"""Workload planner: sizing, optimisation, verification and the description format."""
import contextlib
import io
import json
import math
import os
import random
import unittest

from gpusched import planner as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(ROOT, "examples", "workload.json")


def spec(workloads, objective="deadlines", **cluster):
    c = {"nodes": 2, "gpus_per_node": 8, "gpu": "H100-80GB"}
    c.update(cluster)
    return P.parse_spec({"cluster": c, "objective": objective, "workloads": workloads})


class TestSizing(unittest.TestCase):
    def test_full_training_memory_floor(self):
        s = spec([{"name": "t", "kind": "training", "params_b": 70, "tokens_b": 0.1}], nodes=4)
        w = s.workloads[0]
        # 70B x 16 B = 1120 GB over (80*0.92 - 1 - 6) = 66.6 GB per GPU -> 17 GPUs -> 3 whole nodes
        self.assertEqual(w.shapes[0].gpus, 24)
        self.assertEqual([x.gpus for x in w.shapes], [24, 32])
        self.assertTrue(all(a.hours > b.hours for a, b in zip(w.shapes, w.shapes[1:])))

    def test_training_compute_from_tokens(self):
        s = spec([{"name": "t", "kind": "training", "params_b": 1, "tokens_b": 1, "mfu": 0.5,
                   "parallel_fraction": 1.0}], nodes=1)
        one = s.workloads[0].shapes[0]
        self.assertEqual(one.gpus, 1)
        self.assertAlmostEqual(one.hours, 6e18 / (989e12 * 0.5) / 3600, places=3)

    def test_lora_needs_far_less_memory(self):
        s = spec([{"name": "full", "kind": "training", "params_b": 8, "tokens_b": 1},
                  {"name": "lora", "kind": "training", "params_b": 8, "tokens_b": 1, "method": "lora"}])
        full, lora = s.workloads
        self.assertEqual(full.shapes[0].gpus, 2)  # 128 GB of state
        self.assertEqual(lora.shapes[0].gpus, 1)
        self.assertLess(lora.shapes[0].hours, full.shapes[0].hours * 2)

    def test_measured_job_reproduces_its_runtime(self):
        s = spec([{"name": "m", "kind": "training", "gpus": 8, "hours": 10}])
        (sh,) = s.workloads[0].shapes
        self.assertEqual((sh.gpus, sh.hours), (8, 10))

    def test_inference_tensor_parallel_and_replicas(self):
        s = spec([{"name": "big", "kind": "inference", "params_b": 70, "precision": "bf16", "qps": 4},
                  {"name": "small", "kind": "inference", "params_b": 8, "precision": "fp8", "qps": 40,
                   "output_tokens": 300}])
        big, small = s.workloads
        self.assertEqual(big.shapes[0].gpus, 4)  # 140 GB + 42 GB KV > 2 x 72.6 GB
        self.assertTrue(big.service and small.service)
        tp1 = next(x for x in small.shapes if x.gpus == 1)
        self.assertEqual(tp1.replicas, 2)  # 12,000 tok/s needed, ~6,700 per H100 replica

    def test_batch_count(self):
        s = spec([{"name": "b", "kind": "batch", "gpus": 2, "hours": 1, "count": 5}])
        (sh,) = s.workloads[0].shapes
        self.assertEqual((sh.replicas, sh.total_gpus, sh.gpu_hours), (5, 10, 10))

    def test_speedup_is_sublinear_and_penalises_slow_links(self):
        for n in (2, 4, 8, 16, 64):
            self.assertLessEqual(P.speedup(n, 0.999, 8, "nvswitch"), n)
            self.assertGreater(P.speedup(n, 0.999, 8, "nvswitch"), P.speedup(n // 2, 0.999, 8, "nvswitch"))
            self.assertLess(P.speedup(n, 0.999, 8, "pcie"), P.speedup(n, 0.999, 8, "nvswitch"))

    def test_gpu_counts(self):
        self.assertEqual(P.gpu_counts(1, 32, 8, 4), [1, 2, 4, 8, 16, 24, 32])
        self.assertEqual(P.gpu_counts(3, 16, 8, 4), [4, 8, 16])


class TestSpecErrors(unittest.TestCase):
    def bad(self, workloads, msg, **cluster):
        with self.assertRaises(P.SpecError) as cm:
            spec(workloads, **cluster)
        self.assertIn(msg, str(cm.exception))

    def test_errors(self):
        self.bad([{"name": "x", "kind": "trainnig"}], "kind must be one of")
        self.bad([{"name": "x", "kind": "batch", "hours": 1, "gpu": 2}], "unknown keys")
        self.bad([{"name": "x", "kind": "batch", "gpus": 1}], "needs hours")
        self.bad([{"name": "x", "kind": "batch", "gpus": 12, "hours": 1}], "whole nodes")
        self.bad([{"name": "x", "kind": "training", "params_b": 400, "tokens_b": 1}], "the cluster has 16")
        self.bad([{"name": "x", "kind": "training"}], "training needs")
        self.bad([{"name": "x", "kind": "inference", "params_b": 8, "qps": -1}], "qps must be > 0")
        self.bad([{"name": "x", "kind": "batch", "gpus": 1, "hours": 1},
                  {"name": "x", "kind": "batch", "gpus": 1, "hours": 1}], "unique")
        self.bad([{"name": "s", "kind": "inference", "params_b": 8, "replicas": 16},
                  {"name": "b", "kind": "batch", "gpus": 1, "hours": 1}], "nothing is left")
        with self.assertRaises(P.SpecError):
            P.parse_spec({"cluster": {"gpu": "H900"}, "workloads": [{"kind": "batch", "hours": 1}]})
        with self.assertRaises(P.SpecError):
            P.parse_spec({"workloads": [{"kind": "batch", "hours": 1}], "objective": "fastest"})

    def test_custom_gpu(self):
        s = P.parse_spec({"cluster": {"nodes": 1, "gpus_per_node": 4,
                                      "gpu": {"name": "X", "memory_gb": 24, "tflops": 100}},
                          "workloads": [{"kind": "training", "params_b": 7, "tokens_b": 0.1, "method": "qlora"}]})
        self.assertEqual(s.gpu.name, "X")
        self.assertEqual(s.workloads[0].name, "w1")


class TestOptimiser(unittest.TestCase):
    def test_example_plan(self):
        plan = P.optimize(P.load_spec(EXAMPLE), budget=200)
        self.assertTrue(plan.report.ok, str(plan.report))
        self.assertEqual(plan.best.unfinished, 0)
        self.assertEqual(plan.best.misses, 0)
        self.assertGreater(plan.baseline.misses, 0)
        self.assertLess(plan.best.mean_jct, plan.baseline.mean_jct)
        d = plan.to_dict()
        json.dumps(d)
        self.assertTrue(d["verified"])
        self.assertEqual(len(d["workloads"]), 6)
        text = P.render(plan)
        self.assertIn("Allocation verified", text)
        self.assertIn("chat-api", text)

    def test_deterministic(self):
        s = P.load_spec(EXAMPLE)
        a, b = P.optimize(s, budget=80, seed=3), P.optimize(s, budget=80, seed=3)
        self.assertEqual(a.candidate, b.candidate)

    def test_deadline_forces_wider_shape(self):
        w = [{"name": "t", "kind": "training", "gpu_hours": 64, "deadline_h": 5, "parallel_fraction": 0.99}]
        plan = P.optimize(spec(w, objective="cost"), budget=50)
        self.assertEqual(plan.best.misses, 0)
        self.assertGreaterEqual(plan.to_dict()["workloads"][0]["gpus"], 16)
        relaxed = P.optimize(spec([dict(w[0], deadline_h=100)], objective="cost"), budget=50)
        self.assertLess(relaxed.best.gpu_hours, plan.best.gpu_hours + 1e-9)
        self.assertEqual(relaxed.to_dict()["workloads"][0]["gpus"], 1)

    def test_objectives_trade_off(self):
        s_cost, s_fast = P.load_spec(EXAMPLE, "cost"), P.load_spec(EXAMPLE, "makespan")
        cost, fast = P.optimize(s_cost, budget=150), P.optimize(s_fast, budget=150)
        self.assertLessEqual(cost.best.gpu_hours, fast.best.gpu_hours)
        self.assertLessEqual(fast.best.makespan, cost.best.makespan)
        self.assertEqual(cost.best.misses + fast.best.misses, 0)

    def test_priority_wins_when_capacity_is_short(self):
        w = [{"name": "low", "kind": "batch", "gpus": 8, "hours": 4, "deadline_h": 4},
             {"name": "high", "kind": "batch", "gpus": 8, "hours": 4, "deadline_h": 4, "priority": 5}]
        plan = P.optimize(spec(w, nodes=1), budget=30)
        rows = {r["name"]: r for r in plan.to_dict()["workloads"]}
        self.assertTrue(rows["high"]["deadline_met"])
        self.assertFalse(rows["low"]["deadline_met"])

    def test_never_worse_than_baseline_and_always_verified(self):
        rng = random.Random(5)
        for trial in range(12):
            ws = []
            for i in range(rng.randint(2, 7)):
                k = rng.choice(["training", "batch", "batch", "inference"])
                if k == "training":
                    ws.append({"name": f"t{i}", "kind": k, "gpu_hours": rng.choice([8, 30, 100]),
                               "deadline_h": rng.choice([None, 6, 20]), "submit_h": rng.choice([0, 0, 2])})
                elif k == "batch":
                    ws.append({"name": f"b{i}", "kind": k, "gpus": rng.choice([1, 2, 4, 8, 16]),
                               "hours": rng.choice([0.5, 2, 5]), "count": rng.randint(1, 4),
                               "priority": rng.choice([1, 3])})
                else:
                    ws.append({"name": f"s{i}", "kind": k, "params_b": rng.choice([1, 8]), "replicas": 1})
            ws = [{k: v for k, v in w.items() if v is not None} for w in ws]
            if all(w["kind"] == "inference" for w in ws):
                continue
            obj = P.OBJECTIVES[trial % 4]
            plan = P.optimize(spec(ws, objective=obj, nodes=3, topology=rng.choice(["nvswitch", "quads"]),
                                   nodes_per_rack=2), budget=40, seed=trial)
            self.assertTrue(plan.report.ok, f"trial {trial}: {plan.report}")
            self.assertLessEqual(plan.best.score, plan.baseline.score + 1e-6, f"trial {trial}")

    def test_right_size(self):
        w = [{"name": "a", "kind": "batch", "gpus": 8, "hours": 2, "count": 3, "deadline_h": 2}]
        nodes, plan = P.right_size(spec(w, nodes=1), budget=20)
        self.assertEqual(nodes, 3)
        self.assertEqual(plan.spec.cluster.nodes, 3)
        self.assertTrue(plan.report.ok)


class TestCli(unittest.TestCase):
    def test_main_plan(self):
        import tempfile

        import main

        with tempfile.TemporaryDirectory() as d:
            out, jobs = os.path.join(d, "plan.json"), os.path.join(d, "jobs.json")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main.main(["--plan", EXAMPLE, "--budget", "40", "--plan-json", out, "--emit-jobs", jobs])
            self.assertEqual(rc, 0)
            self.assertIn("Workload plan", buf.getvalue())
            with open(out, encoding="utf-8") as f:
                self.assertTrue(json.load(f)["verified"])
            from gpusched.workloads import load_jobs

            with open(out, encoding="utf-8") as f:
                expected = sum(r["replicas"] for r in json.load(f)["workloads"])
            self.assertEqual(len(load_jobs(jobs)), expected)

    def test_bad_file(self):
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            self.assertEqual(P.main([os.path.join(ROOT, "nope.json")]), 2)
        self.assertIn("error", buf.getvalue())


if __name__ == "__main__":
    unittest.main()


class TestDifficultySuite(unittest.TestCase):
    """The 20 graded levels of gpusched.planner_suite: every one must pass and verify."""

    def test_twenty_levels(self):
        from gpusched import planner_suite as S

        lv = S.levels()
        self.assertEqual(len(lv), 20)
        self.assertEqual([x.difficulty for x in lv[:4]], ["easy"] * 4)
        self.assertEqual([x.difficulty for x in lv[-5:]], ["very hard"] * 5)
        for level in lv:
            with self.subTest(level=level.number, title=level.title):
                r = S.run_level(level)
                self.assertTrue(r["verified"])
                self.assertTrue(r["passed"], r["problems"])
                self.assertGreaterEqual(r["planned"]["makespan_h"], r["makespan_lb"] - 1e-6)

    def test_exported_files_match_the_catalogue(self):
        from gpusched import planner_suite as S

        folder = os.path.join(ROOT, "examples", "workloads")
        files = sorted(f for f in os.listdir(folder) if f.endswith(".json"))
        self.assertEqual(len(files), 20)
        for f, level in zip(files, S.levels()):
            spec = P.load_spec(os.path.join(folder, f))
            self.assertEqual(len(spec.workloads), len(level.spec["workloads"]), f)
