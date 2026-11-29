"""Workload planner: sizing, optimisation, verification and the description format."""
import contextlib
import io
import json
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


class TestDependencies(unittest.TestCase):
    def test_dependent_starts_after_every_dependency(self):
        s = spec([{"name": "train", "kind": "training", "gpu_hours": 32, "deadline_h": 12},
                  {"name": "eval", "kind": "batch", "gpus": 2, "hours": 1, "count": 3, "after": "train"},
                  {"name": "ship", "kind": "batch", "gpus": 1, "hours": 0.5, "after": ["eval"]}])
        plan = P.optimize(s, budget=60)
        self.assertTrue(plan.report.ok, plan.report.violations)
        per = plan.best.per_workload
        self.assertGreaterEqual(per["eval"]["start"], per["train"]["end"] - 1e-9)
        self.assertGreaterEqual(per["ship"]["start"], per["eval"]["end"] - 1e-9)

    def test_dependency_errors(self):
        bad = [
            [{"name": "a", "kind": "batch", "gpus": 1, "hours": 1, "after": "zz"}],
            [{"name": "a", "kind": "batch", "gpus": 1, "hours": 1, "after": "a"}],
            [{"name": "a", "kind": "batch", "gpus": 1, "hours": 1, "after": "b"},
             {"name": "b", "kind": "batch", "gpus": 1, "hours": 1, "after": "a"}],
            [{"name": "svc", "kind": "inference", "params_b": 1, "replicas": 1},
             {"name": "a", "kind": "batch", "gpus": 1, "hours": 1, "after": "svc"}],
        ]
        for w in bad:
            with self.subTest(w=w):
                with self.assertRaises(P.SpecError):
                    spec(w)

    def test_verifier_catches_a_broken_dependency(self):
        from gpusched.model import ClusterConfig, Job
        from gpusched.simulator import SchedulerConfig, simulate
        from gpusched.verify import verify_simulation

        jobs = [Job("a", 4, duration=2.0), Job("b", 4, duration=1.0, after=("a",))]
        result = simulate(ClusterConfig(1, 8), jobs, SchedulerConfig())
        self.assertTrue(verify_simulation(result).ok)
        self.assertGreaterEqual(result.jobs["b"].first_start, 2.0 - 1e-9)
        result.jobs["b"].history[0][0] = 0.5  # pretend b started before a finished
        self.assertIn("dependency", verify_simulation(result).rules_broken())


MIXED = {"pools": [{"name": "h100", "nodes": 1, "gpus_per_node": 8, "gpu": "H100-80GB", "price_per_gpu_hour": 4.0},
                   {"name": "a100", "nodes": 1, "gpus_per_node": 8, "gpu": "A100-80GB", "price_per_gpu_hour": 1.6}]}


class TestPools(unittest.TestCase):
    def test_shapes_on_every_pool_and_measured_times_scale(self):
        s = P.parse_spec({"cluster": MIXED, "workloads": [
            {"name": "t", "kind": "training", "gpu_hours": 16, "parallel_fraction": 1.0},
            {"name": "b", "kind": "batch", "gpus": 1, "hours": 1, "pool": "a100"}]})
        t, b = s.workloads
        self.assertEqual({x.pool for x in t.shapes}, {"h100", "a100"})
        one = {x.pool: x.hours for x in t.shapes if x.gpus == 1}
        self.assertAlmostEqual(one["a100"] / one["h100"], 989 / 312, places=3)
        self.assertEqual([x.pool for x in b.shapes], ["a100"])

    def test_plan_respects_pools_and_prices(self):
        s = P.parse_spec({"cluster": MIXED, "objective": "cost", "workloads": [
            {"name": "t", "kind": "training", "gpu_hours": 40, "deadline_h": 30},
            {"name": "b", "kind": "batch", "gpus": 2, "hours": 1, "count": 2, "pool": "a100"}]})
        plan = P.optimize(s, budget=80)
        self.assertTrue(plan.report.ok, plan.report.violations)
        jobs = {j.id: j for j in plan.jobs()}
        result = plan.best.result
        pool_of = {i: sp.pool for i, sp in enumerate(result.cluster.specs)}
        for jid, st in result.jobs.items():
            for node, _ in st.history[0][2]:
                self.assertEqual(pool_of[node], jobs[jid].pool or pool_of[node])
        self.assertEqual({jobs[j].pool for j in jobs if j.startswith("b")}, {"a100"})
        # an H100 is 3.2x faster for 2.5x the price, so the cheapest plan trains on H100
        self.assertEqual(jobs["t"].pool, "h100")
        self.assertAlmostEqual(plan.best.cost, sum(
            sh.gpu_hours * s.price(sh.pool) for w, k in zip(s.workloads, plan.candidate.shapes)
            for sh in [w.shapes[k]]), places=6)

    def test_pool_errors(self):
        with self.assertRaises(P.SpecError):
            P.parse_spec({"cluster": MIXED, "workloads": [{"name": "x", "kind": "batch", "gpus": 1, "hours": 1,
                                                           "pool": "nope"}]})
        with self.assertRaises(P.SpecError):
            spec([{"name": "x", "kind": "batch", "gpus": 1, "hours": 1, "pool": "h100"}])
        with self.assertRaises(P.SpecError):
            P.parse_spec({"cluster": {**MIXED, "nodes": 2}, "workloads": [{"name": "x", "kind": "batch",
                                                                          "gpus": 1, "hours": 1}]})

    def test_verifier_catches_a_pod_outside_its_pool(self):
        from gpusched.model import ClusterConfig, Job, PoolConfig
        from gpusched.simulator import SchedulerConfig, simulate
        from gpusched.verify import verify_simulation

        cfg = ClusterConfig(1, 8, pools=(PoolConfig("x", 1, 8), PoolConfig("y", 1, 8)))
        result = simulate(cfg, [Job("j", 4, duration=1.0, pool="y")], SchedulerConfig(placement="firstfit"))
        self.assertTrue(verify_simulation(result).ok)
        self.assertEqual(result.cluster.specs[result.jobs["j"].history[0][2][0][0]].pool, "y")
        result.jobs["j"].history[0][2] = [(0, (0, 1, 2, 3))]  # move it onto pool x
        self.assertIn("shape", verify_simulation(result).rules_broken())


class TestSearch(unittest.TestCase):
    def test_exact_mode_matches_brute_force(self):
        from gpusched import planner_bench as B

        for seed in range(3):
            s = B.random_spec(5000 + seed, "small")
            if P.decision_space(s) > P.EXACT_LIMIT:
                continue
            plan = P.optimize(s, verify=False)
            self.assertTrue(plan.exact)
            self.assertAlmostEqual(plan.best.score, B.exhaustive(s).score, places=6)

    def test_job_that_only_fits_after_a_service_is_unfinished(self):
        # 16 GPUs, a service holds 2: a 16-GPU shape can only start when the service ends, so it never runs
        s = spec([{"name": "svc", "kind": "inference", "params_b": 1, "replicas": 2},
                  {"name": "t", "kind": "training", "gpu_hours": 10, "min_gpus": 16}])
        o = P.evaluate(s, P.Candidate((0, 0), (1,), "firstfit", "backfill"))
        self.assertEqual(o.unfinished, 1)

    def test_planner_beats_production_policies(self):
        from gpusched import planner_bench as B

        r = B.compare_policies(instances=4, budget=60)
        s = r["summary"]
        self.assertEqual(s["planner"]["ties_or_beats_best_policy"], 4)
        self.assertLessEqual(s["planner"]["late"], min(s[p]["late"] for p in B.POLICIES) + 1e-6)


class TestScale(unittest.TestCase):
    def _big(self, n, nodes):
        rng = random.Random(7)
        w = []
        for i in range(n):
            d = {"name": f"w{i:03d}", "kind": "batch", "gpus": rng.choice([1, 2, 4, 8]),
                 "hours": round(rng.uniform(0.5, 4), 1), "count": rng.randint(1, 3)}
            if rng.random() < 0.5:
                d["deadline_h"] = round(rng.uniform(2, 20), 1)
            w.append(d)
        return P.parse_spec({"cluster": {"nodes": nodes, "gpus_per_node": 8}, "workloads": w})

    def test_time_limit_returns_a_plan_in_time(self):
        import time
        s = self._big(120, 16)
        t0 = time.perf_counter()
        plan = P.optimize(s, budget=10_000, time_limit=2.0, verify=False)
        self.assertLess(time.perf_counter() - t0, 2.0 + 5.0)  # at most one evaluation past the limit
        self.assertLessEqual(plan.best.score, plan.baseline.score)

    def test_large_report_is_summarised(self):
        s = self._big(60, 8)
        text = P.render(P.optimize(s, budget=5, time_limit=2.0))
        self.assertIn("60 workloads: showing late workloads and services only", text)
        self.assertNotIn("Timeline", text)

    def test_indexed_cluster_matches_plain_cluster(self):
        from gpusched.model import Cluster, ClusterConfig, IndexedCluster
        from gpusched.placement import place_pods

        rng = random.Random(3)
        cfg = ClusterConfig(6, 8, "quads", 2)
        fast, plain = IndexedCluster.build(cfg), Cluster.build(cfg)
        live = []
        for step in range(400):
            if live and rng.random() < 0.4:
                jid = live.pop(rng.randrange(len(live)))
                self.assertEqual(fast.release(jid), plain.release(jid))
                continue
            k, pods, pol = rng.choice([1, 2, 4, 8]), rng.choice([1, 1, 2]), rng.choice(["firstfit", "binpack", "spread", "topology"])
            a, b = place_pods(fast, k, pods, pol), place_pods(plain, k, pods, pol)
            self.assertEqual(a, b, (step, k, pods, pol))
            self.assertEqual(fast.pod_capacity(k), plain.pod_capacity(k))
            if a:
                fast.allocate(f"j{step}", a)
                plain.allocate(f"j{step}", b)
                live.append(f"j{step}")
            self.assertEqual(fast.owner, plain.owner)
            self.assertEqual(fast.free_total, plain.free_total)


class TestReplanning(unittest.TestCase):
    LIVE = {"cluster": {"nodes": 4, "gpus_per_node": 8, "unavailable_nodes": ["n3"]},
            "planning": {"duration_margin": 1.2},
            "running": [{"name": "sft", "gpus": 16, "remaining_h": 2.5, "nodes": ["n0", "n1"], "priority": 3,
                         "deadline_h": 6}],
            "workloads": [{"name": "lora", "kind": "training", "params_b": 8, "tokens_b": 1, "method": "lora",
                           "deadline_h": 8},
                          {"name": "evals", "kind": "batch", "gpus": 2, "hours": 1, "count": 4, "after": "sft"}]}

    def test_running_jobs_down_nodes_and_margin(self):
        plan = P.optimize(P.parse_spec(self.LIVE))
        self.assertTrue(plan.report.ok, plan.report.violations)
        res = plan.best.result
        name = {i: sp.name for i, sp in enumerate(res.cluster.specs)}
        self.assertEqual(sorted(name[n] for n, _ in res.jobs["sft"].history[0][2]), ["n0", "n1"])
        self.assertAlmostEqual(res.jobs["sft"].end_time, 3.0)  # 2.5 h x 1.2
        for jid, st in res.jobs.items():  # nothing but the placeholder uses the down node
            if st.history and jid != "_down_n3":
                self.assertNotIn("n3", [name[n] for n, _ in st.history[0][2]])
        self.assertGreaterEqual(plan.best.per_workload["evals"]["start"], 3.0 - 1e-9)
        self.assertNotIn("sft", [plan.spec.workloads[i].name for i in plan.candidate.order])  # never reordered

    def test_running_errors(self):
        bad = [{"name": "x", "gpus": 8, "remaining_h": 1, "nodes": ["n99"]},
               {"name": "x", "gpus": 12, "gpus_per_pod": 8, "remaining_h": 1},
               {"name": "x", "gpus": 8}]
        for r in bad:
            with self.subTest(r=r), self.assertRaises(P.SpecError):
                P.parse_spec({"cluster": {"nodes": 2}, "running": [r], "workloads": []})
        with self.assertRaises(P.SpecError):
            P.parse_spec({"cluster": {"nodes": 2}, "planning": {"duration_margin": 0.8},
                          "workloads": [{"name": "a", "kind": "batch", "gpus": 1, "hours": 1}]})

    def test_rolling_horizon(self):
        from gpusched import replan

        with open(EXAMPLE, encoding="utf-8") as f:
            d0 = json.load(f)
        p0 = P.optimize(P.parse_spec(d0)).to_dict()
        d1 = replan.advance(d0, p0, 4.0)
        rows = {w["name"]: w for w in p0["workloads"]}
        done = sorted(n for n, w in rows.items() if w["end_h"] is not None and w["end_h"] <= 4.0)
        self.assertEqual(sorted(d1["_replanned"]["finished"]), done)
        self.assertTrue(done)
        live = {n for n, w in rows.items() if w["start_h"] is not None and w["start_h"] < 4.0
                and (w["end_h"] is None or w["end_h"] > 4.0) and w["kind"] != "inference"}
        self.assertEqual({r["name"].split("#")[0] for r in d1.get("running", [])}, live)
        (r,) = [r for r in d1["running"] if r["name"] == "llama-70b-sft"]
        w = rows["llama-70b-sft"]
        self.assertEqual((r["gpus"], sorted(r["nodes"])), (w["gpus"], sorted(w["nodes"])))
        self.assertAlmostEqual(r["remaining_h"], w["end_h"] - 4.0, places=2)
        p1 = P.optimize(P.parse_spec(d1))
        self.assertTrue(p1.report.ok)
        self.assertEqual(p1.best.misses, 0)
        # a node fails: the job running there goes back to the queue
        bad = r["nodes"][-1]
        d2 = replan.advance(d1, p1.to_dict(), 1.0, down=[bad])
        self.assertNotIn("llama-70b-sft", [x["name"] for x in d2.get("running", [])])
        self.assertTrue(all(bad not in x.get("nodes", []) for x in d2.get("running", [])))
        self.assertIn("llama-70b-sft", [x["name"] for x in d2["workloads"]])
        self.assertEqual(d2["cluster"]["unavailable_nodes"], [bad])
        P.parse_spec(d2)  # still a valid description

    def test_verifier_catches_a_pinned_job_moved(self):
        from gpusched.model import ClusterConfig, Job
        from gpusched.simulator import SchedulerConfig, simulate
        from gpusched.verify import verify_simulation

        result = simulate(ClusterConfig(2, 8), [Job("j", 8, duration=1.0, nodes=("n1",))], SchedulerConfig())
        self.assertTrue(verify_simulation(result).ok)
        self.assertEqual(result.jobs["j"].history[0][2][0][0], 1)
        result.jobs["j"].history[0][2] = [(0, tuple(range(8)))]
        self.assertIn("shape", verify_simulation(result).rules_broken())


class TestExporters(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp()

    def _plan(self, path):
        return P.optimize(P.load_spec(os.path.join(ROOT, "examples", path)), budget=40)

    def test_slurm_pipeline(self):
        from gpusched import exporters as X

        plan = self._plan("pipeline.json")
        files = X.export_slurm(plan, self.tmp)
        names = {os.path.basename(f) for f in files}
        self.assertEqual(names, {"pretrain.sbatch", "evaluate.sbatch", "finetune.sbatch", "red-team.sbatch",
                                 "sweep.sbatch", "submit.sh"})
        with open(os.path.join(self.tmp, "submit.sh"), encoding="utf-8") as f:
            sub = f.read()
        # dependencies become afterok chains, submitted after what they depend on
        self.assertIn("--dependency=afterok:${JID_pretrain}", sub)
        self.assertLess(sub.index("JID_pretrain=$("), sub.index("JID_evaluate=$("))
        self.assertLess(sub.index("JID_evaluate=$("), sub.index("JID_finetune=$("))
        with open(os.path.join(self.tmp, "sweep.sbatch"), encoding="utf-8") as f:
            sweep = f.read()
        self.assertIn("#SBATCH --array=0-15", sweep)
        self.assertIn("#SBATCH --gres=gpu:1", sweep)

    def test_kueue_mixed_pools(self):
        from gpusched import exporters as X

        plan = self._plan("mixed-pools.json")
        X.export_kueue(plan, self.tmp, namespace="ml")
        with open(os.path.join(self.tmp, "00-kueue-setup.yaml"), encoding="utf-8") as f:
            setup = f.read()
        for fl, quota in (("h100", 16), ("a100", 24)):
            self.assertIn(f'gpusched.io/pool: "{fl}"', setup)
            self.assertIn(f"nominalQuota: {quota}", setup)
        rows = {w.name: (w, w.shapes[k]) for w, k in zip(plan.spec.workloads, plan.candidate.shapes)}
        for name, (w, s) in rows.items():
            with open(os.path.join(self.tmp, f"{X._safe(name)}.yaml"), encoding="utf-8") as f:
                doc = f.read()
            self.assertIn('namespace: "ml"', doc)
            self.assertIn(f"nvidia.com/gpu: {s.gpus_per_pod}", doc)
            self.assertIn(f'gpusched.io/pool: "{s.pool}"', doc)
            self.assertIn('kind: "Deployment"' if w.service else "suspend: true", doc)

    def test_yaml_scalars_are_quoted(self):
        from gpusched import exporters as X

        text = X._yaml({"a": "x: y", "b": [1, "#c"], "c": {}, "d": True})
        self.assertEqual(text, 'a: "x: y"\nb:\n  - 1\n  - "#c"\nc: {}\nd: true')
