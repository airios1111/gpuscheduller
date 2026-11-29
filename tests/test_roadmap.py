"""Calibration, scheduler sync, trace replay, risk, resizing, MIG, serving SLOs, parallel search, service security."""
import json
import os
import unittest

from gpusched import planner as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def spec(workloads, planning=None, **cluster):
    c = {"nodes": 2, "gpus_per_node": 8, "gpu": "H100-80GB"}
    c.update(cluster)
    d = {"cluster": c, "workloads": workloads}
    if planning:
        d["planning"] = planning
    return P.parse_spec(d)


class TestLicence(unittest.TestCase):
    def test_apache_licence_present(self):
        with open(os.path.join(ROOT, "LICENSE"), encoding="utf-8") as f:
            self.assertIn("Apache License", f.read(200))


class TestCalibration(unittest.TestCase):
    def test_round_trip_recovers_mfu(self):
        from gpusched import calibrate as C

        records = []
        for method, mfu in (("lora", 0.3), ("full", 0.45)):
            for gpus, params, tokens in ((8, 8, 1), (16, 8, 2), (24, 70, 0.4)):
                s = spec([{"name": "x", "kind": "training", "params_b": params, "tokens_b": tokens, "method": method,
                           "mfu": mfu, "min_gpus": gpus, "max_gpus": gpus}], nodes=4).workloads[0].shapes[0]
                records.append({"params_b": params, "tokens_b": tokens, "method": method, "gpus": s.gpus,
                                "hours": s.hours})
        records.append({"params_b": 8, "tokens_b": 1, "gpus": 8, "hours": 0.0001})  # impossible: skipped
        out = C.calibrate(records)
        self.assertEqual(out["planning"]["mfu"], {"full": 0.45, "lora": 0.3})
        self.assertEqual(len(out["report"]["skipped"]), 1)

    def test_planner_uses_calibrated_mfu(self):
        w = [{"name": "t", "kind": "training", "params_b": 8, "tokens_b": 1, "method": "lora"}]
        base = spec(w).workloads[0].shapes[0].hours
        slow = spec(w, planning={"mfu": {"lora": 0.2}}).workloads[0].shapes[0].hours
        self.assertAlmostEqual(slow / base, 0.4 / 0.2, places=3)
        own = spec([dict(w[0], mfu=0.4)], planning={"mfu": 0.2}).workloads[0].shapes[0].hours
        self.assertAlmostEqual(own, base, places=6)  # a workload's own mfu wins
        with self.assertRaises(P.SpecError):
            spec(w, planning={"mfu": {"lora": 2}})

    def test_sacct_parsing(self):
        from gpusched import calibrate as C

        text = ("ft|7200|billing=8,cpu=8,gres/gpu=8,node=1|COMPLETED|params_b=8,tokens_b=1,method=lora\n"
                "bad|5|gres/gpu=1|FAILED|\n"
                "typed|3600|gres/gpu:h100=4|COMPLETED|params_b=1,tokens_b=1\n")
        recs = C.parse_sacct(text)
        self.assertEqual([(r["name"], r["gpus"], r["hours"]) for r in recs], [("ft", 8, 2.0), ("typed", 4, 1.0)])
        self.assertEqual(recs[0]["method"], "lora")


BASE = {"cluster": {"nodes": 4, "gpus_per_node": 8, "node_names": ["gpu-a01", "gpu-a02", "gpu-a03", "gpu-b07"]},
        "workloads": [{"name": "sft", "kind": "training", "gpu_hours": 64, "deadline_h": 12},
                      {"name": "evals", "kind": "batch", "gpus": 2, "hours": 1, "count": 4, "after": "sft"},
                      {"name": "sweep", "kind": "batch", "gpus": 1, "hours": 2, "count": 6}]}


class TestConnectors(unittest.TestCase):
    def test_hostlist_and_times(self):
        from gpusched import connectors as C

        self.assertEqual(C.expand_hostlist("gpu-a[01-03,07],gpu-b1"),
                         ["gpu-a01", "gpu-a02", "gpu-a03", "gpu-a07", "gpu-b1"])
        self.assertAlmostEqual(C.slurm_hours("1-02:30:00"), 26.5)
        self.assertAlmostEqual(C.slurm_hours("45:00"), 0.75)
        self.assertIsNone(C.slurm_hours("UNLIMITED"))

    def test_slurm_state_to_plan(self):
        from gpusched import connectors as C

        hosts = C.node_map(BASE)
        sq = "\n".join(["101|sft|1:00:00|8:00:00|2|gres/gpu:8|gpu-a[01-02]|workload=sft,planned_h=4,priority=3",
                        "102|cpu-job|0:10:00|1:00:00|1|(null)|gpu-a03|",
                        "103|probe|0:30:00|2:00:00|1|gres/gpu:h100:1|gpu-a03|"])
        running, warnings = C.parse_squeue(sq, hosts)
        self.assertEqual([(r["name"], r["gpus"], r["remaining_h"], r.get("nodes")) for r in running],
                         [("sft", 16, 3.0, ["n0", "n1"]), ("probe", 1, 1.5, ["n2"])])
        down = C.parse_sinfo("\n".join(["gpu-a01|mixed", "gpu-a03|allocated", "gpu-b07|drained*", "other|down"]),
                             hosts)
        self.assertEqual(down, ["n3"])
        now = C.live_description(BASE, running, down)
        self.assertNotIn("sft", [w["name"] for w in now["workloads"]])  # it is running, no longer waiting
        plan = P.optimize(P.parse_spec(now))
        self.assertTrue(plan.report.ok, plan.report.violations)
        self.assertGreaterEqual(plan.best.per_workload["evals"]["start"], 3.0 - 1e-9)

    def test_kubernetes_state(self):
        from datetime import datetime, timezone
        from gpusched import connectors as C

        def pod(name, job, node, gpus, start, ann=None, phase="Running"):
            return {"metadata": {"name": name, "namespace": "ml", "labels": {"batch.kubernetes.io/job-name": job},
                                 "annotations": ann or {}},
                    "spec": {"nodeName": node, "containers": [{"resources": {"limits": {"nvidia.com/gpu": gpus}}}]},
                    "status": {"phase": phase, "startTime": start}}
        pods = {"items": [pod("sft-0", "sft", "gpu-a01", 8, "2026-11-29T10:00:00Z",
                              {"gpusched.io/workload": "sft", "gpusched.io/planned-hours": "5"}),
                          pod("sft-1", "sft", "gpu-a02", 8, "2026-11-29T10:00:00Z",
                              {"gpusched.io/workload": "sft", "gpusched.io/planned-hours": "5"}),
                          pod("web-0", "web", "gpu-a03", 0, "2026-11-29T10:00:00Z"),
                          pod("old-0", "old", "gpu-a03", 1, "2026-11-29T09:00:00Z", phase="Succeeded")]}
        nodes = {"items": [{"metadata": {"name": "gpu-a01"}, "status": {"conditions": [{"type": "Ready", "status": "True"}]}},
                           {"metadata": {"name": "gpu-a03"}, "spec": {"unschedulable": True},
                            "status": {"conditions": [{"type": "Ready", "status": "True"}]}},
                           {"metadata": {"name": "gpu-b07"}, "status": {"conditions": [{"type": "Ready", "status": "False"}]}}]}
        now = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
        running, down, warnings = C.parse_k8s(pods, nodes, C.node_map(BASE), now)
        self.assertEqual(running, [{"name": "sft", "gpus": 16, "gpus_per_pod": 8, "remaining_h": 3.0,
                                    "nodes": ["n0", "n1"]}])
        self.assertEqual(down, ["n2", "n3"])

    def test_node_names_validated(self):
        with self.assertRaises(P.SpecError):
            P.parse_spec({"cluster": {"nodes": 2, "node_names": ["a"]},
                          "workloads": [{"name": "x", "kind": "batch", "gpus": 1, "hours": 1}]})


class TestMig(unittest.TestCase):
    def test_mig_pool(self):
        s = P.parse_spec({"cluster": {"pools": [
            {"name": "mig", "nodes": 1, "gpus_per_node": 8, "gpu": "H100-80GB", "mig_profile": "1g.10gb"},
            {"name": "full", "nodes": 1, "gpus_per_node": 8}]},
            "workloads": [{"name": "tiny", "kind": "batch", "gpus": 1, "hours": 1, "count": 20, "pool": "mig"}]})
        mig = s.pools[0]
        self.assertEqual((mig.cfg.gpus_per_node, mig.gpu.memory_gb), (56, 10.0))
        self.assertAlmostEqual(mig.gpu.tflops, 989 / 7)
        plan = P.optimize(s)
        self.assertTrue(plan.report.ok)
        self.assertAlmostEqual(plan.best.makespan, 1.0)  # all 20 run at once on one node's 56 instances
        with self.assertRaises(P.SpecError):
            P.parse_spec({"cluster": {"nodes": 1, "gpu": "L40S-48GB", "mig_profile": "1g.10gb"},
                          "workloads": [{"name": "x", "kind": "batch", "gpus": 1, "hours": 1}]})


if __name__ == "__main__":
    unittest.main()


class TestRisk(unittest.TestCase):
    def test_probabilities_and_margin(self):
        from gpusched import risk

        with open(os.path.join(ROOT, "examples", "workload.json"), encoding="utf-8") as f:
            d = json.load(f)
        r0 = risk.assess(P.optimize(P.parse_spec(d), budget=60), samples=150)
        self.assertEqual(r0["samples"], 150)
        rows = {w["name"]: w for w in r0["workloads"]}
        self.assertLess(rows["eval-suite"]["p_meet"], 0.9)  # zero slack: at risk
        self.assertEqual(rows["llama-70b-sft"]["p_meet"], 1.0)
        d["planning"] = {"duration_margin": 1.2}
        r1 = risk.assess(P.optimize(P.parse_spec(d), budget=60), samples=150)
        self.assertGreater(r1["p_all_deadlines"], r0["p_all_deadlines"])  # the margin buys safety
        zero = risk.assess(P.optimize(P.parse_spec(d), budget=20), samples=5, cv=0.0)
        self.assertEqual(zero["p_all_deadlines"], 1.0)  # no scatter, nominal times: always met
