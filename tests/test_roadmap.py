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


class TestResize(unittest.TestCase):
    DESC = {"cluster": {"nodes": 4, "gpus_per_node": 8},
            "running": [{"name": "pretrain", "gpus": 8, "remaining_h": 12, "nodes": ["n0"], "deadline_h": 6,
                         "priority": 3, "resize": {"checkpoint_h": 0.3, "parallel_fraction": 0.995}}],
            "workloads": [{"name": "evals", "kind": "batch", "gpus": 1, "hours": 1, "count": 4, "after": "pretrain"}]}

    def test_resize_meets_deadline(self):
        spec = P.parse_spec(self.DESC)
        w = spec.workloads[0]
        self.assertEqual(w.shapes[0].label, "running")
        self.assertTrue(all(s.label == "resize" for s in w.shapes[1:]))
        work = 12 * P.speedup(8, 0.995, 8, "nvswitch")
        s32 = next(s for s in w.shapes if s.gpus == 32)
        self.assertAlmostEqual(s32.hours, 0.3 + work / P.speedup(32, 0.995, 8, "nvswitch"), places=3)
        plan = P.optimize(spec)
        self.assertTrue(plan.report.ok, plan.report.violations)
        self.assertEqual(plan.best.misses, 0)
        self.assertEqual(w.shapes[plan.candidate.shapes[0]].label, "resize")

    def test_kept_when_on_time(self):
        d = json.loads(json.dumps(self.DESC))
        d["running"][0]["deadline_h"] = 20
        d["objective"] = "cost"
        plan = P.optimize(P.parse_spec(d))
        self.assertEqual(plan.candidate.shapes[0], 0)  # a restart only adds GPU-hours: keep it running

    def test_export_marks_resize(self):
        import tempfile
        from gpusched import exporters

        plan = P.optimize(P.parse_spec(self.DESC))
        with tempfile.TemporaryDirectory() as out:
            exporters.export_slurm(plan, out)
            sub = open(os.path.join(out, "submit.sh"), encoding="utf-8").read()
            self.assertIn("# Resize pretrain", sub)
            self.assertIn("pretrain.sbatch", sub)

    def test_connector_adds_resize(self):
        from gpusched import connectors as C

        base = {"cluster": {"nodes": 4}, "workloads": [
            {"name": "sft", "kind": "training", "gpu_hours": 64, "checkpoint_h": 0.2, "max_gpus": 16}]}
        now = C.live_description(base, [{"name": "sft", "gpus": 8, "remaining_h": 5}], [])
        self.assertEqual(now["running"][0]["resize"], {"checkpoint_h": 0.2, "max_gpus": 16})
        self.assertEqual(now["workloads"], [])
        P.parse_spec(dict(now, workloads=[{"name": "x", "kind": "batch", "gpus": 1, "hours": 1}]))


class TestTraces(unittest.TestCase):
    def test_generic_trace_replay(self):
        import csv
        import random
        import tempfile
        from gpusched import traces

        r = random.Random(3)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.csv")
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["job_id", "user", "gpu_num", "submit_time", "duration"])
                t = 1_600_000_000
                for k in range(40):
                    t += r.expovariate(1 / 900)
                    w.writerow([f"x{k}", f"u{k % 3}", r.choice([1, 2, 4, 8, 12]), int(t), int(r.lognormvariate(8, 1))])
                w.writerow(["huge", "u0", 1024, t + 10, 3600])
                w.writerow(["tiny", "u0", 1, t + 20, 30])
            desc, info = traces.to_description(traces.read_generic(path), nodes=4, max_jobs=30)
        self.assertEqual(info["jobs"], 30)
        self.assertEqual(desc["workloads"][0]["submit_h"], 0)
        self.assertTrue(all(w["gpus"] in (1, 2, 4, 8, 16) for w in desc["workloads"]))  # 12 -> 2 whole nodes
        rep = traces.replay(desc, budget=60)
        self.assertTrue(rep["verified"])
        best = min(rep["rows"][p]["late_h"] for p in traces.POLICIES)
        self.assertLessEqual(rep["rows"]["planner"]["late_h"], best + 1e-6)

    def test_pai_and_philly_readers(self):
        import tempfile
        from gpusched import traces

        with tempfile.TemporaryDirectory() as d:
            pai = os.path.join(d, "pai.csv")
            with open(pai, "w", encoding="utf-8") as f:
                f.write("j1,worker,2,Terminated,100,3700,600,29,50,V100\n"
                        "j2,worker,1,Failed,100,200,600,29,100,V100\n"
                        "j3,ps,1,Terminated,100,3700,600,29,,\n")
            self.assertEqual(traces.read_pai(pai), [{"submit_s": 100.0, "duration_s": 3600.0, "gpus": 1,
                                                     "name": "j1.worker"}])
            ph = os.path.join(d, "philly.json")
            with open(ph, "w", encoding="utf-8") as f:
                json.dump([{"jobid": "a", "vc": "vc1", "status": "Pass", "submitted_time": "2017-10-03 02:00:00",
                            "attempts": [{"start_time": "2017-10-03 02:10:00", "end_time": "2017-10-03 04:10:00",
                                          "detail": [{"ip": "x", "gpus": ["gpu0", "gpu1"]}]}]},
                           {"jobid": "b", "status": "Killed", "attempts": []}], f)
            jobs = traces.read_philly(ph)
        self.assertEqual([(j["gpus"], j["duration_s"], j["team"]) for j in jobs], [(2, 7200.0, "vc1")])


class TestRankOrder(unittest.TestCase):
    def test_late_high_priority_job_jumps_the_queue(self):
        from gpusched.model import ClusterConfig, Job
        from gpusched.simulator import SchedulerConfig, simulate
        from gpusched.verify import audited_simulate

        cfg = ClusterConfig(1, 8, "nvswitch", 1)
        jobs = [Job("urgent", 8, 1, duration=1, arrival=0.5), Job("a", 8, 1, duration=1, arrival=0),
                Job("b", 8, 1, duration=1, arrival=0.1)]
        res = simulate(cfg, jobs, SchedulerConfig(placement="firstfit", order="rank", blocking="strict"))
        self.assertEqual(res.jobs["urgent"].first_start, 1.0)  # ahead of b, which arrived earlier
        self.assertEqual(res.jobs["b"].first_start, 2.0)
        _, report = audited_simulate(cfg, jobs, SchedulerConfig(placement="firstfit", order="rank", blocking="strict"))
        self.assertTrue(report.ok, report.violations)


class TestServing(unittest.TestCase):
    def test_latency_target_caps_batch(self):
        base = {"name": "chat", "kind": "inference", "params_b": 70, "precision": "fp8", "qps": 4, "output_tokens": 300}
        free = spec([base], nodes=4).workloads[0].shapes
        slo = spec([dict(base, latency_slo_ms=30)], nodes=4).workloads[0].shapes
        self.assertNotIn("ms/token", free[0].detail)
        tp2 = next(s for s in slo if s.label == "tp2")
        self.assertIn("ms/token", tp2.detail)
        self.assertGreater(tp2.replicas, next(s for s in free if s.label == "tp2").replicas)  # smaller batch
        self.assertIn("tp8", [s.label for s in slo])  # wider TP offered to meet the target
        with self.assertRaises(P.SpecError):
            spec([dict(base, latency_slo_ms=1)], nodes=4)

    def test_peaks_need_room(self):
        d = {"cluster": {"nodes": 2, "gpus_per_node": 8},
             "planning": {"horizon_h": 24},
             "workloads": [{"name": "chat", "kind": "inference", "params_b": 8, "qps": 1, "output_tokens": 200,
                            "max_batch": 8, "qps_profile": [{"from_h": 4, "to_h": 8, "qps": 40}]},
                           {"name": "sft", "kind": "training", "gpu_hours": 60, "deadline_h": 30}]}
        s = P.parse_spec(d)
        chat = s.workloads[0].shapes[0]
        self.assertEqual(chat.bursts[0][:2], (4.0, 4.0))
        extra = chat.bursts[0][2]
        self.assertEqual(extra, 9)
        plan = P.optimize(s)
        self.assertTrue(plan.report.ok, plan.report.violations)
        self.assertEqual(plan.best.per_workload["chat"]["peak_late_h"], 0.0)
        self.assertEqual(plan.best.misses, 0)
        # sft on 8 GPUs from t=0 (to 7.6 h) leaves 7 GPUs for the 9 peak replicas at 4 h
        wide = P.Candidate((0, 3), plan.candidate.order, "firstfit", "strict")
        self.assertGreater(P.evaluate(s, wide).per_workload["chat"]["peak_late_h"], 0)

    def test_profile_repeats_daily(self):
        s = spec([{"name": "c", "kind": "inference", "params_b": 8, "qps": 1, "max_batch": 8,
                   "qps_profile": [{"from_h": 9, "to_h": 17, "qps": 20}]}],
                 planning={"horizon_h": 60}, nodes=2)
        self.assertEqual([b[:2] for b in s.workloads[0].shapes[0].bursts], [(9.0, 8.0), (33.0, 8.0), (57.0, 3.0)])
        with self.assertRaises(P.SpecError):
            spec([{"name": "c", "kind": "inference", "params_b": 8, "qps_profile": [{"from_h": 9, "to_h": 30, "qps": 1}]}])


def _two_pools(n=24, seed=1):
    import random

    r = random.Random(seed)
    pools = [{"name": "h100", "nodes": 4, "gpus_per_node": 8, "gpu": "H100-80GB"},
             {"name": "a100", "nodes": 4, "gpus_per_node": 8, "gpu": "A100-80GB"}]
    ws = []
    for k in range(n):
        sub = round(r.uniform(0, 8), 1)
        ws.append({"name": f"t{k}", "kind": "training", "gpu_hours": r.choice([8, 16, 32, 64]), "max_gpus": 16,
                   "pool": r.choice(["h100", "a100"]), "submit_h": sub, "deadline_h": round(sub + r.uniform(3, 12), 1)})
    return {"cluster": {"pools": pools}, "workloads": ws}


class TestParallel(unittest.TestCase):
    def test_parallel_search(self):
        spec = P.parse_spec(_two_pools())
        plan = P.optimize(spec, 40, time_limit=8, workers=2)
        self.assertTrue(plan.report.ok, plan.report.violations)
        self.assertIn("parallel search", plan.seed_name)
        best_policy = min(P.evaluate(spec, c).score for c in P.policy_candidates(spec).values())
        self.assertLessEqual(plan.best.score, best_policy + 1e-6)

    def test_split_by_pool(self):
        from gpusched import parallel

        spec = P.parse_spec(_two_pools())
        self.assertEqual(sorted(parallel.pool_groups(spec)), ["a100", "h100"])
        plan = parallel.optimize_split(spec, 60, workers=2)
        self.assertTrue(plan.report.ok, plan.report.violations)
        self.assertIn("split by pool", plan.seed_name)
        d = _two_pools()
        del d["workloads"][0]["pool"]  # may run on either pool: no clean split
        self.assertIsNone(parallel.pool_groups(P.parse_spec(d)))

    def test_release_keeps_index_consistent(self):
        from gpusched.model import ClusterConfig, Cluster, IndexedCluster

        c = IndexedCluster(Cluster.build(ClusterConfig(3, 8, "nvswitch", 1)).specs)
        c.allocate("a", [(0, (0, 1, 2)), (1, (0, 1, 2, 3, 4, 5, 6, 7))])
        c.allocate("b", [(0, (5,))])
        c.release("a")
        self.assertEqual(c.free_total, 23)
        self.assertEqual([c.free_count(n) for n in range(3)], [7, 8, 8])
        self.assertEqual(c.pod_capacity(8), 2)
        self.assertEqual(c.best_node(7, "binpack"), 0)
