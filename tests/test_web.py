"""Tests for the web dashboard: analytical models, the HTTP API and the facility agents."""
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from gpusched.live import SimEnvironment
from gpusched.live.backend import power_perf
from gpusched.web import models as M
from gpusched.web.modules import MODULES, registry, run_section
from gpusched.web.server import LiveSession, make_handler


class TestModels(unittest.TestCase):
    def test_every_section_runs_with_defaults(self):
        for mod in MODULES:
            for sec in mod.sections:
                r = run_section(mod.id, sec.id, {})
                self.assertTrue(r["metrics"], f"{mod.id}/{sec.id}")
                json.dumps(r)
        self.assertEqual(len(registry()["modules"]), 15)

    def test_amdahl_matches_llnl_table(self):
        self.assertAlmostEqual(M.amdahl(0.5, 10), 1.82, places=2)
        self.assertAlmostEqual(M.amdahl(0.95, 100), 16.81, places=1)
        self.assertAlmostEqual(M.amdahl(0.99, 1000), 90.99, places=2)

    def test_1f1b_bubble_matches_formula(self):
        p, m = 4, 8
        _, makespan = M.one_f_one_b(p, m)
        ideal = m * 3.0  # forward 1 + backward 2 per micro-batch
        self.assertAlmostEqual(1 - ideal / makespan, (p - 1) / (m + p - 1))

    def test_occupancy_and_coalescing(self):
        blocks, occ, limiter, _ = M.occupancy("H100 (sm_90)", 256, 64, 16 * 1024)
        self.assertEqual((blocks, occ, limiter), (4, 50.0, "registers"))
        r = M.b12_occupancy(stride=32, elem_bytes=4)
        self.assertEqual(r["metrics"][2]["value"], "12%")  # 32 sectors for 128 useful bytes

    def test_speculative_and_power(self):
        r = M.b15_speculative(acceptance=0.7, draft_tokens=4, cost_ratio=0.05)
        self.assertEqual(r["metrics"][0]["value"], "2.31×")
        self.assertEqual(power_perf(700), 1.0)
        self.assertLess(power_perf(300), power_perf(450))
        best = M.b05_power()["metrics"][2]["value"]
        self.assertIn(best, ("375 W", "400 W", "425 W"))

    def test_parallel_os_models_behave(self):
        smp = M.parallel_os("smp", "uma", cores=64, sockets=4, load=1.0)
        sep = M.parallel_os("sep", "uma", cores=64, sockets=4, load=1.0)
        self.assertGreater(sep["throughput"], smp["throughput"])  # the kernel lock caps SMP
        numa = M.parallel_os("sep", "numa", remote_frac=0.5)
        norma = M.parallel_os("sep", "norma", remote_frac=0.5)
        self.assertGreater(norma["mem_ns"], numa["mem_ns"] * 3)


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = LiveSession("Steady mix")
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.session))
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def get(self, path, raw=False):
        with urllib.request.urlopen(self.url + path, timeout=30) as r:
            data = r.read()
        return data if raw else json.loads(data)

    def post(self, body, path="/api/cmd"):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    def test_pages_and_state(self):
        self.assertIn(b"GPU Cluster", self.get("/", raw=True))
        self.assertIn(b"Charts", self.get("/static/charts.js", raw=True))
        self.assertEqual(self.get("/api/modules")["modules"][0]["id"], "b01")
        self.assertIn("metrics", self.get("/api/model/b03/mig?p4=2&gpus=2"))
        st = self.get("/api/state")
        self.assertEqual(len(st["nodes"]), 8)
        self.assertIn("history", st)
        self.assertNotIn("history", self.get("/api/state?hist=0"))
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.get("/static/../server.py")
        self.assertEqual(cm.exception.code, 404)
        cm.exception.close()

    def test_commands(self):
        ok = lambda body: self.assertTrue(self.post(body)["ok"], body)  # noqa: E731
        ok({"cmd": "step", "seconds": 1200})
        for body in ({"cmd": "env", "attr": "tdp_cap", "value": 450}, {"cmd": "env", "attr": "fan", "value": "quiet"},
                     {"cmd": "env", "attr": "ckpt_mode", "value": "async"}, {"cmd": "fault", "kind": "thermal", "node": 0, "gpu": 1},
                     {"cmd": "autoscaler", "enabled": True, "min_nodes": 2}, {"cmd": "cloud", "enabled": True, "threshold_wait": 30},
                     {"cmd": "chaos", "enabled": True, "interval": 600}, {"cmd": "canary", "action": "start"},
                     {"cmd": "param", "key": "reserve", "value": 6}, {"cmd": "target", "key": "util", "value": 80},
                     {"cmd": "algorithm", "cls": "batch", "queue_policy": "tiresias"}, {"cmd": "profile", "name": "LLM training"},
                     {"cmd": "timestamp", "note": "test"}, {"cmd": "benchmark", "node": 0, "gpu": 0}):
            ok(body)
        self.assertFalse(self.post({"cmd": "env", "attr": "fan", "value": "turbo"})["ok"])
        self.assertFalse(self.post({"cmd": "env", "attr": "__class__", "value": 1})["ok"])
        self.assertFalse(self.post({"cmd": "submit", "cls": "batch", "pods": 1, "gpus_per_pod": 1, "minutes": 1,
                                    "priority": 50, "command": "rm -rf /"})["ok"])  # commands disabled by default
        ok({"cmd": "step", "seconds": 1800})
        st = self.get("/api/state")
        jid = st["active"][0]["id"]
        for op in ("checkpoint", "protect", "interrupt", "resume"):
            ok({"cmd": "job", "op": op, "id": jid})
        self.assertIn(b"gpusched_utilization_percent", self.get("/metrics", raw=True))
        self.assertIn(b"health report", self.get("/api/report", raw=True))
        self.assertIn(b"timestamp", self.get("/api/audit", raw=True))
        self.assertIn("map", self.get("/api/replay?t=600"))
        dump = self.get("/api/dump")
        self.assertTrue(self.post(dump, "/api/restore")["ok"])


class TestFacility(unittest.TestCase):
    def test_canary_rolls_back_a_bad_driver(self):
        env = SimEnvironment("Steady mix", seed=2)
        c = env.ctrl
        c.facility.canary.start(c, regression=True)
        env.step(4 * 3600)
        self.assertEqual(c.facility.canary.status, "rolled back")
        self.assertTrue(all(c.facility.canary.version(n) == "550.54" for n in range(8)))

    def test_canary_completes_a_good_driver(self):
        env = SimEnvironment("Steady mix", seed=2)
        c = env.ctrl
        c.facility.canary.start(c, regression=False)
        env.step(5 * 3600)
        self.assertEqual(c.facility.canary.status, "done")

    def test_autoscaler_powers_off_and_boots(self):
        env = SimEnvironment("Steady mix", seed=1, warm_start=False)
        c = env.ctrl
        c.gen.enabled = False
        a = c.facility.autoscaler
        a.enabled, a.idle_down, a.min_nodes = True, 120, 2
        env.step(600)
        self.assertGreaterEqual(len(c.powered_off), 5)
        c.burst("batch", 40)
        env.step(600)
        self.assertLess(len(c.powered_off), 5)

    def test_cloud_burst_runs_jobs_off_cluster(self):
        env = SimEnvironment("Interactive storm", seed=1)
        c = env.ctrl
        c.facility.cloud.enabled, c.facility.cloud.threshold_wait = True, 5
        c.burst("interactive", 150)
        env.step(1800)
        self.assertGreater(c.facility.cloud.bursts, 0)
        self.assertGreater(c.facility.cloud.spent, 0)
        self.assertTrue(any(j.location == "cloud" and j.state == "done" for j in c.jobs.values()))

    def test_quiet_fans_throttle_and_power_cap_slows(self):
        env = SimEnvironment("Long-haul training", seed=1)
        c = env.ctrl
        env.step(1800)
        # a GPU of a long-running job (busy GPUs draw most power, so they run hottest)
        n, g = next((n, g) for n, row in enumerate(c.cluster.owner) for g, o in enumerate(row)
                    if o and c.jobs[o].cls == "long")
        c.backend.fan = "quiet"
        c.backend.thermal_spike(n, g, c.now, 600)
        env.step(60)
        self.assertTrue(c.backend.throttled[n][g])
        job = c.jobs[c.cluster.owner[n][g]] if c.cluster.owner[n][g] else None
        if job:
            self.assertLess(job.speed, 0.75)  # the whole job runs at the throttled GPU's pace
        c.backend.tdp_cap = 350
        self.assertLess(c.backend.power_factor(), 0.8)

    def test_link_drop_fails_only_multinode_jobs(self):
        env = SimEnvironment("Long-haul training", seed=3)
        c = env.ctrl
        env.step(1800)
        multi = [j for j in c.running() if len({n for n, _ in j.placement}) > 1]
        if not multi:
            self.skipTest("no multi-node job running in this seed")
        node = multi[0].placement[0][0]
        c.facility.link_drop(node)
        self.assertEqual(multi[0].state, "queued")
        self.assertIn(node, c.link_down)


if __name__ == "__main__":
    unittest.main()
