"""Tests for the real GPU backend. No GPU needed: nvidia-smi output is replayed from samples,
and jobs run as real processes against dry-run (simulated) telemetry."""
import tempfile
import threading
import time
import types
import unittest

from gpusched.live import LiveController
from gpusched.real import FakeSMI, LocalNode, NvidiaSMI, RealBackend, RemoteNode
from gpusched.real.daemon import make_server
from gpusched.real.nvsmi import FIELDS, parse_query, parse_topology

SAMPLE = """0, GPU-1a2b, NVIDIA H100 80GB HBM3, 81559, 1024, 97, 71, 612.34, 700.00, 0x0000000000000004, 3, 0
1, GPU-3c4d, NVIDIA H100 80GB HBM3, 81559, 75000, 100, 88, 698.10, 700.00, 0x0000000000000020, [N/A], [N/A]
"""

TOPO = """\tGPU0\tGPU1\tGPU2\tGPU3\tCPU Affinity\tNUMA Affinity
GPU0\t X \tNV18\tSYS\tSYS\t0-63\t0
GPU1\tNV18\t X \tSYS\tSYS\t0-63\t0
GPU2\tSYS\tSYS\t X \tNV18\t64-127\t1
GPU3\tSYS\tSYS\tNV18\t X \t64-127\t1
"""


def run_result(code, out="", err=""):
    return types.SimpleNamespace(returncode=code, stdout=out, stderr=err)


class TestNvidiaSmiParsing(unittest.TestCase):
    def test_parse_query_and_normalise(self):
        rows = parse_query(SAMPLE, FIELDS)
        self.assertEqual(rows[0]["name"], "NVIDIA H100 80GB HBM3")
        self.assertEqual(rows[0]["clocks_event_reasons.active"], 4)
        self.assertIsNone(rows[1]["ecc.errors.corrected.volatile.total"])
        smi = NvidiaSMI(runner=lambda args: run_result(0, SAMPLE))
        g0, g1 = smi.query()
        self.assertTrue(g0["power_capped"])
        self.assertFalse(g0["throttled"])
        self.assertTrue(g1["throttled"])  # 0x20 = SW thermal slowdown
        self.assertAlmostEqual(g1["mem_gb"], 75000 / 1024)
        self.assertEqual(g1["ecc"], 0.0)

    def test_old_driver_field_name_fallback(self):
        calls = []

        def runner(args):
            calls.append(args)
            if "topo" in args:
                return run_result(0, TOPO)
            if "clocks_event_reasons.active" in args[1]:
                return run_result(2, "", 'Field "clocks_event_reasons.active" is not a valid field to query.')
            return run_result(0, SAMPLE)

        smi = NvidiaSMI(runner=runner)
        self.assertEqual(len(smi.query()), 2)
        self.assertIn("clocks_throttle_reasons.active", smi.fields)
        self.assertEqual(smi.domains(4), [[0, 1], [2, 3]])

    def test_topology_without_nvlink(self):
        pcie = TOPO.replace("NV18", "PHB")
        self.assertEqual(parse_topology(pcie), [[0], [1], [2], [3]])


def drive(ctrl, seconds, until=None):
    t0 = last = time.monotonic()
    while time.monotonic() - t0 < seconds:
        time.sleep(0.1)
        now = time.monotonic()
        ctrl.advance(now - last)
        last = now
        if until and until():
            return True
    return False


class TestRealBackendDryRun(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.be = RealBackend([LocalNode("box", dry_run_gpus=4, workdir=self.dir)], poll_interval=0.1)
        self.c = LiveController.for_backend(self.be)
        self.c.sup.params["reserve"].set(0)

    def tearDown(self):
        for j in self.c.jobs.values():
            if j.state == "running":
                self.c.kill(j.id)
        self.c.advance(0.01)

    def test_job_runs_to_completion_as_a_process(self):
        self.assertFalse(self.c.gen.enabled)  # no random jobs on real hardware
        j = self.c.submit_new("batch", gpus_per_pod=2, work=1.5)
        self.assertTrue(drive(self.c, 15, lambda: j.state == "done"), j.note)
        self.assertEqual(j.progress, j.work)

    def test_interrupt_checkpoints_and_resume_continues(self):
        j = self.c.submit_new("long", gpus_per_pod=4, pods=1, work=4.0)
        drive(self.c, 1.5)
        self.c.interrupt(j.id)
        drive(self.c, 2.0)
        self.assertEqual(j.state, "suspended")
        saved = j.ckpt_progress
        self.assertGreater(saved, 0.5)  # the process wrote a checkpoint before exiting
        self.c.resume(j.id)
        self.assertTrue(drive(self.c, 15, lambda: j.state == "done"))

    def test_kill_terminates_the_process(self):
        j = self.c.submit_new("batch", gpus_per_pod=1, work=60)
        drive(self.c, 1.0)
        self.c.kill(j.id)
        drive(self.c, 0.5)
        self.assertEqual(j.state, "killed")
        self.assertEqual(self.be.nodes[0].procs, {})

    def test_custom_commands_are_refused_by_default(self):
        j = self.c.submit_new("batch", gpus_per_pod=1, work=5, command="echo hi")
        drive(self.c, 2.0, lambda: j.failures > 0)
        self.assertGreater(j.failures, 0)
        self.assertTrue(any("disabled" in e["msg"] for e in self.c.events))


class TestDaemon(unittest.TestCase):
    def test_token_required_and_remote_calls(self):
        node = LocalNode("remote", dry_run_gpus=2, workdir=tempfile.mkdtemp())
        srv = make_server(node, "s3cret", "127.0.0.1", 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            with self.assertRaises(RuntimeError):
                RemoteNode(url, "wrong").info()
            rn = RemoteNode(url, "s3cret")
            self.assertEqual(len(rn.info()["gpus"]), 2)
            be = RealBackend([rn], poll_interval=0.1)
            c = LiveController.for_backend(be)
            c.sup.params["reserve"].set(0)
            j = c.submit_new("batch", gpus_per_pod=2, work=1.0)
            self.assertTrue(drive(c, 15, lambda: j.state == "done"))
        finally:
            srv.shutdown()


class TestFakeSMI(unittest.TestCase):
    def test_busy_gpus_report_load(self):
        f = FakeSMI(2)
        f.busy.add(1)
        q = f.query()
        self.assertEqual(q[0]["util"], 0.0)
        self.assertGreater(q[1]["util"], 50)


if __name__ == "__main__":
    unittest.main()
