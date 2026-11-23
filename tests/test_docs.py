"""Re-compute every number quoted in the dashboard tutorial (tools/build_docs.py) so the docs cannot go stale."""
import unittest

from gpusched.web import models as M
from gpusched.web.server import LiveSession, build_state, run_command


def vals(fn, **kw):
    return [m["value"] for m in fn(**kw)["metrics"]]


class TestTutorialNumbers(unittest.TestCase):
    def test_lesson1_live_state(self):
        s = LiveSession("Steady mix")
        for _ in range(6):
            run_command(s, {"cmd": "step", "seconds": 600})
        st = build_state(s, -1)
        k = st["kpis"]
        self.assertEqual(st["clock"], "01:00:01")
        self.assertEqual(st["health"], "ok")
        self.assertEqual(round(k["util_now"]), 64)
        self.assertEqual(k["interactive_p95"], 5.0)
        self.assertEqual(round(st["cost"]["burn_hr"]), 164)
        self.assertAlmostEqual(st["cost"]["tflops_per_w"], 1.32, places=2)
        longs = {a["id"]: a["where"] for a in st["active"] if a["cls"] == "long"}
        self.assertEqual(longs, {"L-0001": "n4:8 n5:8", "L-0002": "n6:8"})
        self.assertTrue(all(a["ckn"] for a in st["active"] if a["cls"] == "long"))
        first = next(e["msg"] for e in s.ctrl.events if e["src"] == "supervisor")
        self.assertEqual(first, "Optimizer order weight: 1.00 → 0.90 (fragmentation 33% with batch waiting)")

    def test_model_lessons(self):
        cases = [
            (M.b01_os, dict(control="smp", cores=64, load=1.0), {0: "16.68 M tasks/s", 2: "1181", 4: "48.2%"}),
            (M.b01_os, dict(control="amp", cores=64, load=1.0), {0: "8.34 M tasks/s", 4: "100%"}),
            (M.b01_os, dict(control="sep", cores=64, load=1.0), {0: "38.76 M tasks/s", 2: "77"}),
            (M.b01_os, dict(control="sep", memory="norma", remote_frac=0.5), {3: "1546 ns"}),
            (M.b01_amdahl, {}, {0: "19.64×", 1: "20.0×", 2: "1.9%", 3: "973×"}),
            (M.b03_fabric, {}, {0: "85.94 ms", 1: "Inter-node", 2: "116.4 GB/s"}),
            (M.b03_fabric, dict(inter="Ethernet 100 GbE per node"), {0: "1.54 s"}),
            (M.b03_fabric, dict(gpudirect=False), {0: "125.00 ms"}),
            (M.b03_mig, dict(model="A100 40GB", gpus=4, p7=0, p4=4, p3=4, p2=0, p1=0), {0: "4/4", 1: "28/28", 3: "0"}),
            (M.b03_mig, dict(gpus=1, p7=0, p4=2, p3=0, p2=0, p1=0), {3: "1"}),
            (M.b05_power, dict(tdp=400), {0: "81%", 1: "1.45 TFLOPS/W", 2: "400 W", 3: "43%"}),
            (M.b06_io, dict(hit=0, net_gbs=2), {2: "42%"}),
            (M.b07_nccl, {}, {0: "3.40 ms", 1: "2.76 ms", 3: "2.0 GB"}),
            (M.b07_nccl, dict(message_mb=4), {0: "921.2 µs", 1: "239.8 µs"}),
            (M.b08_mttr, {}, {0: "1.0 TB", 1: "5.60 s", 3: "4.6%", 4: "9.5 min"}),
            (M.b08_mttr, dict(async_ckpt=False), {1: "22.40 s", 3: "5.5%", 4: "18.9 min"}),
            (M.b09_3d, {}, {0: "256", 1: "77.1 GB", 2: "2.3%", 3: "15.82 s"}),
            (M.b09_3d, dict(micro_batch=4, zero=3), {1: "264.8 GB", 2: "8.6%"}),
            (M.b09_3d, dict(micro_batch=4, recompute=True), {1: "14.7 GB"}),
            (M.b09_3d, dict(tp=16), {4: "NO"}),
            (M.b10_inference, {}, {1: "236.46 ms", 2: "11.2 ms"}),
            (M.b10_inference, dict(disaggregated=False), {1: "154.39 ms", 2: "14.3 ms"}),
            (M.b10_inference, dict(rate=16), {1: "2.11 s"}),
            (M.b10_roofline, {}, {2: "295 FLOP/B"}),
            (M.b12_occupancy, {}, {0: "50%", 1: "registers"}),
            (M.b12_occupancy, dict(regs=128), {0: "25%"}),
            (M.b12_occupancy, dict(stride=8), {2: "12%"}),
            (M.b13_tco, {}, {1: "$30.9 M", 3: "27%", 4: "month 43"}),
            (M.b13_tco, dict(utilization=0.4), {3: "-26%", 4: "never"}),
            (M.b13_carbon, {}, {1: "+10.0 h", 2: "54%"}),
            (M.b14_privacy, {}, {0: "2.26"}),
            (M.b14_privacy, dict(epsilon=1), {0: "6.79"}),
            (M.b14_georeplication, {}, {0: "30.00 s", 1: "4.0 min"}),
            (M.b14_georeplication, dict(replication="sync"), {0: "0 s"}),
            (M.b14_registry, {}, {1: "3"}),
            (M.b15_rlhf, {}, {0: "38.48 s", 1: "training"}),
            (M.b15_rlhf, dict(gen_share=0.3), {0: "47.06 s", 1: "generation"}),
            (M.b15_speculative, {}, {0: "2.31×", 2: "6"}),
            (M.b15_speculative, dict(acceptance=0.9), {0: "3.41×", 2: "12"}),
        ]
        for fn, kw, expect in cases:
            got = vals(fn, **kw)
            for i, v in expect.items():
                self.assertEqual(got[i], v, f"{fn.__name__}({kw}) metric {i}")


if __name__ == "__main__":
    unittest.main()
