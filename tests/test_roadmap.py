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


if __name__ == "__main__":
    unittest.main()
