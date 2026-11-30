"""The compiled planner engine must reproduce the Python simulator exactly.

CI sets GPUSCHED_REQUIRE_NATIVE=1, so there a missing compiler is a failure, not a skip.
"""
import glob
import json
import math
import os
import shutil
import tempfile
import unittest
from unittest import mock

from gpusched import native
from gpusched import planner as P
from gpusched.planner_bench import random_description

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = sorted(glob.glob(os.path.join(ROOT, "examples", "workloads", "*.json"))
                  + [os.path.join(ROOT, "examples", n + ".json") for n in ("workload", "mixed-pools", "pipeline",
                                                                          "serving-peaks")])


def load(path):
    with open(path, encoding="utf-8") as f:
        return P.parse_spec(json.load(f))


class NativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="gpusched-native-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, ignore_errors=True)
        env = mock.patch.dict(os.environ, {"GPUSCHED_NATIVE_DIR": cls.dir})
        env.start()
        cls.addClassCleanup(env.stop)
        try:
            native.build("native")
        except native.EngineError as e:
            if os.environ.get("GPUSCHED_REQUIRE_NATIVE"):
                raise
            raise unittest.SkipTest(str(e))

    def check(self, spec, n, seed=0):
        cands = native.random_candidates(spec, n, seed)
        engine = native.Engine(spec)
        fast, quick = engine.evaluate(cands), engine.quick(cands)
        for c, f, q in zip(cands, fast, quick):
            o = P.evaluate(spec, c)
            self.assertEqual(o.score, f.score, c)
            self.assertEqual({k: (v["start"], v["end"]) for k, v in o.per_workload.items()},
                             {k: (v["start"], v["end"]) for k, v in f.per_workload.items()}, c)
            self.assertTrue(math.isclose(o.score, q.score, rel_tol=1e-12), (o.score, q.score, c))
            self.assertEqual({k: v["end"] for k, v in o.per_workload.items()},
                             {k: v["end"] for k, v in q.per_workload.items()}, c)
        return cands

    def test_examples(self):
        done = 0
        for path in EXAMPLES:
            spec = load(path)
            if spec.quotas:
                self.assertRaises(native.Unsupported, native.Engine, spec)
                continue
            with self.subTest(os.path.basename(path)):
                self.check(spec, 60)
                done += 1
        self.assertGreater(done, 15)

    def test_random_instances(self):
        for k in range(40):  # nvswitch, quads and pcie nodes, services, deadlines, priorities
            with self.subTest(k):
                self.check(P.parse_spec(random_description(k)), 60, k)

    def test_running_pinned_and_down_nodes(self):
        for topo in ("nvswitch", "pairs"):
            d = {"cluster": {"nodes": 5, "gpus_per_node": 8, "gpu": "H100-80GB", "topology": topo, "nodes_per_rack": 2,
                             "unavailable_nodes": ["n3"]},
                 "running": [{"name": "r1", "gpus": 8, "remaining_h": 3, "nodes": ["n1"]},
                             {"name": "r2", "gpus": 16, "remaining_h": 2.5, "nodes": ["n0", "n4"],
                              "resize": {"min_gpus": 8, "max_gpus": 32}}],
                 "workloads": [{"name": f"b{i}", "kind": "batch", "gpus": g, "hours": h, "priority": 1 + i % 3,
                                "deadline_h": 6 + i, **({"after": ["b0"]} if i in (4, 6) else {})}
                               for i, (g, h) in enumerate([(8, 2), (3, 4), (5, 1), (2, 6), (4, 2), (16, 1), (6, 3)])]}
            spec = P.parse_spec(d)
            self.assertTrue(spec.down_nodes and any(w.running and w.nodes for w in spec.workloads))
            with self.subTest(topo):
                self.check(spec, 200)

    def test_same_plan_as_python(self):
        specs = [load(EXAMPLES[4]), load(os.path.join(ROOT, "examples", "workload.json"))]
        specs += [P.parse_spec(random_description(k)) for k in range(3)]
        for spec in specs:
            a, b = P.optimize(spec, 80), P.optimize(spec, 80, engine="native")
            self.assertEqual(a.candidate, b.candidate)
            self.assertEqual((a.best.score, a.baseline.score, a.evaluations), (b.best.score, b.baseline.score, b.evaluations))
            self.assertTrue(b.report.ok)

    def test_exhaustive(self):
        spec = P.parse_spec(random_description(1, "small"))
        a, b = P.optimize(spec, exact_limit=3000), P.optimize(spec, exact_limit=3000, engine="native")
        self.assertEqual((a.candidate, a.exact), (b.candidate, b.exact))

    def test_chains(self):
        spec = P.parse_spec(random_description(3))
        seeds_only = P.optimize(spec, 0, exact_limit=0)
        a = P.optimize(spec, 30, exact_limit=0, engine="native", chains=16)
        b = P.optimize(spec, 30, exact_limit=0, engine="native", chains=16)
        self.assertEqual(a.candidate, b.candidate)  # deterministic, whatever the thread count
        self.assertLessEqual(a.best.score, seeds_only.best.score)
        self.assertGreater(a.evaluations, 16 * 30)
        self.assertTrue(a.report.ok)

    def test_auto_falls_back_to_python(self):
        spec = load(next(p for p in EXAMPLES if "12-team-quotas" in p))
        self.assertEqual(P.optimize(spec, 20).candidate, P.optimize(spec, 20, engine="auto").candidate)

    def test_engine_not_built(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"GPUSCHED_NATIVE_DIR": d}):
            spec = load(EXAMPLES[0])
            self.assertRaisesRegex(native.EngineError, "not built", native.Engine, spec)
            self.assertIsNone(native.open_engine(spec, "auto"))
            self.assertEqual(P.main([EXAMPLES[0], "--engine", "native"]), 2)


if __name__ == "__main__":
    unittest.main()
