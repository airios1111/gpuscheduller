"""Published algorithms: search, lower bounds, ATC order and FGD placement."""
import dataclasses
import math
import os
import random
import unittest

from gpusched import planner as P
from gpusched import research as R
from gpusched import verify
from gpusched.model import Cluster, ClusterConfig, IndexedCluster, Job
from gpusched.placement import demand_of, fragmentation, place_job
from gpusched.planner_bench import decision_space_size, exhaustive, random_spec
from gpusched.simulator import SchedulerConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def spec_of(*workloads, nodes=1, gpus=8):
    return P.parse_spec({"cluster": {"nodes": nodes, "gpus_per_node": gpus, "gpu": "H100-80GB"},
                         "workloads": list(workloads)})


def batch(name, gpus, hours, **kw):
    return {"name": name, "kind": "batch", "gpus": gpus, "hours": hours, **kw}


@dataclasses.dataclass
class Fake:
    score: float
    per_workload: dict


class SearchTest(unittest.TestCase):
    def test_never_worse_than_the_seeds_and_deterministic(self):
        spec = random_spec(7)
        seeds = P.optimize(spec, 0, exact_limit=0, verify=False)
        for a in R.ALGORITHMS[1:]:
            with self.subTest(a):
                p = P.optimize(spec, 60, exact_limit=0, algorithm=a)
                q = P.optimize(spec, 60, exact_limit=0, algorithm=a)
                self.assertEqual(p.candidate, q.candidate)
                self.assertLessEqual(p.best.score, seeds.best.score)
                self.assertTrue(p.report.ok)

    def test_budget_counts_distinct_simulations(self):
        spec = random_spec(8)
        start = P.Candidate(tuple(0 for _ in spec.workloads),
                            tuple(i for i, w in enumerate(spec.workloads) if w.movable))
        for a in ("lahc", "dlas", "ig", "portfolio"):
            seen = []

            def ev(c):
                seen.append(c.key())
                return P.evaluate(spec, c)
            _, _, used = R.search(a, spec, ev, (start, P.evaluate(spec, start)), 50, 1)
            self.assertEqual(len(seen), len(set(seen)), a)
            self.assertEqual((len(seen), used), (50, 50), a)

    def test_stops_when_nothing_new_is_left(self):
        spec = spec_of(batch("a", 8, 1))
        start = P.Candidate((0,), (0,))
        for a in ("lahc", "dlas", "ig", "portfolio"):
            R.search(a, spec, lambda c: P.evaluate(spec, c), (start, P.evaluate(spec, start)), 10_000, 1)

    def test_acceptance_rules(self):
        """The rules of Figs. 1 and 2 of arXiv:1806.09328, replayed against a literal transcription."""
        spec = random_spec(9)
        start = P.Candidate(tuple(0 for _ in spec.workloads),
                            tuple(i for i, w in enumerate(spec.workloads) if w.movable))
        per = P.evaluate(spec, start).per_workload
        for name, fn in (("lahc", R.lahc), ("dlas", R.dlas)):
            costs = random.Random(3)
            values, proposed = {}, []

            def ev(c):
                proposed.append(c)
                values.setdefault(c.key(), Fake(float(costs.randrange(5, 40)), per))
                return values[c.key()]
            e = R.Evaluator(ev, 200)
            first = Fake(30.0, per)
            e.know(start, first)
            currents, real = [], R._propose

            def spy(spec_, c, o, rng, elastic):
                currents.append(o.score)
                return real(spec_, c, o, rng, elastic)
            R._propose = spy
            calls, orig = [], R.Evaluator.__call__

            def log(self, c):
                o = orig(self, c)
                calls.append(o.score)
                return o
            R.Evaluator.__call__ = log
            try:
                _, best = fn(spec, e, start, first, random.Random(5), length=4)
            finally:
                R._propose, R.Evaluator.__call__ = real, orig
            F, phi, want, low = 30.0, [30.0] * 4, [], 30.0
            for k, new in enumerate(calls):
                want.append(F)
                before, at = F, k % 4
                if (new <= F or new < phi[at]) if name == "lahc" else (new == F or new < max(phi)):
                    F = new
                    low = min(low, F)
                if name == "lahc":
                    if F < phi[at]:
                        phi[at] = F
                elif F > phi[at] or (F < phi[at] and F < before):
                    phi[at] = F
            self.assertEqual(currents, want, name)
            self.assertEqual(best.score, low)

    def test_unknown_algorithm(self):
        self.assertRaises(ValueError, P.optimize, random_spec(1), 10, algorithm="nope")

    def test_command_line(self):
        path = os.path.join(ROOT, "examples", "workload.json")
        self.assertEqual(P.main([path, "--algorithm", "portfolio", "--budget", "40", "--bounds", "--exact-limit", "0"]), 0)


class AtcTest(unittest.TestCase):
    def test_order(self):
        spec = spec_of(batch("late", 8, 2, deadline_h=3), batch("far", 8, 2, deadline_h=500), batch("none", 8, 1),
                       batch("heavy", 8, 2, deadline_h=3, priority=5), batch("future", 8, 1, deadline_h=1000, submit_h=100))
        names = [spec.workloads[i].name for i in R.atc_order(spec, (0,) * 5)]
        self.assertEqual(names[:2], ["heavy", "late"])
        self.assertEqual(sorted(names), sorted(w.name for w in spec.workloads))
        self.assertLess(names.index("far"), names.index("none"))  # no deadline: after the jobs that have one
        self.assertEqual(names[-1], "future")

    def test_distant_deadlines_do_not_underflow(self):
        spec = spec_of(batch("b", 1, 0.1, deadline_h=90_000), batch("a", 1, 0.1, deadline_h=80_000))
        self.assertEqual([spec.workloads[i].name for i in R.atc_order(spec, (0, 0), k=0.01)], ["a", "b"])


class BoundsTest(unittest.TestCase):
    def test_never_above_the_optimum(self):
        n = 0
        for k in range(40):
            spec = random_spec(5000 + k, "small")
            if decision_space_size(spec) > 1500:
                continue
            for objective in ("deadlines", "makespan"):
                s = dataclasses.replace(spec, objective=objective)
                o, b = exhaustive(s), R.lower_bounds(s)
                if not o.unfinished:
                    self.assertLessEqual(b.tardiness, o.tardiness + 1e-6, k)
                    self.assertLessEqual(b.makespan, o.makespan + 1e-6, k)
                    n += 1
        self.assertGreater(n, 10)

    def test_never_above_any_plan(self):
        for k in range(15):
            spec = random_spec(60_000 + k)
            b = R.lower_bounds(spec)
            for name, c in P.policy_candidates(spec).items():
                o = P.evaluate(spec, c)
                if not o.unfinished:
                    self.assertLessEqual(b.tardiness, o.tardiness + 1e-6, (k, name))
                    self.assertLessEqual(b.makespan, o.makespan + 1e-6, (k, name))

    def test_known_values(self):
        # Two whole-cluster jobs of 4 h: the second ends at 8 h, 4 h late. As divisible work, one job's 32
        # GPU-hours must be done in [4, 8], 2 h late on average (a little less, as slots count from their start).
        b = R.lower_bounds(spec_of(batch("a", 8, 4, deadline_h=4), batch("b", 8, 4, deadline_h=4)))
        self.assertAlmostEqual(b.makespan, 8.0)
        self.assertTrue(1.5 < b.tardiness <= 4.0, b)
        b = R.lower_bounds(spec_of(batch("a", 8, 4, deadline_h=1, priority=3)))
        self.assertAlmostEqual(b.tardiness, 9.0)  # alone and still 3 h late, priority 3
        b = R.lower_bounds(spec_of(batch("a", 8, 2), batch("b", 8, 3, after=["a"], submit_h=1)))
        self.assertAlmostEqual(b.makespan, 5.0)  # the chain
        b = R.lower_bounds(spec_of(batch("a", 1, 1), batch("b", 8, 2, submit_h=10), batch("c", 8, 2, submit_h=10)))
        self.assertAlmostEqual(b.makespan, 14.0)  # area after the release

    def test_unfinished_plan_gets_no_bounds(self):
        plan = P.optimize(random_spec(3), 5, verify=False)
        plan.best.unfinished = 1
        self.assertIn("not given", R.render_bounds(plan))


class FgdTest(unittest.TestCase):
    def test_measure(self):
        spec = Cluster.build(ClusterConfig(1, 8)).specs[0]
        mix = ((1, "", 0.5), (4, "", 0.25), (8, "", 0.25))
        self.assertEqual(fragmentation(spec, 8, mix), 0)
        self.assertEqual(fragmentation(spec, 5, mix), 5 * 0.25)
        self.assertEqual(fragmentation(spec, 3, mix), 3 * 0.5)
        self.assertEqual(fragmentation(spec, 3, ((1, "other", 1.0),)), 3)  # pods of another pool cannot use it
        self.assertEqual(demand_of([Job("a", 2, pods=3), Job("b", 1)]), ((1, "", 0.25), (2, "", 0.75)))

    def test_differs_from_best_fit(self):
        # Free: n0 5, n1 6; a 2-GPU pod arrives and the workload is mostly 5-GPU pods. Best fit takes n0 and
        # breaks the 5; FGD would strand 4 on n1 or 3 on n0, and strands fewer.
        c = Cluster.build(ClusterConfig(2, 8))
        c.demand = ((4, "", 0.9), (2, "", 0.1))
        c.allocate("x", [(0, (0, 1, 2))])
        c.allocate("y", [(1, (0, 1))])
        self.assertEqual(place_job(c, Job("p", 2), "binpack")[0][0], 0)
        self.assertEqual(place_job(c, Job("p", 2), "fgd")[0][0], 1)
        self.assertEqual(place_job(c.clone(), Job("p", 2), "fgd")[0][0], 1)  # the workload survives a clone

    def test_indexed_cluster_agrees(self):
        rng = random.Random(1)
        a, b = Cluster.build(ClusterConfig(6, 8, "quads")), IndexedCluster.build(ClusterConfig(6, 8, "quads"))
        a.demand = b.demand = ((1, "", 0.3), (3, "", 0.3), (6, "", 0.4))
        live = []
        for k in range(200):
            j = Job(f"j{k}", rng.choice((1, 3, 6)))
            p = place_job(a, j, "fgd")
            self.assertEqual(p, place_job(b.clone(), j, "fgd"))
            if p:
                a.allocate(j.id, p)
                b.allocate(j.id, p)
                live.append(j.id)
            if not p or rng.random() < 0.4:
                x = live.pop(rng.randrange(len(live)))
                a.release(x)
                b.release(x)

    def test_verifier_checks_the_policy(self):
        jobs = [Job(f"j{k}", k % 5 + 1, duration=5 + k % 7, arrival=k) for k in range(40)]
        _, rep = verify.audited_simulate(ClusterConfig(3, 8), jobs, SchedulerConfig(placement="fgd", blocking="backfill"))
        self.assertTrue(rep.ok, rep.violations[:3])
        c = Cluster.build(ClusterConfig(2, 8))
        c.demand = ((4, "", 0.9), (2, "", 0.1))
        c.allocate("x", [(0, (0, 1, 2))])
        c.allocate("y", [(1, (0, 1))])
        for node, gpus, ok in ((1, (2, 3), True), (0, (3, 4), False)):
            rep = verify.Report("t")
            verify.check_placement(rep, c, "p", 2, 1, "fgd", [(node, gpus)])
            self.assertEqual(rep.ok, ok)

    def test_experiment(self):
        r = R.fragmentation(0, nodes=16)
        self.assertGreater(r["fgd"], r["spread"])
        self.assertTrue(all(0 < v <= 1 for v in r.values()) and not math.isnan(r["fgd"]))


if __name__ == "__main__":
    unittest.main()
