"""Behavioural tests: each lab recipe must reproduce its documented outcome."""
import unittest
from dataclasses import replace

from gpusched.mig import pack
from gpusched.model import Cluster, ClusterConfig, Job
from gpusched.placement import place_job
from gpusched.simulator import SchedulerConfig, simulate
from gpusched.workloads import PRESETS, backfill, fragmentation, gang_deadlock, generate, quota_gang


def starts(result):
    return {k: s.first_start for k, s in result.jobs.items()}


class FragmentationTest(unittest.TestCase):
    def test_spread_fragments_and_delays_big_job(self):
        sc = fragmentation()
        r = simulate(sc.cluster, sc.jobs, replace(sc.sched, placement="spread"))
        self.assertEqual(starts(r)["big"], 100)
        self.assertTrue(r.jobs["big"].frag_blocked)
        # two small pods per node
        first = r.frames[0].owners
        self.assertEqual([sum(o is not None for o in row) for row in first], [4, 4])

    def test_binpack_fits_big_job_immediately(self):
        sc = fragmentation()
        r = simulate(sc.cluster, sc.jobs, replace(sc.sched, placement="binpack"))
        self.assertEqual(starts(r)["big"], 1)
        self.assertEqual(r.metrics["Makespan"], 100)
        self.assertEqual(r.metrics["Jobs blocked by fragmentation"], 0)


class GangTest(unittest.TestCase):
    def test_without_gang_deadlocks(self):
        sc = gang_deadlock()
        r = simulate(sc.cluster, sc.jobs, replace(sc.sched, gang=False))
        self.assertTrue(r.deadlocked)
        self.assertEqual(sorted(r.stuck), ["ddp-A", "ddp-B"])
        self.assertEqual(sum(o is not None for o in r.frames[-1].owners[0]), 8)

    def test_with_gang_completes(self):
        sc = gang_deadlock()
        r = simulate(sc.cluster, sc.jobs, replace(sc.sched, gang=True))
        self.assertFalse(r.deadlocked)
        self.assertEqual(starts(r), {"ddp-A": 0, "ddp-B": 50})


class QuotaTest(unittest.TestCase):
    def test_one_job_admitted_at_a_time(self):
        sc = quota_gang()
        r = simulate(sc.cluster, sc.jobs, sc.sched)
        self.assertEqual(starts(r), {"ddp-1": 0, "ddp-2": 60, "ddp-3": 120})

    def test_without_quota_two_run_together(self):
        sc = quota_gang()
        r = simulate(sc.cluster, sc.jobs, replace(sc.sched, quotas=None))
        self.assertEqual(r.metrics["Makespan"], 120)

    def test_job_larger_than_quota_is_rejected(self):
        r = simulate(ClusterConfig(2, 8), [Job("x", 8, 2, team="a")], SchedulerConfig(quotas={"a": 8}, borrowing=False))
        self.assertEqual(r.jobs["x"].status, "unschedulable")

    def test_borrowing_and_preemption(self):
        jobs = [Job("b-big", 8, 2, duration=100, arrival=0, team="b"),
                Job("a-job", 8, 1, duration=10, arrival=5, team="a")]
        sched = SchedulerConfig(quotas={"a": 8, "b": 8}, borrowing=True, preemption=True)
        r = simulate(ClusterConfig(2, 8), jobs, sched)
        self.assertTrue(r.jobs["b-big"].preemptions >= 1)
        self.assertEqual(r.jobs["a-job"].first_start, 5)
        # preempted work is kept: b-big restarts at 15 with 95 left
        self.assertAlmostEqual(r.jobs["b-big"].end_time, 110)
        no_pre = simulate(ClusterConfig(2, 8), jobs, replace(sched, preemption=False))
        self.assertEqual(no_pre.jobs["a-job"].first_start, 100)


class BackfillTest(unittest.TestCase):
    def run_mode(self, mode):
        sc = backfill()
        return starts(simulate(sc.cluster, sc.jobs, replace(sc.sched, blocking=mode)))

    def test_easy_backfill(self):
        s = self.run_mode("backfill")
        self.assertEqual(s["short-2"], 2)
        self.assertEqual(s["full-8"], 100)
        self.assertEqual(s["long-2"], 150)

    def test_strict(self):
        s = self.run_mode("strict")
        self.assertEqual(s["short-2"], 150)
        self.assertEqual(s["full-8"], 100)

    def test_greedy_starves_head(self):
        s = self.run_mode("skip")
        self.assertEqual(s["long-2"], 42)
        self.assertEqual(s["full-8"], 242)


class PlacementTest(unittest.TestCase):
    def test_topology_prefers_single_nvlink_domain(self):
        c = Cluster.build(ClusterConfig(1, 8, topology="quads"))
        c.allocate("x", [(0, (0, 1))])  # quad 0 has 2 free, quad 1 has 4 free
        p = place_job(c, Job("y", 4), "topology")
        self.assertEqual(p, [(0, (4, 5, 6, 7))])
        p2 = place_job(c, Job("z", 2), "topology")
        self.assertEqual(p2, [(0, (2, 3))])  # tightest domain that fits

    def test_gang_placement_all_or_nothing(self):
        c = Cluster.build(ClusterConfig(2, 8))
        c.allocate("x", [(0, tuple(range(5)))])
        self.assertIsNone(place_job(c, Job("y", 4, 3), "binpack"))
        self.assertEqual(c.free_total, 11)  # nothing was allocated

    def test_no_gpu_double_booked(self):
        jobs = generate(seed=3, n_jobs=80, mean_interarrival=1, max_gpus=32)
        for placement in ("binpack", "firstfit", "spread", "topology"):
            for blocking in ("strict", "backfill", "skip"):
                r = simulate(ClusterConfig(4, 8, "quads", 2), jobs, SchedulerConfig(placement, "fifo", blocking))
                self.assertEqual(r.metrics["Jobs completed"], "80/80")
                for f in r.frames:  # every holder is a running job
                    holders = {o for row in f.owners for o in row if o is not None}
                    self.assertLessEqual(holders, set(f.running))


class PresetsTest(unittest.TestCase):
    def test_all_presets_run(self):
        for name, fn in PRESETS.items():
            sc = fn()
            r = simulate(sc.cluster, sc.jobs, sc.sched)
            self.assertTrue(r.frames, name)


class MigTest(unittest.TestCase):
    def test_4g_plus_3g_per_gpu(self):
        plan = pack({"4g.40gb": 4, "3g.40gb": 4}, max_gpus=4)
        self.assertEqual(plan.unplaced, [])
        for g in plan.gpus:
            self.assertEqual(sorted((p.name, s) for p, s, _ in g.instances), [("3g.40gb", 4), ("4g.40gb", 0)])

    def test_seven_1g_per_gpu(self):
        plan = pack({"1g.10gb": 14}, max_gpus=2)
        self.assertEqual(plan.unplaced, [])
        self.assertEqual([len(g.instances) for g in plan.gpus], [7, 7])
        plan = pack({"1g.10gb": 8}, max_gpus=1)
        self.assertEqual(len(plan.unplaced), 1)

    def test_two_4g_do_not_share_a_gpu(self):
        plan = pack({"4g.40gb": 2}, max_gpus=1)
        self.assertEqual(len(plan.unplaced), 1)


if __name__ == "__main__":
    unittest.main()
