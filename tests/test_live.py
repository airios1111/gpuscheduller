"""Tests for the live agent system and its simulated backend."""
import os
import tempfile
import unittest

from gpusched.live import LiveController, SimEnvironment
from gpusched.live.algorithms import optimize_batch, order_queue
from gpusched.live.jobs import LiveJob
from gpusched.model import ClusterConfig


def job(jid, cls="batch", gpp=1, pods=1, work=600.0, prio=50, **kw):
    return LiveJob(id=jid, cls=cls, gpus_per_pod=gpp, pods=pods, work=work, estimate=work, priority=prio,
                   submit=0.0, **kw)


def quiet(cfg=None) -> LiveController:
    c = LiveController(cfg or ClusterConfig(nodes=2, gpus_per_node=8, topology="quads", nodes_per_rack=2))
    c.gen.enabled = False
    c.sup.params["reserve"].set(0)  # no interactive headroom unless a test asks for it
    return c


def check_consistent(tc: unittest.TestCase, c: LiveController) -> None:
    owners = {}
    for n, row in enumerate(c.cluster.owner):
        for g, o in enumerate(row):
            if o is not None:
                owners.setdefault(o, set()).add((n, g))
    for j in c.jobs.values():
        if j.state == "running":
            held = {(n, g) for n, gs in j.placement for g in gs}
            tc.assertEqual(owners.get(j.id), held, j.id)
            tc.assertEqual(len(held), j.total_gpus)
            for n, g in held:
                tc.assertTrue(c.backend.healthy(n, g), f"{j.id} on faulty GPU n{n}/{g}")
        else:
            tc.assertNotIn(j.id, owners, f"{j.id} is {j.state} but holds GPUs")


class TestOperatorCommands(unittest.TestCase):
    def test_interrupt_resume_keeps_progress(self):
        c = quiet()
        c.submit(job("a", work=1000))
        c.advance(300)
        a = c.jobs["a"]
        self.assertEqual(a.state, "running")
        done = a.progress
        self.assertGreater(done, 250)
        c.interrupt("a")
        self.assertEqual(a.state, "suspended")
        self.assertEqual(c.cluster.used_total, 0)
        c.advance(100)
        self.assertEqual(a.state, "suspended")  # stays on hold
        c.resume("a")
        c.advance(1)
        self.assertEqual(a.state, "running")
        self.assertGreaterEqual(a.progress, done)  # nothing lost
        c.advance(2000)
        self.assertEqual(a.state, "done")

    def test_kill_frees_gpus(self):
        c = quiet()
        c.submit(job("a", gpp=8))
        c.advance(10)
        c.kill("a")
        self.assertEqual(c.jobs["a"].state, "killed")
        self.assertEqual(c.cluster.used_total, 0)

    def test_checkpoint_limits_lost_work_on_preemption(self):
        c = quiet()
        c.submit(job("L", cls="long", gpp=8, pods=2, work=100000, prio=10))
        c.advance(600)
        c.checkpoint("L")
        saved = c.jobs["L"].ckpt_progress
        self.assertGreater(saved, 500)
        c.advance(100)
        c.submit(job("vip", cls="interactive", gpp=1, prio=99))
        msg = c.allocate_now("vip", preempt=True)
        self.assertIn("preempted L", msg)
        L = c.jobs["L"]
        self.assertEqual(L.state, "queued")
        self.assertAlmostEqual(L.progress, saved)  # rolled back to the checkpoint, not to zero
        check_consistent(self, c)

    def test_protect_blocks_preemption(self):
        c = quiet()
        c.submit(job("L", cls="long", gpp=8, pods=2, work=100000, prio=10))
        c.advance(5)
        c.protect("L", True)
        c.submit(job("vip", cls="interactive", prio=99))
        msg = c.allocate_now("vip", preempt=True)
        self.assertIn("does not fit", msg)
        self.assertEqual(c.jobs["L"].state, "running")

    def test_priority_and_allocate_now(self):
        c = quiet(ClusterConfig(nodes=1, gpus_per_node=8, topology="nvswitch", nodes_per_rack=1))
        c.submit(job("big", gpp=8, work=5000))
        c.advance(5)
        c.submit(job("small", gpp=2))
        c.set_priority("small", 90)
        self.assertEqual(c.jobs["small"].priority, 90)
        self.assertEqual(c.allocate_now("small"), "small does not fit now (try again with preemption)")
        self.assertIn("preempted big", c.allocate_now("small", preempt=True))
        self.assertEqual(c.jobs["small"].state, "running")

    def test_timestamp_and_dump_restore(self):
        c = SimEnvironment("Steady mix", seed=4).ctrl
        c.advance(1800)
        c.timestamp("before dump")
        with tempfile.TemporaryDirectory() as d:
            path = c.dump(os.path.join(d, "s.json"))
            r = LiveController.restore(path)
        self.assertEqual(r.now, c.now)
        self.assertEqual(r.markers[-1]["note"], "before dump")
        self.assertEqual({j.id: j.state for j in r.jobs.values()}, {j.id: j.state for j in c.jobs.values()})
        self.assertEqual(r.cluster.owner, c.cluster.owner)
        r.advance(1800)  # the restored system keeps running
        check_consistent(self, r)

    def test_drain_requeues_with_progress(self):
        c = quiet()
        c.submit(job("a", gpp=4, work=5000))
        c.advance(100)
        node = c.jobs["a"].placement[0][0]
        before = c.jobs["a"].progress
        c.drain(node)
        self.assertIn(node, c.cordoned)
        c.advance(1)
        a = c.jobs["a"]
        self.assertGreaterEqual(a.progress, before)
        self.assertTrue(all(n != node for n, _ in a.placement))


    def test_headroom_waived_for_starving_job(self):
        c = quiet(ClusterConfig(nodes=1, gpus_per_node=8, topology="nvswitch", nodes_per_rack=1))
        c.sup.params["reserve"].set(2)
        c.sup.params["reclaim_wait"].auto = False
        c.sup.params["reclaim_wait"].set(300)
        c.submit(job("whole", gpp=8))
        c.advance(100)
        self.assertEqual(c.jobs["whole"].state, "queued")  # headroom keeps 2 GPUs back
        self.assertIn("budget", c.jobs["whole"].note)
        c.advance(300)
        self.assertEqual(c.jobs["whole"].state, "running")  # waived after the reclaim wait


class TestAlgorithms(unittest.TestCase):
    def test_optimizer_packs_better_than_greedy(self):
        c = quiet(ClusterConfig(nodes=1, gpus_per_node=8, topology="nvswitch", nodes_per_rack=1))
        window = [job("six", gpp=6), job("four1", gpp=4), job("four2", gpp=4)]
        picks = optimize_batch(c.view(), window, budget=8, order_weight=0.0)
        self.assertEqual(sorted(j.id for j, _ in picks), ["four1", "four2"])  # 8 GPUs, not 6
        picks = optimize_batch(c.view(), window, budget=8, order_weight=3.0)
        self.assertEqual([j.id for j, _ in picks], ["six"])  # strong order weight keeps the head

    def test_tiresias_prefers_least_attained(self):
        a, b = job("a"), job("b")
        a.attained, b.attained = 50000.0, 10.0
        self.assertEqual([j.id for j in order_queue([a, b], "tiresias", 0.0, 0.5)], ["b", "a"])

    def test_srpt_and_themis(self):
        short, long_ = job("s", work=60), job("l", work=6000)
        self.assertEqual(order_queue([long_, short], "srpt", 0, 0)[0].id, "s")
        short.submit, long_.submit = 900.0, 0.0  # long job waited longer relative to its size? short is more stretched
        self.assertEqual(order_queue([long_, short], "themis", 1000.0, 0)[0].id, "s")


class TestEnvironment(unittest.TestCase):
    def test_no_double_booking_with_faults(self):
        env = SimEnvironment("Flaky hardware", seed=2)
        for _ in range(240):
            env.step(60)
            check_consistent(self, env.ctrl)
        kinds = {e["kind"] for e in env.ctrl.events}
        self.assertIn("fault", kinds)

    def test_agents_protect_interactive_latency(self):
        base = SimEnvironment("Long-haul training", seed=1, config="Baseline: FIFO + best-fit, no agents").run(6)
        auto = SimEnvironment("Long-haul training", seed=1, config="Agents + autopilot (default)").run(6)
        self.assertLess(auto["Interactive p95 wait s"], base["Interactive p95 wait s"])
        self.assertLessEqual(auto["Interactive p95 wait s"], 30.0)

    def test_autopilot_reacts_to_storm(self):
        env = SimEnvironment("Interactive storm", seed=1)
        start = env.ctrl.sup.params["reserve"].value
        env.run(2.5)
        notes = [e["msg"] for e in env.ctrl.events if e["kind"] == "control"]
        self.assertTrue(notes, "the supervisor never adjusted anything")
        self.assertTrue(any("Interactive headroom" in n or "preempt" in n.lower() for n in notes))
        self.assertIsNotNone(start)


if __name__ == "__main__":
    unittest.main()
