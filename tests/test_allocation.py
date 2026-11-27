"""Allocation correctness: workloads x policies, verified by gpusched.verify.

    python -m unittest tests.test_allocation
    GPUSCHED_FULL_MATRIX=1 python -m unittest tests.test_allocation   # every policy combination

1. Workload matrix   every simulator workload under every placement / queue / blocking / gang /
                     quota setting, each run checked by audited_simulate (decisions + replay).
2. Directed cases    small workloads whose correct placement is worked out by hand.
3. Live system       scenarios, a randomised operator and facility agents, audited at every step.
4. Mutation tests    deliberately broken schedulers and corrupted states: the verifier must catch
                     each one with the right rule, otherwise a passing matrix proves nothing.
"""
import copy
import os
import random
import unittest
from unittest import mock

from gpusched import verify as V
from gpusched.live import LiveController, SimEnvironment
from gpusched.live.env import CONFIGS, SCENARIOS
from gpusched.live.jobs import LiveJob
from gpusched.mig import pack
from gpusched.model import ClusterConfig, Job
from gpusched.placement import place_job
from gpusched.simulator import SchedulerConfig, Simulator, simulate

FULL = os.environ.get("GPUSCHED_FULL_MATRIX") == "1"


def placement_of(result, jid):
    return [(n, list(g)) for n, g in result.jobs[jid].history[0][2]]


# ============================================================== 1. workload matrix
class TestSimulatorWorkloads(unittest.TestCase):
    def test_every_workload_under_every_policy(self):
        total = runs = 0
        for w in V.SIM_WORKLOADS:
            jobs = w.make(random.Random(1))
            for sched in V.sim_configs(w, full=FULL):
                with self.subTest(workload=w.name, config=sched.describe()):
                    _, rep = V.audited_simulate(w.cluster, jobs, sched)
                    rep.raise_if_failed()
                    total += rep.checks
                    runs += 1
        self.assertGreaterEqual(runs, 200)
        self.assertGreater(total, 500_000, "the verifier checked suspiciously little")

    def test_other_seeds(self):
        for seed in (2, 3):
            for w in V.SIM_WORKLOADS:
                jobs = w.make(random.Random(seed))
                for placement in ("binpack", "topology"):
                    sched = SchedulerConfig(placement=placement, blocking="backfill", quotas=w.quotas,
                                            borrowing=True, preemption=bool(w.quotas))
                    with self.subTest(seed=seed, workload=w.name, placement=placement):
                        V.audited_simulate(w.cluster, jobs, sched)[1].raise_if_failed()

    def test_workloads_exercise_what_they_claim(self):
        by_name = {w.name: w for w in V.SIM_WORKLOADS}

        def run(name, **kw):
            w = by_name[name]
            return simulate(w.cluster, w.make(random.Random(1)), SchedulerConfig(quotas=w.quotas, **kw))

        r = run("Oversized requests on 4-GPU PCIe nodes")
        self.assertEqual(r.jobs["too-big-pod"].status, "unschedulable")
        self.assertEqual(r.jobs["too-many-pods"].status, "unschedulable")
        self.assertEqual(r.jobs["fits-exactly"].status, "done")
        r = run("Whole nodes and multi-node gangs")
        self.assertTrue(any(len({n for n, _ in s.history[0][2]}) > 1 for s in r.jobs.values() if s.history))
        r = run("Multi-pod jobs of small pods", gang=False)
        self.assertTrue(any(f.partial for f in r.frames), "pod-by-pod mode never held partial jobs")
        r = run("Multi-tenant quotas", borrowing=True, preemption=True)
        self.assertGreater(sum(s.preemptions for s in r.jobs.values()), 0)


# ============================================================== 2. directed cases
class TestDirectedPlacements(unittest.TestCase):
    def run_ok(self, cfg, jobs, **sched):
        result, rep = V.audited_simulate(cfg, jobs, SchedulerConfig(**sched))
        rep.raise_if_failed()
        return result

    def test_best_fit_packs_then_opens_a_new_node(self):
        jobs = [Job("a", 2, duration=50), Job("b", 2, duration=50), Job("c", 6, duration=50, arrival=1)]
        r = self.run_ok(ClusterConfig(2, 8), jobs, placement="binpack")
        self.assertEqual(placement_of(r, "a"), [(0, [0, 1])])
        self.assertEqual(placement_of(r, "b"), [(0, [2, 3])])  # tightest node: n0 (6 free) over n1 (8)
        self.assertEqual(placement_of(r, "c"), [(1, [0, 1, 2, 3, 4, 5])])  # n0 has 4 free < 6
        self.assertEqual(r.jobs["c"].first_start, 1)

    def test_spread_alternates_nodes(self):
        jobs = [Job("a", 2, duration=50), Job("b", 2, duration=50), Job("c", 6, duration=50, arrival=1)]
        r = self.run_ok(ClusterConfig(2, 8), jobs, placement="spread")
        self.assertEqual(placement_of(r, "a"), [(0, [0, 1])])
        self.assertEqual(placement_of(r, "b"), [(1, [0, 1])])
        self.assertEqual(placement_of(r, "c"), [(0, [2, 3, 4, 5, 6, 7])])  # tie 6/6 free: lowest node

    def test_topology_keeps_pods_in_one_nvlink_quad(self):
        jobs = [Job("two", 2, duration=50), Job("four", 4, duration=50)]
        r = self.run_ok(ClusterConfig(1, 8, "quads"), jobs, placement="topology")
        self.assertEqual(placement_of(r, "two"), [(0, [0, 1])])
        self.assertEqual(placement_of(r, "four"), [(0, [4, 5, 6, 7])])  # the untouched quad
        r = self.run_ok(ClusterConfig(1, 8, "quads"), jobs, placement="binpack")
        self.assertEqual(placement_of(r, "four"), [(0, [2, 3, 4, 5])])  # plain best-fit crosses quads

    def test_topology_keeps_a_gang_inside_one_rack(self):
        jobs = [Job("one", 8, duration=100), Job("gang", 8, pods=2, duration=50, arrival=1)]
        r = self.run_ok(ClusterConfig(4, 8, "quads", 2), jobs, placement="topology")
        racks = {n // 2 for n, _ in r.jobs["gang"].history[0][2]}
        self.assertEqual(racks, {1})  # rack 0 has only one free node left

    def test_strict_fifo_waits_easy_backfills(self):
        jobs = [Job("long-6", 6, duration=100), Job("full-8", 8, duration=50, arrival=1),
                Job("short-2", 2, duration=40, arrival=2), Job("long-2", 2, duration=200, arrival=3)]
        strict = self.run_ok(ClusterConfig(1, 8), jobs, blocking="strict")
        easy = self.run_ok(ClusterConfig(1, 8), jobs, blocking="backfill")
        self.assertEqual(strict.jobs["short-2"].first_start, 150)
        self.assertEqual(easy.jobs["short-2"].first_start, 2)  # fits in the gap before t=100
        self.assertEqual(easy.jobs["full-8"].first_start, 100)  # head not delayed
        self.assertEqual(easy.jobs["long-2"].first_start, 150)  # would have delayed the head

    def test_quota_without_borrowing_admits_one_gang_at_a_time(self):
        jobs = [Job(f"ddp-{i}", 4, pods=2, duration=60, team="team-a") for i in range(3)]
        r = self.run_ok(ClusterConfig(2, 8), jobs, quotas={"team-a": 8}, borrowing=False)
        self.assertEqual(sorted(s.first_start for s in r.jobs.values()), [0, 60, 120])

    def test_gang_off_can_deadlock_but_stays_consistent(self):
        jobs = [Job("A", 2, pods=4, duration=50), Job("B", 2, pods=4, duration=50)]
        r = self.run_ok(ClusterConfig(1, 8), jobs, gang=False)
        self.assertTrue(r.deadlocked)


# ============================================================== 3. live system
def quiet(nodes=2, reserve=0):
    c = LiveController(ClusterConfig(nodes, 8, "quads", 2))
    c.gen.enabled = False
    c.sup.params["reserve"].set(reserve)
    return c


def mk(jid, cls="batch", gpp=1, pods=1, work=600.0, prio=None):
    from gpusched.live.jobs import DEFAULT_PRIORITY
    return LiveJob(id=jid, cls=cls, gpus_per_pod=gpp, pods=pods, work=work, estimate=work,
                   priority=DEFAULT_PRIORITY[cls] if prio is None else prio, submit=0.0)


class TestLiveSystem(unittest.TestCase):
    def audited_run(self, env, minutes):
        audit = V.LiveAuditor(env.ctrl)
        for _ in range(minutes):
            env.step(60)
            audit.verify().raise_if_failed()
        return audit

    def test_scenarios(self):
        configs = list(CONFIGS) if FULL else ["Agents + autopilot (default)", "Baseline: FIFO + best-fit, no agents"]
        for sc in SCENARIOS:
            for cfg in configs:
                with self.subTest(scenario=sc, config=cfg):
                    audit = self.audited_run(SimEnvironment(sc, seed=3, config=cfg), 60 if not FULL else 120)
                    self.assertGreater(audit.decisions["start"], 20)

    def test_randomised_operator_and_facility_agents(self):
        """A chaos monkey at the console: random operator commands, faults, link drops, a driver
        rollout, autoscaling and cloud bursting, with every decision audited."""
        env = SimEnvironment("Interactive storm", seed=5)
        c = env.ctrl
        fac = c.facility
        fac.autoscaler.enabled = True
        fac.cloud.enabled, fac.cloud.threshold_wait, fac.cloud.max_gpus = True, 30.0, 6
        fac.chaos.enabled, fac.chaos.interval = True, 600.0
        fac.canary.start(c, regression=False)
        rng = random.Random(9)
        audit = V.LiveAuditor(c)
        for minute in range(240):
            for _ in range(rng.randint(0, 3)):
                ids = list(c.jobs)
                jid = rng.choice(ids) if ids else None
                op = rng.choice(["interrupt", "resume", "kill", "checkpoint", "protect", "priority", "allocate",
                                 "allocate+preempt", "fault", "cordon", "uncordon", "drain", "link", "submit"])
                n, g = rng.randrange(c.cfg.nodes), rng.randrange(c.cfg.gpus_per_node)
                if op == "interrupt" and jid:
                    c.interrupt(jid)
                elif op == "resume" and jid:
                    c.resume(jid)
                elif op == "kill" and jid and rng.random() < 0.3:
                    c.kill(jid)
                elif op == "checkpoint" and jid:
                    c.checkpoint(jid)
                elif op == "protect" and jid:
                    c.protect(jid)
                elif op == "priority" and jid:
                    c.set_priority(jid, rng.randint(0, 100))
                elif op.startswith("allocate") and jid:
                    c.allocate_now(jid, preempt=op.endswith("preempt"))
                elif op == "fault" and rng.random() < 0.3:
                    c.inject_fault(n, g)
                elif op == "cordon":
                    c.cordon(n, True)
                elif op == "uncordon":
                    c.cordon(n, False)
                elif op == "drain" and rng.random() < 0.2:
                    c.drain(n)
                elif op == "link" and rng.random() < 0.2:
                    fac.link_drop(n)
                elif op == "submit":
                    c.submit_new(rng.choice(["interactive", "batch", "long"]))
                audit.verify().raise_if_failed()  # operator commands are decisions too
            env.step(60)
            audit.verify().raise_if_failed()
        self.assertGreater(audit.decisions["start"], 200)
        self.assertGreater(audit.decisions["preempt"], 0)
        self.assertGreater(audit.decisions["cloud"], 0)

    def test_headroom_is_kept_for_interactive(self):
        c = quiet(nodes=2, reserve=4)
        audit = V.LiveAuditor(c)
        for i in range(16):
            c.submit(mk(f"b{i}"))
        c.advance(30)
        audit.verify().raise_if_failed()
        self.assertEqual(c.cluster.used_total, 12)  # 4 GPUs kept free
        c.submit(mk("i0", cls="interactive"))
        c.advance(15)
        audit.verify().raise_if_failed()
        self.assertEqual(c.jobs["i0"].state, "running")

    def test_operator_preemption_only_takes_lower_priority(self):
        c = quiet(nodes=1)
        audit = V.LiveAuditor(c)
        for i in range(8):
            c.submit(mk(f"b{i}", prio=50))
        c.advance(20)
        c.submit(mk("vip", gpp=2, prio=90))
        c.protect("b0", True)
        self.assertIn("allocated", c.allocate_now("vip", preempt=True))
        c.advance(5)
        audit.verify().raise_if_failed()
        self.assertEqual(c.jobs["b0"].state, "running")  # protected
        self.assertEqual(sum(1 for j in c.jobs.values() if j.preemptions), 2)


# ============================================================== 4. mutation tests
class TestVerifierCatchesErrors(unittest.TestCase):
    """Each case breaks one rule on purpose; the verifier must report exactly that kind of error."""

    def assertCaught(self, rep, rule):
        self.assertFalse(rep.ok, f"verifier missed a broken '{rule}' rule")
        self.assertIn(rule, rep.rules_broken(), rep.violations[:5])

    @classmethod
    def setUpClass(cls):
        w = next(w for w in V.SIM_WORKLOADS if w.name.startswith("Mixed"))
        cls.cfg, cls.jobs = w.cluster, w.make(random.Random(1))
        cls.good = simulate(cls.cfg, cls.jobs, SchedulerConfig())
        assert V.verify_simulation(cls.good).ok

    def mutated(self):
        return copy.deepcopy(self.good)

    # --- corrupted simulator results ---
    def test_extra_gpu_in_frame(self):
        r = self.mutated()
        f = next(f for f in r.frames if f.running and any(o is None for row in f.owners for o in row))
        owners = [list(row) for row in f.owners]
        n, g = next((n, g) for n, row in enumerate(owners) for g, o in enumerate(row) if o is None)
        owners[n][g] = f.running[0]
        r.frames[r.frames.index(f)] = copy.replace(f, owners=tuple(map(tuple, owners))) if hasattr(copy, "replace") \
            else type(f)(f.time, tuple(map(tuple, owners)), f.pending, f.partial, f.running, f.events, f.reasons)
        self.assertCaught(V.verify_simulation(r), "ownership")

    def test_gpu_given_to_a_waiting_job(self):
        r = self.mutated()
        i, f = next((i, f) for i, f in enumerate(r.frames) if f.pending and f.running)
        owners = [list(row) for row in f.owners]
        n, g = next((n, g) for n, row in enumerate(owners) for g, o in enumerate(row) if o is not None)
        owners[n][g] = f.pending[0]
        r.frames[i] = type(f)(f.time, tuple(map(tuple, owners)), f.pending, f.partial, f.running, f.events, f.reasons)
        rep = V.verify_simulation(r)
        self.assertCaught(rep, "state")
        self.assertCaught(rep, "ownership")  # the job that lost the GPU

    def test_missing_pod(self):
        r = self.mutated()
        s = next(s for s in r.jobs.values() if s.job.pods > 1 and s.history)
        s.history[0][2] = s.history[0][2][:-1]
        self.assertCaught(V.verify_simulation(r), "shape")

    def test_wrong_runtime(self):
        r = self.mutated()
        s = next(s for s in r.jobs.values() if s.status == "done")
        s.job.duration += 5
        self.assertCaught(V.verify_simulation(r), "runtime")

    def test_wrong_rejection(self):
        r = self.mutated()
        next(s for s in r.jobs.values() if s.status == "done").status = "unschedulable"
        self.assertCaught(V.verify_simulation(r), "admission")

    def test_started_before_arrival(self):
        r = self.mutated()
        s = next(s for s in r.jobs.values() if s.history and s.job.arrival > 1)
        s.job.arrival = s.history[0][0] + 1
        self.assertCaught(V.verify_simulation(r), "arrival")

    # --- broken schedulers ---
    def test_lazy_scheduler_leaves_gpus_idle(self):
        class Lazy(Simulator):
            calls = 0

            def _schedule_gang(self, t, events):
                Lazy.calls += 1
                if Lazy.calls % 3:  # skips two passes out of three
                    super()._schedule_gang(t, events)

        self.assertCaught(V.verify_simulation(Lazy(self.cfg, self.jobs, SchedulerConfig()).run()), "work-conserving")

    def test_scheduler_ignoring_its_placement_policy(self):
        real = place_job
        with mock.patch("gpusched.simulator.place_job", lambda c, j, p, pods=None: real(c, j, "spread", pods)):
            _, rep = V.audited_simulate(self.cfg, self.jobs, SchedulerConfig(placement="binpack"))
        self.assertCaught(rep, "policy")

    def test_topology_policy_split_across_domains(self):
        real = place_job
        jobs = [Job("two", 2, duration=50), Job("four", 4, duration=50)]
        with mock.patch("gpusched.simulator.place_job", lambda c, j, p, pods=None: real(c, j, "firstfit", pods)):
            _, rep = V.audited_simulate(ClusterConfig(1, 8, "quads"), jobs, SchedulerConfig(placement="topology"))
        self.assertCaught(rep, "policy")

    def test_scheduler_ignoring_quotas(self):
        w = next(w for w in V.SIM_WORKLOADS if w.quotas)
        sched = SchedulerConfig(quotas=w.quotas, borrowing=False)
        with mock.patch.object(Simulator, "_quota_status", lambda self, s, need, exclude_self=False: "ok"):
            r = simulate(w.cluster, w.make(random.Random(1)), sched)
        self.assertCaught(V.verify_simulation(r), "quota")

    def test_scheduler_breaking_fifo_order(self):
        jobs = [Job("big", 8, duration=50, arrival=1), Job("blocker", 4, duration=100),
                Job("small", 2, duration=10, arrival=2)]
        r = simulate(ClusterConfig(1, 8), jobs, SchedulerConfig(blocking="skip"))
        r.sched = SchedulerConfig(blocking="strict")  # claim it was strict FIFO
        self.assertCaught(V.verify_simulation(r), "order")

    def test_scheduler_without_gang_reported_as_gang(self):
        jobs = [Job("A", 2, pods=4, duration=50), Job("B", 2, pods=4, duration=50)]
        r = simulate(ClusterConfig(1, 8), jobs, SchedulerConfig(gang=False))
        r.sched = SchedulerConfig(gang=True)
        self.assertCaught(V.verify_simulation(r), "gang")

    # --- corrupted live state ---
    def live(self):
        c = quiet(nodes=2, reserve=4)
        audit = V.LiveAuditor(c)
        for i in range(6):
            c.submit(mk(f"b{i}", gpp=2))
        c.advance(20)
        assert audit.verify().ok
        return c, audit

    def test_live_queued_job_holding_a_gpu(self):
        c, _ = self.live()
        c.submit(mk("q", gpp=8, pods=2))
        n, g = next((n, g) for n, row in enumerate(c.cluster.owner) for g, o in enumerate(row) if o is None)
        c.cluster.owner[n][g] = "q"
        self.assertCaught(V.check_live_state(c), "state")

    def test_live_placement_and_map_disagree(self):
        c, _ = self.live()
        j = next(j for j in c.jobs.values() if j.state == "running")
        n, gs = j.placement[0]
        c.cluster.owner[n][gs[0]] = None
        self.assertCaught(V.check_live_state(c), "ownership")

    def test_live_fault_not_handled(self):
        c, _ = self.live()
        n, gs = next(j for j in c.jobs.values() if j.state == "running").placement[0]
        c.backend.inject_fault(n, gs[0], c.now)  # backend only: the controller never hears of it
        self.assertCaught(V.check_live_state(c), "health")

    def test_live_backend_out_of_sync(self):
        c, _ = self.live()
        c.backend.tasks.pop(next(j.id for j in c.jobs.values() if j.state == "running"))
        self.assertCaught(V.check_live_state(c), "backend-sync")

    def test_live_agent_eating_the_headroom(self):
        c, audit = self.live()
        free = c.view().free_total
        self.assertEqual(free, 4)  # exactly the headroom is left
        job = mk("greedy", gpp=4)
        c.submit(job)
        c.start(job, [(1, (4, 5, 6, 7))] if c.cluster.owner[1][4] is None else [(0, (4, 5, 6, 7))], None, "Batch agent")
        self.assertCaught(audit.verify(), "budget")

    def test_live_start_on_cordoned_node_and_busy_gpu(self):
        c, audit = self.live()
        c.cordon(1, True)
        job = mk("x", gpp=2)
        c.submit(job)
        busy = next(j for j in c.jobs.values() if j.state == "running").placement[0]
        with self.assertRaises(RuntimeError):  # the cluster refuses too, but only after the auditor saw it
            c.start(job, [(busy[0], busy[1][:2])], None, "operator")
        rep = audit.verify()
        self.assertCaught(rep, "exclusive")
        job2 = mk("y", gpp=1)
        c.submit(job2)
        free_on_1 = next(g for g, o in enumerate(c.cluster.owner[1]) if o is None)
        c.start(job2, [(1, (free_on_1,))], None, "operator")
        self.assertCaught(audit.verify(), "schedulable")

    def test_live_preempting_protected_job_for_nothing(self):
        c, audit = self.live()
        victim = next(j for j in c.jobs.values() if j.state == "running")
        c.protect(victim.id, True)
        c.submit(mk("vip", prio=99))
        c.preempt(victim, None, "operator allocated vip")
        rep = audit.verify()
        self.assertCaught(rep, "preemption")
        self.assertTrue(any("did not start" in v for v in rep.violations))
        self.assertTrue(any("protected" in v for v in rep.violations))

    # --- MIG ---
    def test_mig_plans(self):
        req = {"3g.40gb": 3, "2g.20gb": 4, "1g.10gb": 9}
        plan = pack(req, max_gpus=3)
        V.verify_mig(plan, req).raise_if_failed()
        bad = copy.deepcopy(plan)
        p, s, label = bad.gpus[0].instances[0]
        bad.gpus[0].instances[0] = (p, s + 1, label)
        rep = V.verify_mig(bad, req)
        self.assertCaught(rep, "mig-start")
        bad = copy.deepcopy(plan)
        bad.gpus[0].instances.append(bad.gpus[0].instances[0])
        self.assertCaught(V.verify_mig(bad, req), "mig-overlap")
        roomy = pack({"1g.10gb": 2}, max_gpus=1)
        roomy.unplaced.append(("1g.10gb", "1g.10gb#3"))
        self.assertCaught(V.verify_mig(roomy), "mig-unplaced")


if __name__ == "__main__":
    unittest.main()
