"""Allocation verification: independent checks that an allocation is correct.

The schedulers decide; this module checks the decisions against rules that every correct
allocation must satisfy, without reusing the schedulers' own decision code. It covers the
three allocators of the project:

    verify_simulation(result)      replay a simulator run frame by frame
    audited_simulate(cfg, jobs, s) run the simulator and also check every placement decision
                                   against its placement policy, then replay it
    LiveAuditor(ctrl)              watch a live controller: every start, preemption and cloud
                                   burst is checked when it happens; verify() checks the state
    check_live_state(ctrl)         one-off consistency check of a live controller
    verify_mig(plan)               MIG instance layout

Each returns a Report: `report.ok`, `report.violations` (strings "[rule] detail"),
`report.raise_if_failed()`. The rules are listed in RULES and in docs/verification.md.

    python -m gpusched.verify            # run the workload matrix and print a summary
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from .mig import COMPUTE_SLOTS, MEM_SLOTS, MigPlan
from .model import Cluster, ClusterConfig, Job, NodeSpec
from .placement import domains_spanned, max_domain, place_pods
from .simulator import EPS, SchedulerConfig, SimResult, Simulator

RULES = {
    # every allocator
    "shape": "a job gets exactly `pods` pods; each pod has `gpus_per_pod` distinct GPUs on one existing node",
    "exclusive": "a GPU belongs to at most one job at a time",
    "ownership": "the GPU map and each running job's placement agree exactly",
    "state": "only running jobs hold GPUs; queued, pending, finished or killed jobs hold none",
    # simulator
    "gang": "with gang scheduling no job ever holds only part of its pods",
    "arrival": "no job is queued, placed or run before it arrives",
    "dependency": "a job with dependencies starts only after every job it depends on has finished",
    "runtime": "a finished job ran for exactly its duration, in non-overlapping segments",
    "admission": "a job is rejected if and only if it can never fit (cluster, node or quota limit)",
    "quota": "without borrowing, a team never holds more GPUs than its quota",
    "work-conserving": "after a scheduling pass, the job the policy must consider next does not fit in the free GPUs",
    "order": "strict order: no job starts while an earlier-arriving (FIFO) or higher-ranked (rank) job that has arrived is still waiting",
    "policy": "each placement is the one its placement policy prescribes for the GPUs free at that moment",
    # live controller
    "health": "no job runs on a failed GPU",
    "schedulable": "no job is started on a cordoned, powered-off, booting, upgrading or link-down node",
    "node-state": "powered-off and upgrading nodes hold no jobs; a link-down node holds no multi-node job",
    "budget": "a batch or long job started by its class agent fits the class budget (the interactive headroom is kept)",
    "preemption": "victims are running, unprotected, on the cluster and allowed by the rule that preempted them; "
                  "the job they were preempted for starts at once",
    "cloud": "cloud bursts respect the class list, the wait threshold and the GPU cap, and hold no cluster GPUs",
    "progress": "0 <= checkpointed progress <= progress <= work; finished jobs have progress = work",
    "backend-sync": "the backend runs exactly the jobs the controller thinks are running",
    # MIG
    "mig-start": "a MIG instance starts at an offset its profile allows",
    "mig-overlap": "MIG instances on one GPU use disjoint memory slices and at most 7 compute slices",
    "mig-unplaced": "every requested instance is placed or reported unplaced, and an unplaced one fits nowhere",
}


class AllocationError(AssertionError):
    """Raised by Report.raise_if_failed()."""


@dataclass
class Report:
    subject: str
    checks: int = 0
    violations: list = field(default_factory=list)

    def check(self, ok: bool, rule: str, detail) -> bool:
        """Count one check; record a violation when `ok` is false. `detail` may be a callable (built lazily)."""
        self.checks += 1
        if not ok:
            self.violations.append(f"[{rule}] {detail() if callable(detail) else detail}")
        return ok

    @property
    def ok(self) -> bool:
        return not self.violations

    def rules_broken(self) -> set:
        return {v[1:v.index("]")] for v in self.violations}

    def merge(self, other: "Report") -> "Report":
        self.checks += other.checks
        self.violations.extend(other.violations)
        return self

    def raise_if_failed(self, limit: int = 15) -> None:
        if self.violations:
            raise AllocationError(str(self) + "\n" + "\n".join(self.violations[:limit])
                                  + (f"\n... {len(self.violations) - limit} more" if len(self.violations) > limit else ""))

    def __str__(self) -> str:
        state = "OK" if self.ok else f"{len(self.violations)} violation(s)"
        return f"{self.subject}: {self.checks:,} checks, {state}"


# ---------------------------------------------------------------- shared helpers
def _cells(placement) -> set:
    return {(n, g) for n, gs in placement for g in gs}


def check_shape(report: Report, specs: list[NodeSpec], jid: str, gpus_per_pod: int, pods: int, placement,
                pool: str = "", nodes: tuple = ()) -> None:
    report.check(len(placement) == pods, "shape", lambda: f"{jid}: {len(placement)} pods placed, needs {pods}")
    seen = set()
    for n, gs in placement:
        if not report.check(0 <= n < len(specs), "shape", lambda: f"{jid}: pod on unknown node {n}"):
            continue
        report.check(not pool or specs[n].pool == pool, "shape",
                     lambda: f"{jid}: pod on n{n} (pool {specs[n].pool!r}) but the job must run in pool {pool!r}")
        report.check(not nodes or specs[n].name in nodes, "shape",
                     lambda: f"{jid}: pod on {specs[n].name} but the job is pinned to {list(nodes)}")
        report.check(len(gs) == gpus_per_pod and len(set(gs)) == len(gs), "shape",
                     lambda: f"{jid}: pod on n{n} has GPUs {list(gs)}, needs {gpus_per_pod} distinct")
        report.check(all(0 <= g < specs[n].gpus for g in gs), "shape", lambda: f"{jid}: GPU index out of range on n{n}: {list(gs)}")
        cells = {(n, g) for g in gs}
        report.check(not (cells & seen), "exclusive", lambda: f"{jid}: two of its pods share a GPU on n{n}")
        seen |= cells


# ---------------------------------------------------------------- placement policies
def check_placement(report: Report, cluster: Cluster, jid: str, gpus_per_pod: int, pods: int, policy: str,
                    placement, pool: str = "", nodes: tuple = ()) -> None:
    """Check one gang placement against its policy, given the cluster *before* the allocation.

    first-fit / best-fit / spread: each pod goes to the lowest-index node with room / the node
    left with the fewest free GPUs / the node with the most free GPUs (ties: lowest index), on the
    lowest-numbered free GPUs. FGD: the node where fragmentation grows least. Topology-aware: a pod stays inside one NVLink domain whenever its
    node has a domain with room, and a multi-pod job stays inside one rack whenever a rack can hold it.
    """
    specs = cluster.specs
    check_shape(report, specs, jid, gpus_per_pod, pods, placement, pool, nodes)
    free = [set(cluster.free_gpus(n)) for n in range(len(specs))]
    allowed = [n for n, s in enumerate(specs) if (not pool or s.pool == pool) and (not nodes or s.name in nodes)]
    k = gpus_per_pod
    if policy == "topology" and pods > 1:
        racks: dict = {}
        for n in allowed:
            racks.setdefault(specs[n].rack, []).append(n)
        one_rack_possible = any(sum(len(free[n]) // k for n in ns) >= pods for ns in racks.values())
        used_racks = {specs[n].rack for n, _ in placement if 0 <= n < len(specs)}
        report.check(not one_rack_possible or len(used_racks) <= 1, "policy",
                     lambda: f"{jid}: spans racks {sorted(used_racks)} although one rack could hold all {pods} pods")
    for n, gs in placement:
        if not (0 <= n < len(specs)):
            return
        if not report.check(set(gs) <= free[n], "exclusive", lambda: f"{jid}: n{n} GPUs {sorted(set(gs) - free[n])} not free"):
            return
        cands = [m for m in allowed if len(free[m]) >= k]
        expect = None
        if policy == "firstfit":
            expect = min(cands)
        elif policy == "binpack":
            expect = min(cands, key=lambda m: (len(free[m]) - k, m))
        elif policy == "spread":
            expect = min(cands, key=lambda m: (-len(free[m]), m))
        elif policy == "fgd":
            mix = cluster.demand or ((1, "", 0.25), (2, "", 0.25), (4, "", 0.25), (8, "", 0.25))

            def wasted(m, f):  # expected unusable free GPUs of node m, GPU by GPU
                return sum(p for _ in range(f) for size, pl, p in mix if size > f or (pl and pl != specs[m].pool))
            grow = {m: wasted(m, len(free[m]) - k) - wasted(m, len(free[m])) for m in cands}
            least = [m for m in cands if grow[m] <= min(grow.values()) + 1e-8]
            expect = min(least, key=lambda m: (len(free[m]), m))
        if expect is not None:
            report.check(n == expect, "policy", lambda: f"{jid}: {policy} must use n{expect}, used n{n} (free {[len(f) for f in free]})")
            want = tuple(sorted(free[n])[:k])
            report.check(tuple(sorted(gs)) == want, "policy", lambda: f"{jid}: {policy} must take GPUs {list(want)} on n{n}, took {list(gs)}")
        elif policy == "topology":
            spec = specs[n]
            room = any(sum(1 for g in dom if g in free[n]) >= k for dom in spec.domains)
            report.check(not (k <= max_domain(spec) and room and domains_spanned(spec, gs) > 1), "policy",
                         lambda: f"{jid}: pod {list(gs)} on n{n} spans NVLink domains although one domain had room")
        free[n] -= set(gs)


# ---------------------------------------------------------------- simulator
def _can_fit_empty(specs, job: Job) -> bool:
    return place_pods(Cluster(specs), job.gpus_per_pod, job.pods, "firstfit", job.pool, job.nodes) is not None


def _quota_blocked(sched: SchedulerConfig, owners_by_job: dict, jobs: dict, job: Job) -> bool:
    q = sched.quotas
    if not q:
        return False
    used = sum(len(c) for jid, c in owners_by_job.items() if jobs[jid].job.team == job.team)
    if used + job.total_gpus <= q.get(job.team, 0):
        return False
    total = sum(len(c) for c in owners_by_job.values())
    return not (sched.borrowing and total + job.total_gpus <= sum(q.values()))


def verify_simulation(result: SimResult) -> Report:
    """Replay a finished simulator run and check every frame and every job."""
    sched, specs, jobs = result.sched, result.cluster.specs, result.jobs
    rep = Report(f"simulation [{sched.describe()}]")
    q = sched.quotas

    # --- per job -----------------------------------------------------------------
    for jid, st in jobs.items():
        j = st.job
        prev_end = -math.inf
        for seg in st.history:
            check_shape(rep, specs, jid, j.gpus_per_pod, j.pods, seg[2], j.pool, j.nodes)
            rep.check(seg[0] >= j.arrival - EPS, "arrival", lambda: f"{jid} started at {seg[0]:g} before arriving at {j.arrival:g}")
            rep.check(seg[0] >= prev_end - EPS, "runtime", lambda: f"{jid}: run segments overlap")
            prev_end = seg[1] if seg[1] is not None else math.inf
        for dep in j.after:
            d = jobs.get(dep)
            if st.history:
                rep.check(d is not None and d.status == "done" and d.end_time is not None
                          and d.end_time <= st.history[0][0] + EPS, "dependency",
                          lambda: f"{jid} started at {st.history[0][0]:g} before its dependency {dep} finished")
        rep.check(len(st.history) - st.preemptions in (0, 1), "runtime",
                  lambda: f"{jid}: {len(st.history)} run segments but {st.preemptions} preemptions")
        if st.status == "done":
            ran = sum(e - s for s, e, _ in st.history)
            rep.check(abs(ran - j.duration) <= 1e-6 * max(1.0, j.duration), "runtime",
                      lambda: f"{jid} ran {ran:g}s, its duration is {j.duration:g}s")
        reject = not _can_fit_empty(specs, j)
        if q and not reject:
            limit = sum(q.values()) if sched.borrowing else q.get(j.team, 0)
            reject = j.total_gpus > limit
        rep.check((st.status == "unschedulable") == reject, "admission",
                  lambda: f"{jid} ({j.pods}x{j.gpus_per_pod}, team {j.team}) is {st.status}; "
                          f"it {'can never' if reject else 'can'} fit")

    # --- strict FIFO start order -----------------------------------------------
    if sched.gang and sched.blocking == "strict" and sched.order == "rank" and not q:
        # No job starts while a higher-ranked job that had already arrived is still waiting.
        live = sorted((s for s in jobs.values() if s.status != "unschedulable"), key=lambda s: s.seq)
        for k, st in enumerate(live):
            if st.first_start is None:
                continue
            for o in live[:k]:
                if o.job.arrival <= st.first_start + EPS:
                    rep.check(o.first_start is not None and o.first_start <= st.first_start + EPS, "order",
                              lambda: f"{st.id} started at {st.first_start:g} while the higher-ranked {o.id} "
                                      f"(arrived {o.job.arrival:g}) was still waiting")
    if sched.gang and sched.blocking == "strict" and sched.order == "fifo" and not q:
        # First starts must be non-decreasing in arrival order, and nothing may start after an
        # earlier job that never started.
        latest, never = -math.inf, None
        for st in sorted(jobs.values(), key=lambda s: (s.job.arrival, s.seq)):
            if st.status == "unschedulable":
                continue
            if st.first_start is None:
                never = never or st.id
                continue
            rep.check(never is None, "order", lambda: f"{st.id} started although the earlier job {never} never did")
            rep.check(st.first_start >= latest - EPS, "order",
                      lambda: f"{st.id} started at {st.first_start:g}, before an earlier job that started at {latest:g}")
            latest = max(latest, st.first_start)

    # --- per frame ---------------------------------------------------------------
    for f in result.frames:
        t = f.time
        owned: dict = {}
        for n, row in enumerate(f.owners):
            for g, o in enumerate(row):
                if o is not None:
                    if rep.check(o in jobs, "ownership", lambda: f"t={t:g}: n{n}/{g} held by unknown job {o!r}"):
                        owned.setdefault(o, set()).add((n, g))
        running, pending, partial = set(f.running), set(f.pending), set(f.partial)
        rep.check(not (running & pending or running & partial or pending & partial), "state",
                  lambda: f"t={t:g}: a job is in two of running/pending/partial")
        if sched.gang:
            rep.check(not partial, "gang", lambda: f"t={t:g}: jobs {sorted(partial)} hold only some pods")
        for jid in running | pending | partial:
            rep.check(jobs[jid].job.arrival <= t + EPS, "arrival", lambda: f"t={t:g}: {jid} listed before it arrives")
        for jid, st in jobs.items():
            active = [s for s in st.history if s[0] <= t + EPS and (s[1] is None or s[1] > t + EPS)]
            rep.check(len(active) <= 1, "runtime", lambda: f"t={t:g}: {jid} has overlapping run segments")
            rep.check(bool(active) == (jid in running), "state",
                      lambda: f"t={t:g}: {jid} {'is' if jid in running else 'is not'} listed running but "
                              f"{'has' if active else 'has no'} active run segment")
            held = owned.get(jid, set())
            if jid in running and active:
                rep.check(held == _cells(active[0][2]), "ownership",
                          lambda: f"t={t:g}: {jid} holds {sorted(held)}, its placement is {sorted(_cells(active[0][2]))}")
            elif jid in partial:
                j = st.job
                rep.check(0 < len(held) < j.total_gpus and len(held) % j.gpus_per_pod == 0, "state",
                          lambda: f"t={t:g}: partial job {jid} holds {len(held)} GPUs")
            else:
                rep.check(not held, "state", lambda: f"t={t:g}: {jid} ({st.status if jid not in pending else 'pending'}) holds {sorted(held)}")
        if q and not sched.borrowing:
            usage: dict = {}
            for jid, c in owned.items():
                usage[jobs[jid].job.team] = usage.get(jobs[jid].job.team, 0) + len(c)
            for team, u in usage.items():
                rep.check(u <= q.get(team, 0), "quota", lambda: f"t={t:g}: team {team} holds {u} GPUs, quota {q.get(team, 0)}")
        # Work conservation: after the pass, the job the policy considers next must not fit.
        if sched.gang and pending:
            cl = Cluster(specs, [list(r) for r in f.owners])
            waiting = sorted((jobs[x] for x in pending),
                             key=lambda s: (s.job.arrival, s.seq) if sched.order == "fifo" else s.seq)
            eligible = [s for s in waiting if not _quota_blocked(sched, owned, jobs, s.job)]
            if sched.blocking == "skip":
                must_not_fit = eligible
            elif sched.order in ("fifo", "rank"):
                must_not_fit = eligible[:1]
            else:
                must_not_fit = []
            for s in must_not_fit:
                rep.check(place_pods(cl, s.job.gpus_per_pod, s.job.pods, sched.placement, s.job.pool, s.job.nodes) is None,
                          "work-conserving",
                          lambda: f"t={t:g}: {s.id} ({s.job.pods}x{s.job.gpus_per_pod}) fits in the "
                                  f"{cl.free_total} free GPUs but was left waiting")
    return rep


class _AuditedSimulator(Simulator):
    """The simulator, with every gang placement checked against its policy before it is applied."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.report = Report("placement decisions")

    def _start(self, s, placement, t, events, how="started"):
        if placement is not None:
            check_placement(self.report, self.cluster, s.id, s.job.gpus_per_pod, s.job.pods, self.sched.placement,
                            placement, s.job.pool, s.job.nodes)
        super()._start(s, placement, t, events, how)


def audited_simulate(cfg: ClusterConfig, jobs: list, sched: SchedulerConfig) -> tuple:
    """Run the simulator with placement-decision checks, then replay the result. Returns (result, report)."""
    sim = _AuditedSimulator(cfg, jobs, sched)
    result = sim.run()
    rep = verify_simulation(result)
    rep.merge(sim.report)
    return result, rep


# ---------------------------------------------------------------- live controller
def check_live_state(ctrl) -> Report:
    """Consistency of a live controller's allocation state (call between steps)."""
    rep = Report(f"live controller at t={ctrl.now:,.0f}s")
    specs = ctrl.cluster.specs
    owned: dict = {}
    for n, row in enumerate(ctrl.cluster.owner):
        for g, o in enumerate(row):
            if o is not None:
                owned.setdefault(o, set()).add((n, g))
    for o in owned:
        rep.check(o in ctrl.jobs and ctrl.jobs[o].state == "running" and ctrl.jobs[o].location != "cloud", "state",
                  lambda: f"GPUs {sorted(owned[o])} held by {o!r}, which is "
                          f"{ctrl.jobs[o].state if o in ctrl.jobs else 'unknown'}")
    for j in ctrl.jobs.values():
        held = owned.get(j.id, set())
        if j.state == "running" and j.location != "cloud":
            check_shape(rep, specs, j.id, j.gpus_per_pod, j.pods, j.placement)
            rep.check(held == _cells(j.placement), "ownership",
                      lambda: f"{j.id} holds {sorted(held)}, its placement is {sorted(_cells(j.placement))}")
            for n, g in _cells(j.placement):
                rep.check(ctrl.backend.healthy(n, g), "health", lambda: f"{j.id} runs on failed GPU n{n}/{g}")
            nodes = {n for n, _ in j.placement}
            for n in nodes:
                rep.check(n not in ctrl.powered_off and n not in ctrl.maintenance, "node-state",
                          lambda: f"{j.id} runs on n{n}, which is powered off or upgrading")
                rep.check(not (n in ctrl.link_down and len(nodes) > 1), "node-state",
                          lambda: f"multi-node job {j.id} still runs on n{n} whose link is down")
        else:
            rep.check(not held and not j.placement, "state",
                      lambda: f"{j.id} is {j.state} ({j.location}) but holds {sorted(held) or j.placement}")
        e = 1e-6 * max(1.0, j.work)
        rep.check(-e <= j.ckpt_progress <= j.progress + e and j.progress <= j.work + e, "progress",
                  lambda: f"{j.id}: ckpt {j.ckpt_progress:.1f}, progress {j.progress:.1f}, work {j.work:.1f}")
        if j.state == "done":
            rep.check(abs(j.progress - j.work) <= e and j.end is not None, "progress", lambda: f"{j.id} done at {j.progress:.1f}/{j.work:.1f}")
        if j.state == "killed":
            rep.check(j.end is not None, "progress", lambda: f"{j.id} killed without an end time")
    running = {j.id for j in ctrl.jobs.values() if j.state == "running"}
    tasks = getattr(ctrl.backend, "tasks", None)
    if isinstance(tasks, dict):
        rep.check(set(tasks) == running, "backend-sync",
                  lambda: f"backend runs {sorted(set(tasks) - running)} extra, misses {sorted(running - set(tasks))}")
    cloud = ctrl.facility.cloud
    used = cloud.used(ctrl)
    rep.check(used <= cloud.max_gpus, "cloud", lambda: f"{used} cloud GPUs in use, cap {cloud.max_gpus}")
    return rep


class LiveAuditor:
    """Checks every allocation decision of a LiveController when it is made.

        audit = LiveAuditor(ctrl)
        ctrl.advance(600)
        audit.verify().raise_if_failed()

    It wraps the controller's start, preempt and start_cloud methods on this instance only.
    """

    _URGENT = re.compile(r"^supervisor: (\S+) \(interactive\) waited")
    _RECLAIM = re.compile(r"^supervisor: reclaim for (\S+) ")
    _OPERATOR = re.compile(r"^operator allocated (\S+)")

    def __init__(self, ctrl):
        self.ctrl = ctrl
        self.report = Report("live decisions")
        self.owed: dict = {}  # job id a preemption was made for -> reason
        self.decisions = {"start": 0, "preempt": 0, "cloud": 0}
        self._wrap()

    def _wrap(self) -> None:
        c = self.ctrl
        start, preempt, start_cloud = c.start, c.preempt, c.start_cloud

        def audited_start(job, placement, view, by):
            self._check_start(job, placement, by)
            self.owed.pop(job.id, None)
            self.decisions["start"] += 1
            return start(job, placement, view, by)

        def audited_preempt(job, view, reason):
            self._check_preempt(job, reason)
            self.decisions["preempt"] += 1
            return preempt(job, view, reason)

        def audited_cloud(job, egress, price):
            self._check_cloud(job)
            self.decisions["cloud"] += 1
            return start_cloud(job, egress, price)

        c.start, c.preempt, c.start_cloud = audited_start, audited_preempt, audited_cloud

    # --- decisions -------------------------------------------------------------
    def _check_start(self, job, placement, by: str) -> None:
        c, rep = self.ctrl, self.report
        rep.check(job.state == "queued", "state", lambda: f"{by} started {job.id}, which is {job.state}")
        check_shape(rep, c.cluster.specs, job.id, job.gpus_per_pod, job.pods, placement)
        for n, g in _cells(placement):
            if not (0 <= n < len(c.cluster.specs) and 0 <= g < c.cluster.specs[n].gpus):
                continue
            holder = c.cluster.owner[n][g]
            rep.check(holder is None, "exclusive", lambda: f"{by} put {job.id} on n{n}/{g}, held by {holder}")
            rep.check(c.backend.healthy(n, g), "health", lambda: f"{by} put {job.id} on failed GPU n{n}/{g}")
        for n in {n for n, _ in placement}:
            rep.check(not c.node_unschedulable(n), "schedulable", lambda: f"{by} put {job.id} on unschedulable node n{n}")
        sup = c.sup
        exempt = (job.cls == "interactive" or by.startswith(("supervisor", "operator")) or "starvation guard" in by
                  or job.wait(c.now) >= sup.p("reclaim_wait"))
        if not exempt:
            free = c.view().free_total
            guaranteed = max(0, int(sup.entitlement(c)[job.cls] - c.usage(job.cls)))
            budget = min(free, max(guaranteed, free - int(sup.p("reserve"))))
            rep.check(job.total_gpus <= budget, "budget",
                      lambda: f"{by} started {job.id} ({job.total_gpus} GPUs) with a class budget of {budget} "
                              f"({free} free, headroom {int(sup.p('reserve'))}, guaranteed {guaranteed})")

    def _check_preempt(self, victim, reason: str) -> None:
        from .live.algorithms import eff_priority

        c, rep, now = self.ctrl, self.report, self.ctrl.now
        rep.check(victim.state == "running" and victim.location != "cloud", "preemption",
                  lambda: f"preempting {victim.id}, which is {victim.state} ({victim.location})")
        rep.check(not victim.protected, "preemption", lambda: f"preempting protected job {victim.id}")
        aging = c.sup.p("aging")
        m = self._URGENT.match(reason) or self._RECLAIM.match(reason) or self._OPERATOR.match(reason)
        if not rep.check(m is not None and m.group(1) in c.jobs, "preemption", lambda: f"{victim.id}: unknown preemption reason {reason!r}"):
            return
        ben = c.jobs[m.group(1)]
        self.owed[ben.id] = reason
        if m.re is self._URGENT:
            rep.check(ben.cls == "interactive" and victim.cls != "interactive", "preemption",
                      lambda: f"urgent preemption of {victim.id} ({victim.cls}) for {ben.id} ({ben.cls})")
            rep.check(ben.wait(now) >= c.sup.p("preempt_wait") - 1e-6, "preemption",
                      lambda: f"{ben.id} waited {ben.wait(now):.0f}s < preemption wait {c.sup.p('preempt_wait'):.0f}s")
            rep.check(eff_priority(victim, now, aging) < eff_priority(ben, now, aging), "preemption",
                      lambda: f"victim {victim.id} has priority >= {ben.id}")
        elif m.re is self._RECLAIM:
            ent = c.sup.entitlement(c)
            rep.check(victim.cls not in (ben.cls, "interactive"), "preemption",
                      lambda: f"reclaim for {ben.id} ({ben.cls}) took {victim.id} ({victim.cls})")
            rep.check(ben.wait(now) >= c.sup.p("reclaim_wait") - 1e-6, "preemption",
                      lambda: f"reclaim for {ben.id} after only {ben.wait(now):.0f}s")
            rep.check(c.usage(victim.cls) - victim.total_gpus >= ent[victim.cls] - 1e-6, "preemption",
                      lambda: f"reclaim pushes {victim.cls} below its share: {c.usage(victim.cls)} - {victim.total_gpus} "
                              f"< {ent[victim.cls]:.1f}")
        else:
            rep.check(eff_priority(victim, now, aging) < eff_priority(ben, now, aging), "preemption",
                      lambda: f"operator allocation of {ben.id} preempted {victim.id} of equal or higher priority")

    def _check_cloud(self, job) -> None:
        c, rep = self.ctrl, self.report
        cloud = c.facility.cloud
        rep.check(job.state == "queued", "cloud", lambda: f"burst {job.id}, which is {job.state}")
        rep.check(job.cls in cloud.classes, "cloud", lambda: f"burst {job.id} of class {job.cls}, allowed {cloud.classes}")
        rep.check(job.wait(c.now) >= cloud.threshold_wait - 1e-6, "cloud", lambda: f"burst {job.id} after {job.wait(c.now):.0f}s")
        rep.check(cloud.used(c) + job.total_gpus <= cloud.max_gpus, "cloud",
                  lambda: f"burst {job.id} exceeds the cloud cap {cloud.max_gpus}")

    # --- state ---------------------------------------------------------------------
    def verify(self) -> Report:
        """Decisions so far plus the current state. Call it between steps, not inside one."""
        rep = Report(f"live controller at t={self.ctrl.now:,.0f}s")
        rep.merge(self.report)
        for jid, reason in self.owed.items():
            rep.check(False, "preemption", f"jobs were preempted for {jid} ({reason!r}) but it did not start")
        self.owed.clear()
        return rep.merge(check_live_state(self.ctrl))


# ---------------------------------------------------------------- MIG
def verify_mig(plan: MigPlan, requests: Optional[dict] = None) -> Report:
    rep = Report("MIG plan")
    for gpu in plan.gpus:
        used: set = set()
        for p, start, label in gpu.instances:
            rep.check(start in p.starts, "mig-start", lambda: f"GPU {gpu.index}: {label} starts at {start}, allowed {p.starts}")
            mem = set(range(start, start + p.mem_slots))
            rep.check(max(mem) < MEM_SLOTS and not (mem & used), "mig-overlap",
                      lambda: f"GPU {gpu.index}: {label} slices {sorted(mem)} overlap or exceed {MEM_SLOTS}")
            used |= mem
        rep.check(gpu.compute_used() <= COMPUTE_SLOTS, "mig-overlap",
                  lambda: f"GPU {gpu.index}: {gpu.compute_used()} compute slices > {COMPUTE_SLOTS}")
    if requests is not None:
        placed: dict = {}
        for gpu in plan.gpus:
            for p, _, _ in gpu.instances:
                placed[p.name] = placed.get(p.name, 0) + 1
        for name, count in requests.items():
            got = placed.get(name, 0) + sum(1 for n, _ in plan.unplaced if n == name)
            rep.check(got == int(count), "mig-unplaced", lambda: f"{name}: requested {count}, placed+unplaced {got}")
    for name, label in plan.unplaced:
        prof = next((p for g in plan.gpus for p, _, _ in g.instances if p.name == name), None)
        if prof is None:
            from .mig import GPU_MODELS
            prof = next((m[name] for m in GPU_MODELS.values() if name in m), None)
        if prof is not None:
            rep.check(all(g.first_start(prof) is None for g in plan.gpus), "mig-unplaced",
                      lambda: f"{label} reported unplaced but still fits")
    return rep


# ---------------------------------------------------------------- workloads
def _sized(prefix: str, sizes: list, gpn: int, rng: random.Random, gap: float, dur: tuple) -> list:
    jobs, t = [], 0.0
    for i, size in enumerate(sizes):
        pods, gpp = (math.ceil(size / gpn), gpn) if size > gpn else (1, size)
        jobs.append(Job(f"{prefix}{i:03d}", gpp, pods, duration=round(rng.uniform(*dur), 1), arrival=round(t, 1),
                        team=rng.choice(("team-a", "team-b", "team-c"))))
        t += rng.expovariate(1 / gap) if gap > 0 else 0.0
    return jobs


def _w_small(rng):
    return _sized("s", [rng.choice([1, 1, 1, 2]) for _ in range(80)], 8, rng, 1.0, (20, 90))


def _w_odd(rng):
    return _sized("o", [rng.choice([3, 5, 6, 7, 1]) for _ in range(40)], 8, rng, 3.0, (20, 120))


def _w_gangs(rng):
    return _sized("g", [rng.choice([8, 8, 16, 24, 32]) for _ in range(25)], 8, rng, 15.0, (30, 200))


def _w_mixed(rng):
    from .workloads import generate
    return generate(seed=rng.randrange(1000), n_jobs=60, mean_interarrival=3, mean_duration=60, max_gpus=32, gpus_per_node=8)


def _w_burst(rng):
    return _sized("b", [rng.randint(1, 8) for _ in range(30)], 8, rng, 0.0, (10, 100))


def _w_oversized(rng):
    jobs = _sized("x", [rng.choice([1, 2, 4]) for _ in range(20)], 4, rng, 2.0, (10, 60))
    jobs += [Job("too-big-pod", 5, 1, duration=30, arrival=3), Job("too-many-pods", 4, 3, duration=30, arrival=4),
             Job("fits-exactly", 4, 2, duration=30, arrival=5)]
    return jobs


def _w_bad_estimates(rng):
    from .workloads import generate
    return generate(seed=rng.randrange(1000), n_jobs=50, mean_interarrival=2, mean_duration=60, max_gpus=16,
                    gpus_per_node=8, estimate_error=0.6)


def _w_pods(rng):
    jobs, t = [], 0.0
    for i in range(30):
        jobs.append(Job(f"p{i:03d}", rng.choice([1, 2]), rng.choice([2, 3, 4]), duration=round(rng.uniform(20, 80), 1),
                        arrival=round(t, 1)))
        t += rng.expovariate(1 / 4)
    return jobs


def _w_tenants(rng):
    return _sized("t", [rng.choice([1, 2, 4, 8, 8, 16]) for _ in range(40)], 8, rng, 3.0, (30, 150))


@dataclass
class SimWorkload:
    name: str
    cluster: ClusterConfig
    make: Callable
    quotas: Optional[dict] = None


SIM_WORKLOADS = [
    SimWorkload("Small jobs (1-2 GPUs), heavy load", ClusterConfig(2, 8, "nvswitch"), _w_small),
    SimWorkload("Odd sizes (3, 5, 6, 7 GPUs)", ClusterConfig(3, 8, "quads", 2), _w_odd),
    SimWorkload("Whole nodes and multi-node gangs", ClusterConfig(4, 8, "quads", 2), _w_gangs),
    SimWorkload("Mixed powers of two", ClusterConfig(8, 8, "quads", 4), _w_mixed),
    SimWorkload("Everything arrives at t=0", ClusterConfig(2, 8, "pairs"), _w_burst),
    SimWorkload("Oversized requests on 4-GPU PCIe nodes", ClusterConfig(2, 4, "pcie"), _w_oversized),
    SimWorkload("Bad runtime estimates", ClusterConfig(2, 8, "quads"), _w_bad_estimates),
    SimWorkload("Multi-pod jobs of small pods", ClusterConfig(2, 8, "quads", 1), _w_pods),
    SimWorkload("Multi-tenant quotas", ClusterConfig(4, 8, "quads", 2), _w_tenants,
                quotas={"team-a": 8, "team-b": 8, "team-c": 16}),
]


def sim_configs(workload: SimWorkload, full: bool = False) -> list[SchedulerConfig]:
    """Scheduler settings to run a workload under. full=True: every combination."""
    out = []
    placements = ("binpack", "firstfit", "spread", "topology", "fgd")
    orders = ("fifo", "sjf", "fair")
    blockings = ("strict", "backfill", "skip")
    quota_modes = [(None, True, False)] if not workload.quotas else \
        [(workload.quotas, False, False), (workload.quotas, True, False), (workload.quotas, True, True)]
    for qv, borrow, preempt in quota_modes:
        for p in placements:
            for o in orders:
                for b in blockings:
                    if full or o == "fifo" or b == "skip":
                        out.append(SchedulerConfig(placement=p, order=o, blocking=b, gang=True, quotas=qv,
                                                   borrowing=borrow, preemption=preempt))
            out.append(SchedulerConfig(placement=p, order="fifo", blocking="strict", gang=False, quotas=qv,
                                       borrowing=borrow, preemption=preempt))
    return out


def run_sim_matrix(full: bool = False, seed: int = 1, on_result: Optional[Callable] = None) -> list[dict]:
    rows = []
    for w in SIM_WORKLOADS:
        jobs = w.make(random.Random(seed))
        for sched in sim_configs(w, full):
            _, rep = audited_simulate(w.cluster, jobs, sched)
            row = {"workload": w.name, "config": sched.describe(), "checks": rep.checks, "report": rep}
            rows.append(row)
            if on_result:
                on_result(row)
    return rows


def run_live_matrix(hours: float = 1.5, seeds=(1,), configs: Optional[list] = None,
                    on_result: Optional[Callable] = None) -> list[dict]:
    from .live import SimEnvironment
    from .live.env import CONFIGS, SCENARIOS

    rows = []
    for sc in SCENARIOS:
        for cfg in configs or list(CONFIGS):
            for seed in seeds:
                env = SimEnvironment(sc, seed=seed, config=cfg)
                audit = LiveAuditor(env.ctrl)
                total = Report(f"{sc} · {cfg} · seed {seed}")
                for _ in range(int(hours * 60)):
                    env.step(60)
                    total.merge(audit.verify())
                row = {"workload": sc, "config": cfg, "seed": seed, "checks": total.checks, "report": total,
                       "decisions": dict(audit.decisions)}
                rows.append(row)
                if on_result:
                    on_result(row)
    return rows


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="verify allocations over a matrix of workloads and policies")
    p.add_argument("--full", action="store_true", help="every simulator policy combination")
    p.add_argument("--hours", type=float, default=1.5, help="simulated hours per live run")
    p.add_argument("--no-live", action="store_true")
    a = p.parse_args(argv)
    bad = 0

    def show(row):
        nonlocal bad
        rep = row["report"]
        bad += not rep.ok
        mark = "ok " if rep.ok else "FAIL"
        print(f"{mark} {row['workload'][:38]:38} {row['config'][:70]:70} {rep.checks:>9,} checks")
        for v in rep.violations[:5]:
            print("       ", v)

    print("Simulator (offline scheduler)")
    run_sim_matrix(a.full, on_result=show)
    if not a.no_live:
        print("\nLive agent system")
        run_live_matrix(a.hours, on_result=show)
    print(f"\n{'all allocations verified' if not bad else f'{bad} run(s) with violations'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
