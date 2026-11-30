"""Discrete-event GPU cluster scheduling simulator.

Events are job arrivals and job completions. After every event the scheduler runs
one pass that may start, backfill, or preempt jobs. A Frame (full allocation
snapshot) is recorded after each pass so the GUI can replay the run.
"""
from __future__ import annotations

import bisect
import heapq
import math
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace
from typing import Optional

from .model import Cluster, ClusterConfig, IndexedCluster, Job
from .placement import Placement, can_ever_fit, demand_of, domains_spanned, max_domain, place_job, place_pods

EPS = 1e-9

QUEUE_ORDERS = {
    "FIFO (arrival order)": "fifo",
    "Shortest job first": "sjf",
    "Fair share (team with least GPUs first)": "fair",
    "Priority rank (job list order, whenever submitted)": "rank",
}

BLOCKING_MODES = {
    "Strict (head-of-line blocking)": "strict",
    "EASY backfill": "backfill",
    "Skip blocked jobs (greedy)": "skip",
}


@dataclass
class SchedulerConfig:
    placement: str = "binpack"
    order: str = "fifo"
    blocking: str = "strict"
    gang: bool = True
    quotas: Optional[dict] = None  # team -> nominal GPU quota; None disables quotas
    borrowing: bool = True  # may use other teams' idle quota (Kueue cohort)
    preemption: bool = False  # reclaim borrowed GPUs for teams within their quota

    def describe(self) -> str:
        inv = lambda d, v: next((k for k, x in d.items() if x == v), v)  # noqa: E731
        from .placement import PLACEMENTS

        parts = [inv(PLACEMENTS, self.placement), inv(QUEUE_ORDERS, self.order), inv(BLOCKING_MODES, self.blocking)]
        parts.append("gang" if self.gang else "no gang")
        if self.quotas:
            parts.append("quotas" + ("+borrow" if self.borrowing else "") + ("+preempt" if self.preemption else ""))
        return " | ".join(parts)


@dataclass
class JobState:
    job: Job
    seq: int
    remaining: float
    status: str = "waiting"  # waiting(not arrived) pending partial running done unschedulable
    placement: Placement = field(default_factory=list)
    run_start: Optional[float] = None
    first_start: Optional[float] = None
    end_time: Optional[float] = None
    preemptions: int = 0
    frag_blocked: bool = False
    borrowed: bool = False
    reason: str = ""
    history: list = field(default_factory=list)  # list of (start, end_or_None, placement)

    @property
    def id(self) -> str:
        return self.job.id

    @property
    def held(self) -> int:
        return sum(len(g) for _, g in self.placement)

    @property
    def wait(self) -> Optional[float]:
        return None if self.first_start is None else self.first_start - self.job.arrival

    @property
    def jct(self) -> Optional[float]:
        return None if self.end_time is None or self.status != "done" else self.end_time - self.job.arrival


@dataclass
class Frame:
    time: float
    owners: tuple
    pending: tuple
    partial: tuple
    running: tuple
    events: tuple
    reasons: dict = field(default_factory=dict)  # queued job id -> why it is waiting at this moment


@dataclass
class SimResult:
    cluster_cfg: ClusterConfig
    sched: SchedulerConfig
    cluster: Cluster  # final state (specs used for drawing)
    jobs: dict  # id -> JobState
    frames: list
    stuck: list  # ids still queued when no more events could happen
    metrics: dict = field(default_factory=dict)

    @property
    def deadlocked(self) -> bool:
        return bool(self.stuck)


class Simulator:
    def __init__(self, cluster_cfg: ClusterConfig, jobs: list[Job], sched: SchedulerConfig, max_events: int = 200_000,
                 record_frames: bool = True):
        ids = [j.id for j in jobs]
        if len(ids) != len(set(ids)):
            raise ValueError("job ids must be unique")
        self.cfg = cluster_cfg
        self.jobs = list(jobs)
        self.sched = sched
        self.max_events = max_events
        # Frames (a full allocation snapshot after every pass) feed the GUI replay, the metrics and the
        # verifier. Searches that only need each job's start and end can switch them off: much faster.
        self.record_frames = record_frames
        self._fits: dict = {}

    # ------------------------------------------------------------------ run
    def run(self) -> SimResult:
        self.cluster = IndexedCluster.build(self.cfg)
        if self.sched.placement == "fgd":
            self.cluster.demand = demand_of(self.jobs)
        self.states = {j.id: JobState(j, i, j.duration) for i, j in enumerate(self.jobs)}
        for j in self.jobs:
            unknown = [d for d in j.after if d not in self.states or d == j.id]
            if unknown:
                raise ValueError(f"{j.id}: unknown dependencies {unknown}")
        # Jobs with dependencies are held back until every dependency has finished.
        self.blocked: dict[str, set] = {s.id: set(s.job.after) for s in self.states.values() if s.job.after}
        self.arrivals: list = [(s.job.arrival, s.seq, s.id) for s in self.states.values() if s.id not in self.blocked]
        heapq.heapify(self.arrivals)
        self.queue: list[JobState] = []
        self.running: dict[str, JobState] = {}
        frames: list[Frame] = []

        if not self.arrivals or self.arrivals[0][0] > 0:
            if self.record_frames:
                frames.append(self._frame(0.0, ()))

        for _ in range(self.max_events):
            next_arr = self.arrivals[0][0] if self.arrivals else math.inf
            next_end = min((s.end_time for s in self.running.values()), default=math.inf)
            t = min(next_arr, next_end)
            if t == math.inf:
                break
            events: list[str] = []
            for s in sorted(self.running.values(), key=lambda s: (s.end_time, s.seq)):
                if s.end_time <= t + EPS:
                    self._finish(s, t, events)
            while self.arrivals and self.arrivals[0][0] <= t + EPS:
                self._arrive(self.states[heapq.heappop(self.arrivals)[2]], t, events)
            if self.sched.gang:
                self._schedule_gang(t, events)
            else:
                self._schedule_pods(t, events)
            if self.record_frames:
                frames.append(self._frame(t, events))
        else:
            raise RuntimeError("simulation exceeded max_events")

        for sid, deps in self.blocked.items():
            self.states[sid].reason = f"never released: waiting for {', '.join(sorted(deps))} to finish"
        stuck = [s.id for s in self.queue]
        for sid in stuck:
            s = self.states[sid]
            s.reason = (s.reason + "; " if s.reason else "") + "stuck: no future event can free resources"
        if stuck and frames:
            last = frames[-1]
            frames[-1] = Frame(last.time, last.owners, last.pending, last.partial, last.running,
                               last.events + (f"DEADLOCK/STARVATION: {', '.join(stuck)} can never start",),
                               {sid: self.states[sid].reason for sid in stuck})
        result = SimResult(self.cfg, self.sched, self.cluster, self.states, frames, stuck)
        result.metrics = compute_metrics(result) if self.record_frames else {}
        return result

    # ------------------------------------------------------------ lifecycle
    def _arrive(self, s: JobState, t: float, events: list) -> None:
        key = (s.job.gpus_per_pod, s.job.pods, s.job.pool, s.job.nodes)
        if key not in self._fits:
            self._fits[key] = can_ever_fit(self.cluster, s.job)
        if not self._fits[key]:
            s.status = "unschedulable"
            s.reason = "larger than the cluster (or a pod larger than a node)"
            events.append(f"{s.id} rejected: {s.reason}")
            return
        q = self.sched.quotas
        if q:
            team_q = q.get(s.job.team, 0)
            limit = sum(q.values()) if self.sched.borrowing else team_q
            if s.job.total_gpus > limit:
                s.status = "unschedulable"
                s.reason = f"needs {s.job.total_gpus} GPUs, quota limit is {limit}"
                events.append(f"{s.id} rejected: {s.reason}")
                return
        s.status = "pending"
        self._enqueue(s)
        events.append(f"{s.id} arrived ({s.job.pods}x{s.job.gpus_per_pod} GPUs, team {s.job.team})")

    def _start(self, s: JobState, placement: Optional[Placement], t: float, events: list, how: str = "started") -> None:
        if placement is not None:
            self.cluster.allocate(s.id, placement)
            s.placement = list(placement)
        s.status = "running"
        s.run_start = t
        if s.first_start is None:
            s.first_start = t
        s.end_time = t + s.remaining
        s.reason = ""
        s.history.append([t, None, list(s.placement)])
        self.running[s.id] = s
        self.queue.remove(s)
        s.borrowed = self._quota_status(s, 0, exclude_self=True) == "borrow"
        where = ", ".join(f"n{n}[{','.join(map(str, g))}]" for n, g in s.placement)
        events.append(f"{s.id} {how} on {where}" + (" (borrowed quota)" if s.borrowed else ""))

    def _finish(self, s: JobState, t: float, events: list) -> None:
        self.cluster.release(s.id)
        del self.running[s.id]
        s.status = "done"
        s.remaining = 0.0
        s.end_time = t
        s.history[-1][1] = t
        events.append(f"{s.id} finished")
        for did in [d for d, deps in self.blocked.items() if s.id in deps]:
            deps = self.blocked[did]
            deps.discard(s.id)
            if not deps:  # every dependency done: release it, arriving no earlier than now
                del self.blocked[did]
                d = self.states[did]
                d.job = dc_replace(d.job, arrival=max(d.job.arrival, t))
                heapq.heappush(self.arrivals, (d.job.arrival, d.seq, did))

    def _preempt(self, v: JobState, t: float, events: list, by: JobState) -> None:
        self.cluster.release(v.id)
        del self.running[v.id]
        v.remaining = max(EPS, v.remaining - (t - v.run_start))
        v.status = "pending"
        v.placement = []
        v.preemptions += 1
        v.end_time = None
        v.history[-1][1] = t
        v.reason = f"preempted by {by.id} (quota reclaim)"
        self._enqueue(v)
        events.append(f"{v.id} preempted to reclaim quota for {by.id}")

    # --------------------------------------------------------------- quota
    def _usage(self, team: str) -> int:
        return sum(s.held for s in self._holders() if s.job.team == team)

    def _holders(self):
        yield from self.running.values()
        yield from (s for s in self.queue if s.status == "partial")

    def _quota_status(self, s: JobState, need: int, exclude_self: bool = False) -> str:
        """'ok' (within nominal quota), 'borrow' (using idle cohort quota) or 'blocked'."""
        q = self.sched.quotas
        if not q:
            return "ok"
        used = self._usage(s.job.team)
        if exclude_self:  # status of an already-allocated job
            return "ok" if used <= q.get(s.job.team, 0) else "borrow"
        if used + need <= q.get(s.job.team, 0):
            return "ok"
        total_used = sum(h.held for h in self._holders())
        if self.sched.borrowing and total_used + need <= sum(q.values()):
            return "borrow"
        return "blocked"

    # ------------------------------------------------------------ ordering
    def _enqueue(self, s: JobState) -> None:
        if self.sched.order == "fifo":  # keep the FIFO queue sorted, so ordering it costs nothing
            bisect.insort(self.queue, s, key=lambda x: (x.job.arrival, x.seq))
        elif self.sched.order == "rank":  # the job list is the priority order, as in Slurm or Kueue
            bisect.insort(self.queue, s, key=lambda x: x.seq)
        else:
            self.queue.append(s)

    def _ordered(self) -> list[JobState]:
        order = self.sched.order
        if order in ("fifo", "rank"):
            return list(self.queue)  # kept sorted in _enqueue
        elif order == "sjf":
            key = lambda s: (self._est_remaining(s), s.job.arrival, s.seq)  # noqa: E731
        elif order == "fair":
            q = self.sched.quotas or {}
            usage = {}
            for s in self.queue:
                if s.job.team not in usage:
                    usage[s.job.team] = self._usage(s.job.team) / max(1, q.get(s.job.team, 1))
            key = lambda s: (usage[s.job.team], s.job.arrival, s.seq)  # noqa: E731
        else:
            raise ValueError(f"unknown queue order {order!r}")
        return sorted(self.queue, key=key)

    def _est_remaining(self, s: JobState) -> float:
        done = s.job.duration - s.remaining
        return max(EPS, s.job.estimate - done)

    def _est_end(self, s: JobState, t: float) -> float:
        return max(t, s.run_start + self._est_remaining_at_start(s))

    def _est_remaining_at_start(self, s: JobState) -> float:
        # remaining work estimate as of the current run segment's start
        done_before = s.job.duration - (s.end_time - s.run_start)
        return max(EPS, s.job.estimate - done_before)

    # --------------------------------------------------------- gang mode
    def _schedule_gang(self, t: float, events: list) -> None:
        pol = self.sched.placement
        while True:
            started = False
            order = self._ordered()
            for idx, s in enumerate(order):
                need = s.job.total_gpus
                qs = self._quota_status(s, need)
                if qs == "blocked":
                    s.reason = "waiting for quota"
                    continue
                p = place_job(self.cluster, s.job, pol)
                if p is not None:
                    self._start(s, p, t, events)
                    started = True
                    break
                if self.cluster.free_total >= need:
                    s.frag_blocked = True
                    s.reason = f"fragmented: {self.cluster.free_total} GPUs free but no placement fits"
                else:
                    s.reason = f"waiting for GPUs ({self.cluster.free_total} free, needs {need})"
                if qs == "ok" and self._try_preempt(s, t, events):
                    started = True
                    break
                if self.sched.blocking == "skip":
                    continue
                if self.sched.blocking == "backfill":
                    started = self._backfill(s, order[idx + 1:], t, events)
                if not started:
                    why = "would delay it (EASY)" if self.sched.blocking == "backfill" else "strict FIFO"
                    for r in order[idx + 1:]:
                        if r.status == "pending" and self._quota_status(r, r.job.total_gpus) != "blocked":
                            r.reason = f"queued behind head job {s.id} ({why})"
                break  # strict / backfill: head-of-line
            if not started:
                return

    def _try_preempt(self, s: JobState, t: float, events: list) -> bool:
        q = self.sched.quotas
        if not (q and self.sched.preemption):
            return False
        usage = {team: self._usage(team) for team in {r.job.team for r in self.running.values()}}
        clone = self.cluster.clone()
        victims = []
        for v in sorted(self.running.values(), key=lambda v: (-v.run_start, -v.seq)):
            if v.job.team == s.job.team or usage[v.job.team] <= q.get(v.job.team, 0):
                continue
            clone.release(v.id)
            usage[v.job.team] -= v.held
            victims.append(v)
            if place_job(clone, s.job, self.sched.placement) is not None:
                for victim in victims:
                    self._preempt(victim, t, events, s)
                p = place_job(self.cluster, s.job, self.sched.placement)
                self._start(s, p, t, events, how="started (after preemption)")
                return True
        return False

    def _backfill(self, head: JobState, rest: list, t: float, events: list) -> bool:
        """EASY backfill: start the first later job that fits now without delaying the head job's
        reserved start (the shadow time, when enough running jobs will have ended for it to fit)."""
        pol = self.sched.placement
        key = (head.id, t, frozenset(self.running))
        cached = getattr(self, "_shadow_cache", None)
        if cached is not None and cached[0] == key:
            # Same head, same moment, and only jobs backfilled by this pass started since: those were
            # checked not to delay the head, so its shadow time and the cluster then are unchanged
            # (a backfilled job still running at the shadow time was added to at_shadow below).
            _, shadow, at_shadow = cached
        else:
            ends = sorted(((self._est_end(r, t), r.id) for r in self.running.values()))
            at_shadow = self.cluster.clone()  # the cluster as it will be at the shadow time
            shadow = math.inf
            need = head.job.total_gpus
            for i, (end, rid) in enumerate(ends):
                at_shadow.release(rid)
                if at_shadow.free_total < need:
                    continue  # cannot fit yet: skip the placement attempt
                if place_job(at_shadow, head.job, pol) is not None:
                    shadow = end
                    for end2, rid2 in ends[i + 1:]:  # jobs ending at the same moment are gone too
                        if end2 > shadow + EPS:
                            break
                        at_shadow.release(rid2)
                    break
        room: dict = {}  # (gpus per pod, pool) -> how many such pods fit right now

        def fits_now(job) -> bool:
            key = (job.gpus_per_pod, job.pool)
            if key not in room:
                room[key] = self.cluster.pod_capacity(job.gpus_per_pod, job.pool)
            return room[key] >= job.pods

        for c in rest:
            if c.status != "pending" or not fits_now(c.job):
                continue
            if self._quota_status(c, c.job.total_gpus) == "blocked":
                continue
            p = place_job(self.cluster, c.job, pol)
            if p is None:
                continue
            if shadow != math.inf and t + self._est_remaining(c) > shadow + EPS:
                # c is still running at the shadow time: the head job must fit beside it.
                at_shadow.allocate(c.id, p)
                ok = place_job(at_shadow, head.job, pol) is not None
                if not ok:
                    at_shadow.release(c.id)
                    continue  # would delay the head job's reservation
            self._start(c, p, t, events, how=f"backfilled (ahead of {head.id})")
            self._shadow_cache = ((head.id, t, frozenset(self.running)), shadow, at_shadow)
            return True
        self._shadow_cache = None
        return False

    # ------------------------------------------------------ pod-by-pod mode
    def _schedule_pods(self, t: float, events: list) -> None:
        """No gang scheduling: pods are placed one at a time, round-robin across jobs,
        like the default kube-scheduler. A job only makes progress once all its pods run."""
        pol = self.sched.placement
        progress = True
        while progress:
            progress = False
            for s in self._ordered():
                placed = len(s.placement)
                if placed >= s.job.pods:
                    continue
                if self._quota_status(s, s.job.gpus_per_pod) == "blocked":
                    s.reason = "waiting for quota"
                    continue
                p = place_pods(self.cluster, s.job.gpus_per_pod, 1, pol, s.job.pool, s.job.nodes)
                if p is None:
                    s.reason = f"{placed}/{s.job.pods} pods placed, waiting for GPUs"
                    continue
                self.cluster.allocate(s.id, p)
                s.placement.extend(p)
                progress = True
                if len(s.placement) == s.job.pods:
                    self._start(s, None, t, events)
                else:
                    s.status = "partial"
                    s.reason = f"{len(s.placement)}/{s.job.pods} pods placed, holding GPUs"
                    events.append(f"{s.id} pod {len(s.placement)}/{s.job.pods} placed on n{p[0][0]} (job not running yet)")

    # ---------------------------------------------------------------- frames
    def _frame(self, t: float, events) -> Frame:
        return Frame(
            time=t,
            owners=self.cluster.snapshot(),
            pending=tuple(s.id for s in self.queue if s.status == "pending"),
            partial=tuple(s.id for s in self.queue if s.status == "partial"),
            running=tuple(self.running),
            events=tuple(events),
            reasons={s.id: s.reason for s in self.queue},
        )


# ---------------------------------------------------------------- metrics
def _pct(values: list, p: float) -> float:
    if not values:
        return float("nan")
    v = sorted(values)
    k = (len(v) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def compute_metrics(r: SimResult) -> dict:
    total = r.cluster.total_gpus
    frames = r.frames
    makespan = frames[-1].time if frames else 0.0
    used_area = useful_area = stranded_area = free_area = 0.0
    for f, nxt in zip(frames, frames[1:]):
        dt = nxt.time - f.time
        running = set(f.running)
        tmp = Cluster(r.cluster.specs, [list(row) for row in f.owners])
        used = tmp.used_total
        used_area += used * dt
        useful_area += sum(1 for row in f.owners for o in row if o in running) * dt
        stranded_area += tmp.stranded_free() * dt
        free_area += (total - used) * dt

    states = list(r.jobs.values())
    done = [s for s in states if s.status == "done"]
    started = [s for s in states if s.first_start is not None]
    waits = [s.wait for s in started]
    jcts = [s.jct for s in done]
    slowdowns = [s.jct / s.job.duration for s in done]

    cross_domain_pods = total_pods = multi_node_jobs = multi_rack_jobs = 0
    for s in states:
        for _, _, placement in s.history:
            nodes = {n for n, _ in placement}
            racks = {r.cluster.specs[n].rack for n in nodes}
            multi_node_jobs += len(nodes) > 1
            multi_rack_jobs += len(racks) > 1
            for n, g in placement:
                spec = r.cluster.specs[n]
                if len(g) <= max_domain(spec):  # only pods that could fit in one domain
                    total_pods += 1
                    cross_domain_pods += domains_spanned(spec, g) > 1

    def avg(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    span = makespan if makespan > 0 else float("nan")
    return {
        "Jobs completed": f"{len(done)}/{len(states)}",
        "Unschedulable jobs": sum(1 for s in states if s.status == "unschedulable"),
        "Stuck (deadlock/starved)": len(r.stuck),
        "Makespan": makespan,
        "Avg wait": avg(waits),
        "P95 wait": _pct(waits, 0.95),
        "Max wait": max(waits) if waits else float("nan"),
        "Avg JCT": avg(jcts),
        "Avg slowdown (JCT/runtime)": avg(slowdowns),
        "GPU allocation %": 100 * used_area / (total * span),
        "Useful GPU %": 100 * useful_area / (total * span),
        "Stranded free GPUs %": (100 * stranded_area / free_area) if free_area > 0 else 0.0,
        "Jobs blocked by fragmentation": sum(1 for s in states if s.frag_blocked),
        "Preemptions": sum(s.preemptions for s in states),
        "Pods split across NVLink domains": f"{cross_domain_pods}/{total_pods}",
        "Multi-node / multi-rack runs": f"{multi_node_jobs}/{multi_rack_jobs}",
    }


# Metrics where a lower value is better (used by the comparison view).
LOWER_IS_BETTER = {
    "Makespan", "Avg wait", "P95 wait", "Max wait", "Avg JCT", "Avg slowdown (JCT/runtime)",
    "Stranded free GPUs %", "Jobs blocked by fragmentation", "Preemptions", "Stuck (deadlock/starved)",
}
NUMERIC_METRICS = [
    "Makespan", "Avg wait", "P95 wait", "Max wait", "Avg JCT", "Avg slowdown (JCT/runtime)",
    "GPU allocation %", "Useful GPU %", "Stranded free GPUs %", "Jobs blocked by fragmentation", "Preemptions",
]


def simulate(cluster_cfg: ClusterConfig, jobs: list[Job], sched: SchedulerConfig, record_frames: bool = True) -> SimResult:
    return Simulator(cluster_cfg, jobs, sched, record_frames=record_frames).run()
