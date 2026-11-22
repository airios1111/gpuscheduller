"""Live controller: the clock, the job table, operator commands, KPIs and dump/restore.

It owns the *allocation view* (which job holds which GPU) and drives a Backend
(the local SimBackend by default) through the agent hierarchy in agents.py.
"""
from __future__ import annotations

import json
import os
import time
from typing import Optional

from ..model import Cluster, ClusterConfig
from ..placement import place_pods
from .agents import Supervisor, default_agents, default_params, NodeAgent, ClassAgent
from .algorithms import eff_priority, place
from .backend import SimBackend
from .facility import Facility
from .jobs import CLASSES, CLASS_LABELS, LiveJob, WorkloadGenerator

OFF = "#off"  # marker for GPUs that are cordoned or faulty in the scheduling view


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    i = min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))
    return v[i]


def fmt_time(t: float) -> str:
    t = int(t)
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


class LiveController:
    def __init__(self, cfg: Optional[ClusterConfig] = None, seed: int = 1, backend=None):
        cfg = cfg or ClusterConfig(nodes=8, gpus_per_node=8, topology="quads", nodes_per_rack=4)
        self.cfg = cfg
        self.seed = seed
        self.cluster = Cluster.build(cfg)
        self.backend = backend or SimBackend(cfg, seed=seed + 100)
        self.gen = WorkloadGenerator(seed, cfg.gpus_per_node)
        self.sup = Supervisor(default_params(cfg.total_gpus))
        self.agents: dict[str, ClassAgent] = default_agents()
        self.node_agents = [NodeAgent(n) for n in range(cfg.nodes)]
        self.now = 0.0
        self.jobs: dict[str, LiveJob] = {}
        self.cordoned: set[int] = set()
        self.events: list[dict] = []
        self.markers: list[dict] = []
        self.history: list[dict] = []
        self.starts: list[tuple] = []  # (t, cls, wait)
        self.interrupts: list[tuple] = []  # (t, cls, kind, lost GPU-s)
        self.finished: list[tuple] = []  # (t, cls, jct, gpu_s)
        self._next_control = self.sup.control_period
        self._next_sample = 0.0
        self._next_sched = 0.0
        self._dirty = True
        self._seq = 0
        # Node states managed by facility agents (all empty unless those agents are used).
        self.powered_off: set[int] = set()
        self.booting: dict[int, float] = {}
        self.link_down: dict[int, float] = {}
        self.maintenance: set[int] = set()
        self.facility = Facility(self)

    # ------------------------------------------------------------------ helpers
    def log(self, src: str, kind: str, msg: str, job: Optional[str] = None) -> None:
        self._seq += 1
        self.events.append({"seq": self._seq, "t": self.now, "src": src, "kind": kind, "msg": msg, "job": job})
        if len(self.events) > 5000:
            del self.events[:1000]

    def node_unschedulable(self, n: int) -> bool:
        return (n in self.cordoned or n in self.powered_off or n in self.booting or n in self.link_down
                or n in self.maintenance)

    def view(self) -> Cluster:
        v = self.cluster.clone()
        for n, row in enumerate(v.owner):
            blocked = self.node_unschedulable(n)
            for g, o in enumerate(row):
                if o is None and (blocked or not self.backend.healthy(n, g)):
                    row[g] = OFF
        return v

    def usable_gpus(self) -> int:
        return sum(1 for n, s in enumerate(self.cluster.specs) for g in range(s.gpus)
                   if not self.node_unschedulable(n) and self.backend.healthy(n, g))

    def usage(self, cls: str) -> int:
        return sum(j.total_gpus for j in self.jobs.values()
                   if j.state == "running" and j.cls == cls and j.location != "cloud")

    def running(self) -> list[LiveJob]:
        return [j for j in self.jobs.values() if j.state == "running"]

    def queued(self, cls: Optional[str] = None) -> list[LiveJob]:
        return [j for j in self.jobs.values() if j.state == "queued" and (cls is None or j.cls == cls)]

    def _get(self, job_id: str) -> LiveJob:
        if job_id not in self.jobs:
            raise KeyError(f"no job {job_id!r}")
        return self.jobs[job_id]

    # ------------------------------------------------------------------ lifecycle
    def submit(self, job: LiveJob, src: str = "generator") -> bool:
        empty = Cluster(self.cluster.specs)
        if place_pods(empty, job.gpus_per_pod, job.pods, "firstfit") is None:
            self.log(src, "reject", f"{job.id} rejected: {job.pods}x{job.gpus_per_pod} GPUs can never fit", job.id)
            return False
        job.queued_since = self.now
        job.submit = self.now
        self.jobs[job.id] = job
        self.log(src, "submit", f"{job.id} submitted ({CLASS_LABELS[job.cls]}, {job.pods}x{job.gpus_per_pod} GPU, "
                                f"est {job.estimate / 60:.0f} min, prio {job.priority})", job.id)
        self._dirty = True
        return True

    def start(self, job: LiveJob, placement: list, view: Optional[Cluster], by: str) -> None:
        self.cluster.allocate(job.id, placement)
        if view is not None and view is not self.cluster:
            view.allocate(job.id, placement)
        wait = self.now - job.queued_since
        job.state, job.placement, job.run_start = "running", placement, self.now
        job.location = "cluster"
        if job.first_start is None:
            job.first_start = self.now
        if job.cls == "long" and job.last_ckpt < job.run_start:
            job.last_ckpt = self.now
        self.backend.launch(job, self.now)
        self.starts.append((self.now, job.cls, wait))
        ent = self.sup.entitlement(self)
        job.note = "borrowing idle GPUs" if self.usage(job.cls) > ent[job.cls] + 1e-9 else ""
        where = ", ".join(f"n{n}:{list(g)}" for n, g in placement)
        self.log(by, "start", f"{job.id} started after {wait:,.0f}s on {where} (speed {job.speed:.2f})", job.id)
        self._dirty = True

    def start_cloud(self, job: LiveJob, egress: float, price: float) -> None:
        """Run a queued job on the (simulated) cloud spot pool instead of the cluster."""
        wait = self.now - job.queued_since
        job.state, job.placement, job.run_start, job.location = "running", [], self.now, "cloud"
        if job.first_start is None:
            job.first_start = self.now
        self.backend.launch(job, self.now)
        job.ckpt_until = self.now + egress  # data staging / egress before compute starts
        self.starts.append((self.now, job.cls, wait))
        job.note = f"burst to cloud at ${price:.2f}/GPU-h (egress {egress:.0f}s)"
        self.log("cloud-burst", "start", f"{job.id} burst to the cloud after {wait:,.0f}s "
                                         f"({job.total_gpus} GPU at ${price:.2f}/GPU-h)", job.id)
        self._dirty = True

    def _release(self, job: LiveJob, view: Optional[Cluster] = None, graceful: bool = False) -> None:
        self.cluster.release(job.id)
        if view is not None and view is not self.cluster:
            view.release(job.id)
        self.backend.stop(job, graceful=graceful)
        job.placement = []

    def _requeue(self, job: LiveJob, view, kind: str, src: str, reason: str, keep_progress: bool) -> None:
        lost = 0.0 if keep_progress else max(0.0, job.progress - job.ckpt_progress)
        if keep_progress:
            job.ckpt_progress = job.progress
        else:
            job.progress = job.ckpt_progress
        job.lost_work += lost * job.total_gpus
        self._release(job, view, graceful=keep_progress)
        job.state, job.queued_since, job.ckpt_until = "queued", self.now, 0.0
        self.interrupts.append((self.now, job.cls, kind, lost * job.total_gpus))
        job.note = f"{kind}: {reason}"
        self.log(src, kind, f"{job.id} {kind} — {reason}; lost {lost:,.0f}s of progress", job.id)
        self._dirty = True

    def preempt(self, job: LiveJob, view, reason: str) -> None:
        job.preemptions += 1
        self._requeue(job, view, "preempted", "supervisor", reason, keep_progress=False)

    def _finish(self, job: LiveJob) -> None:
        self._release(job)
        job.state, job.end, job.progress = "done", self.now, job.work
        self.finished.append((self.now, job.cls, self.now - job.submit, job.work * job.total_gpus))
        self.log("backend", "finish", f"{job.id} finished (JCT {(self.now - job.submit) / 60:,.1f} min)", job.id)
        self._dirty = True

    # ------------------------------------------------------------------ operator commands
    def interrupt(self, job_id: str) -> str:
        job = self._get(job_id)
        if job.state == "running":
            job.ckpt_progress = job.progress  # graceful: state is saved before release
            self._release(job, graceful=True)
            self.interrupts.append((self.now, job.cls, "interrupted", 0.0))
        elif job.state != "queued":
            return f"{job_id} is {job.state}; only running or queued jobs can be interrupted"
        job.state, job.note = "suspended", "interrupted by operator (progress saved)"
        self.log("operator", "interrupt", f"{job.id} interrupted at {job.progress / job.work:.0%} — progress saved", job.id)
        self._dirty = True
        return f"{job_id} suspended"

    def resume(self, job_id: str) -> str:
        job = self._get(job_id)
        if job.state != "suspended":
            return f"{job_id} is {job.state}, not suspended"
        job.state, job.queued_since, job.note = "queued", self.now, "resumed by operator"
        self.log("operator", "resume", f"{job.id} resumed (back in the {CLASS_LABELS[job.cls]} queue)", job.id)
        self._dirty = True
        return f"{job_id} queued"

    def kill(self, job_id: str) -> str:
        job = self._get(job_id)
        if job.state in ("done", "killed"):
            return f"{job_id} already {job.state}"
        if job.state == "running":
            job.lost_work += job.progress * job.total_gpus
            self._release(job)
        job.state, job.end, job.note = "killed", self.now, "killed by operator"
        self.log("operator", "kill", f"{job.id} killed", job.id)
        self._dirty = True
        return f"{job_id} killed"

    def checkpoint(self, job_id: str) -> str:
        job = self._get(job_id)
        if job.state != "running":
            return f"{job_id} is not running"
        self.backend.checkpoint(job, self.now, self.sup.ckpt_cost)
        self.log("operator", "checkpoint", f"{job.id} checkpoint at {job.progress / job.work:.0%} "
                                           f"(pauses {self.sup.ckpt_cost:.0f}s to write state)", job.id)
        return f"{job_id} checkpointed"

    def protect(self, job_id: str, on: Optional[bool] = None) -> str:
        job = self._get(job_id)
        job.protected = (not job.protected) if on is None else on
        self.log("operator", "protect", f"{job.id} {'protected from' if job.protected else 'exposed to'} preemption", job.id)
        return f"{job_id} {'protected' if job.protected else 'unprotected'}"

    def set_priority(self, job_id: str, priority: int) -> str:
        job = self._get(job_id)
        old, job.priority = job.priority, int(max(0, min(100, priority)))
        self.log("operator", "priority", f"{job.id} priority {old} → {job.priority}", job.id)
        self._dirty = True
        return f"{job_id} priority {job.priority}"

    def allocate_now(self, job_id: str, preempt: bool = False) -> str:
        """Operator override: start a queued/suspended job now, ignoring shares and headroom."""
        job = self._get(job_id)
        if job.state not in ("queued", "suspended"):
            return f"{job_id} is {job.state}; only queued or suspended jobs can be allocated"
        policy = self.agents[job.cls].placement
        view = self.view()
        pl = place(view, job, policy)
        victims = []
        if pl is None and preempt:
            mine = eff_priority(job, self.now, self.sup.p("aging"))
            cands = sorted((v for v in self.running() if not v.protected and v.location != "cloud"
                            and eff_priority(v, self.now, self.sup.p("aging")) < mine),
                           key=lambda v: (v.priority, -(v.run_start or 0)))
            found = self.sup._victims(view, job, cands, policy)
            if found:
                victims, pl = found
        if pl is None:
            return (f"{job_id} does not fit now" + ("" if preempt else " (try again with preemption)")
                    + ("" if not preempt else ": no lower-priority, unprotected victims free enough GPUs"))
        for v in victims:
            self.preempt(v, view, f"operator allocated {job.id}")
        job.state = "queued"
        self.start(job, pl, view, "operator")
        return f"{job_id} allocated" + (f" (preempted {', '.join(v.id for v in victims)})" if victims else "")

    def timestamp(self, note: str = "") -> dict:
        m = {"t": self.now, "note": note or f"mark {len(self.markers) + 1}", "wall": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.markers.append(m)
        self.log("operator", "timestamp", f"⏱ {m['note']} (wall clock {m['wall']})")
        return m

    def cordon(self, node: int, on: bool, reason: str = "operator") -> None:
        if on:
            self.cordoned.add(node)
        else:
            self.cordoned.discard(node)
        self.log(reason.split(":")[0], "cordon", f"n{node} {'cordoned' if on else 'uncordoned'} ({reason})")
        self._dirty = True

    def drain(self, node: int) -> str:
        self.cordon(node, True, "operator: drain")
        moved = [j for j in self.running() if any(n == node for n, _ in j.placement)]
        for j in moved:
            self._requeue(j, None, "drained", "operator", f"n{node} drained", keep_progress=True)
        return f"n{node} drained: {len(moved)} job(s) requeued with progress saved"

    def inject_fault(self, node: int, gpu: int, reason: str = "fault injected", src: str = "operator") -> None:
        self.backend.inject_fault(node, gpu, self.now)
        self.log(src, "fault", f"GPU n{node}/{gpu} {reason}")
        self._on_fault(node, gpu, reason)

    def _on_fault(self, node: int, gpu: int, reason: str = "fault") -> None:
        owner = self.cluster.owner[node][gpu]
        if owner and owner in self.jobs and self.jobs[owner].state == "running":
            job = self.jobs[owner]
            job.failures += 1
            self._requeue(job, None, "failed", "backend", f"GPU n{node}/{gpu} {reason} (restart from checkpoint)",
                          keep_progress=False)
        self._dirty = True

    def submit_new(self, cls: str, src: str = "operator", **over) -> Optional[LiveJob]:
        job = self.gen.make(cls, self.now, **over)
        return job if self.submit(job, src) else None

    def burst(self, cls: str, n: int) -> int:
        ok = sum(1 for _ in range(n) if self.submit_new(cls, src=f"operator ({cls} upload)"))
        self.log("operator", "burst", f"{CLASS_LABELS[cls]} upload: {ok} jobs submitted")
        return ok

    # ------------------------------------------------------------------ clock
    def advance(self, dt: float) -> None:
        end = self.now + dt
        step = max(1.0, min(5.0, dt / 10.0))
        while self.now < end - 1e-9:
            h = min(step, end - self.now)
            for job in self.gen.arrivals(self.now, h):
                self.submit(job)
            events = self.backend.tick(self.now, h)
            self.now += h
            for ev in events:
                if ev[0] == "finished" and self.jobs.get(ev[1]) and self.jobs[ev[1]].state == "running":
                    self._finish(self.jobs[ev[1]])
                elif ev[0] == "gpu_fault":
                    reason = ev[4] if len(ev) > 4 else "Xid error"
                    self.log("backend", "fault", f"GPU n{ev[1]}/{ev[2]} failed ({reason})")
                    self._on_fault(ev[1], ev[2], reason)
                elif ev[0] == "job_failed" and self.jobs.get(ev[1]) and self.jobs[ev[1]].state == "running":
                    job = self.jobs[ev[1]]
                    job.failures += 1
                    self._requeue(job, None, "failed", "backend", ev[2], keep_progress=False)
                    if job.failures >= 3:
                        self._release(job)
                        job.state, job.end, job.note = "killed", self.now, f"failed 3 times: {ev[2]}"
                        self.log("backend", "kill", f"{job.id} gave up after 3 failures ({ev[2]})", job.id)
                elif ev[0] == "repaired":
                    self.log("backend", "repair", f"GPU n{ev[1]}/{ev[2]} repaired")
                    self._dirty = True
            self.facility.step(h)
            interval = self.sup.p("ckpt_interval")
            for job in self.running():
                if job.cls == "long" and self.now - job.last_ckpt >= interval and not job.checkpointing(self.now):
                    self.backend.checkpoint(job, self.now, self.sup.ckpt_cost)
            if self.now >= self._next_control:
                self._next_control = self.now + self.sup.control_period
                for na in self.node_agents:
                    na.observe(self)
                for note in self.sup.control(self):
                    self.log("supervisor", "control", note)
            if self._dirty or self.now >= self._next_sched:
                self._dirty = False
                self._next_sched = self.now + 15.0
                self.sup.schedule(self)
            if self.now >= self._next_sample:
                self._next_sample = self.now + 15.0
                self._sample()

    # ------------------------------------------------------------------ KPIs
    def kpis(self) -> dict:
        now = self.now
        w = min(self.sup.window, max(60.0, now))
        lo = now - w
        waits = {c: [x for t, cc, x in self.starts if t >= lo and cc == c] for c in CLASSES}
        fast = now - min(600.0, w)  # interactive latency reacts within 10 minutes
        waits["interactive"] = [x for t, cc, x in self.starts if t >= fast and cc == "interactive"]
        for j in self.queued():
            waits[j.cls].append(j.wait(now))
        used = self.cluster.used_total
        usable = max(1, self.usable_gpus())
        recent = [h for h in self.history if h["t"] >= lo]
        util = (sum(h["util"] for h in recent) / len(recent)) if recent else 100.0 * used / usable
        view = self.view()
        free = view.free_total
        stranded = sum(view.free_count(n) for n, s in enumerate(view.specs)
                       if 0 < view.free_count(n) < s.gpus)
        preempts = [x for x in self.interrupts if x[0] >= lo and x[2] in ("preempted", "failed")]
        long_int = [x for x in preempts if x[1] == "long"]
        queued = {c: len(self.queued(c)) for c in CLASSES}
        qgpus = {c: sum(j.total_gpus for j in self.queued(c)) for c in CLASSES}
        return {
            "t": now,
            "util": util,
            "util_now": 100.0 * used / usable,
            "interactive_p95": _pct(waits["interactive"], 0.95),
            "batch_wait": (sum(waits["batch"]) / len(waits["batch"])) if waits["batch"] else 0.0,
            "long_wait": max([j.wait(now) for j in self.queued("long")] or [0.0]),
            "preempt_per_h": len(preempts) * 3600.0 / w,
            "long_interrupts_per_h": len(long_int) * 3600.0 / w,
            # Only meaningful when a whole node's worth of GPUs is free somewhere in total.
            "fragmentation": 100.0 * stranded / free if free >= self.cfg.gpus_per_node else 0.0,
            "free": free,
            "queued": queued,
            "queued_gpus": sum(qgpus.values()),
            "queued_gpus_interactive": qgpus["interactive"],
            "demand": {c: self.usage(c) + qgpus[c] for c in CLASSES},
            "lost_gpu_h": sum(j.lost_work for j in self.jobs.values()) / 3600.0,
            "done": {c: sum(1 for x in self.finished if x[1] == c) for c in CLASSES},
            "throughput_gpu_h": sum(x[3] for x in self.finished if x[0] >= lo) / 3600.0 * 3600.0 / w,
        }

    def _sample(self) -> None:
        used = self.cluster.used_total
        usable = max(1, self.usable_gpus())
        h = {"t": self.now, "util": 100.0 * used / usable,
             "used": {c: self.usage(c) for c in CLASSES},
             "queued": {c: len(self.queued(c)) for c in CLASSES},
             "params": {k: p.value for k, p in self.sup.params.items()}}
        k = self.kpis()
        h.update({"interactive_p95": k["interactive_p95"], "long_wait": k["long_wait"],
                  "batch_wait": k["batch_wait"], "fragmentation": k["fragmentation"],
                  "map": self.map_snapshot(), "cost": dict(self.facility.cost.last),
                  "cloud_gpus": self.facility.cloud.used(self),
                  "throttled": sum(1 for n, s in enumerate(self.cluster.specs) for g in range(s.gpus)
                                   if self.backend.throttled[n][g])})
        self.history.append(h)
        if len(self.history) > 6000:
            del self.history[:1000]

    def map_snapshot(self) -> list[str]:
        """One string per node, one char per GPU: . free, i/b/l class, x failed, o off/booting, m maintenance."""
        out = []
        for n, row in enumerate(self.cluster.owner):
            chars = []
            for g, o in enumerate(row):
                if not self.backend.healthy(n, g):
                    chars.append("x")
                elif o is not None and o in self.jobs:
                    chars.append(self.jobs[o].cls[0])
                elif n in self.powered_off or n in self.booting:
                    chars.append("o")
                elif n in self.maintenance or n in self.link_down:
                    chars.append("m")
                else:
                    chars.append(".")
            out.append("".join(chars))
        return out

    # ------------------------------------------------------------------ dump / restore
    def to_dict(self) -> dict:
        return {
            "format": "gpusched-live-dump/1",
            "wall_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cluster": {"nodes": self.cfg.nodes, "gpus_per_node": self.cfg.gpus_per_node,
                        "topology": self.cfg.topology, "nodes_per_rack": self.cfg.nodes_per_rack},
            "seed": self.seed,
            "now": self.now,
            "jobs": [j.to_dict() for j in self.jobs.values()],
            "owner": self.cluster.owner,
            "cordoned": sorted(self.cordoned),
            "powered_off": sorted(self.powered_off),
            "link_down": {str(k): v for k, v in self.link_down.items()},
            "facility": self.facility.to_dict(),
            "supervisor": self.sup.to_dict(),
            "agents": {c: a.to_dict() for c, a in self.agents.items()},
            "generator": self.gen.to_dict(),
            "backend": self.backend.to_dict(),
            "markers": self.markers,
            "starts": self.starts[-5000:],
            "interrupts": self.interrupts[-5000:],
            "finished": self.finished[-5000:],
            "history": self.history[-2000:],
            "events": self.events[-1000:],
            "kpis": self.kpis(),
        }

    def dump(self, path: Optional[str] = None, folder: str = "dumps") -> str:
        if path is None:
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, f"live_{time.strftime('%Y%m%d_%H%M%S')}_t{int(self.now)}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=1)
        self.log("operator", "dump", f"state dumped to {path}")
        return path

    @classmethod
    def for_backend(cls, backend, seed: int = 1) -> "LiveController":
        """A controller for an existing backend (e.g. RealBackend): the cluster shape comes from the backend.

        The random workload generator is off: on real GPUs, jobs come from the operator.
        """
        specs = backend.specs
        cfg = ClusterConfig(nodes=len(specs), gpus_per_node=specs[0].gpus, topology="nvswitch",
                            nodes_per_rack=max(1, sum(1 for s in specs if s.rack == 0)))
        c = cls(cfg, seed=seed, backend=backend)
        c.cluster = Cluster(specs)
        c.gen.enabled = False
        c.log("environment", "backend", f"backend '{backend.name}': {len(specs)} node(s) x {specs[0].gpus} GPU(s)"
                                        + (" [dry run]" if getattr(backend, "dry_run", False) else ""))
        return c

    @classmethod
    def from_dict(cls, d: dict) -> "LiveController":
        if d.get("format") != "gpusched-live-dump/1":
            raise ValueError("not a gpusched live dump")
        cfg = ClusterConfig(**d["cluster"])
        c = cls(cfg, seed=d.get("seed", 1))
        c.now = d["now"]
        c.jobs = {j["id"]: LiveJob.from_dict(j) for j in d["jobs"]}
        c.cluster.owner = [list(r) for r in d["owner"]]
        c.cordoned = set(d.get("cordoned", []))
        c.powered_off = set(d.get("powered_off", []))
        c.link_down = {int(k): v for k, v in d.get("link_down", {}).items()}
        c.facility.load(d.get("facility", {}))
        c.sup.load(d.get("supervisor", {}))
        for k, a in d.get("agents", {}).items():
            if k in c.agents:
                for key in ("queue_policy", "placement", "strict", "optimizer", "window"):
                    setattr(c.agents[k], key, a[key])
        c.gen.load(d.get("generator", {}))
        c.backend.load(d["backend"])
        for j in c.jobs.values():
            if j.state == "running":
                c.backend.launch(j, c.now)
        c.markers = d.get("markers", [])
        c.starts = [tuple(x) for x in d.get("starts", [])]
        c.interrupts = [tuple(x) for x in d.get("interrupts", [])]
        c.finished = [tuple(x) for x in d.get("finished", [])]
        c.history = d.get("history", [])
        c.events = [dict(e, seq=i) for i, e in enumerate(d.get("events", []))]
        c._seq = len(c.events)
        c._next_control = c.now + c.sup.control_period
        c._next_sample = c.now
        c.log("operator", "restore", f"state restored (sim time {fmt_time(c.now)})")
        return c

    @classmethod
    def restore(cls, path: str) -> "LiveController":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
