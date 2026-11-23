"""The agent hierarchy.

    Supervisor (cluster level)        feedback loop: reads KPIs, tunes parameters,
        │                             splits GPUs between classes, arbitrates preemption
        ├── ClassAgent interactive    owns a queue; queue policy + placement policy
        ├── ClassAgent batch          (+ optional lookahead optimizer)
        ├── ClassAgent long
        └── NodeAgent n0 … nN         watch health/telemetry of one node, cordon on faults

Agents are deterministic software controllers (no LLM): every decision they make is
logged with its reason, so the dashboard can show *why* something happened.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from .algorithms import eff_priority, optimize_batch, order_queue, place
from .jobs import CLASSES, CLASS_LABELS, LiveJob

if TYPE_CHECKING:  # pragma: no cover
    from .controller import LiveController


@dataclass
class Param:
    key: str
    label: str
    value: float
    lo: float
    hi: float
    unit: str
    help: str
    auto: bool = True
    integer: bool = False

    def set(self, v: float) -> float:
        v = min(self.hi, max(self.lo, float(v)))
        self.value = round(v) if self.integer else v
        return self.value

    def text(self) -> str:
        if self.integer:
            return f"{int(self.value)} {self.unit}".strip()
        if self.unit == "s":
            return f"{self.value:,.0f} s"
        return f"{self.value:.2f} {self.unit}".strip()


def default_params(total_gpus: int) -> dict[str, Param]:
    ps = [
        Param("share_interactive", "Interactive share", 0.15, 0.05, 0.6, "", "Guaranteed fraction of the cluster for interactive jobs"),
        Param("share_batch", "Batch share", 0.35, 0.15, 0.8, "", "Guaranteed fraction for batch jobs"),
        Param("share_long", "Long-running share", 0.50, 0.20, 0.8, "", "Guaranteed fraction for long-running jobs"),
        Param("reserve", "Interactive headroom", min(max(2, total_gpus // 16), total_gpus // 4), 0, max(4, total_gpus // 3), "GPUs",
              "Free GPUs that batch/long may not borrow, kept for interactive bursts", integer=True),
        Param("preempt_wait", "Interactive preempt after", 60.0, 5.0, 900.0, "s",
              "An interactive job waiting this long may preempt lower-priority work"),
        Param("reclaim_wait", "Quota reclaim after", 300.0, 120.0, 3600.0, "s",
              "A class under its share may reclaim GPUs from borrowers after waiting this long"),
        Param("aging", "Priority aging", 0.5, 0.0, 5.0, "pt/min", "Priority points gained per minute of waiting"),
        Param("ckpt_interval", "Checkpoint interval", 1800.0, 300.0, 7200.0, "s",
              "How often long-running jobs checkpoint (Young's formula when auto)"),
        Param("order_weight", "Optimizer order weight", 1.0, 0.0, 3.0, "",
              "0 = pack as many GPUs as possible, high = respect queue order"),
    ]
    return {p.key: p for p in ps}


DEFAULT_TARGETS = {
    "interactive_p95": 30.0,  # s
    "util": 85.0,  # %
    "long_wait": 7200.0,  # s
    "preempt_per_h": 12.0,
}

TARGET_LABELS = {
    "interactive_p95": ("Interactive p95 wait ≤", "s"),
    "util": ("GPU utilisation ≥", "%"),
    "long_wait": ("Long-running max wait ≤", "s"),
    "preempt_per_h": ("Preemptions per hour ≤", "/h"),
}


@dataclass
class ClassAgent:
    cls: str
    queue_policy: str
    placement: str
    strict: bool = False  # head-of-line: nothing passes a blocked head (protects big gang jobs)
    optimizer: bool = False
    window: int = 10
    last_action: str = "idle"
    started: int = 0

    @property
    def name(self) -> str:
        return f"{CLASS_LABELS[self.cls]} agent"

    def queue(self, ctrl: "LiveController") -> list[LiveJob]:
        jobs = [j for j in ctrl.jobs.values() if j.cls == self.cls and j.state == "queued"]
        return order_queue(jobs, self.queue_policy, ctrl.now, ctrl.sup.p("aging"))

    def schedule(self, ctrl: "LiveController", view, sup: "Supervisor") -> int:
        queue = self.queue(ctrl)
        if not queue:
            return 0
        n = 0
        rest = queue
        if self.optimizer and not self.strict:
            # Starving jobs (waited past the reclaim wait) go first, greedily, with the headroom waived.
            starving = [j for j in queue if j.wait(ctrl.now) >= sup.p("reclaim_wait")]
            for job in starving:
                pl = place(view, job, self.placement) if job.total_gpus <= sup.budget(self.cls, view, job) else None
                if pl is not None:
                    ctrl.start(job, pl, view, f"{self.name} (starvation guard)")
                    n += 1
            queue = [j for j in queue if j.state == "queued"]
            window, rest = queue[: self.window], queue[self.window:]
            budget = sup.budget(self.cls, view)
            picks = optimize_batch(view, window, budget, sup.p("order_weight"), topo=self.placement == "topology")
            for job, pl in picks:
                ctrl.start(job, pl, view, f"{self.name} (optimizer)")
                n += 1
            chosen = {j.id for j, _ in picks}
            for j in window:
                if j.id not in chosen:
                    free = view.free_total
                    j.note = (f"waiting for GPUs ({free} free, needs {j.total_gpus})" if free < j.total_gpus
                              else f"class budget {budget} GPUs < {j.total_gpus} (headroom kept for interactive)"
                              if j.total_gpus > budget
                              else "not chosen by the optimizer this round (a better packing was found)")
        for job in rest:
            budget = sup.budget(self.cls, view, job)
            if job.total_gpus > budget:
                free = view.free_total
                job.note = (f"waiting for GPUs ({free} free, needs {job.total_gpus})" if free < job.total_gpus
                            else f"class budget {budget} GPUs < {job.total_gpus} (headroom kept for interactive)")
                if self.strict:
                    self._block(queue, job)
                    break
                continue
            pl = place(view, job, self.placement)
            if pl is None:
                free = view.free_total
                job.note = (f"fragmented: {free} GPUs free, no placement fits" if free >= job.total_gpus
                            else f"waiting for GPUs ({free} free, needs {job.total_gpus})")
                if self.strict:
                    self._block(queue, job)
                    break
                continue
            ctrl.start(job, pl, view, self.name)
            n += 1
        if n:
            self.last_action = f"started {n} job(s) at t={ctrl.now:,.0f}"
        self.started += n
        return n

    def _block(self, queue: list[LiveJob], head: LiveJob) -> None:
        for j in queue[queue.index(head) + 1:]:
            j.note = f"behind head {head.id} (strict order)"

    def to_dict(self) -> dict:
        return {"cls": self.cls, "queue_policy": self.queue_policy, "placement": self.placement,
                "strict": self.strict, "optimizer": self.optimizer, "window": self.window}


@dataclass
class NodeAgent:
    node: int
    status: str = "ok"  # ok | busy | hot | degraded | cordoned
    auto_cordoned: bool = False
    detail: str = ""

    def observe(self, ctrl: "LiveController") -> None:
        be, n = ctrl.backend, self.node
        gpus = range(ctrl.cluster.specs[n].gpus)
        faults = sum(1 for g in gpus if not be.healthy(n, g))
        temp = max(be.telemetry(n, g)["temp_c"] for g in gpus)
        used = sum(1 for g in gpus if ctrl.cluster.owner[n][g] is not None)
        slow = sum(1 for g in gpus if be.telemetry(n, g)["slow"] < 1.0)
        if ctrl.sup.auto_cordon:
            if faults >= 2 and n not in ctrl.cordoned:
                ctrl.cordon(n, True, f"node agent n{n}: {faults} faulty GPUs")
                self.auto_cordoned = True
            elif faults == 0 and self.auto_cordoned and n in ctrl.cordoned:
                ctrl.cordon(n, False, f"node agent n{n}: GPUs repaired")
                self.auto_cordoned = False
        if n in ctrl.powered_off:
            self.status = "booting" if n in ctrl.booting else "off"
        elif n in ctrl.link_down:
            self.status = "link down"
        elif n in ctrl.maintenance:
            self.status = "upgrading"
        elif n in ctrl.cordoned:
            self.status = "cordoned"
        elif faults or slow:
            self.status = "degraded"
        elif temp > 83:
            self.status = "hot"
        elif used:
            self.status = "busy"
        else:
            self.status = "ok"
        self.detail = f"{used}/{len(gpus)} used · max {temp:.0f}°C" + (f" · {faults} fault" if faults else "") + \
                      (f" · {slow} slow" if slow else "")


@dataclass
class Supervisor:
    params: dict
    targets: dict = field(default_factory=lambda: dict(DEFAULT_TARGETS))
    autopilot: bool = True
    auto_cordon: bool = True
    control_period: float = 60.0
    window: float = 1800.0
    ckpt_cost: float = 30.0
    health: str = "ok"
    last_decision: str = "waiting for first control cycle"
    demand_ema: dict = field(default_factory=lambda: {c: 0.0 for c in CLASSES})

    def p(self, key: str) -> float:
        return self.params[key].value

    # --- budgets ----------------------------------------------------------
    def entitlement(self, ctrl: "LiveController") -> dict:
        total = ctrl.usable_gpus()
        shares = {c: self.p(f"share_{c}") for c in CLASSES}
        s = sum(shares.values()) or 1.0
        return {c: total * shares[c] / s for c in CLASSES}

    def budget(self, cls: str, view, job: Optional[LiveJob] = None) -> int:
        """GPUs a class may take right now (its unused guarantee, or idle GPUs beyond the headroom).

        A job that has waited longer than the reclaim wait may also use the headroom, so a job
        bigger than (cluster - headroom) cannot starve forever.
        """
        free = view.free_total
        if cls == "interactive" or (job is not None and job.wait(self._ctrl.now) >= self.p("reclaim_wait")):
            return free
        ctrl = self._ctrl
        guaranteed = max(0, int(self._ent[cls] - ctrl.usage(cls)))
        borrow = max(0, free - int(self.p("reserve")))
        return min(free, max(guaranteed, borrow))

    # --- scheduling pass --------------------------------------------------
    def schedule(self, ctrl: "LiveController") -> None:
        self._ctrl = ctrl
        self._ent = self.entitlement(ctrl)
        view = ctrl.view()
        for _ in range(4):
            order = ["interactive"] + sorted(
                ("batch", "long"), key=lambda c: ctrl.usage(c) / max(1e-9, self._ent[c]))
            started = sum(ctrl.agents[c].schedule(ctrl, view, self) for c in order)
            started += self._preempt_pass(ctrl, view)
            if not started:
                break

    def _victims(self, view, job: LiveJob, cands: list[LiveJob], policy: str):
        scratch = view.clone()
        chosen = []
        for v in cands:
            scratch.release(v.id)
            chosen.append(v)
            pl = place(scratch, job, policy)
            if pl is not None:
                # Drop victims that turned out not to be needed.
                for extra in list(chosen[:-1]):
                    trial = scratch.clone()
                    trial.allocate(extra.id, extra.placement)
                    if place(trial, job, policy) is not None:
                        scratch = trial
                        chosen.remove(extra)
                return chosen, place(scratch, job, policy)
        return None

    def _preempt_pass(self, ctrl: "LiveController", view) -> int:
        now, n = ctrl.now, 0
        running = [j for j in ctrl.jobs.values() if j.state == "running" and not j.protected
                   and j.location != "cloud"]
        # 1) Urgent: interactive jobs that waited too long preempt lower-priority work.
        for job in ctrl.agents["interactive"].queue(ctrl):
            if job.wait(now) < self.p("preempt_wait"):
                continue
            mine = eff_priority(job, now, self.p("aging"))
            cands = [v for v in running if v.cls != "interactive"
                     and eff_priority(v, now, self.p("aging")) < mine]
            cands.sort(key=lambda v: (ctrl.usage(v.cls) <= self._ent[v.cls], v.priority, lost_cost(v)))
            found = self._victims(view, job, cands, ctrl.agents["interactive"].placement)
            if found:
                victims, pl = found
                for v in victims:
                    ctrl.preempt(v, view, f"supervisor: {job.id} (interactive) waited {job.wait(now):.0f}s")
                    running.remove(v)
                ctrl.start(job, pl, view, "supervisor (urgent preemption)")
                n += 1
                if n >= 3:
                    return n
        # 2) Reclaim: a class under its share takes GPUs back from borrowing classes.
        for cls in ("batch", "long"):
            agent = ctrl.agents[cls]
            q = agent.queue(ctrl)
            if not q:
                continue
            head = q[0]
            if head.wait(now) < self.p("reclaim_wait") or ctrl.usage(cls) + head.total_gpus > self._ent[cls] + 1e-9:
                continue
            cands = [v for v in running if v.cls != cls and v.cls != "interactive"
                     and ctrl.usage(v.cls) - v.total_gpus >= self._ent[v.cls] - 1e-9]
            cands.sort(key=lost_cost)
            found = self._victims(view, head, cands, agent.placement)
            if found:
                victims, pl = found
                for v in victims:
                    ctrl.preempt(v, view, f"supervisor: reclaim for {head.id} ({CLASS_LABELS[cls]} under its share)")
                    running.remove(v)
                ctrl.start(head, pl, view, "supervisor (quota reclaim)")
                n += 1
        return n

    # --- feedback loop ----------------------------------------------------
    def control(self, ctrl: "LiveController") -> list[str]:
        k = ctrl.kpis()
        t = self.targets
        P = self.params
        notes: list[str] = []
        violations = 0
        violations += k["interactive_p95"] > t["interactive_p95"]
        violations += k["util"] < t["util"] and k["queued_gpus"] > k["free"]
        violations += k["long_wait"] > t["long_wait"]
        violations += k["preempt_per_h"] > t["preempt_per_h"]
        self.health = "ok" if violations == 0 else ("warn" if violations == 1 else "bad")

        for c in CLASSES:  # demand = GPUs running + GPUs queued, smoothed
            self.demand_ema[c] = 0.7 * self.demand_ema[c] + 0.3 * k["demand"][c]
        if not self.autopilot:
            self.last_decision = "autopilot off: parameters are manual"
            return notes

        def adjust(key: str, new: float, why: str) -> None:
            p = P[key]
            if not p.auto:
                return
            old = p.value
            p.set(new)
            if abs(p.value - old) > 1e-6 and abs(p.value - old) >= 0.05 * max(abs(old), 1e-9):
                notes.append(f"{p.label}: {_short(old, p)} → {_short(p.value, p)} ({why})")

        scale = max(1.0, ctrl.usable_gpus() / 64.0)
        # 1) Interactive latency loop: integral action on the headroom and the preemption wait.
        e = (k["interactive_p95"] - t["interactive_p95"]) / t["interactive_p95"]
        idle_while_waiting = k["util"] < t["util"] and k["queued_gpus"] - k["queued_gpus_interactive"] > 0
        if e > 0:
            adjust("reserve", P["reserve"].value + min(3.0, 1 + 2 * e) * scale,
                   f"interactive p95 {k['interactive_p95']:.0f}s > {t['interactive_p95']:.0f}s")
            adjust("preempt_wait", P["preempt_wait"].value * 0.8, "interactive too slow")
        elif e < -0.3:
            if idle_while_waiting:  # headroom only costs something when other work is waiting for it
                adjust("reserve", P["reserve"].value - 0.5 * scale, "interactive within target, headroom idle while work waits")
            if k["preempt_per_h"] > 0.5 * t["preempt_per_h"]:
                adjust("preempt_wait", P["preempt_wait"].value * 1.1, "interactive within target, preemptions costly")
            else:
                adjust("preempt_wait", P["preempt_wait"].value * 0.95 + 60.0 * 0.05, "drift to default")
        # 2) Shares follow smoothed demand, with a boost for starving long jobs.
        tot = sum(self.demand_ema.values())
        if tot > 0:
            for c in CLASSES:
                desired = max(0.05, self.demand_ema[c] / tot)
                cur = P[f"share_{c}"].value
                boost = 0.05 if (c == "long" and k["long_wait"] > t["long_wait"]) else 0.0
                adjust(f"share_{c}", 0.95 * cur + 0.05 * desired + boost / 4, "follow demand" + (" + long starving" if boost else ""))
        # 3) Preemption budget.
        if k["preempt_per_h"] > t["preempt_per_h"]:
            adjust("preempt_wait", P["preempt_wait"].value * 1.3, f"{k['preempt_per_h']:.0f} preemptions/h > {t['preempt_per_h']:.0f}")
            adjust("reclaim_wait", P["reclaim_wait"].value * 1.3, "too many preemptions")
        # 4) Starvation of long jobs.
        if k["long_wait"] > t["long_wait"]:
            adjust("aging", P["aging"].value + 0.25, f"long job waited {k['long_wait'] / 60:.0f} min")
            adjust("reclaim_wait", P["reclaim_wait"].value * 0.85, "long jobs starving")
        else:
            adjust("aging", P["aging"].value * 0.97 + 0.5 * 0.03, "relax toward default")
        # 5) Checkpoint interval: Young's formula sqrt(2 x cost x mean time between interruptions).
        rate = k["long_interrupts_per_h"]
        if rate > 0:
            mtbi = 3600.0 / rate
            adjust("ckpt_interval", math.sqrt(2 * self.ckpt_cost * mtbi), f"Young: interruptions every {mtbi / 60:.0f} min")
        else:
            adjust("ckpt_interval", P["ckpt_interval"].value * 0.9 + 1800.0 * 0.1, "no interruptions seen: drift to default")
        # 6) Packing vs order: pack harder when GPUs idle while work waits and the cluster is fragmented.
        if k["util"] < t["util"] and k["queued"]["batch"] > 0 and k["fragmentation"] > 30:
            adjust("order_weight", P["order_weight"].value * 0.9, f"fragmentation {k['fragmentation']:.0f}% with batch waiting")
        else:
            adjust("order_weight", P["order_weight"].value * 0.9 + 1.0 * 0.1, "relax toward default")

        self.last_decision = notes[0] if notes else "all KPIs within targets: no change"
        return notes

    def to_dict(self) -> dict:
        return {"params": {k: {"value": p.value, "auto": p.auto} for k, p in self.params.items()},
                "targets": self.targets, "autopilot": self.autopilot, "auto_cordon": self.auto_cordon,
                "control_period": self.control_period, "window": self.window, "ckpt_cost": self.ckpt_cost,
                "demand_ema": self.demand_ema}

    def load(self, d: dict) -> None:
        for k, v in d.get("params", {}).items():
            if k in self.params:
                self.params[k].set(v["value"])
                self.params[k].auto = v["auto"]
        self.targets.update(d.get("targets", {}))
        for key in ("autopilot", "auto_cordon", "control_period", "window", "ckpt_cost"):
            if key in d:
                setattr(self, key, d[key])
        self.demand_ema.update(d.get("demand_ema", {}))


def lost_cost(job: LiveJob) -> float:
    """GPU-seconds of progress a preemption would throw away (work since the last checkpoint)."""
    return max(0.0, job.progress - job.ckpt_progress) * job.total_gpus


def _short(v: float, p: Param) -> str:
    if p.integer:
        return str(int(round(v)))
    return f"{v:.0f}" if abs(v) >= 10 else f"{v:.2f}"


def default_agents() -> dict[str, ClassAgent]:
    return {
        "interactive": ClassAgent("interactive", "priority", "binpack"),
        "batch": ClassAgent("batch", "srpt", "binpack", optimizer=True),
        "long": ClassAgent("long", "priority", "topology", strict=True),
    }
