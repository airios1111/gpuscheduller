"""Facility agents: the infrastructure side of the control plane.

They sit beside the class agents under the supervisor (see agents.py) and act on the
cluster rather than on individual queues:

- CostMeter         $/hr burn rate, energy, TFLOPS/W, cumulative spend
- Autoscaler        powers nodes off when idle, boots them when the queue grows
- CloudBurst        overflows waiting jobs to a (simulated) spot-priced cloud pool
- ChaosScheduler    injects faults on a schedule (ECC, thermal spike, link drop, straggler)
- CanaryRollout     rolls a driver upgrade out in waves, soaks, auto-rolls back on regression
- PredictiveMaint.  fits the ECC error trend of every GPU and forecasts HBM failure
- Alerts            SLA breaches and infrastructure warnings, de-duplicated

All of them are off by default except metering, alerts and prediction (which only observe),
so enabling the web dashboard does not change scheduling results.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from .backend import ECC_UNCORRECTABLE_AT, FAN_CURVES, HBM_BW, IDLE_W, PEAK_TFLOPS, TDP_MAX
from .jobs import CLASSES

if TYPE_CHECKING:  # pragma: no cover
    from .controller import LiveController

WORKLOAD_PROFILES = {
    "Mixed (default)": {"interactive": 60.0, "batch": 12.0, "long": 0.5},
    "LLM training": {"interactive": 15.0, "batch": 6.0, "long": 1.2},
    "Inference serving": {"interactive": 240.0, "batch": 6.0, "long": 0.15},
}


@dataclass
class CostMeter:
    gpu_price_hr: float = 2.50  # $/GPU-hour (amortised capex + ops)
    energy_price: float = 0.12  # $/kWh
    pue_base: float = 1.15  # facility overhead excluding fans
    spent: float = 0.0
    energy_kwh: float = 0.0
    last: dict = field(default_factory=dict)

    def step(self, ctrl: "LiveController", h: float) -> None:
        be = ctrl.backend
        it_w = 0.0
        tflops = 0.0
        for n, spec in enumerate(ctrl.cluster.specs):
            if n in ctrl.powered_off:
                continue
            for g in range(spec.gpus):
                it_w += be.power[n][g]
                tflops += PEAK_TFLOPS * be.util[n][g] / 100.0 * be.power_factor()
        fan_frac = FAN_CURVES.get(be.fan, (0, 0.05))[1]
        pue = self.pue_base + fan_frac
        facility_kw = it_w / 1000.0 * pue
        powered = sum(s.gpus for n, s in enumerate(ctrl.cluster.specs) if n not in ctrl.powered_off)
        gpu_cost_hr = powered * self.gpu_price_hr
        energy_cost_hr = facility_kw * self.energy_price
        cloud_hr = ctrl.facility.cloud.burn_rate()
        burn = gpu_cost_hr + energy_cost_hr + cloud_hr
        self.spent += burn * h / 3600.0
        self.energy_kwh += facility_kw * h / 3600.0
        useful = sum(j.total_gpus for j in ctrl.running() if j.placement)
        self.last = {"burn_hr": burn, "gpu_hr": gpu_cost_hr, "energy_hr": energy_cost_hr, "cloud_hr": cloud_hr,
                     "it_kw": it_w / 1000.0, "facility_kw": facility_kw, "pue": pue,
                     "tflops": tflops, "tflops_per_w": tflops / it_w if it_w else 0.0,
                     "cost_per_useful_gpu_h": burn / useful if useful else 0.0,
                     "spent": self.spent, "energy_kwh": self.energy_kwh}


@dataclass
class Autoscaler:
    enabled: bool = False
    min_nodes: int = 2
    scale_up_gpus: int = 8  # queued GPUs beyond free capacity that trigger a boot
    spin_up: float = 180.0  # s to boot a node
    idle_down: float = 900.0  # s a node must be idle before it is powered off
    idle_since: dict = field(default_factory=dict)
    last_action: str = "off"

    def step(self, ctrl: "LiveController") -> None:
        now = ctrl.now
        for n, ready in list(ctrl.booting.items()):
            if now >= ready:
                del ctrl.booting[n]
                ctrl.powered_off.discard(n)
                ctrl.log("autoscaler", "scale", f"n{n} booted and joined the pool")
                ctrl._dirty = True
        if not self.enabled:
            return
        gpn = ctrl.cfg.gpus_per_node
        free = ctrl.view().free_total
        queued = sum(j.total_gpus for j in ctrl.queued())
        active = [n for n in range(ctrl.cfg.nodes) if n not in ctrl.powered_off]
        if queued - free >= self.scale_up_gpus:
            off = [n for n in sorted(ctrl.powered_off) if n not in ctrl.booting]
            need = min(len(off), math.ceil((queued - free) / gpn))
            for n in off[:need]:
                ctrl.booting[n] = now + self.spin_up
                self.last_action = f"booting n{n}"
                ctrl.log("autoscaler", "scale", f"n{n} spinning up ({queued} GPUs queued, {free} free; "
                                                f"ready in {self.spin_up:.0f}s)")
            return
        for n in active:
            busy = any(o is not None for o in ctrl.cluster.owner[n])
            if busy or n in ctrl.cordoned or n in ctrl.maintenance:
                self.idle_since.pop(n, None)
                continue
            since = self.idle_since.setdefault(n, now)
            if (now - since >= self.idle_down and queued == 0
                    and len([a for a in active if a not in ctrl.powered_off]) > self.min_nodes):
                ctrl.powered_off.add(n)
                self.idle_since.pop(n, None)
                self.last_action = f"powered off n{n}"
                ctrl.log("autoscaler", "scale", f"n{n} powered off (idle {self.idle_down / 60:.0f} min, queue empty)")
                ctrl._dirty = True

    def power_on_all(self, ctrl: "LiveController") -> None:
        for n in list(ctrl.powered_off):
            ctrl.booting[n] = ctrl.now + self.spin_up


@dataclass
class CloudBurst:
    enabled: bool = False
    threshold_wait: float = 120.0  # s a job must wait before it may burst
    classes: tuple = ("interactive",)
    max_gpus: int = 16
    egress_s: float = 20.0  # data/egress latency before a burst job starts computing
    price: float = 3.0  # spot $/GPU-hour (random walk)
    price_history: list = field(default_factory=list)
    spent: float = 0.0
    bursts: int = 0

    def used(self, ctrl: "LiveController") -> int:
        return sum(j.total_gpus for j in ctrl.running() if j.location == "cloud")

    def burn_rate(self) -> float:
        return self._used_cache * self.price if hasattr(self, "_used_cache") else 0.0

    def step(self, ctrl: "LiveController", h: float) -> None:
        r = ctrl.facility.rng
        self.price = min(9.0, max(1.2, self.price * math.exp(r.gauss(0, 0.02 * math.sqrt(h / 5.0)))
                                  + 0.002 * (3.0 - self.price)))
        if not self.price_history or ctrl.now - self.price_history[-1][0] >= 60:
            self.price_history.append((ctrl.now, round(self.price, 3)))
            del self.price_history[:-600]
        used = self.used(ctrl)
        self._used_cache = used
        self.spent += used * self.price * h / 3600.0
        if not self.enabled:
            return
        waiting = sorted((j for j in ctrl.queued() if j.cls in self.classes
                          and j.wait(ctrl.now) >= self.threshold_wait), key=lambda j: -j.wait(ctrl.now))
        for job in waiting:
            if used + job.total_gpus > self.max_gpus:
                break
            ctrl.start_cloud(job, self.egress_s, self.price)
            used += job.total_gpus
            self.bursts += 1


@dataclass
class ChaosScheduler:
    enabled: bool = False
    interval: float = 900.0
    kinds: tuple = ("ecc", "thermal", "link", "straggler")
    next_at: float = 0.0
    injected: int = 0

    def step(self, ctrl: "LiveController") -> None:
        if not self.enabled:
            return
        if self.next_at <= 0:
            self.next_at = ctrl.now + self.interval
        if ctrl.now < self.next_at:
            return
        self.next_at = ctrl.now + self.interval
        r = ctrl.facility.rng
        kind = r.choice(list(self.kinds))
        n = r.randrange(ctrl.cfg.nodes)
        g = r.randrange(ctrl.cfg.gpus_per_node)
        self.injected += 1
        ctrl.facility.inject(kind, n, g, src="chaos")


@dataclass
class CanaryRollout:
    current: str = "550.54"
    target: str = "560.28"
    regression: bool = False  # the new driver is faulty (to demonstrate auto-rollback)
    waves: tuple = (0.125, 0.25, 0.5, 1.0)  # fraction of nodes upgraded after each wave
    soak: float = 900.0
    reboot: float = 120.0
    status: str = "idle"  # idle | upgrading | soaking | done | rolling back | rolled back
    wave: int = -1
    versions: dict = field(default_factory=dict)
    upgrading: dict = field(default_factory=dict)  # node -> done time
    soak_until: float = 0.0
    faults_at_wave: int = 0
    detail: str = ""

    def version(self, n: int) -> str:
        return self.versions.get(n, self.current)

    def progress(self, nodes: int) -> float:
        return sum(1 for n in range(nodes) if self.version(n) == self.target) / nodes

    def start(self, ctrl: "LiveController", regression: Optional[bool] = None) -> str:
        if self.status in ("upgrading", "soaking", "rolling back"):
            return "a rollout is already in progress"
        if regression is not None:
            self.regression = regression
        self.versions = {}
        self.wave = -1
        self.status = "soaking"
        self.soak_until = ctrl.now
        ctrl.log("canary", "rollout", f"driver rollout {self.current} → {self.target} started"
                                      + (" (regression injected)" if self.regression else ""))
        return "rollout started"

    def _take(self, ctrl: "LiveController", nodes: list[int], version: str) -> None:
        for n in nodes:
            moved = [j for j in ctrl.running() if any(m == n for m, _ in j.placement)]
            for j in moved:
                ctrl._requeue(j, None, "drained", "canary", f"n{n} driver update", keep_progress=True)
            ctrl.maintenance.add(n)
            self.upgrading[n] = (ctrl.now + self.reboot, version)

    def step(self, ctrl: "LiveController") -> None:
        now, be, total = ctrl.now, ctrl.backend, ctrl.cfg.nodes
        for n, (done, version) in list(self.upgrading.items()):
            if now >= done:
                del self.upgrading[n]
                ctrl.maintenance.discard(n)
                self.versions[n] = version
                if version == self.target and self.regression:
                    be.node_fault_mult[n] = 40.0
                    be.node_slow[n] = 0.85
                else:
                    be.node_fault_mult.pop(n, None)
                    be.node_slow.pop(n, None)
                ctrl._dirty = True
        if self.status == "rolling back" and not self.upgrading:
            self.status = "rolled back"
            ctrl.log("canary", "rollout", f"rollback complete: all nodes on {self.current}")
        if self.status != "soaking" or self.upgrading or now < self.soak_until:
            return
        upgraded = [n for n in range(total) if self.version(n) == self.target]
        if upgraded:  # evaluate the soak: benchmark upgraded vs baseline nodes, count faults
            fac = ctrl.facility
            def node_speed(nodes):  # mean benchmark over healthy GPUs
                vals = [fac.benchmark(n, g, log=False)["tflops"] for n in nodes
                        for g in range(ctrl.cfg.gpus_per_node) if be.healthy(n, g)]
                return sum(vals) / len(vals) if vals else 0.0

            up_speed = node_speed(upgraded)
            base_speed = node_speed([n for n in range(total) if n not in upgraded] or upgraded)
            faults = sum(1 for e in ctrl.events[-400:] if e["kind"] == "fault" and e["t"] >= self.soak_until - self.soak
                         and any(f"n{n}/" in e["msg"] for n in upgraded))
            slower = up_speed < 0.95 * base_speed
            if slower or faults >= 2:
                self.status = "rolling back"
                why = (f"benchmark {up_speed:.0f} vs {base_speed:.0f} TFLOPS" if slower else "") + \
                      (f"{', ' if slower else ''}{faults} faults during soak" if faults >= 2 else "")
                self.detail = f"regression detected ({why})"
                ctrl.facility.alert("canary", "critical", f"driver {self.target} regression: {why}; rolling back")
                ctrl.log("canary", "rollout", f"auto-rollback: {self.detail}")
                self._take(ctrl, upgraded, self.current)
                return
        self.wave += 1
        if self.wave >= len(self.waves):
            self.status = "done"
            self.detail = f"all {total} nodes on {self.target}"
            ctrl.log("canary", "rollout", f"rollout complete: {self.detail}")
            return
        want = max(1, round(self.waves[self.wave] * total))
        todo = [n for n in range(total) if self.version(n) != self.target][: max(0, want - len(upgraded))]
        self._take(ctrl, todo, self.target)
        self.soak_until = now + self.reboot + self.soak
        self.detail = f"wave {self.wave + 1}/{len(self.waves)}: upgrading {', '.join(f'n{n}' for n in todo)}"
        ctrl.log("canary", "rollout", self.detail)


class Facility:
    def __init__(self, ctrl: "LiveController"):
        import random

        self.ctrl = ctrl
        self.rng = random.Random(ctrl.seed + 500)
        self.cost = CostMeter()
        self.autoscaler = Autoscaler()
        self.cloud = CloudBurst()
        self.chaos = ChaosScheduler()
        self.canary = CanaryRollout()
        self.alerts: list[dict] = []
        self.active: dict[str, dict] = {}
        self.ecc_hist: dict = {}  # (n, g) -> [(t, ecc)]
        self.forecasts: dict = {}  # (n, g) -> hours to failure
        self.auto_retire = False
        self.link_recovery = 600.0
        self._next = 0.0

    # --- alerts ----------------------------------------------------------
    def alert(self, key: str, level: str, msg: str) -> None:
        if key in self.active and self.active[key]["msg"] == msg:
            return
        a = {"t": self.ctrl.now, "key": key, "level": level, "msg": msg, "active": True}
        self.active[key] = a
        self.alerts.append(a)
        del self.alerts[:-300]
        self.ctrl.log("alerts", "alert", f"[{level}] {msg}")

    def clear(self, key: str, msg: Optional[str] = None) -> None:
        a = self.active.pop(key, None)
        if a:
            a["active"] = False
            if msg:
                self.alerts.append({"t": self.ctrl.now, "key": key, "level": "resolved", "msg": msg, "active": False})

    # --- fault injection ---------------------------------------------------
    def inject(self, kind: str, n: int, g: int, src: str = "operator") -> str:
        try:
            return self._inject(kind, n, g, src)
        except NotImplementedError as e:
            return f"{kind}: {e}"

    def _inject(self, kind: str, n: int, g: int, src: str) -> str:
        c, be = self.ctrl, self.ctrl.backend
        if kind == "ecc":
            c.inject_fault(n, g, reason="uncorrectable ECC", src=src)
            msg = f"uncorrectable ECC error on n{n}/{g}"
        elif kind == "thermal":
            be.thermal_spike(n, g, c.now)
            msg = f"thermal spike on n{n}/{g} (+25 °C for 5 min)"
        elif kind == "link":
            msg = self.link_drop(n)
        elif kind == "straggler":
            be.set_slow(n, g, 0.5)
            msg = f"n{n}/{g} throttled to 50% (straggler)"
        elif kind == "hbm":
            be.start_degradation(n, g, c.now)
            msg = f"HBM degradation started on n{n}/{g}"
        else:
            raise ValueError(f"unknown fault kind {kind!r}")
        c.log(src, "fault", msg)
        c._dirty = True
        return msg

    def link_drop(self, n: int) -> str:
        c = self.ctrl
        c.link_down[n] = c.now + self.link_recovery
        failed = [j for j in c.running() if any(m == n for m, _ in j.placement) and len({m for m, _ in j.placement}) > 1]
        for j in failed:
            j.failures += 1
            c._requeue(j, None, "failed", "backend", f"n{n} network link down (multi-node collective broken)",
                       keep_progress=False)
        self.alert(f"link{n}", "warning", f"n{n} InfiniBand link down; recovers in {self.link_recovery / 60:.0f} min")
        return f"n{n} link dropped ({len(failed)} multi-node job(s) restarted from checkpoint)"

    # --- benchmark -----------------------------------------------------------
    def benchmark(self, n: int, g: int, log: bool = True) -> dict:
        be = self.ctrl.backend
        if not be.healthy(n, g):
            out = {"node": n, "gpu": g, "tflops": 0.0, "hbm_gbs": 0.0, "ok": False, "note": "GPU failed"}
        else:
            f = be.power_factor() * be.slow[n][g] * be.node_slow.get(n, 1.0)
            f *= be.throttle_factor if be.throttled[n][g] else 1.0
            f *= 0.97 if be.tee else 1.0
            noise = 0.985 + 0.015 * self.rng.random()
            out = {"node": n, "gpu": g, "tflops": round(PEAK_TFLOPS * f * noise, 1),
                   "hbm_gbs": round(HBM_BW * (f ** 0.3) * noise, 0), "ok": True,
                   "note": ("throttled " if be.throttled[n][g] else "") + ("capped " if be.tdp_cap < TDP_MAX else "")
                   + ("(estimate from telemetry: run a benchmark job for a measurement)" if be.name == "real" else "")}
        if log:
            self.ctrl.log("operator", "benchmark", f"benchmark n{n}/{g}: {out['tflops']} TFLOPS BF16, "
                                                   f"{out['hbm_gbs']:.0f} GB/s HBM {out['note']}".strip())
        return out

    # --- per-step and periodic work ------------------------------------------
    def step(self, h: float) -> None:
        c = self.ctrl
        for n, t in list(c.link_down.items()):
            if c.now >= t:
                del c.link_down[n]
                self.clear(f"link{n}", f"n{n} link restored")
                c.log("backend", "repair", f"n{n} network link restored")
                c._dirty = True
        self.cost.step(c, h)
        self.cloud.step(c, h)
        self.chaos.step(c)
        self.canary.step(c)
        if c.now >= self._next:
            self._next = c.now + 60.0
            self.autoscaler.step(c)
            self._predict()
            self._check_slas()

    def _predict(self) -> None:
        """Linear trend of correctable ECC errors per GPU -> hours until the uncorrectable threshold."""
        c, be = self.ctrl, self.ctrl.backend
        self.forecasts = {}
        for n, spec in enumerate(c.cluster.specs):
            for g in range(spec.gpus):
                hist = self.ecc_hist.setdefault((n, g), [])
                hist.append((c.now, be.ecc[n][g]))
                del hist[:-30]
                if len(hist) < 5 or hist[-1][1] <= 0 or be.fault[n][g]:
                    continue
                ts, ys = [t for t, _ in hist], [y for _, y in hist]
                mt, my = sum(ts) / len(ts), sum(ys) / len(ys)
                var = sum((t - mt) ** 2 for t in ts)
                slope = sum((t - mt) * (y - my) for t, y in zip(ts, ys)) / var if var else 0.0
                if slope <= 0:
                    continue
                hours = (ECC_UNCORRECTABLE_AT - ys[-1]) / slope / 3600.0
                self.forecasts[(n, g)] = hours
                key = f"hbm{n}/{g}"
                if hours < 6.0:
                    self.alert(key, "warning" if hours > 1.5 else "critical",
                               f"HBM degradation on n{n}/{g}: {ys[-1]:.0f} correctable ECC errors, "
                               f"uncorrectable predicted in ~{hours:.1f} h")
                    if self.auto_retire and hours < 1.5:
                        c.inject_fault(n, g, reason="retired by predictive maintenance", src="maintenance")
                        be.repair_at[n][g] = c.now + be.repair_time
                        self.clear(key, f"n{n}/{g} retired before failure")

    def _check_slas(self) -> None:
        c = self.ctrl
        k = c.kpis()
        t = c.sup.targets
        checks = [("sla_interactive", k["interactive_p95"] > t["interactive_p95"], "critical",
                   f"SLA breach: interactive p95 wait {k['interactive_p95']:.0f}s > {t['interactive_p95']:.0f}s"),
                  ("sla_long", k["long_wait"] > t["long_wait"], "warning",
                   f"long-running job waiting {k['long_wait'] / 60:.0f} min > {t['long_wait'] / 60:.0f} min"),
                  ("preempt", k["preempt_per_h"] > t["preempt_per_h"], "warning",
                   f"{k['preempt_per_h']:.0f} preemptions/h > {t['preempt_per_h']:.0f}")]
        hot = sum(1 for n, s in enumerate(c.cluster.specs) for g in range(s.gpus) if c.backend.throttled[n][g])
        checks.append(("thermal", hot > 0, "warning", f"{hot} GPU(s) thermally throttled"))
        for key, bad, level, msg in checks:
            if bad:
                self.alert(key, level, msg)
            else:
                self.clear(key, f"resolved: {key.replace('_', ' ')}")

    # --- reports ----------------------------------------------------------------
    def report(self) -> str:
        from .controller import fmt_time

        c = self.ctrl
        k = c.kpis()
        lines = [f"# GPU cluster health report — sim time {fmt_time(c.now)}", "",
                 f"- Utilisation now {k['util_now']:.0f}% (avg {k['util']:.0f}%), supervisor health **{c.sup.health}**",
                 f"- Interactive p95 wait {k['interactive_p95']:.0f}s · batch avg wait {k['batch_wait'] / 60:.1f} min · "
                 f"long max wait {k['long_wait'] / 60:.0f} min",
                 f"- Queued: " + ", ".join(f"{cl} {k['queued'][cl]}" for cl in CLASSES),
                 f"- Preemptions/h {k['preempt_per_h']:.1f} · lost work {k['lost_gpu_h']:.1f} GPU-h",
                 f"- Burn rate ${self.cost.last.get('burn_hr', 0):,.0f}/h · spent ${self.cost.spent:,.0f} · "
                 f"{self.cost.last.get('tflops_per_w', 0):.2f} TFLOPS/W · PUE {self.cost.last.get('pue', 0):.2f}",
                 "", "## Active alerts"]
        lines += [f"- [{a['level']}] {a['msg']}" for a in self.active.values()] or ["- none"]
        faults = [(n, g) for n, s in enumerate(c.cluster.specs) for g in range(s.gpus) if not c.backend.healthy(n, g)]
        lines += ["", "## Hardware", f"- Failed GPUs: {', '.join(f'n{n}/{g}' for n, g in faults) or 'none'}",
                  f"- Cordoned: {sorted(c.cordoned) or 'none'} · powered off: {sorted(c.powered_off) or 'none'} · "
                  f"link down: {sorted(c.link_down) or 'none'}",
                  f"- Driver: {self.canary.status} ({self.canary.detail or 'no rollout'})"]
        lines += ["", "## Parameters (autopilot " + ("on" if c.sup.autopilot else "off") + ")"]
        lines += [f"- {p.label}: {p.text()}" for p in c.sup.params.values()]
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict:
        a = self.autoscaler
        return {"cost": {"gpu_price_hr": self.cost.gpu_price_hr, "energy_price": self.cost.energy_price,
                         "spent": self.cost.spent, "energy_kwh": self.cost.energy_kwh},
                "autoscaler": {"enabled": a.enabled, "min_nodes": a.min_nodes, "scale_up_gpus": a.scale_up_gpus,
                               "spin_up": a.spin_up, "idle_down": a.idle_down},
                "cloud": {"enabled": self.cloud.enabled, "threshold_wait": self.cloud.threshold_wait,
                          "max_gpus": self.cloud.max_gpus, "egress_s": self.cloud.egress_s,
                          "price": self.cloud.price, "spent": self.cloud.spent, "classes": list(self.cloud.classes)},
                "chaos": {"enabled": self.chaos.enabled, "interval": self.chaos.interval},
                "canary": {"status": self.canary.status, "versions": {str(k): v for k, v in self.canary.versions.items()},
                           "regression": self.canary.regression},
                "alerts": self.alerts[-100:], "auto_retire": self.auto_retire}

    def load(self, d: dict) -> None:
        for k, v in d.get("cost", {}).items():
            setattr(self.cost, k, v)
        for k, v in d.get("autoscaler", {}).items():
            setattr(self.autoscaler, k, v)
        for k, v in d.get("cloud", {}).items():
            setattr(self.cloud, k, tuple(v) if k == "classes" else v)
        for k, v in d.get("chaos", {}).items():
            setattr(self.chaos, k, v)
        cn = d.get("canary", {})
        self.canary.versions = {int(k): v for k, v in cn.get("versions", {}).items()}
        self.canary.regression = cn.get("regression", False)
        self.canary.status = cn.get("status", "idle") if cn.get("status") in ("idle", "done", "rolled back") else "idle"
        self.alerts = d.get("alerts", [])
        self.auto_retire = d.get("auto_retire", False)
