"""Web dashboard server (standard library only).

    python main.py --web                       # simulated cluster, http://127.0.0.1:8050
    python main.py --web --backend dry-run     # real processes, simulated GPU telemetry
    python main.py --web --backend local       # this machine's NVIDIA GPUs
    python main.py --web --backend remote --node-urls http://gpu1:7070,http://gpu2:7070 --token SECRET

API
    GET  /api/modules                 module registry (phases, builds, inputs, concepts)
    GET  /api/model/<module>/<sec>?k=v  analytical model result
    GET  /api/state?since=<seq>       live snapshot (+ events newer than seq)
    POST /api/cmd  {"cmd": ..., ...}  operator command
    GET  /api/replay?t=<seconds>      recorded GPU map / KPIs / events at a past moment
    GET  /api/report                  markdown health report
    GET  /api/audit                   JSON Lines audit log (operator + agent decisions)
    GET  /api/dump                    full state as JSON; POST /api/restore with that JSON
    GET  /metrics                     Prometheus exposition format
"""
from __future__ import annotations

import json
import mimetypes
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

from ..live.agents import TARGET_LABELS
from ..live.algorithms import QUEUE_POLICIES, eff_priority
from ..live.controller import LiveController, fmt_time
from ..live.env import SCENARIOS, SimEnvironment
from ..live.facility import WORKLOAD_PROFILES
from ..live.jobs import CLASS_LABELS, CLASSES, DEFAULT_PRIORITY
from ..placement import PLACEMENTS
from . import modules

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
ENV_KNOBS = {  # attribute -> (type, lo, hi) settable from the UI on the backend
    "fault_rate": (float, 0, 1000), "repair_time": (float, 30, 86400), "penalty_domain": (float, 0, 0.9),
    "penalty_node": (float, 0, 0.9), "penalty_rack": (float, 0, 0.9), "tdp_cap": (float, 150, 700),
    "fan": (str, ("quiet", "balanced", "performance")), "nvme_hit": (float, 0, 1), "nvme_bw": (float, 1, 200),
    "net_bw": (float, 0.1, 200), "tee": (bool,), "ckpt_mode": (str, ("sync", "async")),
}


class LiveSession:
    """Owns the live controller and advances its clock on a background thread."""

    def __init__(self, scenario: str = "Steady mix", backend=None, allow_commands: bool = False):
        self.lock = threading.RLock()
        self.allow_commands = allow_commands
        self.real = backend is not None
        self.scenario = scenario
        if self.real:
            self.env = None
            self._ctrl = LiveController.for_backend(backend)
            self.speed, self.running = 1.0, True
        else:
            self.env = SimEnvironment(scenario)
            self.speed, self.running = 60.0, False
        threading.Thread(target=self._loop, daemon=True).start()

    @property
    def ctrl(self) -> LiveController:
        return self.env.ctrl if self.env else self._ctrl

    def _loop(self) -> None:
        last = time.monotonic()
        while True:
            time.sleep(0.2)
            now = time.monotonic()
            dt, last = now - last, now
            if self.running:
                with self.lock:
                    try:
                        if self.env:
                            self.env.step(dt * self.speed)
                        else:
                            self.ctrl.advance(dt)
                    except Exception as e:  # noqa: BLE001 - keep serving; surface the error
                        self.running = False
                        self.ctrl.log("server", "error", f"clock stopped: {e!r}")

    # ------------------------------------------------------------------ state
    def state(self, since: int = -1, history: bool = True) -> dict:
        with self.lock:
            st = build_state(self, since)
        if not history:
            st.pop("history", None)
        return st

    # ------------------------------------------------------------------ commands
    def command(self, body: dict) -> dict:
        with self.lock:
            try:
                msg = run_command(self, body)
                return {"ok": True, "msg": msg}
            except (KeyError, ValueError, TypeError, PermissionError, NotImplementedError, RuntimeError) as e:
                return {"ok": False, "msg": str(e)}


def _round(x, n=1):
    return round(float(x), n)


def build_state(s: LiveSession, since: int) -> dict:
    c = s.ctrl
    be, fac = c.backend, c.facility
    now = c.now
    k = c.kpis()
    ent = c.sup.entitlement(c)
    nodes = []
    for n, spec in enumerate(c.cluster.specs):
        na = c.node_agents[n]
        gpus = []
        for g in range(spec.gpus):
            o = c.cluster.owner[n][g]
            job = c.jobs.get(o) if o else None
            gpus.append({"o": job.id if job else None, "c": job.cls[0] if job else None,
                         "u": _round(be.util[n][g]), "m": _round(be.mem[n][g]), "t": _round(be.temp[n][g]),
                         "p": _round(be.power[n][g], 0), "f": bool(be.fault[n][g]), "s": be.slow[n][g] < 1.0,
                         "th": bool(be.throttled[n][g]), "e": _round(be.ecc[n][g], 0),
                         "d": be.degrade_since[n][g] >= 0, "ck": bool(job and job.checkpointing(now)),
                         "pr": bool(job and job.protected), "pri": job.priority if job else None})
        nodes.append({"name": spec.name, "rack": spec.rack, "status": na.status, "detail": na.detail,
                      "domains": [list(d) for d in spec.domains], "version": fac.canary.version(n),
                      "gpus": gpus})
    queues = {}
    aging = c.sup.p("aging")
    for cls in CLASSES:
        q = c.agents[cls].queue(c)
        queues[cls] = [{"id": j.id, "g": j.total_gpus, "prio": _round(eff_priority(j, now, aging), 0),
                        "wait": _round(j.wait(now), 0), "est": _round(j.estimate / 60, 1), "note": j.note,
                        "cmd": bool(j.command)} for j in q[:60]]
    active = []
    for j in c.jobs.values():
        if j.state in ("running", "suspended"):
            active.append({"id": j.id, "cls": j.cls, "state": j.state, "g": j.total_gpus,
                           "where": "cloud" if j.location == "cloud" else " ".join(f"n{n}:{len(g)}" for n, g in j.placement),
                           "prog": _round(100 * j.progress / j.work), "speed": _round(j.speed, 2),
                           "ckpt": _round(now - j.last_ckpt, 0) if j.state == "running" and j.cls == "long" else None,
                           "prio": j.priority, "prot": j.protected, "ckn": j.checkpointing(now), "note": j.note,
                           "pre": j.preemptions, "fail": j.failures})
    active.sort(key=lambda a: ({"suspended": 0, "running": 1}[a["state"]], a["cls"], a["id"]))
    events = [e for e in c.events if e.get("seq", -1) > since][-250:]
    hist = c.history[-360:]
    au, cl, ch, cn = fac.autoscaler, fac.cloud, fac.chaos, fac.canary
    return {
        "t": now, "clock": fmt_time(now), "running": s.running, "speed": s.speed, "real": s.real,
        "backend": {"name": be.name, "dry_run": bool(getattr(be, "dry_run", False))},
        "scenario": s.scenario if s.env else "real cluster", "scenarios": list(SCENARIOS),
        "health": c.sup.health, "decision": c.sup.last_decision, "autopilot": c.sup.autopilot,
        "nodes": nodes, "queues": queues, "active": active[:300],
        "kpis": {kk: (v if not isinstance(v, float) else _round(v, 2)) for kk, v in k.items()},
        "targets": c.sup.targets, "target_labels": TARGET_LABELS,
        "params": [{"key": key, "label": p.label, "value": p.value, "lo": p.lo, "hi": p.hi, "unit": p.unit,
                    "auto": p.auto, "integer": p.integer, "help": p.help, "text": p.text()}
                   for key, p in c.sup.params.items()],
        "agents": {cls: {"queue_policy": a.queue_policy, "placement": a.placement, "optimizer": a.optimizer,
                         "strict": a.strict, "queue": len(c.queued(cls)), "usage": c.usage(cls),
                         "ent": _round(ent[cls], 1), "label": CLASS_LABELS[cls], "last": a.last_action}
                   for cls, a in c.agents.items()},
        "queue_policies": QUEUE_POLICIES, "placements": PLACEMENTS,
        "events": events, "seq": c.events[-1]["seq"] if c.events else -1,
        "alerts": {"active": list(fac.active.values()), "recent": fac.alerts[-40:]},
        "env": {"fault_rate": be.fault_rate, "repair_time": be.repair_time, "penalty_domain": be.penalty_domain,
                "penalty_node": be.penalty_node, "penalty_rack": be.penalty_rack, "tdp_cap": be.tdp_cap, "fan": be.fan,
                "nvme_hit": be.nvme_hit, "nvme_bw": be.nvme_bw, "net_bw": be.net_bw, "tee": be.tee,
                "ckpt_mode": be.ckpt_mode, "io_bw": _round(be.io_bandwidth(), 2), "power_factor": _round(be.power_factor(), 3),
                "auto_cordon": c.sup.auto_cordon, "auto_retire": fac.auto_retire, "link_recovery": fac.link_recovery},
        "rates": c.gen.rates, "generator": c.gen.enabled, "profiles": list(WORKLOAD_PROFILES),
        "cost": {**fac.cost.last, "gpu_price_hr": fac.cost.gpu_price_hr, "energy_price": fac.cost.energy_price},
        "autoscaler": {"enabled": au.enabled, "min_nodes": au.min_nodes, "scale_up_gpus": au.scale_up_gpus,
                       "spin_up": au.spin_up, "idle_down": au.idle_down, "last": au.last_action,
                       "off": sorted(c.powered_off), "booting": {str(kk): _round(v - now, 0) for kk, v in c.booting.items()}},
        "cloud": {"enabled": cl.enabled, "threshold_wait": cl.threshold_wait, "max_gpus": cl.max_gpus,
                  "egress_s": cl.egress_s, "price": _round(cl.price, 3), "used": cl.used(c), "spent": _round(cl.spent, 2),
                  "bursts": cl.bursts, "classes": list(cl.classes), "history": cl.price_history[-180:]},
        "chaos": {"enabled": ch.enabled, "interval": ch.interval, "injected": ch.injected,
                  "next_in": _round(max(0.0, ch.next_at - now), 0) if ch.enabled else None, "kinds": list(ch.kinds)},
        "canary": {"status": cn.status, "current": cn.current, "target": cn.target, "regression": cn.regression,
                   "progress": _round(100 * cn.progress(c.cfg.nodes), 0), "detail": cn.detail, "wave": cn.wave,
                   "waves": len(cn.waves), "versions": [cn.version(n) for n in range(c.cfg.nodes)],
                   "upgrading": sorted(cn.upgrading)},
        "ecc": sorted(({"n": n, "g": g, "hours": _round(h, 2), "ecc": _round(be.ecc[n][g], 0)}
                       for (n, g), h in fac.forecasts.items()), key=lambda x: x["hours"])[:12],
        "history": [{"t": h["t"], "util": _round(h["util"]), "ip95": _round(h["interactive_p95"]),
                     "lw": _round(h["long_wait"] / 60), "used": h["used"],
                     "burn": _round(h.get("cost", {}).get("burn_hr", 0.0), 0),
                     "kw": _round(h.get("cost", {}).get("facility_kw", 0.0), 1),
                     "tpw": h.get("cost", {}).get("tflops_per_w", 0.0),
                     "cloud": h.get("cloud_gpus", 0), "throttled": h.get("throttled", 0),
                     "params": {kk: h["params"].get(kk) for kk in ("reserve", "preempt_wait", "share_long", "ckpt_interval", "aging")}}
                    for h in hist],
        "markers": c.markers[-30:],
        "link_down": sorted(c.link_down), "cordoned": sorted(c.cordoned), "maintenance": sorted(c.maintenance),
        "allow_commands": s.allow_commands,
    }


def _num(body: dict, key: str, lo: float, hi: float) -> float:
    v = float(body[key])
    if not lo <= v <= hi:
        raise ValueError(f"{key} must be between {lo} and {hi}")
    return v


def run_command(s: LiveSession, b: dict) -> str:
    c = s.ctrl
    fac = c.facility
    cmd = b.get("cmd")
    if cmd == "run":
        s.running = True
        return "running"
    if cmd == "pause":
        s.running = False
        return "paused"
    if cmd == "speed":
        if s.real:
            raise ValueError("a real cluster always runs in real time")
        s.speed = _num(b, "value", 1, 3600)
        return f"speed {s.speed:g}x"
    if cmd == "step":
        if s.real:
            raise ValueError("cannot fast-forward a real cluster")
        s.env.step(_num(b, "seconds", 1, 86400))
        return f"advanced to {fmt_time(c.now)}"
    if cmd == "reset":
        if s.real:
            raise ValueError("cannot reset a real cluster")
        sc = b.get("scenario", s.scenario)
        if sc not in SCENARIOS:
            raise ValueError(f"unknown scenario {sc!r}")
        s.env, s.scenario, s.running = SimEnvironment(sc), sc, False
        return f"scenario '{sc}' loaded"
    if cmd == "job":
        op, jid = b["op"], b["id"]
        ops = {"interrupt": lambda: c.interrupt(jid), "resume": lambda: c.resume(jid), "kill": lambda: c.kill(jid),
               "checkpoint": lambda: c.checkpoint(jid), "protect": lambda: c.protect(jid),
               "allocate": lambda: c.allocate_now(jid), "allocate_preempt": lambda: c.allocate_now(jid, preempt=True),
               "priority": lambda: c.set_priority(jid, int(_num(b, "value", 0, 100)))}
        out = ops[op]()
        c._dirty = True
        return out
    if cmd == "submit":
        cls = b["cls"]
        if cls not in CLASSES:
            raise ValueError("unknown class")
        command = str(b.get("command", "")).strip()
        if command and not s.allow_commands:
            raise PermissionError("custom commands are disabled (start the server with --allow-commands)")
        over = {"pods": int(_num(b, "pods", 1, 64)), "gpus_per_pod": int(_num(b, "gpus_per_pod", 1, 16)),
                "work": _num(b, "minutes", 0.05, 100000) * 60, "priority": int(_num(b, "priority", 0, 100)),
                "command": command}
        j = c.submit_new(cls, **over)
        return f"submitted {j.id}" if j else "rejected: that job can never fit this cluster"
    if cmd == "burst":
        return f"{c.burst(b['cls'], int(_num(b, 'n', 1, 500)))} jobs submitted"
    if cmd == "timestamp":
        m = c.timestamp(str(b.get("note", ""))[:120])
        return f"marked {fmt_time(m['t'])}: {m['note']}"
    if cmd == "dump":
        return f"state written to {os.path.abspath(c.dump())}"
    if cmd == "param":
        p = c.sup.params[b["key"]]
        if "value" in b:
            p.set(float(b["value"]))
            p.auto = False
        if "auto" in b:
            p.auto = bool(b["auto"])
        return f"{p.label} = {p.text()} ({'auto' if p.auto else 'manual'})"
    if cmd == "autopilot":
        c.sup.autopilot = bool(b["on"])
        c.log("operator", "autopilot", f"autopilot {'on' if c.sup.autopilot else 'off'}")
        return f"autopilot {'on' if c.sup.autopilot else 'off'}"
    if cmd == "target":
        if b["key"] not in c.sup.targets:
            raise KeyError(b["key"])
        c.sup.targets[b["key"]] = _num(b, "value", 0, 1e6)
        return "target updated"
    if cmd == "algorithm":
        a = c.agents[b["cls"]]
        if "queue_policy" in b:
            if b["queue_policy"] not in QUEUE_POLICIES.values():
                raise ValueError("unknown queue policy")
            a.queue_policy = b["queue_policy"]
        if "placement" in b:
            if b["placement"] not in PLACEMENTS.values():
                raise ValueError("unknown placement")
            a.placement = b["placement"]
        for key in ("optimizer", "strict"):
            if key in b:
                setattr(a, key, bool(b[key]))
        c.log("operator", "algorithm", f"{a.name}: {a.queue_policy} · {a.placement}"
                                       + (" · optimizer" if a.optimizer else "") + (" · strict" if a.strict else ""))
        c._dirty = True
        return "algorithm updated"
    if cmd == "rate":
        c.gen.rates[b["cls"]] = _num(b, "value", 0, 5000)
        return "rate updated"
    if cmd == "generator":
        c.gen.enabled = bool(b["on"])
        return f"generator {'on' if c.gen.enabled else 'off'}"
    if cmd == "profile":
        c.gen.rates = dict(WORKLOAD_PROFILES[b["name"]])
        c.log("operator", "profile", f"workload profile '{b['name']}'")
        return f"profile '{b['name']}'"
    if cmd == "env":
        attr = b["attr"]
        spec = ENV_KNOBS[attr]
        be = c.backend
        if s.real and attr not in ("tdp_cap",):
            raise NotImplementedError("this setting only exists in the simulator")
        if spec[0] is bool:
            val = bool(b["value"])
        elif spec[0] is str:
            val = str(b["value"])
            if val not in spec[1]:
                raise ValueError(f"{attr} must be one of {spec[1]}")
        else:
            val = _num(b, "value", spec[1], spec[2])
        if s.real and attr == "tdp_cap":
            return "; ".join(be.set_power_limit(val))
        setattr(be, attr, val)
        c.log("operator", "environment", f"{attr} = {val}")
        c._dirty = True
        return f"{attr} = {val}"
    if cmd == "fault":
        return fac.inject(b["kind"], int(b["node"]), int(b.get("gpu", 0)))
    if cmd == "repair":
        c.backend.repair(int(b["node"]), int(b["gpu"]))
        c._dirty = True
        return f"n{b['node']}/{b['gpu']} repaired"
    if cmd == "restore_speed":
        c.backend.set_slow(int(b["node"]), int(b["gpu"]), 1.0)
        return "full speed"
    if cmd == "cordon":
        c.cordon(int(b["node"]), bool(b["on"]))
        return f"n{b['node']} {'cordoned' if b['on'] else 'uncordoned'}"
    if cmd == "drain":
        return c.drain(int(b["node"]))
    if cmd == "benchmark":
        r = fac.benchmark(int(b["node"]), int(b["gpu"]))
        return f"n{r['node']}/{r['gpu']}: {r['tflops']} TFLOPS, {r['hbm_gbs']:.0f} GB/s {r['note']}".strip()
    if cmd == "autoscaler":
        a = fac.autoscaler
        for key, (lo, hi) in {"min_nodes": (1, c.cfg.nodes), "scale_up_gpus": (1, 4096), "spin_up": (0, 3600),
                              "idle_down": (30, 86400)}.items():
            if key in b:
                setattr(a, key, type(getattr(a, key))(_num(b, key, lo, hi)))
        if "enabled" in b:
            a.enabled = bool(b["enabled"])
            if not a.enabled:
                a.power_on_all(c)
        c.log("operator", "autoscaler", f"autoscaler {'on' if a.enabled else 'off'} (min {a.min_nodes} nodes)")
        return "autoscaler updated"
    if cmd == "cloud":
        cl = fac.cloud
        for key, (lo, hi) in {"threshold_wait": (0, 86400), "max_gpus": (0, 4096), "egress_s": (0, 3600)}.items():
            if key in b:
                setattr(cl, key, type(getattr(cl, key))(_num(b, key, lo, hi)))
        if "classes" in b:
            cl.classes = tuple(x for x in b["classes"] if x in CLASSES)
        if "enabled" in b:
            cl.enabled = bool(b["enabled"])
        c.log("operator", "cloud", f"cloud burst {'on' if cl.enabled else 'off'} (after {cl.threshold_wait:.0f}s, max {cl.max_gpus} GPUs)")
        return "cloud burst updated"
    if cmd == "chaos":
        ch = fac.chaos
        if "interval" in b:
            ch.interval = _num(b, "interval", 30, 86400)
        if "kinds" in b:
            ch.kinds = tuple(k for k in b["kinds"] if k in ("ecc", "thermal", "link", "straggler", "hbm")) or ch.kinds
        if "enabled" in b:
            ch.enabled = bool(b["enabled"])
            ch.next_at = c.now + ch.interval
        return f"chaos {'on' if ch.enabled else 'off'}"
    if cmd == "canary":
        cn = fac.canary
        if b.get("action") == "start":
            return cn.start(c, bool(b.get("regression", False)))
        if b.get("action") == "reset":
            if cn.status in ("upgrading", "soaking", "rolling back"):
                raise ValueError("wait until the rollout finishes")
            cn.status, cn.versions, cn.detail = "idle", {}, ""
            c.backend.node_fault_mult.clear()
            c.backend.node_slow.clear()
            return "canary reset"
        raise ValueError("action must be start or reset")
    if cmd == "cost":
        if "gpu_price_hr" in b:
            fac.cost.gpu_price_hr = _num(b, "gpu_price_hr", 0, 100)
        if "energy_price" in b:
            fac.cost.energy_price = _num(b, "energy_price", 0, 5)
        return "prices updated"
    if cmd == "flag":
        key, on = b["key"], bool(b["on"])
        if key == "auto_cordon":
            c.sup.auto_cordon = on
        elif key == "auto_retire":
            fac.auto_retire = on
        else:
            raise KeyError(key)
        return f"{key} {'on' if on else 'off'}"
    raise ValueError(f"unknown command {cmd!r}")


def replay_at(s: LiveSession, t: float) -> dict:
    with s.lock:
        c = s.ctrl
        hist = c.history
        if not hist:
            return {"t": 0, "map": [], "events": []}
        h = min(hist, key=lambda x: abs(x["t"] - t))
        ev = [e for e in c.events if h["t"] - 300 <= e["t"] <= h["t"] + 60][-60:]
        return {"t": h["t"], "clock": fmt_time(h["t"]), "map": h.get("map", []), "util": h["util"],
                "ip95": h["interactive_p95"], "lw": h["long_wait"], "used": h["used"], "events": ev,
                "range": [hist[0]["t"], hist[-1]["t"]], "markers": c.markers}


def prometheus(s: LiveSession) -> str:
    with s.lock:
        c = s.ctrl
        k = c.kpis()
        cost = c.facility.cost.last
        lines = []

        def g(name, help_, value, labels=""):
            lines.append(f"# HELP gpusched_{name} {help_}")
            lines.append(f"# TYPE gpusched_{name} gauge")
            lines.append(f"gpusched_{name}{labels} {value}")

        g("sim_time_seconds", "Controller clock", c.now)
        g("utilization_percent", "GPU allocation now", k["util_now"])
        g("interactive_p95_wait_seconds", "Interactive p95 wait", k["interactive_p95"])
        g("long_max_wait_seconds", "Longest long-running wait", k["long_wait"])
        g("preemptions_per_hour", "Preemptions and failures per hour", k["preempt_per_h"])
        g("lost_gpu_hours", "Work lost to preemption/failure", k["lost_gpu_h"])
        g("burn_rate_dollars_per_hour", "Cost burn rate", cost.get("burn_hr", 0))
        g("facility_power_kw", "Facility power", cost.get("facility_kw", 0))
        lines.append("# HELP gpusched_queue_length Queued jobs per class\n# TYPE gpusched_queue_length gauge")
        for cls in CLASSES:
            lines.append(f'gpusched_queue_length{{class="{cls}"}} {k["queued"][cls]}')
        lines.append("# HELP gpusched_gpu_utilization_percent Per-GPU utilisation\n# TYPE gpusched_gpu_utilization_percent gauge")
        lines.append("# HELP gpusched_gpu_temperature_celsius Per-GPU temperature\n# TYPE gpusched_gpu_temperature_celsius gauge")
        for n, spec in enumerate(c.cluster.specs):
            for gg in range(spec.gpus):
                lab = f'{{node="n{n}",gpu="{gg}"}}'
                lines.append(f"gpusched_gpu_utilization_percent{lab} {c.backend.util[n][gg]:.1f}")
                lines.append(f"gpusched_gpu_temperature_celsius{lab} {c.backend.temp[n][gg]:.1f}")
        lines.append(f"gpusched_alerts_active {len(c.facility.active)}")
        return "\n".join(lines) + "\n"


def make_handler(session: LiveSession):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: Optional[dict] = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200, extra=None):
            self._send(code, json.dumps(obj, default=str).encode(), "application/json", extra)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(u.query).items()}
            path = u.path
            try:
                if path in ("/", "/index.html"):
                    return self._static("index.html")
                if path.startswith("/static/"):
                    return self._static(path[len("/static/"):])
                if path == "/api/modules":
                    return self._json(modules.registry())
                if path.startswith("/api/model/"):
                    _, _, _, mid, sec = path.split("/")[:5]
                    return self._json(modules.run_section(mid, sec, q))
                if path == "/api/state":
                    return self._json(session.state(int(q.get("since", -1)), q.get("hist", "1") == "1"))
                if path == "/api/replay":
                    return self._json(replay_at(session, float(q.get("t", 0))))
                if path == "/api/report":
                    with session.lock:
                        text = session.ctrl.facility.report()
                    return self._send(200, text.encode(), "text/markdown; charset=utf-8",
                                      {"Content-Disposition": 'attachment; filename="gpu-cluster-report.md"'} if q.get("download") else None)
                if path == "/api/audit":
                    with session.lock:
                        ev = [e for e in session.ctrl.events
                              if e["src"].split(" ")[0] in ("operator", "supervisor", "alerts", "canary", "autoscaler",
                                                            "chaos", "maintenance", "cloud-burst", "node", "environment")]
                    body = "\n".join(json.dumps(e) for e in ev) + "\n"
                    return self._send(200, body.encode(), "application/x-ndjson",
                                      {"Content-Disposition": 'attachment; filename="audit-log.jsonl"'})
                if path == "/api/dump":
                    with session.lock:
                        d = session.ctrl.to_dict()
                    return self._json(d, extra={"Content-Disposition": 'attachment; filename="gpusched-dump.json"'})
                if path == "/metrics":
                    return self._send(200, prometheus(session).encode(), "text/plain; version=0.0.4")
                self._json({"error": "not found"}, 404)
            except (KeyError, ValueError, StopIteration) as e:
                self._json({"error": f"bad request: {e}"}, 400)

        def do_POST(self):
            u = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > 50_000_000:
                    return self._json({"error": "too large"}, 413)
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json({"error": "invalid JSON"}, 400)
            if u.path == "/api/cmd":
                return self._json(session.command(body))
            if u.path == "/api/restore":
                if session.real:
                    return self._json({"ok": False, "msg": "restore is only available in the simulator"})
                try:
                    with session.lock:
                        session.env.ctrl = LiveController.from_dict(body)
                        session.env._script = []
                    return self._json({"ok": True, "msg": "state restored"})
                except (KeyError, ValueError, TypeError) as e:
                    return self._json({"ok": False, "msg": f"cannot restore: {e}"})
            self._json({"error": "not found"}, 404)

        def _static(self, rel: str):
            full = os.path.normpath(os.path.join(STATIC, rel))
            if not full.startswith(STATIC) or not os.path.isfile(full):
                return self._json({"error": "not found"}, 404)
            with open(full, "rb") as f:
                data = f.read()
            ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript",):
                ctype += "; charset=utf-8"
            self._send(200, data, ctype)

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8050, scenario: str = "Steady mix", backend=None,
          allow_commands: bool = False, open_browser: bool = True) -> None:
    session = LiveSession(scenario, backend, allow_commands)
    srv = ThreadingHTTPServer((host, port), make_handler(session))
    url = f"http://{host}:{srv.server_address[1]}/"
    kind = "simulated cluster" if backend is None else f"{backend.name} backend" + (" [dry run]" if getattr(backend, "dry_run", False) else "")
    print(f"GPU Cluster & Parallel OS Control Dashboard — {kind}\n  {url}\n  Ctrl+C to stop")
    if open_browser:
        import webbrowser

        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
