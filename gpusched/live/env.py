"""Local simulation environment: scenarios, a headless runner and a benchmark.

Everything runs on the local machine against SimBackend (no GPUs). Typical use:

    env = SimEnvironment("Interactive storm", seed=3)
    report = env.run(hours=6)          # dict of KPIs
    rows = benchmark(["Steady mix"], list(CONFIGS), hours=6, seeds=[1, 2])
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from ..model import ClusterConfig
from .controller import LiveController
from .jobs import CLASSES


@dataclass
class Scenario:
    name: str
    description: str
    rates: dict
    fault_rate: float = 0.0
    script: list = field(default_factory=list)  # [(sim_time, label, fn(ctrl))]
    setup: Optional[Callable] = None


def _slow_gpu(ctrl: LiveController) -> None:
    ctrl.backend.set_slow(2, 1, 0.5)
    ctrl.log("environment", "straggler", "GPU n2/1 throttled to 50% (straggler)")


SCENARIOS = {
    s.name: s
    for s in [
        Scenario("Steady mix", "Poisson arrivals of all three classes at a load near the cluster's capacity.",
                 {"interactive": 60, "batch": 12, "long": 0.5}),
        Scenario("Interactive storm", "A busy mix, then interactive arrivals x10 for one hour from t=1h. "
                 "Watch the supervisor grow the headroom and shorten the preemption wait.",
                 {"interactive": 60, "batch": 20, "long": 0.6},
                 script=[(3600, "storm begins", lambda c: c.gen.rates.__setitem__("interactive", 600)),
                         (7200, "storm ends", lambda c: c.gen.rates.__setitem__("interactive", 60))]),
        Scenario("Batch flood", "A large batch upload of 120 jobs at t=30 min on top of the normal mix.",
                 {"interactive": 40, "batch": 8, "long": 0.6},
                 script=[(1800, "batch upload x120", lambda c: c.burst("batch", 120))]),
        Scenario("Long-haul training", "Mostly long multi-node jobs; interactive users squeeze in between.",
                 {"interactive": 30, "batch": 4, "long": 1.6}),
        Scenario("Flaky hardware", "GPU faults (about 1 per 20 GPU-hours) and one straggler GPU. Faults restart "
                 "jobs from their last checkpoint; the node agents cordon nodes with 2+ faults.",
                 {"interactive": 50, "batch": 10, "long": 0.5}, fault_rate=50.0,
                 script=[(600, "straggler on n2/1", _slow_gpu)]),
    ]
}


def _baseline(c: LiveController) -> None:
    for a in c.agents.values():
        a.queue_policy, a.placement, a.optimizer, a.strict = "fifo", "binpack", False, False
    c.sup.autopilot = False
    for key, v in (("reserve", 0), ("preempt_wait", 900), ("reclaim_wait", 3600)):
        c.sup.params[key].set(v)


def _fixed(c: LiveController) -> None:
    c.sup.autopilot = False


def _policy(policy: str) -> Callable:
    def apply(c: LiveController) -> None:
        c.agents["batch"].queue_policy = policy
        c.agents["long"].queue_policy = policy
    return apply


CONFIGS: dict[str, Callable] = {
    "Baseline: FIFO + best-fit, no agents": _baseline,
    "Agents, fixed parameters": _fixed,
    "Agents + autopilot (default)": lambda c: None,
    "Agents + autopilot + Tiresias": _policy("tiresias"),
    "Agents + autopilot + Themis": _policy("themis"),
}


class SimEnvironment:
    def __init__(self, scenario: str = "Steady mix", seed: int = 1, cfg: Optional[ClusterConfig] = None,
                 config: Optional[str] = None, warm_start: bool = True):
        self.warm_start = warm_start
        self.scenario = SCENARIOS[scenario]
        self.seed = seed
        self.cfg = cfg
        self.config = config
        self.reset()

    def reset(self) -> LiveController:
        c = LiveController(self.cfg, seed=self.seed)
        sc = self.scenario
        c.gen.rates = dict(sc.rates)
        c.backend.fault_rate = sc.fault_rate
        if sc.setup:
            sc.setup(c)
        if self.config:
            CONFIGS[self.config](c)
        self._script = sorted(sc.script, key=lambda x: x[0])
        if self.warm_start:  # some work already running at t=0
            for cls, n in (("long", 2), ("batch", 8), ("interactive", 3)):
                for _ in range(n):
                    c.submit_new(cls, src="environment (warm start)")
            c.advance(1.0)
        c.log("environment", "scenario", f"scenario '{sc.name}' loaded" + (f" · config '{self.config}'" if self.config else ""))
        self.ctrl = c
        return c

    def step(self, dt: float) -> dict:
        c = self.ctrl
        end = c.now + dt
        while self._script and self._script[0][0] <= end:
            t, label, fn = self._script.pop(0)
            if t > c.now:
                c.advance(t - c.now)
            fn(c)
            c.timestamp(f"scenario: {label}")
        if end > c.now:
            c.advance(end - c.now)
        return c.kpis()

    def run(self, hours: float = 6.0, dt: float = 60.0) -> dict:
        steps = int(hours * 3600 / dt)
        for _ in range(steps):
            self.step(dt)
        return self.report()

    def report(self) -> dict:
        c = self.ctrl
        waits = {cl: [w for t, cc, w in c.starts if cc == cl] for cl in CLASSES}
        util = [h["util"] for h in c.history]

        def p95(v):
            v = sorted(v)
            return v[int(0.95 * (len(v) - 1))] if v else 0.0

        return {
            "GPU util %": sum(util) / len(util) if util else 0.0,
            "Interactive p95 wait s": p95(waits["interactive"]),
            "Interactive avg wait s": sum(waits["interactive"]) / max(1, len(waits["interactive"])),
            "Batch avg wait s": sum(waits["batch"]) / max(1, len(waits["batch"])),
            "Long max wait min": max([w for w in waits["long"]] + [j.wait(c.now) for j in c.queued("long")] + [0]) / 60,
            "Jobs done": len(c.finished),
            "Preemptions": sum(1 for x in c.interrupts if x[2] == "preempted"),
            "Lost GPU-h": sum(j.lost_work for j in c.jobs.values()) / 3600,
            "Useful GPU-h": sum(j.progress * j.total_gpus for j in c.jobs.values()) / 3600,
        }


def benchmark(scenarios: list[str], configs: list[str], hours: float = 6.0, seeds=(1,),
              progress: Optional[Callable[[str], None]] = None) -> list[dict]:
    rows = []
    for sc in scenarios:
        for cfg in configs:
            acc: dict = {}
            for seed in seeds:
                if progress:
                    progress(f"{sc} · {cfg} · seed {seed}")
                r = SimEnvironment(sc, seed=seed, config=cfg).run(hours)
                for k, v in r.items():
                    acc[k] = acc.get(k, 0.0) + v / len(seeds)
            rows.append({"Scenario": sc, "Config": cfg, **acc})
    return rows
