"""Live jobs, workload classes and the arrival generator."""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Optional

CLASSES = ("interactive", "batch", "long")
CLASS_LABELS = {"interactive": "Interactive", "batch": "Batch", "long": "Long-running"}
CLASS_COLORS = {"interactive": "#f28e2b", "batch": "#4e79a7", "long": "#59a14f"}
CLASS_PREFIX = {"interactive": "I", "batch": "B", "long": "L"}
DEFAULT_PRIORITY = {"interactive": 80, "batch": 50, "long": 30}

ACTIVE_STATES = ("queued", "running", "suspended")


@dataclass
class LiveJob:
    """A job in the live system.

    `work` is the true runtime on an ideal placement (sim seconds); `estimate` is what
    the user declared. Progress advances at the placement's speed (see SimBackend).
    """

    id: str
    cls: str
    gpus_per_pod: int
    pods: int
    work: float
    estimate: float
    priority: int
    submit: float
    state: str = "queued"  # queued | running | suspended | done | killed
    queued_since: float = 0.0
    progress: float = 0.0
    ckpt_progress: float = 0.0
    last_ckpt: float = 0.0
    ckpt_until: float = 0.0  # progress stalls until then (checkpoint being written)
    attained: float = 0.0  # GPU-seconds of service received (Tiresias)
    first_start: Optional[float] = None
    run_start: Optional[float] = None
    end: Optional[float] = None
    placement: list = field(default_factory=list)
    speed: float = 1.0
    protected: bool = False
    preemptions: int = 0
    failures: int = 0
    lost_work: float = 0.0  # GPU-seconds of progress thrown away
    note: str = ""
    location: str = "cluster"  # or "cloud" when burst to the cloud pool
    command: str = ""  # real backend only: command to run (empty = the built-in demo job)

    @property
    def total_gpus(self) -> int:
        return self.gpus_per_pod * self.pods

    @property
    def remaining(self) -> float:
        return max(0.0, self.work - self.progress)

    @property
    def est_remaining(self) -> float:
        return max(1.0, self.estimate - self.progress)

    def wait(self, now: float) -> float:
        return now - self.queued_since if self.state == "queued" else 0.0

    def checkpointing(self, now: float) -> bool:
        return self.state == "running" and now < self.ckpt_until

    def to_dict(self) -> dict:
        d = asdict(self)
        d["placement"] = [[n, list(g)] for n, g in self.placement]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "LiveJob":
        d = dict(d)
        d["placement"] = [(int(n), tuple(g)) for n, g in d.get("placement", [])]
        return cls(**d)


def _lognormal(rng: random.Random, median: float, sigma: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, median * math.exp(rng.gauss(0.0, sigma))))


def _poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


class WorkloadGenerator:
    """Poisson arrivals per workload class, plus bursts on demand.

    Rates are jobs per (sim) hour. Templates, by class:
    - interactive: 1-2 GPUs, ~1.5 min (notebooks, debugging, short inference)
    - batch:       1-8 GPUs, ~15 min (sweeps, eval, fine-tunes, data jobs)
    - long:        1-4 pods x 8 GPUs, ~4 h (pre-training / large fine-tunes, checkpointed)
    """

    DEFAULT_RATES = {"interactive": 60.0, "batch": 12.0, "long": 0.5}

    def __init__(self, seed: int = 1, gpus_per_node: int = 8, rates: Optional[dict] = None):
        self.rng = random.Random(seed)
        self.gpus_per_node = gpus_per_node
        self.rates = dict(rates or self.DEFAULT_RATES)
        self.enabled = True
        self.counter = 0
        self.estimate_error = 0.3

    def next_id(self, cls: str) -> str:
        self.counter += 1
        return f"{CLASS_PREFIX[cls]}-{self.counter:04d}"

    def make(self, cls: str, now: float, **over) -> LiveJob:
        r, gpn = self.rng, self.gpus_per_node
        if cls == "interactive":
            gpp, pods = (1 if r.random() < 0.75 else min(2, gpn)), 1
            work = _lognormal(r, 90, 0.7, 10, 900)
        elif cls == "batch":
            gpp, pods = min(gpn, r.choice([1, 1, 2, 2, 4, 4, 8])), 1
            work = _lognormal(r, 900, 0.8, 60, 7200)
        elif cls == "long":
            gpp, pods = gpn, r.choice([1, 2, 2, 4])
            work = _lognormal(r, 4 * 3600, 0.5, 1800, 12 * 3600)
        else:
            raise ValueError(f"unknown class {cls!r}")
        err = self.estimate_error
        est = work * (1 + r.uniform(-err, err)) if err > 0 else work
        fields = dict(id=self.next_id(cls), cls=cls, gpus_per_pod=gpp, pods=pods, work=round(work, 1),
                      estimate=round(max(1.0, est), 1), priority=DEFAULT_PRIORITY[cls], submit=now,
                      queued_since=now)
        fields.update(over)
        if "estimate" not in over and "work" in over:
            fields["estimate"] = over["work"]
        return LiveJob(**fields)

    def arrivals(self, now: float, dt: float) -> list[LiveJob]:
        if not self.enabled:
            return []
        out = []
        for cls in CLASSES:
            for _ in range(_poisson(self.rng, self.rates.get(cls, 0.0) * dt / 3600.0)):
                out.append(self.make(cls, now + self.rng.uniform(0, dt)))
        return out

    def to_dict(self) -> dict:
        return {"rates": self.rates, "enabled": self.enabled, "counter": self.counter,
                "estimate_error": self.estimate_error}

    def load(self, d: dict) -> None:
        self.rates = dict(d.get("rates", self.rates))
        self.enabled = bool(d.get("enabled", True))
        self.counter = int(d.get("counter", 0))
        self.estimate_error = float(d.get("estimate_error", 0.3))
