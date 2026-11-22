"""Execution backends.

The controller talks to GPUs only through the `Backend` interface, so the same agent
hierarchy can drive the local simulator (`SimBackend`) or, later, a real cluster
(e.g. a backend that shells out to `nvidia-smi` / the Kubernetes API).

`SimBackend` is a local simulation environment: fake GPUs with telemetry
(utilisation, memory, temperature, power, ECC counters), placement-dependent speed
(crossing NVLink domains, nodes or racks slows a job down), stragglers, fault
injection, power capping, fan curves with thermal throttling, a storage I/O model
and a confidential-computing (TEE) overhead.

Every facility effect defaults to "neutral" (full power cap, balanced fans that keep
GPUs below the throttle point, storage fast enough for the default workload, TEE off),
so the scheduling results are unchanged unless you turn a knob.
"""
from __future__ import annotations

import math
import random
from typing import Protocol

from ..model import ClusterConfig, Cluster, NodeSpec
from ..placement import domains_spanned
from .jobs import LiveJob


class Backend(Protocol):
    name: str
    specs: list[NodeSpec]

    def launch(self, job: LiveJob, now: float) -> None: ...
    def stop(self, job: LiveJob) -> None: ...
    def checkpoint(self, job: LiveJob, now: float, cost: float) -> None: ...
    def tick(self, now: float, dt: float) -> list[tuple]: ...
    def healthy(self, node: int, gpu: int) -> bool: ...
    def telemetry(self, node: int, gpu: int) -> dict: ...


MEM_GB = {"interactive": 18.0, "batch": 46.0, "long": 72.0}
UTIL_BASE = {"interactive": 45, "batch": 88, "long": 95}

# H100 SXM-class reference numbers (used for power, benchmark and efficiency figures).
TDP_MAX = 700.0  # W
IDLE_W = 70.0  # W, allocated-but-idle / free GPU
PEAK_TFLOPS = 989.0  # dense BF16
HBM_BW = 3350.0  # GB/s
# Fan curves: (temperature offset in °C, cooling power as a fraction of IT power).
FAN_CURVES = {"quiet": (10.0, 0.02), "balanced": (0.0, 0.05), "performance": (-8.0, 0.10)}
# Dataset read bandwidth each GPU needs to stay fed (GB/s).
IO_DEMAND = {"interactive": 0.05, "batch": 1.0, "long": 0.5}
ECC_UNCORRECTABLE_AT = 2000.0
VOLTAGE_KNEE = 0.5  # below ~50% of TDP the voltage cannot drop further


def power_perf(cap: float) -> float:
    """Relative speed under a power cap.

    Above the knee, clock ~ cube root of dynamic power (P ∝ f·V², V ∝ f). Below it the
    voltage is at its floor, so clock falls linearly with power.
    """
    cap = min(max(cap, IDLE_W + 1), TDP_MAX)
    knee = IDLE_W + VOLTAGE_KNEE * (TDP_MAX - IDLE_W)
    if cap >= knee:
        return ((cap - IDLE_W) / (TDP_MAX - IDLE_W)) ** (1 / 3)
    return VOLTAGE_KNEE ** (1 / 3) * (cap - IDLE_W) / (knee - IDLE_W)  # correctable-error count at which a degrading HBM stack fails


class SimBackend:
    """Simulated GPUs. Events returned by tick():
    ("finished", job_id) · ("gpu_fault", node, gpu, job_id|None, reason) · ("repaired", node, gpu)
    """

    name = "simulator"

    def __init__(self, cfg: ClusterConfig, seed: int = 7, gpu_mem_gb: float = 80.0):
        self.cfg = cfg
        self.specs = Cluster.build(cfg).specs
        self.rng = random.Random(seed)
        self.gpu_mem_gb = gpu_mem_gb
        n, g = cfg.nodes, cfg.gpus_per_node
        grid = lambda v: [[v] * g for _ in range(n)]  # noqa: E731
        self.fault = grid(False)
        self.repair_at = grid(0.0)
        self.slow = grid(1.0)
        self.util = grid(0.0)
        self.mem = grid(0.0)
        self.temp = grid(34.0)
        self.power = grid(IDLE_W)
        self.throttled = grid(False)
        self.spike_until = grid(0.0)
        self.ecc = grid(0.0)  # correctable ECC errors
        self.degrade_since = grid(-1.0)  # HBM degradation start time (-1 = healthy)
        self.tasks: dict[str, LiveJob] = {}
        self.io_factor = [1.0] * n
        # Environment knobs (editable in the dashboards).
        self.fault_rate = 0.0  # GPU faults per GPU per 1000 sim-hours
        self.repair_time = 900.0
        self.penalty_domain = 0.05  # a pod spans several NVLink domains
        self.penalty_node = 0.10  # pods on several nodes (network instead of NVLink)
        self.penalty_rack = 0.15  # pods in several racks (crosses the spine)
        self.tdp_cap = TDP_MAX  # W per GPU
        self.fan = "balanced"
        self.throttle_temp, self.throttle_release, self.throttle_factor = 87.0, 82.0, 0.7
        self.nvme_hit, self.nvme_bw, self.net_bw = 0.8, 28.0, 12.5  # cache hit ratio, GB/s per node
        self.tee = False
        self.ckpt_mode = "sync"  # or "async": stage to host RAM, flush in the background
        self.node_fault_mult: dict[int, float] = {}  # e.g. a bad driver on canary nodes
        self.node_slow: dict[int, float] = {}

    # --- speed model ---------------------------------------------------
    def power_factor(self) -> float:
        return power_perf(self.tdp_cap)

    def io_bandwidth(self) -> float:
        """Effective read bandwidth per node when a fraction nvme_hit is served from the local cache."""
        h = min(1.0, max(0.0, self.nvme_hit))
        return 1.0 / (h / self.nvme_bw + (1 - h) / max(0.01, self.net_bw))

    def placement_speed(self, job: LiveJob) -> float:
        if not job.placement:  # e.g. burst to the cloud
            return 1.0
        nodes = {n for n, _ in job.placement}
        speed = 1.0
        if any(domains_spanned(self.specs[n], g) > 1 for n, g in job.placement):
            speed *= 1 - self.penalty_domain
        if len(nodes) > 1:
            speed *= 1 - self.penalty_node
        if len({self.specs[n].rack for n in nodes}) > 1:
            speed *= 1 - self.penalty_rack
        slowest = min(self.slow[n][g] for n, gs in job.placement for g in gs)
        return speed * slowest

    def job_speed(self, job: LiveJob) -> float:
        speed = self.placement_speed(job)
        if self.tee:
            speed *= 0.97 * (0.95 if len({n for n, _ in job.placement}) > 1 else 1.0)
        if not job.placement:
            return speed
        speed *= self.power_factor()
        if any(self.throttled[n][g] for n, gs in job.placement for g in gs):
            speed *= self.throttle_factor
        nodes = {n for n, _ in job.placement}
        speed *= min(self.node_slow.get(n, 1.0) for n in nodes)
        speed *= min(self.io_factor[n] for n in nodes)
        return speed

    # --- Backend interface ---------------------------------------------
    def launch(self, job: LiveJob, now: float) -> None:
        for n, gs in job.placement:
            for g in gs:
                if self.fault[n][g]:
                    raise RuntimeError(f"launch on faulty GPU n{n}/{g}")
        self.tasks[job.id] = job
        self._update_io()
        job.speed = self.job_speed(job)

    def stop(self, job: LiveJob, graceful: bool = False) -> None:
        self.tasks.pop(job.id, None)

    def checkpoint(self, job: LiveJob, now: float, cost: float) -> None:
        job.ckpt_progress = job.progress
        job.last_ckpt = now
        # Async checkpoints stage state in host RAM: the job pauses for ~15% of the sync cost.
        job.ckpt_until = now + (0.15 * cost if self.ckpt_mode == "async" else cost)

    def healthy(self, node: int, gpu: int) -> bool:
        return not self.fault[node][gpu]

    def telemetry(self, node: int, gpu: int) -> dict:
        return {"util": self.util[node][gpu], "mem_gb": self.mem[node][gpu], "temp_c": self.temp[node][gpu],
                "power_w": self.power[node][gpu], "fault": self.fault[node][gpu], "slow": self.slow[node][gpu],
                "throttled": self.throttled[node][gpu], "ecc": self.ecc[node][gpu],
                "degrading": self.degrade_since[node][gpu] >= 0}

    def _update_io(self) -> None:
        demand = [0.0] * len(self.specs)
        for job in self.tasks.values():
            for n, gs in job.placement:
                demand[n] += IO_DEMAND[job.cls] * len(gs)
        bw = self.io_bandwidth()
        self.io_factor = [min(1.0, bw / d) if d > 0 else 1.0 for d in demand]

    def tick(self, now: float, dt: float) -> list[tuple]:
        events: list[tuple] = []
        end = now + dt
        busy = {}
        self._update_io()
        for job in list(self.tasks.values()):
            job.speed = self.job_speed(job)
            stall = max(0.0, min(dt, job.ckpt_until - now))
            job.progress += (dt - stall) * job.speed
            job.attained += dt * job.total_gpus
            active = stall < dt
            for n, gs in job.placement:
                for g in gs:
                    busy[(n, g)] = (job, active)
            if job.progress >= job.work:
                events.append(("finished", job.id))
        # Faults, ECC and repairs.
        owners = {k: v[0].id for k, v in busy.items()}
        for n, spec in enumerate(self.specs):
            p_fault = self.fault_rate * self.node_fault_mult.get(n, 1.0) / 1000.0 * dt / 3600.0
            for g in range(spec.gpus):
                if self.fault[n][g]:
                    if end >= self.repair_at[n][g]:
                        self.fault[n][g] = False
                        self.ecc[n][g] = 0.0
                        self.degrade_since[n][g] = -1.0
                        events.append(("repaired", n, g))
                    continue
                if self.degrade_since[n][g] >= 0:  # degrading HBM: error rate grows exponentially
                    age_h = (end - self.degrade_since[n][g]) / 3600.0
                    rate = 40.0 * math.exp(age_h / 1.5)  # errors per hour
                    self.ecc[n][g] += rate * dt / 3600.0 * (0.7 + 0.6 * self.rng.random())
                if self.ecc[n][g] >= ECC_UNCORRECTABLE_AT:
                    self._fail(n, g, end)
                    events.append(("gpu_fault", n, g, owners.get((n, g)), "uncorrectable ECC (HBM)"))
                elif p_fault and self.rng.random() < p_fault:
                    self._fail(n, g, end)
                    events.append(("gpu_fault", n, g, owners.get((n, g)), "Xid error"))
        self._telemetry(busy, dt, end)
        return events

    def _fail(self, n: int, g: int, now: float) -> None:
        self.fault[n][g] = True
        self.repair_at[n][g] = now + self.repair_time

    def _telemetry(self, busy: dict, dt: float, now: float) -> None:
        r = self.rng
        a = min(1.0, dt / 30.0)  # thermal smoothing
        cap = min(self.tdp_cap, TDP_MAX)
        offset = FAN_CURVES.get(self.fan, (0.0, 0.05))[0]
        for n, spec in enumerate(self.specs):
            for g in range(spec.gpus):
                if self.fault[n][g]:
                    util, mem, power = 0.0, 0.0, 0.0
                elif (n, g) in busy:
                    job, active = busy[(n, g)]
                    util = (UTIL_BASE[job.cls] if active else 20) * self.slow[n][g] + r.uniform(-6, 4)
                    if self.throttled[n][g]:
                        util *= self.throttle_factor
                    mem = MEM_GB[job.cls] * (0.9 + 0.1 * r.random())
                    util = max(0.0, min(100.0, util))
                    power = IDLE_W + (cap - IDLE_W) * util / 100.0
                else:
                    util, mem, power = 0.0, 0.0, IDLE_W * 0.85
                self.util[n][g] = util
                self.mem[n][g] = min(self.gpu_mem_gb, mem)
                self.power[n][g] = power
                spike = 25.0 if now < self.spike_until[n][g] else 0.0
                target_t = 25.0 + 0.075 * power + offset + spike
                self.temp[n][g] += (target_t - self.temp[n][g]) * a
                if self.temp[n][g] >= self.throttle_temp:
                    self.throttled[n][g] = True
                elif self.temp[n][g] <= self.throttle_release:
                    self.throttled[n][g] = False

    # --- environment controls ------------------------------------------
    def inject_fault(self, node: int, gpu: int, now: float) -> None:
        self._fail(node, gpu, now)

    def repair(self, node: int, gpu: int) -> None:
        self.fault[node][gpu] = False
        self.ecc[node][gpu] = 0.0
        self.degrade_since[node][gpu] = -1.0

    def set_slow(self, node: int, gpu: int, factor: float) -> None:
        self.slow[node][gpu] = factor
        for job in self.tasks.values():
            job.speed = self.job_speed(job)

    def thermal_spike(self, node: int, gpu: int, now: float, duration: float = 300.0) -> None:
        self.spike_until[node][gpu] = now + duration

    def start_degradation(self, node: int, gpu: int, now: float) -> None:
        self.degrade_since[node][gpu] = now

    def to_dict(self) -> dict:
        return {"fault": self.fault, "repair_at": self.repair_at, "slow": self.slow,
                "fault_rate": self.fault_rate, "repair_time": self.repair_time,
                "penalties": [self.penalty_domain, self.penalty_node, self.penalty_rack],
                "facility": {"tdp_cap": self.tdp_cap, "fan": self.fan, "nvme_hit": self.nvme_hit,
                             "nvme_bw": self.nvme_bw, "net_bw": self.net_bw, "tee": self.tee,
                             "ckpt_mode": self.ckpt_mode, "ecc": self.ecc, "degrade_since": self.degrade_since,
                             "spike_until": self.spike_until,
                             "node_fault_mult": {str(k): v for k, v in self.node_fault_mult.items()},
                             "node_slow": {str(k): v for k, v in self.node_slow.items()}}}

    def load(self, d: dict) -> None:
        self.fault = d["fault"]
        self.repair_at = d["repair_at"]
        self.slow = d["slow"]
        self.fault_rate = d.get("fault_rate", 0.0)
        self.repair_time = d.get("repair_time", 900.0)
        self.penalty_domain, self.penalty_node, self.penalty_rack = d.get("penalties", [0.05, 0.10, 0.15])
        f = d.get("facility", {})
        for key in ("tdp_cap", "fan", "nvme_hit", "nvme_bw", "net_bw", "tee", "ckpt_mode", "ecc",
                    "degrade_since", "spike_until"):
            if key in f:
                setattr(self, key, f[key])
        self.node_fault_mult = {int(k): v for k, v in f.get("node_fault_mult", {}).items()}
        self.node_slow = {int(k): v for k, v in f.get("node_slow", {}).items()}
