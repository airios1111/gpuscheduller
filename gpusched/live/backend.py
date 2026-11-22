"""Execution backends.

The controller talks to GPUs only through the `Backend` interface, so the same agent
hierarchy can drive the local simulator (`SimBackend`) or, later, a real cluster
(e.g. a backend that shells out to `nvidia-smi` / the Kubernetes API).

`SimBackend` is a local simulation environment: fake GPUs with telemetry
(utilisation, memory, temperature, power), placement-dependent speed (crossing
NVLink domains, nodes or racks slows a job down), stragglers, and fault injection.
"""
from __future__ import annotations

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


class SimBackend:
    """Simulated GPUs. Events returned by tick():
    ("finished", job_id) · ("gpu_fault", node, gpu, job_id|None) · ("repaired", node, gpu)
    """

    name = "simulator"

    def __init__(self, cfg: ClusterConfig, seed: int = 7, gpu_mem_gb: float = 80.0):
        self.cfg = cfg
        self.specs = Cluster.build(cfg).specs
        self.rng = random.Random(seed)
        self.gpu_mem_gb = gpu_mem_gb
        n, g = cfg.nodes, cfg.gpus_per_node
        self.fault = [[False] * g for _ in range(n)]
        self.repair_at = [[0.0] * g for _ in range(n)]
        self.slow = [[1.0] * g for _ in range(n)]
        self.util = [[0.0] * g for _ in range(n)]
        self.mem = [[0.0] * g for _ in range(n)]
        self.temp = [[34.0] * g for _ in range(n)]
        self.power = [[60.0] * g for _ in range(n)]
        self.tasks: dict[str, LiveJob] = {}
        # Environment knobs (editable in the dashboard).
        self.fault_rate = 0.0  # GPU faults per GPU per 1000 sim-hours
        self.repair_time = 900.0
        self.penalty_domain = 0.05  # a pod spans several NVLink domains
        self.penalty_node = 0.10  # pods on several nodes (network instead of NVLink)
        self.penalty_rack = 0.15  # pods in several racks (crosses the spine)

    # --- placement-dependent speed -------------------------------------
    def placement_speed(self, job: LiveJob) -> float:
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

    # --- Backend interface ---------------------------------------------
    def launch(self, job: LiveJob, now: float) -> None:
        for n, gs in job.placement:
            for g in gs:
                if self.fault[n][g]:
                    raise RuntimeError(f"launch on faulty GPU n{n}/{g}")
        job.speed = self.placement_speed(job)
        self.tasks[job.id] = job

    def stop(self, job: LiveJob) -> None:
        self.tasks.pop(job.id, None)

    def checkpoint(self, job: LiveJob, now: float, cost: float) -> None:
        job.ckpt_progress = job.progress
        job.last_ckpt = now
        job.ckpt_until = now + cost

    def healthy(self, node: int, gpu: int) -> bool:
        return not self.fault[node][gpu]

    def telemetry(self, node: int, gpu: int) -> dict:
        return {"util": self.util[node][gpu], "mem_gb": self.mem[node][gpu], "temp_c": self.temp[node][gpu],
                "power_w": self.power[node][gpu], "fault": self.fault[node][gpu], "slow": self.slow[node][gpu]}

    def tick(self, now: float, dt: float) -> list[tuple]:
        events: list[tuple] = []
        end = now + dt
        busy = {}
        for job in list(self.tasks.values()):
            stall = max(0.0, min(dt, job.ckpt_until - now))
            job.progress += (dt - stall) * job.speed
            job.attained += dt * job.total_gpus
            active = stall < dt
            for n, gs in job.placement:
                for g in gs:
                    busy[(n, g)] = (job, active)
            if job.progress >= job.work:
                events.append(("finished", job.id))
        # Faults and repairs.
        p_fault = self.fault_rate / 1000.0 * dt / 3600.0
        owners = {k: v[0].id for k, v in busy.items()}
        for n, spec in enumerate(self.specs):
            for g in range(spec.gpus):
                if self.fault[n][g]:
                    if end >= self.repair_at[n][g]:
                        self.fault[n][g] = False
                        events.append(("repaired", n, g))
                elif p_fault and self.rng.random() < p_fault:
                    self.fault[n][g] = True
                    self.repair_at[n][g] = end + self.repair_time
                    events.append(("gpu_fault", n, g, owners.get((n, g))))
        self._telemetry(busy, dt)
        return events

    def _telemetry(self, busy: dict, dt: float) -> None:
        r = self.rng
        a = min(1.0, dt / 30.0)  # thermal smoothing
        for n, spec in enumerate(self.specs):
            for g in range(spec.gpus):
                if self.fault[n][g]:
                    util, mem = 0.0, 0.0
                elif (n, g) in busy:
                    job, active = busy[(n, g)]
                    base = {"interactive": 45, "batch": 88, "long": 95}[job.cls]
                    util = (base if active else 20) * self.slow[n][g] + r.uniform(-6, 4)
                    mem = MEM_GB[job.cls] * (0.9 + 0.1 * r.random())
                else:
                    util, mem = 0.0, 0.0
                util = max(0.0, min(100.0, util))
                self.util[n][g] = util
                self.mem[n][g] = min(self.gpu_mem_gb, mem)
                target_t = 33 + 0.48 * util
                self.temp[n][g] += (target_t - self.temp[n][g]) * a
                self.power[n][g] = 60 + 3.4 * util

    # --- environment controls ------------------------------------------
    def inject_fault(self, node: int, gpu: int, now: float) -> None:
        self.fault[node][gpu] = True
        self.repair_at[node][gpu] = now + self.repair_time

    def repair(self, node: int, gpu: int) -> None:
        self.fault[node][gpu] = False

    def set_slow(self, node: int, gpu: int, factor: float) -> None:
        self.slow[node][gpu] = factor
        for job in self.tasks.values():
            job.speed = self.placement_speed(job)

    def to_dict(self) -> dict:
        return {"fault": self.fault, "repair_at": self.repair_at, "slow": self.slow,
                "fault_rate": self.fault_rate, "repair_time": self.repair_time,
                "penalties": [self.penalty_domain, self.penalty_node, self.penalty_rack]}

    def load(self, d: dict) -> None:
        self.fault = d["fault"]
        self.repair_at = d["repair_at"]
        self.slow = d["slow"]
        self.fault_rate = d.get("fault_rate", 0.0)
        self.repair_time = d.get("repair_time", 900.0)
        self.penalty_domain, self.penalty_node, self.penalty_rack = d.get("penalties", [0.05, 0.10, 0.15])
