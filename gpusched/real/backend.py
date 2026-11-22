"""RealBackend: drive real GPUs (local and/or remote nodes) through the same Backend interface
as the simulator, so the agent hierarchy, dashboards and operator controls work unchanged.

    from gpusched.real import RealBackend, LocalNode, RemoteNode
    from gpusched.live import LiveController

    be = RealBackend([LocalNode("gpu-box-1")])                      # this machine, real GPUs
    be = RealBackend([RemoteNode("http://10.0.0.5:7070", "SECRET"),  # cluster of node daemons
                      RemoteNode("http://10.0.0.6:7070", "SECRET")])
    be = RealBackend([LocalNode(dry_run_gpus=4)])                   # no GPUs: real processes, fake telemetry
    ctrl = LiveController.for_backend(be)

Mapping of the Backend calls:
    launch      one process per pod, CUDA_VISIBLE_DEVICES = the pod's GPUs (rank/world in env)
    stop        kill (preempt, kill) or graceful stop: the job checkpoints, then exits (interrupt, drain)
    checkpoint  asks the job to write a checkpoint (file protocol, see demo_job.py)
    tick        polls processes (progress, exit codes) and nvidia-smi (util, VRAM, temp, power, ECC, throttling)
Events: ("finished", id) · ("job_failed", id, reason) · ("gpu_fault", n, g, id, reason)

What the simulator can do but real hardware cannot (thermal spikes, stragglers, HBM
degradation) raises NotImplementedError; marking a GPU faulty is an administrative flag.
"""
from __future__ import annotations

import time
from typing import Optional

from ..model import NodeSpec
from .node import STOPPED

UNSUPPORTED = "not possible on real hardware (simulator only)"


class RealBackend:
    name = "real"

    def __init__(self, nodes: list, poll_interval: float = 1.0, nodes_per_rack: int = 4):
        if not nodes:
            raise ValueError("at least one node is required")
        self.nodes = nodes
        self.poll_interval = poll_interval
        infos = [n.info() for n in nodes]
        counts = {len(i["gpus"]) for i in infos}
        if len(counts) != 1 or 0 in counts:
            raise ValueError(f"every node must have the same, non-zero number of GPUs (got {sorted(counts)})")
        g = counts.pop()
        self.infos = infos
        self.dry_run = all(i.get("dry_run") for i in infos)
        self.specs = [NodeSpec(f"n{k}", g, tuple(tuple(d) for d in i["domains"]) or ((tuple(range(g))),),
                               k // nodes_per_rack) for k, i in enumerate(infos)]
        n = len(nodes)
        grid = lambda v: [[v] * g for _ in range(n)]  # noqa: E731
        self.fault, self.repair_at, self.slow = grid(False), grid(float("inf")), grid(1.0)
        self.util, self.mem, self.temp, self.power = grid(0.0), grid(0.0), grid(30.0), grid(0.0)
        self.throttled, self.ecc, self.ecc_unc = grid(False), grid(0.0), grid(0.0)
        self.spike_until, self.degrade_since = grid(0.0), grid(-1.0)
        self.tdp_cap = max((x["power_limit_w"] for i in infos for x in i["gpus"]), default=700.0)
        # Attributes the facility layer reads; real hardware reports these itself.
        self.fan, self.tee, self.ckpt_mode = "balanced", False, "sync"
        self.nvme_hit, self.nvme_bw, self.net_bw = 0.0, 0.0, 0.0
        self.fault_rate, self.repair_time = 0.0, 900.0
        self.penalty_domain = self.penalty_node = self.penalty_rack = 0.0
        self.node_fault_mult: dict = {}
        self.node_slow: dict = {}
        self.io_factor = [1.0] * n
        self.throttle_factor = 1.0
        self.tasks: dict = {}
        self.draining: dict = {}  # job id -> nodes still shutting down gracefully
        self.pending: list = []
        self._last_poll = 0.0

    # --- model hooks used by the facility layer ---------------------------------
    def power_factor(self) -> float:
        return 1.0

    def io_bandwidth(self) -> float:
        return 0.0

    def placement_speed(self, job) -> float:
        return 1.0

    def job_speed(self, job) -> float:
        return 1.0

    # --- Backend interface ----------------------------------------------------
    def launch(self, job, now: float) -> None:
        if job.id in self.draining:  # restarted before the old process finished stopping
            for k in self.draining.pop(job.id):
                self.nodes[k].forget(job.id)
        resume = job.progress > 0 or job.ckpt_progress > 0
        try:
            for pod, (n, gpus) in enumerate(job.placement):
                self.nodes[n].launch(job.id, pod, list(gpus), job.work, getattr(job, "command", ""), resume,
                                     len(job.placement))
        except Exception as e:  # noqa: BLE001 - surface as a job failure, keep the controller running
            self.pending.append(("job_failed", job.id, f"launch failed: {e}"))
        job.speed = 1.0
        self.tasks[job.id] = job

    def stop(self, job, graceful: bool = False) -> None:
        self.tasks.pop(job.id, None)
        nodes = sorted({n for n, _ in job.placement})
        for k in nodes:
            try:
                self.nodes[k].stop(job.id, graceful)
                if not graceful:
                    self.nodes[k].forget(job.id)
            except Exception:  # noqa: BLE001 - node unreachable: nothing more we can do here
                pass
        if graceful and nodes:
            self.draining[job.id] = nodes

    def checkpoint(self, job, now: float, cost: float) -> None:
        for k in sorted({n for n, _ in job.placement}):
            self.nodes[k].checkpoint(job.id)
        job.last_ckpt = now  # ckpt_progress is updated when the job reports it

    def healthy(self, node: int, gpu: int) -> bool:
        return not self.fault[node][gpu]

    def telemetry(self, node: int, gpu: int) -> dict:
        return {"util": self.util[node][gpu], "mem_gb": self.mem[node][gpu], "temp_c": self.temp[node][gpu],
                "power_w": self.power[node][gpu], "fault": self.fault[node][gpu], "slow": 1.0,
                "throttled": self.throttled[node][gpu], "ecc": self.ecc[node][gpu], "degrading": False}

    def tick(self, now: float, dt: float) -> list[tuple]:
        events, self.pending = self.pending, []
        for job in self.tasks.values():
            job.attained += dt * job.total_gpus
        if time.monotonic() - self._last_poll < self.poll_interval:
            return events
        self._last_poll = time.monotonic()
        polls: list[Optional[dict]] = []
        for k, node in enumerate(self.nodes):
            try:
                polls.append(node.poll())
            except Exception:  # noqa: BLE001 - node unreachable: all its GPUs are unhealthy
                polls.append(None)
                for g in range(self.specs[k].gpus):
                    if not self.fault[k][g]:
                        self.fault[k][g] = True
                        events.append(("gpu_fault", k, g, self._owner(k, g), "node unreachable"))
        for k, p in enumerate(polls):
            if p is None:
                continue
            seen = set()
            for t in p["gpus"]:
                g = int(t["index"])
                if g >= self.specs[k].gpus:
                    continue
                seen.add(g)
                self.util[k][g], self.mem[k][g], self.temp[k][g] = t["util"], t["mem_gb"], t["temp_c"]
                self.power[k][g], self.throttled[k][g], self.ecc[k][g] = t["power_w"], t["throttled"], t["ecc"]
                if t["ecc_uncorrected"] > self.ecc_unc[k][g] and not self.fault[k][g]:
                    self.fault[k][g] = True
                    events.append(("gpu_fault", k, g, self._owner(k, g), "uncorrectable ECC (nvidia-smi)"))
                self.ecc_unc[k][g] = t["ecc_uncorrected"]
            for g in range(self.specs[k].gpus):
                if g not in seen and not self.fault[k][g]:
                    self.fault[k][g] = True
                    events.append(("gpu_fault", k, g, self._owner(k, g), "GPU missing from nvidia-smi"))
        # Job progress and exits.
        for job in list(self.tasks.values()):
            pods = []
            for pod, (n, _) in enumerate(job.placement):
                p = polls[n]
                st = p["jobs"].get(f"{job.id}/{pod}") if p else None
                if st:
                    pods.append(st)
            if not pods:
                continue
            job.progress = max(job.progress, min(s["progress"] for s in pods) * job.work)
            job.ckpt_progress = max(job.ckpt_progress, min(s["ckpt"] for s in pods) * job.work)
            if all(not s["running"] for s in pods):
                codes = {s["code"] for s in pods}
                if codes == {0}:
                    job.progress = job.work
                    events.append(("finished", job.id))
                elif not any(s["stopping"] for s in pods):
                    events.append(("job_failed", job.id, f"exit code(s) {sorted(c for c in codes if c is not None)}"))
        # Graceful stops that have completed.
        for jid, nodes in list(self.draining.items()):
            done = True
            for k in nodes:
                p = polls[k]
                if p and any(key.startswith(jid + "/") and s["running"] for key, s in p["jobs"].items()):
                    done = False
            if done:
                for k in nodes:
                    try:
                        self.nodes[k].forget(jid)
                    except Exception:  # noqa: BLE001
                        pass
                del self.draining[jid]
        return events

    def _owner(self, n: int, g: int) -> Optional[str]:
        for job in self.tasks.values():
            if any(m == n and g in gs for m, gs in job.placement):
                return job.id
        return None

    # --- operator controls ------------------------------------------------------
    def inject_fault(self, node: int, gpu: int, now: float) -> None:
        """Administrative: take the GPU out of service until it is repaired by the operator."""
        self.fault[node][gpu] = True
        self.repair_at[node][gpu] = float("inf")

    def repair(self, node: int, gpu: int) -> None:
        self.fault[node][gpu] = False

    def set_slow(self, node, gpu, factor):
        raise NotImplementedError(UNSUPPORTED)

    def thermal_spike(self, node, gpu, now, duration=300.0):
        raise NotImplementedError(UNSUPPORTED)

    def start_degradation(self, node, gpu, now):
        raise NotImplementedError(UNSUPPORTED)

    def set_power_limit(self, watts: float) -> list[str]:
        """Apply a power cap with `nvidia-smi -pl` on every node (needs admin/root on the node)."""
        out = []
        for node in self.nodes:
            out += node.set_power_limit(watts)
        self.tdp_cap = watts
        return out

    def to_dict(self) -> dict:
        return {"real": True, "fault": self.fault, "nodes": [i["name"] for i in self.infos]}

    def load(self, d: dict) -> None:
        if "fault" in d and len(d["fault"]) == len(self.fault):
            self.fault = d["fault"]
