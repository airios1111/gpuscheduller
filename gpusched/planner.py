"""Workload planner: describe *what* you need to run, and the planner decides *how* to run it.

A workload description says what a job is: "fine-tune a 70B model on 0.5B tokens by hour 24",
"serve an 8B model at 40 requests/s", "twelve 1-GPU sweeps of 2 hours". The planner then:

1. **Sizes** each workload. From the model size, precision and work it derives the memory
   floor (minimum GPUs), the candidate shapes (GPU counts and pods), and the runtime for each
   shape from a scaling model (Amdahl plus an inter-node communication penalty).
2. **Allocates** with the existing discrete-event simulator. A candidate plan is a shape per
   workload, a priority order and a scheduler setting (placement policy, blocking mode).
3. **Optimises** that choice against an objective (deadlines, makespan, mean completion time or
   GPU cost). It starts from heuristic seeds (EDF, SJF, LPT, deadline-fit shapes and others),
   then improves the best seed by local search.
4. **Verifies** the winning allocation with gpusched.verify (`audited_simulate`). It also
   reports the gain over a naive allocation: minimum GPUs, submission order, first-fit and
   strict FIFO.

Time is in hours. The description format is documented in docs/workload-planner.md;
examples/workload.json is a complete example.

    python main.py --plan examples/workload.json
    python -m gpusched.planner examples/workload.json --objective makespan --right-size
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Optional

from .model import TOPOLOGIES, ClusterConfig, Job, PoolConfig
from .simulator import SchedulerConfig, simulate

# --------------------------------------------------------------------------- catalogue
@dataclass(frozen=True)
class GpuType:
    name: str
    memory_gb: float
    tflops: float  # dense BF16 tensor TFLOP/s
    hbm_tbs: float  # memory bandwidth, TB/s

    @property
    def usable_gb(self) -> float:
        """Memory left for the workload after the CUDA context, allocator slack and fragmentation."""
        return self.memory_gb * 0.92 - 1.0


GPU_TYPES = {g.name: g for g in (
    GpuType("H100-80GB", 80, 989, 3.35),
    GpuType("H200-141GB", 141, 989, 4.8),
    GpuType("B200-192GB", 192, 2250, 8.0),
    GpuType("A100-80GB", 80, 312, 2.0),
    GpuType("A100-40GB", 40, 312, 1.55),
    GpuType("L40S-48GB", 48, 362, 0.86),
    GpuType("RTX4090-24GB", 24, 165, 1.0),
)}

PRECISION_BYTES = {"fp32": 4.0, "bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "int8": 1.0, "int4": 0.5}
# Training state per parameter (bytes) and compute relative to full training (6·N·T FLOPs).
TRAIN_METHODS = {
    "full": (16.0, 1.0),    # bf16 weights + grads, fp32 master weights + Adam m, v
    "lora": (2.2, 2 / 3),   # frozen bf16 weights + adapters; no weight gradients
    "qlora": (0.7, 2 / 3),  # 4-bit frozen weights + adapters
}
OBJECTIVES = ("deadlines", "makespan", "jct", "cost")
PLANNING_KEYS = {"duration_margin", "mfu", "duration_cv", "horizon_h"}
SCHEMA_VERSION = 1  # the description format; gpusched/schema/workload-description.schema.json
SERVICE_HOURS = 1e6  # duration given to services that run for the whole plan
PLACEMENT_OPTIONS = ("binpack", "topology", "spread", "firstfit")
BLOCKING_OPTIONS = ("backfill", "skip", "strict")

_COMMON_KEYS = {"name", "kind", "priority", "deadline_h", "submit_h", "team", "after", "pool",
                "command", "image", "env"}  # the last three are only used by the exporters
_KIND_KEYS = {
    "training": {"params_b", "tokens_b", "method", "mfu", "gpu_hours", "gpus", "hours", "min_gpus", "max_gpus",
                 "parallel_fraction", "sharding", "activation_gb", "memory_gb",
                 "checkpoint_h"},  # checkpoint_h: when running, it may be checkpointed and resized
    "inference": {"params_b", "precision", "qps", "output_tokens", "replicas", "tp", "hours", "max_batch",
                  "kv_cache_gb", "latency_slo_ms", "qps_profile"},
    "batch": {"gpus", "hours", "count", "memory_gb"},
}


class SpecError(ValueError):
    """The workload description is invalid or cannot run on the described cluster."""


# --------------------------------------------------------------------------- model
@dataclass(frozen=True)
class Shape:
    """One way to run a workload: `replicas` independent jobs of `pods` x `gpus_per_pod` GPUs."""

    pods: int
    gpus_per_pod: int
    hours: Optional[float]  # None = a service that runs for the whole plan
    replicas: int = 1
    label: str = ""   # short tag shown with the shape, e.g. "tp2"
    detail: str = ""  # shown in the list of options, e.g. the scaling efficiency
    pool: str = ""    # node pool (GPU type) the shape runs on, in a mixed cluster
    bursts: tuple = ()  # services: (start_h, hours, extra replicas) for traffic peaks

    @property
    def gpus(self) -> int:
        return self.pods * self.gpus_per_pod

    @property
    def total_gpus(self) -> int:
        return self.gpus * self.replicas

    @property
    def gpu_hours(self) -> float:
        return self.total_gpus * (self.hours or 0.0)

    def describe(self) -> str:
        base = f"{self.pods} x {self.gpus_per_pod} GPUs" if self.pods > 1 else f"{self.gpus} GPU{'s' * (self.gpus > 1)}"
        text = f"{self.replicas} x ({base})" if self.replicas > 1 else base
        peak = max((b[2] for b in self.bursts), default=0)
        return (f"{text} {self.label}".strip() + (f" +{peak} at peak" if peak else "")
                + (f" @{self.pool}" if self.pool else ""))

    def option(self) -> str:
        bits = [self.describe()] + ([self.detail] if self.detail else []) + ([f"{self.hours:,.1f} h"] if self.hours else [])
        return ", ".join(bits)


@dataclass
class Workload:
    name: str
    kind: str
    shapes: list  # Shape, ascending by GPUs per replica
    priority: float = 1.0
    deadline_h: Optional[float] = None
    submit_h: float = 0.0
    team: str = "default"
    notes: list = field(default_factory=list)
    after: tuple = ()  # names of workloads that must finish before this one starts
    running: bool = False  # already running when the plan starts: fixed shape, placed first
    nodes: tuple = ()  # node names a running workload occupies (empty: anywhere)

    @property
    def movable(self) -> bool:
        """True if the planner may order it (not a service, not already running)."""
        return not self.service and not self.running

    @property
    def service(self) -> bool:
        return self.shapes[0].hours is None

    @property
    def elastic(self) -> bool:
        return len(self.shapes) > 1


@dataclass(frozen=True)
class PoolInfo:
    """One node pool of a mixed cluster, as the planner sizes for it."""

    name: str
    gpu: GpuType
    cfg: ClusterConfig  # the pool on its own (used for sizing and scaling)
    price: float = 0.0


@dataclass
class PlanSpec:
    cluster: ClusterConfig
    gpu: GpuType
    workloads: list
    objective: str = "deadlines"
    price_per_gpu_hour: float = 0.0
    quotas: Optional[dict] = None
    warnings: list = field(default_factory=list)
    raw: Optional[dict] = field(default=None, repr=False)  # the description, for right-sizing
    pools: list = field(default_factory=list)  # PoolInfo, for a mixed cluster
    down_nodes: tuple = ()  # node names that are unavailable (failed, cordoned, in maintenance)
    node_gpus: dict = field(default_factory=dict)  # node name -> GPUs, for blocking down nodes
    duration_margin: float = 1.0  # every planned run time is multiplied by this
    duration_cv: float = 0.2  # spread of real run times around the estimates, for risk assessment

    def price(self, pool: str) -> float:
        for p in self.pools:
            if p.name == pool:
                return p.price
        return self.price_per_gpu_hour

    @property
    def priced(self) -> bool:
        return any(p.price for p in self.pools) or bool(self.price_per_gpu_hour)


# --------------------------------------------------------------------------- scaling
def speedup(n: int, parallel_fraction: float, gpus_per_node: int, topology: str) -> float:
    """Speed on n GPUs relative to one GPU: Amdahl, times a penalty for slower links.

    Inside a node, NVSwitch costs nothing, partial NVLink (quads, pairs) 3% and PCIe 10% per
    doubling of GPUs. Across nodes, every doubling of the node count costs another 5%
    (all-reduce over the network)."""
    if n <= 1:
        return 1.0
    amdahl = 1.0 / ((1 - parallel_fraction) + parallel_fraction / n)
    intra = {"nvswitch": 0.0, "quads": 0.03, "pairs": 0.03, "pcie": 0.10}[topology]
    local = min(n, gpus_per_node)
    nodes = math.ceil(n / gpus_per_node)
    penalty = (1 + intra * math.log2(local)) * (1 + 0.05 * math.log2(nodes) if nodes > 1 else 1)
    return amdahl / penalty


def gpu_counts(lo: int, hi: int, gpus_per_node: int, nodes: int) -> list:
    """Allowed GPU counts: powers of two inside a node, then whole nodes."""
    counts = set()
    n = 1
    while n < gpus_per_node:
        counts.add(n)
        n *= 2
    counts.update(k * gpus_per_node for k in range(1, nodes + 1))
    return sorted(c for c in counts if lo <= c <= hi)


def _layout(n: int, gpus_per_node: int) -> tuple:
    return (1, n) if n <= gpus_per_node else (n // gpus_per_node, gpus_per_node)


# --------------------------------------------------------------------------- sizing
def _num(d: dict, key: str, default=None, lo: float = 0.0, integer: bool = False, strict: bool = True):
    v = d.get(key, default)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise SpecError(f"{d.get('name', '?')}: {key} must be a number, got {v!r}")
    if (v <= lo) if strict else (v < lo):
        raise SpecError(f"{d.get('name', '?')}: {key} must be {'>' if strict else '>='} {lo:g}, got {v!r}")
    if integer and int(v) != v:
        raise SpecError(f"{d.get('name', '?')}: {key} must be a whole number, got {v!r}")
    return int(v) if integer else float(v)


def _size_training(d: dict, gpu: GpuType, cfg: ClusterConfig) -> tuple:
    name, gpn, total = d["name"], cfg.gpus_per_node, cfg.total_gpus
    notes = []
    p = _num(d, "parallel_fraction", 0.999, strict=True)
    if p > 1:
        raise SpecError(f"{name}: parallel_fraction must be <= 1")
    method = d.get("method", "full")
    if method not in TRAIN_METHODS:
        raise SpecError(f"{name}: method must be one of {', '.join(TRAIN_METHODS)}")
    bpp, compute_factor = TRAIN_METHODS[method]
    params = _num(d, "params_b")

    # --- work, in single-GPU hours
    if d.get("gpus") is not None or d.get("hours") is not None:
        g, h = _num(d, "gpus", integer=True), _num(d, "hours")
        if g is None or h is None:
            raise SpecError(f"{name}: give both gpus and hours, or neither")
        work = h * speedup(g, p, gpn, cfg.topology)  # single-GPU hours that take h hours on g GPUs
        notes.append(f"measured: {h:g} h on {g} GPUs")
        lo_default = hi_default = g
    elif d.get("gpu_hours") is not None:
        work = _num(d, "gpu_hours")
        notes.append(f"{work:g} GPU-hours of work")
        lo_default, hi_default = 1, total
    elif params is not None and d.get("tokens_b") is not None:
        mfu = _num(d, "mfu", 0.4)
        flops = 6 * params * 1e9 * _num(d, "tokens_b") * 1e9 * compute_factor
        work = flops / (gpu.tflops * 1e12 * mfu) / 3600
        notes.append(f"{flops:.2g} FLOPs = {work:,.0f} GPU-hours at {mfu:.0%} MFU on {gpu.name}")
        lo_default, hi_default = 1, total
    else:
        raise SpecError(f"{name}: training needs params_b + tokens_b, gpu_hours, or gpus + hours")

    # --- memory floor
    min_mem = 1
    if params is not None or d.get("memory_gb") is not None:
        act = _num(d, "activation_gb", 6.0, strict=False)
        if gpu.usable_gb <= act:
            raise SpecError(f"{name}: activation_gb {act:g} leaves no room on a {gpu.name}")
        state = _num(d, "memory_gb") if d.get("memory_gb") is not None else params * bpp
        sharding = d.get("sharding", "fsdp")
        if sharding not in ("fsdp", "none"):
            raise SpecError(f"{name}: sharding must be 'fsdp' or 'none'")
        if sharding == "none":
            if state + act > gpu.usable_gb:
                raise SpecError(f"{name}: {state:,.0f} GB of training state does not fit one {gpu.name} "
                                f"without sharding; use sharding 'fsdp'")
            notes.append(f"{state:,.0f} GB state replicated on every GPU (DDP)")
        else:
            min_mem = math.ceil(state / (gpu.usable_gb - act))
            label = f"{params:g}B params x {bpp:g} B/param ({method})" if d.get("memory_gb") is None else "given"
            notes.append(f"{state:,.0f} GB training state ({label}) -> FSDP over >= {min_mem} GPUs")

    lo = max(min_mem, _num(d, "min_gpus", lo_default, integer=True))
    hi = min(total, _num(d, "max_gpus", hi_default, integer=True))
    counts = gpu_counts(lo, hi, gpn, cfg.nodes)
    if not counts:
        raise SpecError(f"{name}: needs at least {lo} GPUs (max {hi}); the cluster has {total} "
                        f"({cfg.nodes} x {gpn})")
    shapes = []
    for n in counts:
        pods, gpp = _layout(n, gpn)
        hrs = work / speedup(n, p, gpn, cfg.topology)
        eff = speedup(n, p, gpn, cfg.topology) / n
        shapes.append(Shape(pods, gpp, round(hrs, 4), 1, detail=f"{eff:.0%} scaling efficiency" if n > 1 else ""))
    return shapes, notes


def _size_inference(d: dict, gpu: GpuType, cfg: ClusterConfig) -> tuple:
    name, gpn = d["name"], cfg.gpus_per_node
    params = _num(d, "params_b")
    if params is None:
        raise SpecError(f"{name}: inference needs params_b")
    prec = d.get("precision", "bf16")
    if prec not in PRECISION_BYTES:
        raise SpecError(f"{name}: precision must be one of {', '.join(PRECISION_BYTES)}")
    weights = params * PRECISION_BYTES[prec]
    kv = _num(d, "kv_cache_gb", max(4.0, 0.3 * weights), strict=False)
    need = weights + kv
    min_tp = 1
    while min_tp * gpu.usable_gb < need:
        min_tp *= 2
    notes = [f"{weights:,.0f} GB weights ({prec}) + {kv:,.0f} GB KV cache -> tensor parallel >= {min_tp}"]
    if min_tp > gpn and min_tp % gpn:
        min_tp = math.ceil(min_tp / gpn) * gpn
    if min_tp > cfg.total_gpus:
        raise SpecError(f"{name}: one replica needs {min_tp} GPUs, the cluster has {cfg.total_gpus}")
    hours = _num(d, "hours")
    tps = [min_tp] if d.get("tp") is None else [_num(d, "tp", integer=True)]
    if tps[0] < min_tp:
        raise SpecError(f"{name}: tp {tps[0]} is too small; the model needs tp >= {min_tp}")
    if d.get("tp") is None and 2 * min_tp <= min(gpn, cfg.total_gpus):
        tps.append(2 * min_tp)
    qps = _num(d, "qps")
    out_tokens = _num(d, "output_tokens", 256)
    batch = _num(d, "max_batch", 32, integer=True)
    slo = _num(d, "latency_slo_ms")
    profile = _parse_profile(d, name)
    if slo is not None and d.get("tp") is None:  # a tight latency target may need wider tensor parallelism
        t = tps[-1] * 2
        while t <= min(gpn, cfg.total_gpus):
            tps.append(t)
            t *= 2
    shapes = []
    for tp in tps:
        # Decode is memory-bandwidth bound: every step streams the weights once for the whole batch.
        bw = tp * gpu.hbm_tbs * 1e12 * 0.5  # bytes/s actually achieved
        if slo is None:
            tok_s = batch * bw / (weights * 1e9)
            lat = ""
        else:
            # With a per-token latency target the step also reads each sequence's KV cache, so the
            # target caps the batch: step = (weights + batch x KV per sequence) / bandwidth <= target.
            kv_seq = kv / batch
            b = min(batch, math.floor((slo / 1000 * bw / 1e9 - weights) / kv_seq))
            if b < 1:
                continue
            step = (weights + b * kv_seq) * 1e9 / bw
            tok_s = b / step
            lat = f", batch {b} at {step * 1000:.0f} ms/token"
        if d.get("replicas") is not None:
            reps = _num(d, "replicas", integer=True)
        elif qps is not None:
            reps = max(1, math.ceil(qps * out_tokens / tok_s))
        else:
            reps = 1
        bursts = tuple((st, h, extra) for st, h, q in profile
                       for extra in [math.ceil(q * out_tokens / tok_s) - reps] if extra > 0)
        pods, gpp = _layout(tp, gpn)
        shapes.append(Shape(pods, gpp, hours, reps, f"tp{tp}", f"~{tok_s:,.0f} tok/s per replica{lat}",
                            bursts=bursts))
    if not shapes:
        floor_ms = weights * 1e9 / (tps[-1] * gpu.hbm_tbs * 1e12 * 0.5) * 1000
        raise SpecError(f"{name}: no tensor-parallel size up to {tps[-1]} meets latency_slo_ms {slo:g} "
                        f"(reading the weights alone takes {floor_ms:.0f} ms per token)")
    if qps is not None:
        notes.append(f"{qps:g} req/s x {out_tokens:g} tokens = {qps * out_tokens:,.0f} tok/s to serve")
    if slo is not None:
        notes.append(f"per-token latency <= {slo:g} ms caps the batch per replica")
    if profile:
        peak = max(q for _, _, q in profile)
        notes.append(f"traffic peaks at {peak:g} req/s in {len(profile)} window(s) over the "
                     f"{d.get('_horizon_h', 24):g} h horizon: extra replicas start at each peak")
    shapes.sort(key=lambda s: (s.total_gpus, s.gpus))
    if shapes[0].total_gpus > cfg.total_gpus:
        raise SpecError(f"{name}: needs {shapes[0].total_gpus} GPUs, the cluster has {cfg.total_gpus}")
    return [s for s in shapes if s.total_gpus <= cfg.total_gpus], notes


def _parse_profile(d: dict, name: str) -> list:
    """qps_profile: [{from_h, to_h, qps}] in hours of the day, repeated daily over the plan horizon.
    Returns [(start_h, hours, qps)] within the horizon."""
    prof = d.get("qps_profile")
    if prof is None:
        return []
    if not isinstance(prof, list) or not all(isinstance(x, dict) and set(x) == {"from_h", "to_h", "qps"}
                                             for x in prof):
        raise SpecError(f"{name}: qps_profile must be a list of {{from_h, to_h, qps}}")
    horizon = float(d.get("_horizon_h", 24))
    out = []
    for x in prof:
        a, b, q = float(x["from_h"]), float(x["to_h"]), float(x["qps"])
        if not 0 <= a < b <= 24 or q < 0:
            raise SpecError(f"{name}: qps_profile windows need 0 <= from_h < to_h <= 24 and qps >= 0")
        day = 0
        while day * 24 + a < horizon:
            out.append((day * 24 + a, min(b, horizon - day * 24) - a, q))
            day += 1
    return sorted(out)


def _size_batch(d: dict, gpu: GpuType, cfg: ClusterConfig) -> tuple:
    name = d["name"]
    g, h = _num(d, "gpus", 1, integer=True), _num(d, "hours")
    if h is None:
        raise SpecError(f"{name}: batch needs hours")
    count = _num(d, "count", 1, integer=True)
    if d.get("memory_gb") is not None and _num(d, "memory_gb") > g * gpu.usable_gb:
        raise SpecError(f"{name}: needs {d['memory_gb']} GB but {g} x {gpu.name} give {g * gpu.usable_gb:.0f} GB")
    if g > cfg.gpus_per_node and g % cfg.gpus_per_node:
        raise SpecError(f"{name}: jobs larger than a node must use whole nodes ({cfg.gpus_per_node} GPUs each)")
    if g > cfg.total_gpus:
        raise SpecError(f"{name}: needs {g} GPUs, the cluster has {cfg.total_gpus}")
    pods, gpp = _layout(g, cfg.gpus_per_node)
    return [Shape(pods, gpp, h, count)], [f"{count} independent job{'s' * (count > 1)}" if count > 1 else "fixed shape"]


_SIZERS = {"training": _size_training, "inference": _size_inference, "batch": _size_batch}


def _parse_gpu(gpu) -> GpuType:
    if isinstance(gpu, dict):
        try:
            return GpuType(str(gpu.get("name", "custom")), float(gpu["memory_gb"]), float(gpu["tflops"]),
                           float(gpu.get("hbm_tbs", 2.0)))
        except (KeyError, TypeError, ValueError):
            raise SpecError("a custom gpu needs memory_gb and tflops (and optionally hbm_tbs, name)") from None
    if gpu in GPU_TYPES:
        return GPU_TYPES[gpu]
    raise SpecError(f"unknown gpu {gpu!r}; use one of {', '.join(GPU_TYPES)} or a {{memory_gb, tflops}} object")


def _mig_gpu(gpu: GpuType, profile: str) -> tuple:
    """A MIG instance as a GPU of its own: (GpuType, instances per physical GPU). Compute and HBM
    bandwidth scale with the instance's compute and memory slices (7 and 8 per GPU)."""
    from .mig import GPU_MODELS

    table = {80: GPU_MODELS["A100 / H100 80GB"], 40: GPU_MODELS["A100 40GB"]}.get(int(gpu.memory_gb))
    if table is None or profile not in table:
        known = sorted({p for t in GPU_MODELS.values() for p in t})
        raise SpecError(f"mig_profile {profile!r} is not valid for {gpu.name}; MIG profiles here: {', '.join(known)} "
                        "(80 GB and 40 GB A100/H100 GPUs)")
    pr = table[profile]
    mem = float(profile.split(".")[1].rstrip("gb"))
    inst = GpuType(f"{gpu.name} MIG {profile}", mem, gpu.tflops * pr.compute / 7, gpu.hbm_tbs * pr.mem_slots / 8)
    return inst, len(pr.starts)


_NODE_KEYS = {"nodes", "gpus_per_node", "gpu", "topology", "nodes_per_rack", "price_per_gpu_hour", "node_names",
              "mig_profile"}


def _parse_uniform(c: dict) -> tuple:
    unknown = set(c) - _NODE_KEYS
    if unknown:
        raise SpecError(f"unknown cluster keys: {', '.join(sorted(unknown))}")
    gpu = _parse_gpu(c.pop("gpu", "H100-80GB"))
    price = float(c.pop("price_per_gpu_hour", 0.0))
    names = c.pop("node_names", None)  # real hostnames, in order; used by gpusched.connectors
    if names is not None and (not isinstance(names, list) or len(names) != int(c.get("nodes", 2))
                              or len(set(names)) != len(names)):
        raise SpecError("node_names must list one unique hostname per node")
    mig = c.pop("mig_profile", None)
    if mig is not None:
        gpu, per_gpu = _mig_gpu(gpu, mig)
        c["gpus_per_node"] = int(c.get("gpus_per_node", 8)) * per_gpu
        c["topology"] = "pcie"  # MIG instances do not share NVLink with each other
    topo = c.get("topology", "nvswitch")
    c["topology"] = TOPOLOGIES.get(topo, topo)
    try:
        cfg = ClusterConfig(**{k: int(v) if k != "topology" else v for k, v in c.items()})
    except (TypeError, ValueError) as e:
        raise SpecError(f"cluster: {e}") from None
    return cfg, gpu, price


def _parse_pools(c: dict) -> tuple:
    """A mixed cluster: {"pools": [{"name", "nodes", "gpus_per_node", "gpu", "topology", ...}, ...]}."""
    if set(c) - {"pools"}:
        raise SpecError("a cluster with pools takes only the pools key; put the other keys inside each pool")
    items = c["pools"]
    if not isinstance(items, list) or not items:
        raise SpecError("pools must be a non-empty list")
    infos, confs = [], []
    for i, d in enumerate(items):
        if not isinstance(d, dict):
            raise SpecError(f"pool #{i + 1} must be an object")
        d = dict(d)
        name = str(d.pop("name", f"pool{i + 1}"))
        cfg, gpu, price = _parse_uniform(d)
        infos.append(PoolInfo(name, gpu, cfg, price))
        confs.append(PoolConfig(name, cfg.nodes, cfg.gpus_per_node, cfg.topology, cfg.nodes_per_rack))
    first = infos[0].cfg
    try:
        cfg = ClusterConfig(first.nodes, first.gpus_per_node, first.topology, first.nodes_per_rack, tuple(confs))
    except ValueError as e:
        raise SpecError(f"cluster: {e}") from None
    return cfg, infos[0].gpu, infos[0].price, infos


def _size(d: dict, kind: str, gpu: GpuType, cfg: ClusterConfig, pools: list) -> tuple:
    """Shapes and sizing notes for one workload: on the single GPU type, or on every allowed pool."""
    if not pools:
        if d.get("pool") is not None:
            raise SpecError(f"{d['name']}: pool is only valid on a cluster with pools")
        return _SIZERS[kind](d, gpu, cfg)
    want = d.get("pool")
    want = [want] if isinstance(want, str) else want
    names = [p.name for p in pools]
    if want is not None and (not isinstance(want, list) or not all(w in names for w in want)):
        raise SpecError(f"{d['name']}: pool must name one or more of {', '.join(names)}")
    shapes, notes, errors = [], [], []
    for p in pools:
        if want is not None and p.name not in want:
            continue
        try:
            sh, nt = _SIZERS[kind](d, p.gpu, p.cfg)
        except SpecError as e:
            errors.append(f"[{p.name}] {e}")
            continue
        # Measured times (gpu_hours, gpus + hours, batch hours) refer to the first pool's GPU; other
        # pools run them slower or faster in proportion to peak TFLOP/s.
        measured = kind == "batch" or (kind == "training" and (d.get("gpu_hours") is not None or d.get("hours") is not None))
        factor = pools[0].gpu.tflops / p.gpu.tflops
        if measured and abs(factor - 1) > 1e-9:
            sh = [replace(x, hours=round(x.hours * factor, 4)) for x in sh]
            nt = nt + [f"times measured on {pools[0].gpu.name}, x{factor:.2f} here (peak TFLOP/s)"]
        shapes += [replace(x, pool=p.name) for x in sh]
        notes += [f"[{p.name}] {n}" for n in nt]
    if not shapes:
        raise SpecError("; ".join(errors) or f"{d['name']}: no pool can run it")
    notes += [f"does not fit {e}" for e in errors]
    if shapes[0].hours is None:  # services: fewest GPUs first
        shapes.sort(key=lambda x: (x.total_gpus, x.gpus))
    else:  # fewest GPUs first; at equal size, the faster pool second
        shapes.sort(key=lambda x: (x.gpus, -(x.hours or 0)))
    return shapes, notes


_RUNNING_KEYS = {"name", "gpus", "gpus_per_pod", "remaining_h", "priority", "deadline_h", "team", "pool", "nodes",
                 "resize"}
_RESIZE_KEYS = {"checkpoint_h", "min_gpus", "max_gpus", "parallel_fraction"}


def _parse_running(items, cfg: ClusterConfig, pools: list, node_gpus: dict, margin: float) -> list:
    """Jobs already running when the plan starts (for re-planning a live cluster). Each keeps its
    shape and, if `nodes` is given, its nodes; the planner places them first and plans around them."""
    if not isinstance(items, list):
        raise SpecError("running must be a list")
    out = []
    for i, d in enumerate(items):
        if not isinstance(d, dict) or "name" not in d:
            raise SpecError(f"running #{i + 1} must be an object with a name")
        unknown = set(d) - _RUNNING_KEYS
        if unknown:
            raise SpecError(f"{d['name']}: unknown keys for a running job: {', '.join(sorted(unknown))}")
        pool = d.get("pool", "")
        if pool and pool not in [p.name for p in pools]:
            raise SpecError(f"{d['name']}: unknown pool {pool!r}")
        gpn = next((p.cfg.gpus_per_node for p in pools if p.name == pool), cfg.gpus_per_node)
        gpus = _num(d, "gpus", integer=True)
        if gpus is None:
            raise SpecError(f"{d['name']}: a running job needs gpus")
        gpp = _num(d, "gpus_per_pod", min(gpus, gpn), integer=True)
        if gpus % gpp or gpp > gpn:
            raise SpecError(f"{d['name']}: gpus must be a multiple of gpus_per_pod, and a pod must fit in a node")
        hours = _num(d, "remaining_h")
        if hours is None:
            raise SpecError(f"{d['name']}: a running job needs remaining_h")
        nodes = d.get("nodes", [])
        if not isinstance(nodes, list) or any(n not in node_gpus for n in nodes):
            raise SpecError(f"{d['name']}: nodes must list node names ({', '.join(list(node_gpus)[:3])}, ...)")
        shape = Shape(gpus // gpp, gpp, round(hours * margin, 4), pool=pool, label="running")
        notes = [f"already running: {hours:g} h left" + (f", x{margin:g} margin" if margin != 1 else "")
                 + (f", on {', '.join(nodes)}" if nodes else "")]
        shapes = [shape]
        rz = d.get("resize")
        if rz is not None:
            # The job may be checkpointed now and restarted at another size: the remaining work in
            # single-GPU hours is kept, plus the time to save and reload the checkpoint.
            if not isinstance(rz, dict) or set(rz) - _RESIZE_KEYS:
                raise SpecError(f"{d['name']}: resize takes {', '.join(sorted(_RESIZE_KEYS))}")
            p = _num(rz, "parallel_fraction", 0.999)
            if p > 1:
                raise SpecError(f"{d['name']}: resize.parallel_fraction must be <= 1")
            ck = _num(rz, "checkpoint_h", 0.25, strict=False)
            pcfg = next((pi.cfg for pi in pools if pi.name == pool), cfg)
            work = hours * speedup(gpus, p, gpn, pcfg.topology)
            lo = _num(rz, "min_gpus", 1, integer=True)
            hi = min(pcfg.total_gpus, _num(rz, "max_gpus", pcfg.total_gpus, integer=True))
            for n in gpu_counts(lo, hi, gpn, pcfg.nodes):
                if n == gpus:
                    continue
                pods, gpp_n = _layout(n, gpn)
                hrs = (ck + work / speedup(n, p, gpn, pcfg.topology)) * margin
                shapes.append(Shape(pods, gpp_n, round(hrs, 4), pool=pool, label="resize",
                                    detail=f"checkpoint, restart on {n} GPUs (+{ck:g} h)"))
            notes.append(f"may be checkpointed and restarted on {lo}-{hi} GPUs (+{ck:g} h to save and reload)")
        out.append(Workload(name=str(d["name"]), kind="running", shapes=shapes, notes=notes,
                            priority=_num(d, "priority", 1.0), deadline_h=_num(d, "deadline_h"),
                            team=str(d.get("team", "default")), running=True, nodes=tuple(nodes)))
    return out


def parse_spec(data: dict, objective: Optional[str] = None) -> PlanSpec:
    """Build a PlanSpec from a workload description (the parsed JSON)."""
    if not isinstance(data, dict):
        raise SpecError("the description must be a JSON object")
    unknown = {k for k in data if not k.startswith("_")} - {"cluster", "workloads", "objective", "quotas",
                                                          "running", "planning", "schema_version"}
    if unknown:
        raise SpecError(f"unknown top-level keys: {', '.join(sorted(unknown))}")
    if data.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise SpecError(f"schema_version {data['schema_version']!r} is not supported (this planner reads "
                        f"{SCHEMA_VERSION!r})")
    c = dict(data.get("cluster", {}))
    down = c.pop("unavailable_nodes", [])
    pools: list = []
    if "pools" in c:
        cfg, gpu, price, pools = _parse_pools(c)
    else:
        cfg, gpu, price = _parse_uniform(c)

    objective = objective or data.get("objective", "deadlines")
    if objective not in OBJECTIVES:
        raise SpecError(f"objective must be one of {', '.join(OBJECTIVES)}")
    quotas = data.get("quotas")
    if quotas is not None and not (isinstance(quotas, dict) and all(isinstance(v, int) for v in quotas.values())):
        raise SpecError("quotas must map team names to GPU counts")

    planning = data.get("planning", {})
    if not isinstance(planning, dict) or set(planning) - PLANNING_KEYS:
        raise SpecError(f"planning takes only {', '.join(sorted(PLANNING_KEYS))}")
    mfu_default = planning.get("mfu")  # calibrated MFU: a number, or one per training method
    if mfu_default is not None:
        ok = isinstance(mfu_default, (int, float)) or (
            isinstance(mfu_default, dict) and set(mfu_default) <= set(TRAIN_METHODS) | {"default"}
            and all(isinstance(v, (int, float)) for v in mfu_default.values()))
        if not ok or any(not 0 < v <= 1 for v in ([mfu_default] if isinstance(mfu_default, (int, float))
                                                    else mfu_default.values())):
            raise SpecError("planning.mfu must be a number in (0, 1] or {method: number} (full, lora, qlora, default)")
    margin = _num(planning, "duration_margin", 1.0)
    cv = _num(planning, "duration_cv", 0.2, strict=False)
    horizon = _num(planning, "horizon_h", 24.0)
    if margin < 1:
        raise SpecError("planning.duration_margin must be >= 1 (plan for jobs running longer, not shorter)")
    from .model import Cluster

    node_gpus = {sp.name: sp.gpus for sp in Cluster.build(cfg).specs}
    if not isinstance(down, list) or any(n not in node_gpus for n in down):
        raise SpecError(f"cluster.unavailable_nodes must list node names ({', '.join(list(node_gpus)[:3])}, ...)")

    items = data.get("workloads", [])
    if not isinstance(items, list) or not (items or data.get("running")):
        raise SpecError("workloads must be a non-empty list")
    workloads, seen = [], set()
    for w in _parse_running(data.get("running", []), cfg, pools, node_gpus, margin):
        if w.name in seen:
            raise SpecError(f"{w.name}: names must be unique")
        seen.add(w.name)
        workloads.append(w)
    for i, d in enumerate(items):
        if not isinstance(d, dict):
            raise SpecError(f"workload #{i + 1} must be an object")
        d = dict(d)
        d.setdefault("name", f"w{i + 1}")
        kind = d.get("kind")
        if kind not in _SIZERS:
            raise SpecError(f"{d['name']}: kind must be one of {', '.join(_SIZERS)}")
        unknown = set(d) - _COMMON_KEYS - _KIND_KEYS[kind]
        if unknown:
            raise SpecError(f"{d['name']}: unknown keys for a {kind} workload: {', '.join(sorted(unknown))}")
        if d["name"] in seen or "#" in str(d["name"]):
            raise SpecError(f"{d['name']}: names must be unique and must not contain '#'")
        seen.add(d["name"])
        if kind == "training" and "mfu" not in d and mfu_default is not None and d.get("params_b") is not None:
            if isinstance(mfu_default, (int, float)):
                m = mfu_default
            else:
                m = mfu_default.get(d.get("method", "full"), mfu_default.get("default"))
            if m is not None:
                d["mfu"] = m  # d is this function's own copy of the workload
        if kind == "inference":
            d["_horizon_h"] = horizon
        shapes, notes = _size(d, kind, gpu, cfg, pools)
        if margin != 1:
            shapes = [replace(x, hours=round(x.hours * margin, 4)) if x.hours else x for x in shapes]
            notes = notes + [f"run times planned with a x{margin:g} margin"]
        after = d.get("after", [])
        if isinstance(after, str):
            after = [after]
        if not isinstance(after, list) or not all(isinstance(x, str) for x in after):
            raise SpecError(f"{d['name']}: after must be a workload name or a list of names")
        if after:
            notes = notes + [f"starts after {', '.join(after)} finish{'es' * (len(after) == 1)}"]
        workloads.append(Workload(
            name=str(d["name"]), kind=kind, shapes=shapes, notes=notes,
            priority=_num(d, "priority", 1.0), deadline_h=_num(d, "deadline_h"),
            submit_h=_num(d, "submit_h", 0.0, strict=False), team=str(d.get("team", "default")),
            after=tuple(dict.fromkeys(after))))
    _check_dependencies(workloads)

    spec = PlanSpec(cfg, gpu, workloads, objective, price, quotas, raw=data, pools=pools,
                    down_nodes=tuple(dict.fromkeys(down)), node_gpus=node_gpus, duration_margin=margin,
                    duration_cv=cv)
    reserved = (sum(w.shapes[0].total_gpus for w in workloads if w.service)
                + sum(node_gpus[n] for n in spec.down_nodes))
    if reserved >= cfg.total_gpus and any(not w.service for w in workloads):
        raise SpecError(f"services and unavailable nodes take {reserved} of {cfg.total_gpus} GPUs; "
                        "nothing is left for the other workloads")
    for w in workloads:
        if w.movable and w.shapes[0].gpus > cfg.total_gpus - reserved:
            spec.warnings.append(f"{w.name} needs {w.shapes[0].gpus} GPUs but services leave only "
                                 f"{cfg.total_gpus - reserved}; it can only start when a service ends")
    return spec


def _check_dependencies(workloads: list) -> None:
    by_name = {w.name: w for w in workloads}
    for w in workloads:
        for a in w.after:
            if a not in by_name:
                raise SpecError(f"{w.name}: after names an unknown workload {a!r}")
            if a == w.name:
                raise SpecError(f"{w.name}: a workload cannot run after itself")
            if by_name[a].service:
                raise SpecError(f"{w.name}: cannot run after {a}, a service that never finishes")
    state: dict = {}  # name -> 1 visiting, 2 done

    def visit(name: str, path: list) -> None:
        if state.get(name) == 2:
            return
        if state.get(name) == 1:
            raise SpecError(f"dependency cycle: {' -> '.join(path + [name])}")
        state[name] = 1
        for a in by_name[name].after:
            visit(a, path + [name])
        state[name] = 2

    for w in workloads:
        visit(w.name, [])


def load_spec(path: str, objective: Optional[str] = None) -> PlanSpec:
    with open(path, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            raise SpecError(f"{path}: invalid JSON: {e}") from None
    return parse_spec(data, objective)


# --------------------------------------------------------------------------- evaluation
@dataclass(frozen=True)
class Candidate:
    """One allocation to try: a shape index per workload, a priority order, a scheduler setting."""

    shapes: tuple
    order: tuple  # workload indices of the non-service workloads, highest priority first
    placement: str = "binpack"
    blocking: str = "backfill"

    def key(self) -> tuple:
        return self.shapes, self.order, self.placement, self.blocking


@dataclass
class Outcome:
    score: float
    makespan: float
    mean_jct: float
    tardiness: float
    misses: int
    unfinished: int
    gpu_hours: float
    per_workload: dict  # name -> {start, end, nodes}
    result: object = None  # SimResult
    cost: float = 0.0  # price of the finite jobs' GPU-hours (per pool in a mixed cluster)

    def summary(self) -> dict:
        return {"makespan_h": self.makespan, "mean_completion_h": self.mean_jct, "deadline_misses": self.misses,
                "weighted_tardiness_h": self.tardiness, "unfinished": self.unfinished, "gpu_hours": self.gpu_hours}


def _job_id(w: Workload, r: int, s: Shape) -> str:
    return w.name if s.replicas == 1 else f"{w.name}#{r + 1}"


def _peak_id(w: Workload, k: int, r: int) -> str:
    return f"{w.name}+peak{k + 1}#{r + 1}"


def build_jobs(spec: PlanSpec, cand: Candidate) -> list:
    """The simulator jobs for a candidate, in priority order (services first)."""
    seq = ([i for i, w in enumerate(spec.workloads) if w.service]
           + [i for i, w in enumerate(spec.workloads) if w.running] + list(cand.order))
    ids = {}
    for i, w in enumerate(spec.workloads):
        s = w.shapes[cand.shapes[i]]
        ids[w.name] = tuple(_job_id(w, r, s) for r in range(s.replicas))
    jobs = []
    for i in seq:
        w = spec.workloads[i]
        s = w.shapes[cand.shapes[i]]
        after = tuple(j for a in w.after for j in ids[a])
        nodes = () if s.label == "resize" else w.nodes  # a resized job is restarted wherever it fits
        for r in range(s.replicas):
            jobs.append(Job(_job_id(w, r, s), s.gpus_per_pod, s.pods, duration=s.hours or SERVICE_HOURS,
                            arrival=w.submit_h, team=w.team, after=after, pool=s.pool, nodes=nodes))
        for k, (start, hrs, extra) in enumerate(s.bursts):  # peak replicas, ranked with the service
            for r in range(extra):
                jobs.append(Job(_peak_id(w, k, r), s.gpus_per_pod, s.pods, duration=hrs, arrival=start,
                                team=w.team, pool=s.pool))
    # Unavailable nodes are held for the whole plan by a placeholder job pinned to each of them.
    down = [Job(f"_down_{n}", spec.node_gpus[n], 1, duration=SERVICE_HOURS, nodes=(n,)) for n in spec.down_nodes]
    return down + jobs


def sched_config(spec: PlanSpec, cand: Candidate) -> SchedulerConfig:
    return SchedulerConfig(placement=cand.placement, order="rank", blocking=cand.blocking, gang=True,
                           quotas=spec.quotas, borrowing=True)


def evaluate(spec: PlanSpec, cand: Candidate, result=None) -> Outcome:
    if result is None:
        result = simulate(spec.cluster, build_jobs(spec, cand), sched_config(spec, cand), record_frames=False)
    states = result.jobs
    per, ends, jcts, weights = {}, [], [], []
    tardiness = gpu_hours = cost = 0.0
    misses = unfinished = 0
    for i, w in enumerate(spec.workloads):
        s = w.shapes[cand.shapes[i]]
        sts = [states[_job_id(w, r, s)] for r in range(s.replicas)]
        starts = [st.first_start for st in sts if st.first_start is not None]
        # A job that could only start once a service ended (at SERVICE_HOURS) never runs within the plan.
        done = all(st.status == "done" and st.end_time < SERVICE_HOURS / 2 for st in sts)
        nodes = sorted({n for st in sts for _, _, pl in st.history[:1] for n, _ in pl})
        end = max(st.end_time for st in sts) if done else math.inf
        start = min(starts) if starts else None
        if start is not None and start >= SERVICE_HOURS / 2:
            start = None  # could only start once a service ended: never within the plan
        per[w.name] = {"start": start, "end": None if w.service else end,
                       "nodes": nodes}
        if w.service:
            if not starts or len(starts) < len(sts):
                unfinished += 1
            # Peak replicas must start when the peak does; every hour late counts as lateness.
            late = 0.0
            for k, (t0, hrs, extra) in enumerate(s.bursts):
                for r in range(extra):
                    b = states[_peak_id(w, k, r)]
                    late += hrs if b.first_start is None else min(hrs, max(0.0, b.first_start - t0))
            if s.bursts:
                per[w.name]["peak_late_h"] = round(late, 4)
                tardiness += w.priority * late
            continue
        if not done:
            unfinished += 1
            continue
        ends.append(end)
        jcts.append(w.priority * (end - w.submit_h))
        weights.append(w.priority)
        gpu_hours += s.gpu_hours
        cost += s.gpu_hours * spec.price(s.pool)
        if w.deadline_h is not None and end > w.deadline_h + 1e-9:
            misses += 1
            tardiness += w.priority * (end - w.deadline_h)
    makespan = max(ends, default=0.0)
    mean_jct = sum(jcts) / sum(weights) if weights else 0.0
    # In a mixed cluster GPU-hours of different GPUs are not comparable, so the cost objective uses money.
    spend = cost if spec.pools and spec.priced else gpu_hours
    primary = {"deadlines": mean_jct, "makespan": makespan, "jct": mean_jct, "cost": spend}[spec.objective]
    # Deadlines act as near-hard constraints under every objective: an hour of weighted lateness
    # outweighs any realistic gain in makespan, completion time or GPU-hours.
    # Tie-breaks: shorter plans, then services that hold fewer GPUs for the whole plan.
    # Then, at equal GPUs, more replicas over wider tensor parallelism (a replica can fail alone).
    service_gpus = sum(w.shapes[cand.shapes[i]].total_gpus for i, w in enumerate(spec.workloads) if w.service)
    service_tp = sum(w.shapes[cand.shapes[i]].gpus for i, w in enumerate(spec.workloads) if w.service)
    score = (1e9 * unfinished + 1e4 * tardiness + primary + 1e-3 * (makespan + mean_jct) + 1e-4 * service_gpus
             + 1e-6 * service_tp)
    return Outcome(score, makespan, mean_jct, tardiness, misses, unfinished, gpu_hours, per, result, cost)


# --------------------------------------------------------------------------- optimisation
def _orders(spec: PlanSpec, shapes: tuple) -> dict:
    idx = [i for i, w in enumerate(spec.workloads) if w.movable]
    W = spec.workloads

    def hours(i):
        return W[i].shapes[shapes[i]].hours

    inf = math.inf
    return {
        "as written": tuple(idx),
        "arrival": tuple(sorted(idx, key=lambda i: (W[i].submit_h, i))),
        "earliest deadline": tuple(sorted(idx, key=lambda i: (W[i].deadline_h if W[i].deadline_h is not None else inf,
                                                              -W[i].priority, i))),
        "priority": tuple(sorted(idx, key=lambda i: (-W[i].priority, W[i].deadline_h or inf, i))),
        "shortest first": tuple(sorted(idx, key=lambda i: (hours(i) / W[i].priority, i))),
        "largest first": tuple(sorted(idx, key=lambda i: (-W[i].shapes[shapes[i]].gpu_hours, i))),
        "least slack": tuple(sorted(idx, key=lambda i: ((W[i].deadline_h - hours(i)) if W[i].deadline_h is not None
                                                        else inf, i))),
    }


def _shape_seeds(spec: PlanSpec) -> dict:
    W = spec.workloads
    total = spec.cluster.total_gpus

    def knee(w):  # the largest shape whose GPU-hours are within 1/0.8 of the smallest shape's
        if w.service:
            return 0
        base = w.shapes[0].gpu_hours
        return max(k for k, s in enumerate(w.shapes) if s.gpu_hours * 0.8 <= base + 1e-9)

    def fit(w):  # the cheapest shape that meets the deadline if started on submission
        if w.deadline_h is None or w.service:
            return knee(w)
        for k, s in enumerate(w.shapes):
            if w.submit_h + s.hours <= w.deadline_h:
                return k
        return len(w.shapes) - 1

    def fair(w):  # the largest shape no bigger than an even share of the cluster
        share = max(1, total // max(1, sum(1 for x in W if not x.service)))
        ok = [k for k, s in enumerate(w.shapes) if s.gpus <= share]
        return max(ok) if ok else 0

    return {
        "minimum GPUs": tuple(0 for _ in W),
        "maximum GPUs": tuple(len(w.shapes) - 1 for w in W),
        "scaling knee": tuple(knee(w) for w in W),
        "deadline fit": tuple(fit(w) for w in W),
        "fair share": tuple(fair(w) for w in W),
    }


@dataclass
class Plan:
    spec: PlanSpec
    candidate: Candidate
    best: Outcome
    baseline: Outcome
    seed_name: str
    evaluations: int
    seconds: float
    report: object  # verify.Report
    trace: list  # (evaluation number, score) at each improvement
    exact: bool = False  # True: every allocation was tried, so this plan is optimal within the model

    def improvement(self, key: str) -> Optional[float]:
        a, b = getattr(self.baseline, key), getattr(self.best, key)
        return None if not a else (b - a) / a

    def jobs(self) -> list:
        return build_jobs(self.spec, self.candidate)

    def _jobs_of(self, w: Workload, s: Shape) -> list:
        """Each job of a workload as planned: id, start, end (None: a service) and nodes."""
        result = self.best.result
        if result is None:
            return []
        specs = result.cluster.specs
        out = []
        for r in range(s.replicas):
            st = result.jobs.get(_job_id(w, r, s))
            if st is None:
                continue
            seg = st.history[0] if st.history else None
            out.append({"id": st.id, "start_h": st.first_start,
                        "end_h": None if w.service or st.status != "done" else st.end_time,
                        "nodes": [specs[n].name for n, _ in seg[2]] if seg else []})
        return out

    def to_dict(self) -> dict:
        cfg, W = self.spec.cluster, self.spec.workloads
        rows = []
        for i, w in enumerate(W):
            s = w.shapes[self.candidate.shapes[i]]
            p = self.best.per_workload[w.name]
            rows.append({
                "name": w.name, "kind": w.kind, "team": w.team, "priority": w.priority, "running": w.running,
                "shape": s.describe(), "replicas": s.replicas, "pods": s.pods, "gpus_per_pod": s.gpus_per_pod,
                "gpus": s.total_gpus, "hours": s.hours, "gpu_hours": s.gpu_hours if s.hours else None,
                "start_h": p["start"], "end_h": p["end"], "deadline_h": w.deadline_h,
                "deadline_met": None if w.deadline_h is None or p["end"] is None else p["end"] <= w.deadline_h + 1e-9,
                "nodes": [f"n{n}" for n in p["nodes"]], "notes": w.notes,
                "options": [o.option() for o in w.shapes],
                "jobs": self._jobs_of(w, s),
                "peaks": [{"start_h": a, "hours": h, "extra_replicas": e} for a, h, e in s.bursts],
                "peak_late_h": p.get("peak_late_h"),
            })
        return {
            "cluster": ({"pools": [{"name": p.name, "nodes": p.cfg.nodes, "gpus_per_node": p.cfg.gpus_per_node,
                                    "gpu": p.gpu.name, "topology": p.cfg.topology, "price_per_gpu_hour": p.price}
                                   for p in self.spec.pools]} if self.spec.pools else
                        {"nodes": cfg.nodes, "gpus_per_node": cfg.gpus_per_node, "gpu": self.spec.gpu.name,
                         "topology": cfg.topology, "nodes_per_rack": cfg.nodes_per_rack}),
            "objective": self.spec.objective,
            "scheduler": {"placement": self.candidate.placement, "blocking": self.candidate.blocking,
                          "priority_order": [W[i].name for i in self.candidate.order]},
            "workloads": rows,
            "optimised": self.best.summary(),
            "baseline": self.baseline.summary(),
            "cost": self.best.cost if self.spec.priced else None,
            "search": {"evaluations": self.evaluations, "seconds": round(self.seconds, 3), "seed": self.seed_name,
                       "exact": self.exact},
            "verified": self.report.ok,
            "violations": list(self.report.violations),
            "warnings": list(self.spec.warnings),
        }


SEED_SETTINGS = (("binpack", "backfill"), ("topology", "backfill"), ("binpack", "skip"),
                 ("firstfit", "backfill"), ("firstfit", "skip"))


def _random_move(spec: PlanSpec, c: Candidate, rng: random.Random, elastic: list) -> Candidate:
    """A small random change: a shape one step wider or narrower, a reordering, or a scheduler setting."""
    W = spec.workloads
    r = rng.random()
    if elastic and r < 0.4:
        i = rng.choice(elastic)
        sh = list(c.shapes)
        sh[i] = max(0, min(len(W[i].shapes) - 1, sh[i] + rng.choice((-1, 1))))
        return replace(c, shapes=tuple(sh))
    if len(c.order) > 1 and r < 0.7:
        order = list(c.order)
        a = rng.randrange(len(order))
        order.insert(rng.randrange(len(order)), order.pop(a))
        return replace(c, order=tuple(order))
    if len(c.order) > 1 and r < 0.88:
        order = list(c.order)
        a = rng.randrange(len(order) - 1)
        order[a], order[a + 1] = order[a + 1], order[a]
        return replace(c, order=tuple(order))
    if r < 0.95:
        return replace(c, placement=rng.choice(PLACEMENT_OPTIONS))
    return replace(c, blocking=rng.choice(BLOCKING_OPTIONS))


def _directed_move(spec: PlanSpec, c: Candidate, o: Outcome, rng: random.Random) -> Optional[Candidate]:
    """A change aimed at the current plan's weak spot: a late workload (by priority x lateness) is
    widened or moved earlier; failing that, the workload that finishes last is widened; under the
    cost objective a workload with slack may instead be narrowed."""
    W = spec.workloads
    late = []
    for i, w in enumerate(W):
        end = o.per_workload[w.name]["end"]
        if not w.movable or w.deadline_h is None or end is None:
            continue
        if end > w.deadline_h + 1e-9:
            late.append((i, w.priority * (min(end, 1e5) - w.deadline_h)))
    if late:
        total = sum(x for _, x in late)
        pick, acc = rng.random() * total, 0.0
        i = late[-1][0]
        for j, x in late:
            acc += x
            if acc >= pick:
                i = j
                break
        if len(W[i].shapes) > 1 and c.shapes[i] < len(W[i].shapes) - 1 and rng.random() < 0.5:
            sh = list(c.shapes)
            sh[i] += 1
            return replace(c, shapes=tuple(sh))
        order = list(c.order)
        pos = order.index(i)
        if pos == 0:
            return None
        order.insert(rng.randrange(pos), order.pop(pos))
        return replace(c, order=tuple(order))
    if spec.objective == "cost":
        slack = [i for i, w in enumerate(W) if c.shapes[i] > 0 and not w.service]
        if not slack:
            return None
        i = rng.choice(slack)
        sh = list(c.shapes)
        sh[i] -= 1
        return replace(c, shapes=tuple(sh))
    ends = [(o.per_workload[w.name]["end"] or 0.0, i) for i, w in enumerate(W)
            if not w.service and len(w.shapes) > 1 and c.shapes[i] < len(w.shapes) - 1]
    if not ends:
        return None
    _, i = max(ends)
    sh = list(c.shapes)
    sh[i] += 1
    return replace(c, shapes=tuple(sh))


EXACT_LIMIT = 10_000  # enumerate the whole decision space when it has at most this many allocations


def decision_space(spec: PlanSpec) -> int:
    """How many allocations exist: shapes x priority orders x placement policies x blocking modes."""
    n = sum(1 for w in spec.workloads if w.movable)
    if n > 12:  # n! alone is beyond any exact limit; avoid computing a huge number
        return 10 ** 12
    return (math.prod(len(w.shapes) for w in spec.workloads) * math.factorial(n)
            * len(PLACEMENT_OPTIONS) * len(BLOCKING_OPTIONS))


def _exhaustive(spec: PlanSpec, ev, ahead=None) -> tuple:
    import itertools

    idx = [i for i, w in enumerate(spec.workloads) if w.movable]
    best_c, best_o = None, None
    every = (Candidate(shapes, order, pl, bl)
             for shapes in itertools.product(*(range(len(w.shapes)) for w in spec.workloads))
             for order in itertools.permutations(idx) for pl in PLACEMENT_OPTIONS for bl in BLOCKING_OPTIONS)
    while True:
        batch = list(itertools.islice(every, 1024 if ahead else 1))
        if not batch:
            break
        if ahead:
            ahead(batch)
        for c in batch:
            o = ev(c)
            if best_o is None or o.score < best_o.score - 1e-9:
                best_c, best_o = c, o
    return best_c, best_o


# With a time limit, seeds are tried most promising first, so a short search still starts well.
_SEED_PRIORITY = (("deadline fit", "earliest deadline"), ("scaling knee", "earliest deadline"),
                  ("deadline fit", "least slack"), ("scaling knee", "priority"), ("fair share", "earliest deadline"),
                  ("scaling knee", "shortest first"), ("minimum GPUs", "earliest deadline"),
                  ("maximum GPUs", "earliest deadline"))


def requested_shapes(spec: PlanSpec) -> tuple:
    """Each job at its scaling knee, capped to what fits beside the services (what a user would ask for)."""
    room = spec.cluster.total_gpus - sum(w.shapes[0].total_gpus for w in spec.workloads if w.service)
    out = []
    for w, k in zip(spec.workloads, _shape_seeds(spec)["scaling knee"]):
        while k > 0 and not w.service and w.shapes[k].gpus > room:
            k -= 1
        out.append(k)
    return tuple(out)


# What production queues do with user-requested sizes: (order, blocking), first-fit placement.
POLICY_SEEDS = {"fifo": ("arrival", "strict"), "fifo+backfill": ("arrival", "backfill"),
                "priority+bf": ("priority", "backfill"), "edf+bf": ("earliest deadline", "backfill"),
                "sjf+bf": ("shortest first", "backfill")}


def policy_candidates(spec: PlanSpec, shapes: Optional[tuple] = None) -> dict:
    shapes = requested_shapes(spec) if shapes is None else shapes
    orders = _orders(spec, shapes)
    return {name: Candidate(shapes, orders[o], "firstfit", b) for name, (o, b) in POLICY_SEEDS.items()}


def _seed_candidates(spec: PlanSpec, prioritised: bool) -> list:
    """(name, Candidate) for every seed, the production policies first. Without prioritisation the
    rest keep the original nested order."""
    policies = [(f"policy {k}", c) for k, c in policy_candidates(spec).items()]
    out = []
    for sname, shapes in _shape_seeds(spec).items():
        for oname, order in _orders(spec, shapes).items():
            for pl, bl in SEED_SETTINGS:
                out.append((f"{sname} / {oname}", (sname, oname), Candidate(shapes, order, pl, bl)))
    if prioritised:
        rank = {k: i for i, k in enumerate(_SEED_PRIORITY)}
        setting = {k: i for i, k in enumerate(SEED_SETTINGS)}
        out.sort(key=lambda x: (setting[(x[2].placement, x[2].blocking)] > 1, rank.get(x[1], len(rank)),
                                setting[(x[2].placement, x[2].blocking)]))
    return policies + [(name, c) for name, _, c in out]


def optimize(spec: PlanSpec, budget: int = 300, seed: int = 0, verify: bool = True,
             exact_limit: int = EXACT_LIMIT, time_limit: Optional[float] = None,
             extra_seeds: Optional[list] = None, default_seeds: bool = True, workers: int = 1,
             engine: str = "python", chains: Optional[int] = None, algorithm: str = "default") -> Plan:
    """Search allocations for `spec` and return the best plan found (deterministic for a seed).

    Seeds (shape rule x priority order x scheduler setting) give a starting set; an iterated local
    search then spends `budget` evaluations on random and directed moves from the current plan,
    restarting from a perturbed elite seed whenever it stalls.

    `time_limit` (seconds) bounds the whole search, for large clusters: seeds are then tried most
    promising first, at most 40% of the time goes to seeds, and the search stops when time runs out.
    The best plan found so far is always returned (never worse than the naive baseline). With a time
    limit the result depends on machine speed; without one it is fully deterministic.

    `workers` > 1 runs that many independent searches in parallel processes (gpusched.parallel) and
    keeps the best; `default_seeds=False` starts only from the naive plan and `extra_seeds`.

    `engine` runs the simulations: `python`, `native` (compiled, the same plan sooner), `cuda` or `auto`
    (gpusched.native). With `chains` > 0 (default for cuda) the local search becomes that many
    searches in lock-step, each taking `budget` steps, simulated as one batch per step.

    `algorithm` replaces the local search by a published one: see gpusched.research."""
    if algorithm != "default":
        from . import research

        if algorithm not in research.ALGORITHMS:
            raise ValueError(f"unknown algorithm {algorithm!r}: choose from {', '.join(research.ALGORITHMS)}")
        if algorithm == "atc":
            extra_seeds = list(extra_seeds or []) + research.atc_seeds(spec)
    eng = None
    if engine != "python":
        from . import native

        eng = native.open_engine(spec, engine)
    if workers > 1 and eng is None and algorithm in ("default", "atc"):  # compiled engines already use every core
        from .parallel import optimize_parallel

        return optimize_parallel(spec, workers, budget=budget, seed=seed, verify=verify, exact_limit=exact_limit,
                                 time_limit=time_limit, extra_seeds=extra_seeds)
    t0 = time.perf_counter()
    deadline = None if time_limit is None else t0 + time_limit

    def out_of_time(fraction: float = 1.0) -> bool:
        return deadline is not None and time.perf_counter() - t0 >= fraction * time_limit
    W = spec.workloads
    cache: dict = {}
    trace: list = []
    chains = (native.DEFAULT_CHAINS[eng.kind] if chains is None else chains) if eng else 0

    def ev(c: Candidate) -> Outcome:
        k = c.key()
        if k not in cache:
            cache[k] = eng.evaluate([c])[0] if eng else evaluate(spec, c)
        return cache[k]

    def ahead(cands: list) -> None:  # simulate a batch at once, for ev to find in the cache
        new = {c.key(): c for c in cands if c.key() not in cache} if eng else {}
        if new:
            cache.update(zip(new, eng.evaluate(list(new.values()))))

    n_shapes = tuple(0 for _ in W)
    naive = Candidate(n_shapes, _orders(spec, n_shapes)["as written"], "firstfit", "strict")
    baseline = ev(naive)

    best_c, best_o, best_name = naive, baseline, "naive baseline"  # so a plan is never worse than the baseline
    seeds = [(baseline.score, naive)]
    named = [(f"given seed {k + 1}", c) for k, c in enumerate(extra_seeds or [])]
    named += _seed_candidates(spec, prioritised=deadline is not None) if default_seeds else []
    for at, (name, c) in enumerate(named):
        if out_of_time(0.4) and len(seeds) > 1:
            break
        if at % 32 == 0:
            ahead([x for _, x in named[at:at + 32]])
        o = ev(c)
        seeds.append((o.score, c))
        if o.score < best_o.score - 1e-9:
            best_c, best_o, best_name = c, o, name
    trace.append((len(cache), best_o.score))
    elites = []
    for sc, c in sorted(seeds, key=lambda x: x[0]):
        if all(c.key() != e.key() for e in elites):
            elites.append(c)
        if len(elites) == 4:
            break

    exact = decision_space(spec) <= exact_limit and deadline is None
    if exact:  # small enough: try every allocation, so the result is optimal within the model
        c, o = _exhaustive(spec, ev, ahead if eng else None)
        if o.score < best_o.score - 1e-9:
            best_c, best_o = c, o
        best_name = "exhaustive search (optimal)"
        budget = 0
    evaluated = 0
    if algorithm not in ("default", "atc") and budget > 0:
        c, o, _ = research.search(algorithm, spec, ev, (best_c, best_o), budget, seed, out_of_time)
        if o.score < best_o.score - 1e-9:
            best_c, best_o = c, o
            trace.append((len(cache), o.score))
        budget = 0
    elif chains > 0 and budget > 0:
        c, o, evaluated = native.search_chains(spec, eng, seeds, (best_c, best_o), chains, budget, seed, out_of_time)
        if o.score < best_o.score - 1e-9:
            best_c, best_o = c, o
            trace.append((len(cache) + evaluated, o.score))
        budget = 0
    rng = random.Random(seed)
    elastic = [i for i, w in enumerate(W) if w.elastic]
    cur_c, cur_o = best_c, best_o
    stall, restarts = 0, 0
    patience = max(30, budget // 6)
    polish_from = int(budget * 0.7)  # the last 30% of the budget only refines the best plan
    for step in range(budget):
        if out_of_time():
            break
        if step == polish_from:
            cur_c, cur_o, stall = best_c, best_o, 0
        c = None
        if rng.random() < 0.35:
            c = _directed_move(spec, cur_c, cur_o, rng)
        if c is None:
            c = _random_move(spec, cur_c, rng, elastic)
        if c.key() == cur_c.key():
            stall += 1
            continue
        o = ev(c)
        if o.score < best_o.score - 1e-9:
            best_c, best_o = c, o
            cur_c, cur_o = c, o
            stall = 0
            trace.append((len(cache), o.score))
        elif o.score <= cur_o.score + 1e-9:
            cur_c, cur_o = c, o  # drift across plateaus
            stall += 1
        else:
            stall += 1
        if stall >= patience and step < polish_from:  # restart: perturb the best plan or an elite seed
            restarts += 1
            base = best_c if restarts % 2 else elites[(restarts // 2) % len(elites)]
            for _ in range(3):
                base = _random_move(spec, base, rng, elastic)
            cur_c, cur_o = base, ev(base)
            stall = 0
        elif stall >= patience:
            cur_c, cur_o, stall = best_c, best_o, 0

    if eng:  # compiled outcomes carry only times: recompute the two that are kept, in Python
        fast = best_o.score
        best_o, baseline = evaluate(spec, best_c), evaluate(spec, naive)
        if abs(best_o.score - fast) > 1e-9 * max(1.0, abs(fast)):
            raise RuntimeError(f"the {eng.kind} engine disagrees with the simulator "
                               f"({fast!r} against {best_o.score!r}): please report this")
    return finish(spec, best_c, best_o, baseline, best_name, len(cache) + evaluated, t0, trace, exact, verify)


def finish(spec: PlanSpec, best_c: Candidate, best_o: Outcome, baseline: Outcome, name: str, evaluations: int,
           t0: float, trace: list, exact: bool, verify: bool = True) -> Plan:
    """The Plan for a chosen candidate: replayed under the independent verifier when `verify`."""
    if verify:
        from .verify import audited_simulate

        result, report = audited_simulate(spec.cluster, build_jobs(spec, best_c), sched_config(spec, best_c))
        best_o = evaluate(spec, best_c, result)
    else:
        from .verify import Report

        report = Report("not verified")
    return Plan(spec, best_c, best_o, baseline, name, evaluations, time.perf_counter() - t0, report, trace, exact)


def right_size(spec: PlanSpec, budget: int = 150, seed: int = 0, max_nodes: Optional[int] = None,
               engine: str = "python") -> tuple:
    """Find the smallest node count on which every workload finishes and meets its deadline.

    Returns (nodes, plan), or (None, plan at max_nodes) if no size up to max_nodes works."""
    if spec.pools:
        raise SpecError("right-sizing supports a single-pool cluster; size each pool's node count by hand")
    plan = None
    for n in range(1, (max_nodes or spec.cluster.nodes * 4) + 1):
        cfg = replace(spec.cluster, nodes=n)
        try:
            sized = _resize(spec, cfg)
        except SpecError:
            continue
        plan = optimize(sized, budget, seed, verify=False, engine=engine)
        if plan.best.unfinished == 0 and plan.best.misses == 0:
            return n, optimize(sized, budget, seed, engine=engine)
    return None, plan


def _resize(spec: PlanSpec, cfg: ClusterConfig) -> PlanSpec:
    if spec.raw is None:
        raise SpecError("right-sizing needs a spec built by parse_spec")
    data = json.loads(json.dumps(spec.raw))
    data.setdefault("cluster", {})["nodes"] = cfg.nodes
    return parse_spec(data, spec.objective)


# --------------------------------------------------------------------------- report
def _fmt(v, unit="") -> str:
    if v is None:
        return "-"
    if isinstance(v, float) and math.isinf(v):
        return "never"
    return f"{v:,.1f}{unit}" if isinstance(v, float) else f"{v}{unit}"


MAX_ROWS = 40  # above this many workloads the report shows only late workloads and services


def render(plan: Plan, width: int = 48) -> str:
    spec, cfg, d = plan.spec, plan.spec.cluster, plan.to_dict()
    where = (" + ".join(f"{p.name}: {p.cfg.nodes} x {p.cfg.gpus_per_node} {p.gpu.name}" for p in spec.pools)
             + f" ({cfg.total_gpus} GPUs)") if spec.pools else         f"{cfg.nodes} nodes x {cfg.gpus_per_node} {spec.gpu.name} ({cfg.total_gpus} GPUs, {cfg.topology})"
    out = [f"Workload plan: {where}, objective: {spec.objective}",
           (f"Tried all {decision_space(spec):,} allocations in {plan.seconds:.1f} s: this plan is optimal within the "
            f"planner's model; " if plan.exact else
            f"Searched {plan.evaluations} allocations in {plan.seconds:.1f} s (best seed: {plan.seed_name}); ")
           + f"scheduler: {plan.candidate.placement} placement, {plan.candidate.blocking} blocking",
           ("Allocation verified: every rule in gpusched.verify holds" if plan.report.ok
            else f"ALLOCATION FAILED VERIFICATION:\n{plan.report}"), ""]
    for w in d["warnings"]:
        out.append(f"warning: {w}")
    rw = max(2, len(str(len(plan.candidate.order))))  # rank column width
    hdr = f"{'#':>{rw}}  {'WORKLOAD':<18} {'KIND':<9} {'SHAPE':<22} {'START':>6} {'END':>7} {'DEADLINE':>8}  STATUS"
    out += [hdr, "-" * len(hdr)]
    rank = {i: k for k, i in enumerate(plan.candidate.order, 1)}
    big = len(d["workloads"]) > MAX_ROWS
    shown = [i for i, r in enumerate(d["workloads"])
             if not big or r["deadline_met"] is False or r["kind"] == "inference" or r["end_h"] is None]
    for i in shown[:MAX_ROWS] if big else shown:
        r = d["workloads"][i]
        if r["kind"] == "inference" and r["end_h"] is None:
            status = "serving" if r["start_h"] is not None else "NOT PLACED"
            if r.get("peak_late_h"):
                status += f", peaks {r['peak_late_h']:.1f} h short"
        elif r["end_h"] is None or math.isinf(r["end_h"]):
            status = "NOT SCHEDULED"
        elif r["deadline_met"] is None:
            status = "done"
        elif r["deadline_met"]:
            status = f"met ({r['deadline_h'] - r['end_h']:.1f} h slack)"
        else:
            status = f"LATE by {r['end_h'] - r['deadline_h']:.1f} h"
        out.append(f"{rank.get(i, 'R' if spec.workloads[i].running else 'S'):>{rw}}  {r['name'][:18]:<18} {r['kind']:<9} {r['shape'][:22]:<22} "
                   f"{_fmt(r['start_h']):>6} {_fmt(r['end_h']):>7} {_fmt(r['deadline_h']):>8}  {status}")
    out.append("(# = priority rank, S = service, R = already running; both placed first; times in hours)"
               if any(w.running for w in spec.workloads) else
               "(# = priority rank, S = service, placed first; times in hours)")
    if big:
        hidden = len(d["workloads"]) - min(len(shown), MAX_ROWS)
        out.append(f"({len(d['workloads'])} workloads: showing late workloads and services only; {hidden} more not shown. "
                   f"Write every row with --plan-json.)")

    horizon = max([plan.best.makespan] + [r["deadline_h"] or 0 for r in d["workloads"]]) or 1.0
    if not big:
        out += ["", f"Timeline 0 .. {horizon:.1f} h  (# running, | deadline)"]
    for r in ([] if big else d["workloads"]):
        line = [" "] * width
        if r["start_h"] is not None:
            a = int(r["start_h"] / horizon * width)
            end = horizon if r["end_h"] is None or math.isinf(r["end_h"]) else r["end_h"]
            b = max(a + 1, int(math.ceil(end / horizon * width)))
            for x in range(a, min(b, width)):
                line[x] = "#"
        if r["deadline_h"] is not None:
            line[min(width - 1, int(r["deadline_h"] / horizon * width))] = "|"
        out.append(f"  {r['name'][:18]:<18} [{''.join(line)}] {','.join(r['nodes'])}")

    b, o = plan.baseline, plan.best
    out += ["", "Compared with a naive allocation (minimum GPUs, submission order, first-fit, strict FIFO):",
            f"  {'':<26}{'naive':>10}{'planned':>10}{'change':>9}"]
    for label, key in (("makespan (h)", "makespan"), ("mean completion (h)", "mean_jct"),
                       ("deadline misses", "misses"), ("weighted lateness (h)", "tardiness"),
                       ("GPU-hours (finite jobs)", "gpu_hours"), ("unfinished workloads", "unfinished")):
        a, v = getattr(b, key), getattr(o, key)
        ch = plan.improvement(key)
        f = "{:>10,.0f}" if isinstance(a, int) else "{:>10,.1f}"
        out.append(f"  {label:<26}{f.format(a)}{f.format(v)}{'' if ch is None else f'{ch:+.0%}':>9}")
    if spec.priced:
        out.append(f"  {'cost of finite jobs':<26}{b.cost:>10,.0f}{o.cost:>10,.0f}")

    out += ["", "How each workload was sized:" if not big else
            "(Sizing notes for each workload are in the --plan-json output.)"]
    for r in ([] if big else d["workloads"]):
        out.append(f"  {r['name']}: " + "; ".join(r["notes"]))
        if len(r["options"]) > 1:
            out += [f"      option: {o}" for o in r["options"]]
    return "\n".join(out)


# --------------------------------------------------------------------------- CLI
def add_arguments(p: argparse.ArgumentParser, positional: bool = True) -> None:
    if positional:
        p.add_argument("spec", help="workload description (JSON)")
    p.add_argument("--objective", choices=OBJECTIVES, help="override the description's objective")
    p.add_argument("--budget", type=int, default=300, help="local-search steps after the seeds (default 300)")
    p.add_argument("--time-limit", type=float, metavar="SECONDS",
                   help="stop searching after this many seconds and return the best plan so far (large clusters)")
    p.add_argument("--exact-limit", type=int, default=EXACT_LIMIT,
                   help=f"try every allocation when there are at most this many (default {EXACT_LIMIT:,}; 0 = never)")
    p.add_argument("--seed", type=int, default=0, help="random seed of the search")
    p.add_argument("--right-size", action="store_true", help="find the smallest cluster that meets every deadline")
    p.add_argument("--plan-json", metavar="OUT", help="write the plan as JSON")
    p.add_argument("--emit-jobs", metavar="OUT", help="write the planned jobs for `main.py --cli --jobs`")
    p.add_argument("--workers", type=int, default=1,
                   help="independent searches in parallel processes (default 1); 0 = one per CPU")
    p.add_argument("--engine", choices=("python", "native", "cuda", "auto"), default="python",
                   help="what simulates candidate plans: native and cuda are compiled (python -m gpusched.native build)")
    p.add_argument("--algorithm", choices=("default", "lahc", "dlas", "ig", "atc", "portfolio"), default="default",
                   help="the local search: the planner's own, or a published one (docs/research-algorithms.md)")
    p.add_argument("--bounds", action="store_true",
                   help="also print lower bounds: how much better any plan could be")
    p.add_argument("--chains", type=int, metavar="K",
                   help="run K local searches in lock-step, one batch per step (default: 256 with cuda, else off)")
    p.add_argument("--split", choices=("pool",),
                   help="plan each GPU pool on its own (in parallel), then merge and polish: for large clusters")
    p.add_argument("--risk", type=int, metavar="N",
                   help="re-run the plan N times with uncertain run times; report deadline probabilities")
    p.add_argument("--calibration", metavar="FILE",
                   help="calibration from python -m gpusched.calibrate: measured MFU per training method")
    p.add_argument("--export", choices=("slurm", "kueue"), help="write the plan for a production scheduler")
    p.add_argument("--export-dir", metavar="DIR", help="where --export writes (default: plan-<format>)")


def run(spec_path: str, args) -> int:
    try:
        if getattr(args, "calibration", None):
            with open(spec_path, encoding="utf-8") as f:
                data = json.load(f)
            with open(args.calibration, encoding="utf-8") as f:
                cal = json.load(f)
            data.setdefault("planning", {}).update(cal.get("planning", {}))
            spec = parse_spec(data, args.objective)
        else:
            spec = load_spec(spec_path, args.objective)
    except (OSError, SpecError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    engine = getattr(args, "engine", "python")
    if engine != "python" and getattr(args, "split", None):
        print("error: --split does not support --engine", file=sys.stderr)
        return 2
    if engine in ("native", "cuda"):
        from . import native

        try:
            native.open_engine(spec, engine)
        except (native.Unsupported, native.EngineError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    if args.right_size:
        nodes, plan = right_size(spec, max(50, args.budget // 2), args.seed, engine=engine)
        if nodes is None:
            print(f"No cluster up to {spec.cluster.nodes * 4} nodes meets every deadline; best effort below.\n")
        else:
            print(f"Smallest cluster that meets every deadline: {nodes} nodes "
                  f"(described: {spec.cluster.nodes}).\n")
        if plan is None:
            print("error: no cluster size can hold these workloads", file=sys.stderr)
            return 2
    else:
        if getattr(args, "split", None):
            from .parallel import optimize_split

            plan = optimize_split(spec, args.budget, args.seed, time_limit=args.time_limit, workers=args.workers)
        else:
            plan = optimize(spec, args.budget, args.seed, exact_limit=args.exact_limit, time_limit=args.time_limit,
                            workers=args.workers if args.workers != 0 else (os.cpu_count() or 1),
                            engine=engine, chains=getattr(args, "chains", None),
                            algorithm=getattr(args, "algorithm", "default"))
    print(render(plan))
    if getattr(args, "bounds", False):
        from . import research

        print()
        print(research.render_bounds(plan))
    if getattr(args, "risk", None):
        from . import risk

        print()
        print(risk.render(risk.assess(plan, args.risk)))
    if args.plan_json:
        with open(args.plan_json, "w", encoding="utf-8") as f:
            json.dump(plan.to_dict(), f, indent=2, default=lambda x: None)
        print(f"\nplan written to {args.plan_json}")
    if args.emit_jobs:
        from .workloads import save_jobs

        save_jobs(args.emit_jobs, plan.jobs())
        print(f"jobs written to {args.emit_jobs} (services have duration {SERVICE_HOURS:g} h)")
    if args.export:
        from . import exporters

        outdir = args.export_dir or f"plan-{args.export}"
        files = (exporters.export_slurm if args.export == "slurm" else exporters.export_kueue)(plan, outdir)
        print(f"{args.export} export: {len(files)} files in {outdir}")
    if not plan.report.ok:
        return 1
    return 0 if plan.best.unfinished == 0 else 1


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    p = argparse.ArgumentParser(prog="python -m gpusched.planner", description=__doc__.split("\n")[0])
    add_arguments(p)
    args = p.parse_args(argv)
    return run(args.spec, args)


if __name__ == "__main__":
    sys.exit(main())
