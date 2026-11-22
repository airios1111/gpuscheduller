"""The 15 dashboard modules ("builds"), organised in 5 phases like the storyboard.

Each module has:
- `live`: live-cluster panels shown on its page (rendered from /api/state)
- `sections`: analytical models (inputs → /api/model/<module>/<section>)
- `concepts`: the theory, written from the LLNL "Introduction to Parallel Computing" tutorial
  (Blaise Barney & Donald Frederick, LLNL) and the GPU cluster architecture guide.

Text uses a tiny markup the front end renders: "## heading", "- bullet", "**bold**", "`code`".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from . import models as M
from ..live.facility import WORKLOAD_PROFILES

LLNL = ("LLNL — Introduction to Parallel Computing Tutorial (B. Barney, D. Frederick)",
        "https://hpc.llnl.gov/documentation/tutorials/introduction-parallel-computing-tutorial")

PHASES = [
    (1, "Foundational OS Models & Core GPU Lifecycle Controls", "blue"),
    (2, "Resilience, Power/Thermal Caps & Multi-Tenant Scheduling", "teal"),
    (3, "Distributed Collectives, Parallelism & Predictive AI Ops", "purple"),
    (4, "Inference Optimization, Chaos Engineering & Hardware Lifecycle", "orange"),
    (5, "Governance, Post-Training Pipelines & Global Federation", "red"),
]


@dataclass
class Inp:
    key: str
    label: str
    kind: str  # range | select | check | number
    default: object
    lo: float = 0
    hi: float = 100
    step: float = 1
    options: list = field(default_factory=list)
    help: str = ""

    def to_dict(self):
        return dict(self.__dict__)


@dataclass
class Section:
    id: str
    title: str
    fn: Callable
    inputs: list
    intro: str = ""

    def to_dict(self):
        return {"id": self.id, "title": self.title, "intro": self.intro, "inputs": [i.to_dict() for i in self.inputs]}


@dataclass
class Module:
    id: str
    build: int
    phase: int
    tag: str
    title: str
    summary: str
    controls: str
    concepts: str
    live: list = field(default_factory=list)
    sections: list = field(default_factory=list)
    refs: list = field(default_factory=list)

    def to_dict(self):
        return {"id": self.id, "build": self.build, "phase": self.phase, "tag": self.tag, "title": self.title,
                "summary": self.summary, "controls": self.controls, "concepts": self.concepts, "live": self.live,
                "sections": [s.to_dict() for s in self.sections],
                "refs": [{"title": t, "url": u} for t, u in (self.refs or [])]}


def R(key, label, default, lo, hi, step=1, help=""):
    return Inp(key, label, "range", default, lo, hi, step, help=help)


def S(key, label, default, options, help=""):
    return Inp(key, label, "select", default, options=options, help=help)


def B(key, label, default, help=""):
    return Inp(key, label, "check", default, help=help)


GPU_LIST = list(M.GPUS)

MODULES = [
    Module(
        "b01", 1, 1, "FOUNDATION", "Parallel OS Control & Memory Models",
        "Core OS architecture simulator comparing Symmetric (SMP), Asymmetric (AMP) and Separate Supervisor "
        "control models across UMA, NUMA and NORMA memory topologies.",
        "CPU Core Grid, Ready Queue Visualizer, Memory Latency Matrix, Amdahl/Gustafson calculator.",
        """## Flynn's taxonomy (LLNL)
- **SISD** — one instruction stream, one data stream: classic serial computers.
- **SIMD** — every unit runs the same instruction on different data, in lockstep. GPUs execute SIMD instructions (a warp of 32 threads).
- **MISD** — several instruction streams on one data stream; few (if any) real machines.
- **MIMD** — every processor runs its own instructions on its own data: clusters, SMPs, multi-core PCs. A GPU cluster is MIMD across nodes with SIMD inside each GPU.
## Control models (architecture guide)
- **SMP** — all processors are peers under one kernel and one ready queue. Easy load balancing, but the kernel lock becomes contended as cores grow.
- **AMP (master–slave)** — one master runs the kernel, scheduling and I/O; slaves only compute. No lock contention, but the master is a single point of failure and a bottleneck.
- **Separate supervisor** — every node runs its own OS with private memory and coordinates by message passing. Scales across clusters; this is how a GPU cluster is run (one OS per node, a scheduler on top).
## Memory architectures (LLNL)
- **Shared memory / UMA** — identical processors with equal access time to one memory (SMP). Simple global address space, but the CPU–memory path does not scale: more CPUs, more traffic on the shared bus.
- **NUMA** — SMPs linked together; a processor can reach another socket's memory, but more slowly. Needs NUMA-aware placement and affinity.
- **Distributed memory / NORMA** — each processor has private memory; remote data must be sent explicitly (MPI). Scales with processors; the programmer manages communication.
- **Hybrid** — the largest machines combine both: shared-memory nodes (CPUs + GPUs) joined by a network.
## Limits: Amdahl and Gustafson (LLNL)
- Speedup = 1 / (P/N + S), with P the parallel fraction, S = 1 − P and N processors. A 95%-parallel code never beats ~20×.
- **Strong scaling** keeps the problem fixed (Amdahl); **weak scaling** grows it with N (Gustafson) — the goal is a bigger problem in the same time.
- Problems whose parallel fraction grows with problem size are more scalable.
## Try it
- Set 64 cores with SMP: the kernel-lock contention metric climbs. Switch to Separate supervisor: throughput keeps scaling.
- Switch memory to NORMA with remote access 0.5: memory latency explodes; tick affinity / lower remote access to recover.""",
        live=[],
        sections=[
            Section("os", "Control model × memory architecture simulator", M.b01_os, [
                S("control", "Control model", "smp", [["smp", "SMP — symmetric"], ["amp", "AMP — master/slave"], ["sep", "Separate supervisor"]]),
                S("memory", "Memory architecture", "numa", [["uma", "UMA"], ["numa", "NUMA"], ["norma", "NORMA"]]),
                R("cores", "Cores", 16, 4, 64, 4), R("sockets", "Sockets / nodes", 4, 1, 8, 1),
                R("load", "Offered load (× capacity)", 0.8, 0.2, 1.5, 0.05),
                R("remote_frac", "Remote memory accesses", 0.3, 0, 1, 0.05), B("affinity", "Processor affinity", True)]),
            Section("amdahl", "Amdahl's & Gustafson's laws", M.b01_amdahl, [
                R("parallel_fraction", "Parallel fraction P", 0.95, 0.5, 0.999, 0.001),
                R("processors", "Processors N", 1024, 1, 100000, 1)]),
        ],
        refs=[LLNL]),
    Module(
        "b02", 2, 1, "GPU PIVOT", "GPU Adaptation & Active Lifecycle Controls",
        "CPU scheduling translated to GPU cluster management with live telemetry feedback (SM utilisation, VRAM, "
        "temperature) and active process controls, driven by the agent hierarchy.",
        "Allocate, Terminate, Suspend, Resume, Benchmark and Snapshot buttons; agent hierarchy; queues.",
        """## Lifecycle (architecture guide)
- **Allocate** binds GPUs (SMs and VRAM) to a job — here, the class agents place jobs; *Allocate now* overrides them.
- **Suspend / Resume** — context state is saved (checkpoint) and the GPUs are freed; resume continues from it.
- **Terminate** reclaims the resources; progress is lost.
- **Benchmark** measures TFLOPS and memory bandwidth of a GPU (here derived from the simulated power, thermal and straggler state).
- **Snapshot** persists the full state for recovery (dump/restore).
## Scheduling (LLNL: load balancing)
- With a barrier, the slowest task sets the pace — keep work evenly spread.
- **Scheduler / task pool**: when task cost is unpredictable, each worker takes a new piece from a queue as it finishes. The class agents do exactly this for GPU jobs.
- **Gang scheduling / space sharing**: all pods of a distributed job are started together on a dedicated set of GPUs (all-or-nothing), avoiding synchronisation stalls.
## The agent hierarchy
- The **supervisor** runs a feedback loop every simulated minute: it measures the KPIs, compares them with the targets and tunes headroom, preemption wait, class shares, aging, checkpoint interval and optimizer weight.
- **Class agents** (interactive, batch, long-running) each own a queue and their own algorithms.
- **Node agents** watch GPUs and cordon failing nodes; **facility agents** handle autoscaling, cloud bursting, chaos, canaries and maintenance.""",
        live=["hierarchy", "cluster", "lifecycle", "queues", "jobs", "events", "params", "algorithms"]),
    Module(
        "b03", 3, 1, "FABRIC & SLICING", "Interconnect Topologies & MIG Partitioning",
        "Multi-node fabric model comparing NVLink, PCIe and InfiniBand bottlenecks alongside hardware-level "
        "Multi-Instance GPU (MIG) slicing.",
        "Fabric Selector, Bottleneck Meter, MIG Profile Partitioner (1g.5gb to 7g.40gb).",
        """## Interconnect tiers (architecture guide)
- **NVLink / NVSwitch** connects GPUs inside a node (hundreds of GB/s); **PCIe** connects GPUs to the host; **InfiniBand / RoCE** connects nodes. Any tier can stall a collective.
## Communication costs (LLNL)
- **Latency** is the time to send a 0-byte message (µs); **bandwidth** is data per second. Many small messages are latency-bound: pack them into fewer, larger ones.
- Communication always costs: CPU/GPU cycles to package data, waiting at synchronisation points, and contention for shared bandwidth.
- **Granularity** = computation / communication. Coarse grain usually wins because communication is expensive relative to compute.
## MIG (architecture guide)
- MIG splits one A100/H100 into isolated instances (1g.5gb … 7g.40gb), each with its own SMs, L2 slices and memory controllers — QoS for multi-tenant inference.
- Profiles may only start at fixed offsets (7g@0, 4g@0, 3g@0/4, 2g@0/2/4, 1g@0–6), so packing is a puzzle: two 4g never share a GPU.
## Try it
- Switch the inter-node link to Ethernet 100 GbE: the bottleneck meter moves to the network.
- Untick GPUDirect: data is staged through host memory over PCIe.""",
        live=["cluster"],
        sections=[
            Section("fabric", "Interconnect bottleneck meter (hierarchical AllReduce)", M.b03_fabric, [
                S("intra", "Intra-node fabric", list(M.INTRA)[0], [[k, k] for k in M.INTRA]),
                S("inter", "Inter-node fabric", list(M.INTER)[0], [[k, k] for k in M.INTER]),
                R("gpus_per_node", "GPUs per node", 8, 2, 8, 1), R("nodes", "Nodes", 16, 1, 256, 1),
                R("payload_gb", "Gradient payload (GB)", 10, 0.1, 100, 0.1), B("gpudirect", "GPUDirect RDMA", True)]),
            Section("mig", "MIG profile partitioner", M.b03_mig, [
                S("model", "GPU model", "A100 40GB", [[k, k] for k in M.MIG_MODELS]),
                R("gpus", "GPUs available", 4, 1, 8, 1), R("p7", "7g instances", 0, 0, 8), R("p4", "4g instances", 1, 0, 8),
                R("p3", "3g instances", 2, 0, 16), R("p2", "2g instances", 1, 0, 24), R("p1", "1g instances", 3, 0, 56)]),
        ],
        refs=[LLNL]),
    Module(
        "b04", 4, 2, "FAULT TOLERANCE", "Fault Injection & Workload Presets",
        "Active fault-injection triggers (thermal throttling, ECC memory errors, link drops) with automatic "
        "checkpoint recovery, and LLM training vs. inference workload presets.",
        "Fault Trigger Panel, Auto-Recovery Timer, Workload Profile Switcher.",
        """## What happens on a fault
- **Uncorrectable ECC / Xid**: the GPU leaves service; the job on it restarts from its last checkpoint (work since then is lost); the GPU returns after the repair timer.
- **Thermal spike**: the GPU crosses the throttle temperature (87 °C) and runs at 70% clock until it cools below 82 °C — every pod of the job waits for it (LLNL: the slowest task determines overall performance).
- **Link drop**: the node's InfiniBand link goes down; multi-node jobs that use it fail (their collectives break); single-node jobs keep running; the node takes no new multi-node work until the link recovers.
- **Straggler**: a GPU at 50% speed slows its whole job.
## Recovery
- Node agents cordon a node with 2+ failed GPUs; the supervisor's checkpoint interval follows Young's formula from the observed interruption rate.
## Workload profiles
- **LLM training**: few users, many multi-node gang jobs. **Inference serving**: a flood of short interactive requests. **Mixed**: the default.""",
        live=["cluster", "faults", "events", "alerts"]),
    Module(
        "b05", 5, 2, "FACILITY & QOS", "Power/Thermal Caps & Priority Queues",
        "Hardware TDP limiters, cooling fan curves, and multi-tenant priority queues with preemption logic and "
        "SLA latency breach alerts.",
        "TDP Wattage Slider, Fan Curve Selector, Preemptive Priority Scheduler, SLA alerts.",
        """## Power and thermal (architecture guide)
- **TDP caps** limit each GPU's power. Clock speed scales roughly with the cube root of power above ~50% TDP, so a moderate cap costs little speed and saves a lot of energy.
- **Fan curves** trade noise/fan power for temperature: *quiet* runs ~10 °C hotter and can push busy GPUs over the 87 °C throttle point; *performance* runs cooler but adds cooling power (PUE).
## QoS
- Interactive jobs have the highest priority and their own headroom; after waiting *Interactive preempt after* seconds they may preempt lower-priority work.
- **SLA alerts** fire when interactive p95 wait exceeds its target, when long jobs starve, when preemptions get too frequent or when GPUs throttle.""",
        live=["cluster", "power", "qos", "alerts", "params"],
        sections=[Section("power", "Performance and efficiency vs power cap", M.b05_power, [
            S("gpu", "GPU", "H100 SXM", [["H100 SXM", "H100 SXM (700 W)"]]), R("tdp", "Power cap (W)", 450, 200, 700, 25)])]),
    Module(
        "b06", 6, 2, "ECONOMICS & I/O", "Cost/Energy Telemetry & Storage I/O",
        "Real-time $/hr burn rate, TFLOPS/Watt efficiency, and a dataset I/O pipeline comparing a local NVMe cache "
        "against network storage.",
        "$/hr & Efficiency Gauges, NVMe vs. Network Storage Throughput Slider.",
        """## I/O (LLNL)
- I/O is generally an inhibitor of parallelism: it is orders of magnitude slower than memory, and shared file servers become bottlenecks.
- Rule #1: reduce I/O. Use a parallel file system, read large chunks, and let a subset of tasks do the I/O.
- Here a local NVMe read-through cache serves the hits; misses go to network storage. When the per-node read rate cannot keep up with the GPUs' demand, jobs slow down (data stall).
## Economics
- **Burn rate** = powered GPUs × $/GPU-hour + facility power × PUE × $/kWh + cloud burst spend.
- **TFLOPS/W** = achieved TFLOPS / IT power — watch it rise when you cap power and fall when GPUs throttle or sit idle.""",
        live=["cluster", "cost", "storage"],
        sections=[Section("io", "Data-loader feed rate", M.b06_io, [
            R("gpus_per_node", "GPUs per node", 8, 1, 8), R("gb_per_gpu_s", "Read rate per GPU (GB/s)", 0.6, 0.05, 3, 0.05),
            R("nvme_gbs", "Local NVMe (GB/s per node)", 28, 2, 60, 1), R("net_gbs", "Network storage (GB/s per node)", 12.5, 0.5, 50, 0.5),
            R("hit", "NVMe cache hit ratio", 0.8, 0, 1, 0.05)])]),
    Module(
        "b07", 7, 3, "SCALING & NCCL", "Autoscaling & Collective Profiling",
        "Queue-depth autoscaling (node spin-up/drain) and NCCL collective profiling comparing Ring vs. Tree "
        "AllReduce/AllGather latency.",
        "Autoscaler Thresholds, NCCL Ring/Tree Topology Latency Chart.",
        """## Collectives (LLNL)
- **Point-to-point** involves two tasks; **collective** communication involves a group: broadcast, scatter, gather, reduction.
- **Synchronous** (blocking) vs **asynchronous** (non-blocking): overlapping computation with communication is the single greatest benefit of asynchronous operations.
## Ring vs tree (architecture guide)
- **Ring** AllReduce is bandwidth-optimal for large payloads: 2(p−1)/p · n/B, but has 2(p−1) latency steps.
- **Double binary tree** has only ~2·log₂(p) latency steps: it wins for small messages and very large node counts.
## Autoscaling
- When queued demand exceeds free GPUs by the threshold, the autoscaler boots powered-off nodes (spin-up delay); nodes idle longer than the idle timeout are powered off, down to the minimum.""",
        live=["cluster", "autoscaler", "cost"],
        sections=[Section("nccl", "Ring vs tree AllReduce (alpha-beta model)", M.b07_nccl, [
            R("nodes", "Nodes p", 64, 2, 4096, 1), R("alpha_us", "Latency α (µs)", 6, 0.5, 50, 0.5),
            R("bw_gbs", "Link bandwidth B (GB/s)", 50, 5, 450, 5), R("message_mb", "Message size (MB)", 64, 1, 4096, 1)])],
        refs=[LLNL]),
    Module(
        "b08", 8, 3, "RACK & MTTR", "Checkpoint MTTR & Rack Topology View",
        "Synchronous vs. asynchronous checkpoint overhead analytics (MTTR) with an interactive physical rack "
        "heatmap of GPU health and NVSwitch links.",
        "Sync/Async Checkpoint Toggle, Interactive Rack & NVSwitch Heatmap.",
        """## Checkpointing (architecture guide)
- **Synchronous** checkpoints pause training while the full model state is written to storage.
- **Asynchronous** checkpoints stage the state in host DRAM and flush to NVMe/object storage in the background — a much shorter pause and a lower Mean Time To Recovery.
- **Young's formula**: the best interval ≈ √(2 × checkpoint cost × MTBF). The live supervisor applies it to the long-running jobs automatically.
## Rack view
- The heatmap groups GPUs by rack and node; NVSwitch links inside a node are shown as dashed NVLink domains; node borders show health, power state, link state and upgrades.""",
        live=["rack", "ckpt", "events"],
        sections=[Section("mttr", "Checkpoint overhead and MTTR", M.b08_mttr, [
            R("params_b", "Model size (B params)", 70, 1, 1000, 1), R("bytes_per_param", "Bytes per param (state)", 16, 2, 20, 1),
            R("storage_gbs", "Storage write (GB/s)", 50, 1, 500, 1), R("staging_gbs", "Host staging (GB/s)", 200, 10, 1000, 10),
            R("interval_min", "Interval (min)", 30, 2, 240, 1), R("mtbf_h", "Cluster MTBF (h)", 8, 0.5, 200, 0.5),
            R("restart_min", "Restart overhead (min)", 5, 0.5, 60, 0.5), B("async_ckpt", "Asynchronous", True)])]),
    Module(
        "b09", 9, 3, "3D PARALLELISM", "3D Parallelism & Predictive Maintenance",
        "Data, Tensor and Pipeline parallelism (pipeline bubbles and VRAM split) plus anomaly detection that "
        "forecasts HBM degradation from ECC error trends.",
        "DP/TP/PP Degree Sliders, Pipeline Bubble Visualizer, HBM Health Alerts.",
        """## Partitioning (LLNL)
- **Domain decomposition** splits the data; **functional decomposition** splits the work. Data parallelism is domain decomposition (each replica gets different micro-batches); pipeline parallelism is functional decomposition (each stage owns different layers); tensor parallelism splits each layer's matrices.
- Communication is needed whenever tasks depend on each other's data; keep the chattiest partition (TP) inside the fastest fabric (NVLink).
## 3D parallelism (architecture guide)
- **DP** replicates weights and all-reduces gradients every step. **TP** splits matrix multiplies inside an NVLink domain (all-reduce per layer). **PP** puts layer groups on different nodes and pays a **bubble** of (PP−1)/(m+PP−1) idle time.
## Predictive maintenance
- Correctable ECC errors on a degrading HBM stack rise before it fails. The maintenance agent fits each GPU's error trend and forecasts when it will cross the uncorrectable threshold; optionally it retires the GPU first.""",
        live=["cluster", "ecc", "alerts"],
        sections=[Section("3d", "DP × TP × PP planner", M.b09_3d, [
            R("params_b", "Model size (B params)", 70, 1, 1000, 1), R("layers", "Layers", 80, 8, 160, 1),
            R("hidden", "Hidden size", 8192, 1024, 32768, 256), R("heads", "Attention heads", 64, 8, 256, 8),
            R("seq", "Sequence length", 4096, 512, 32768, 512), R("global_batch", "Global batch (sequences)", 1024, 8, 8192, 8),
            R("micro_batch", "Micro-batch", 1, 1, 16, 1), R("dp", "DP degree", 8, 1, 128, 1), R("tp", "TP degree", 8, 1, 16, 1),
            R("pp", "PP degree", 4, 1, 32, 1), R("zero", "ZeRO stage", 1, 0, 3, 1), B("recompute", "Activation recompute", False),
            R("gpu_mem", "GPU memory (GB)", 80, 16, 192, 8), R("mfu", "MFU", 0.45, 0.1, 0.8, 0.01)])]),
    Module(
        "b10", 10, 4, "INFERENCE & ROOFLINE", "KV-Cache Disaggregation & Roofline",
        "Prefill vs. decode disaggregation with continuous batching, kernel roofline (compute vs. memory bound), "
        "and an exportable cluster health summary.",
        "Prefill/Decode Split, Roofline Plot, Summary Report Generator.",
        """## Inference (architecture guide)
- **Prefill** processes the prompt in parallel: compute-bound. **Decode** generates tokens one at a time: memory-bandwidth-bound (all weights + the KV cache are read every step).
- **Disaggregation** puts them on separate GPU pools so long prompts do not stall token generation; the KV cache is shipped between pools.
- **Continuous batching** adds and removes requests every step; larger decode batches raise arithmetic intensity.
## Roofline
- Attainable FLOP/s = min(peak, arithmetic intensity × bandwidth). Kernels left of the ridge point are memory-bound (decode, norms); right of it compute-bound (prefill GEMMs).""",
        live=["report"],
        sections=[
            Section("serve", "Prefill / decode pools", M.b10_inference, [
                R("params_b", "Model size (B params)", 70, 7, 405, 1), S("gpu", "GPU", "H100 SXM", [[g, g] for g in GPU_LIST]),
                R("tp", "TP per replica", 4, 1, 8, 1), R("replicas", "Replicas", 4, 2, 32, 1),
                R("prefill_share", "Prefill share of replicas", 0.5, 0.1, 0.9, 0.05), R("rate", "Requests/s", 8, 0.5, 40, 0.5),
                R("prompt", "Prompt tokens", 2000, 100, 32000, 100), R("output", "Output tokens", 300, 16, 4000, 16),
                R("max_batch", "Max decode batch", 64, 1, 256, 1), B("disaggregated", "Disaggregated", True)]),
            Section("roofline", "Roofline", M.b10_roofline, [
                S("gpu", "GPU", "H100 SXM", [[g, g] for g in GPU_LIST]), R("efficiency", "Fraction of roof achieved", 0.7, 0.1, 1, 0.05)]),
        ]),
    Module(
        "b11", 11, 4, "CHAOS & BURSTING", "Stress Presets, Chaos & Cloud Bursting",
        "One-click stress storms, automated chaos-engineering schedules for SLA benchmarking, and hybrid cloud "
        "bursting with egress latency and spot-price tracking.",
        "Chaos Schedule Toggle, Cloud Burst Overflow Thresholds & Spot Ticker.",
        """## Chaos engineering
- Inject faults on a schedule (ECC, thermal, link drop, straggler) and watch whether the SLAs hold — resilience you have not tested is resilience you do not have.
## Cloud bursting
- Jobs that wait longer than the threshold overflow to a cloud spot pool (up to a GPU limit). They start after an egress/data-staging delay and cost the current spot price per GPU-hour; the ticker shows the random-walk spot price.
- LLNL: non-local resources (cloud) can be used when local resources are scarce.""",
        live=["cluster", "chaos", "cloud", "alerts"]),
    Module(
        "b12", 12, 4, "KERNELS & CANARIES", "Canary Rollouts & Warp/SM Profiling",
        "Zero-downtime GPU driver/firmware canary rollouts with auto-rollback, alongside low-level CUDA warp "
        "profiling (SM occupancy, register pressure, coalescing).",
        "Canary Rollout Progress Bar, Warp Scheduler & Occupancy Inspector.",
        """## Canary rollouts (architecture guide)
- Upgrades roll out in waves (1 node → 25% → 50% → 100%). Each node is drained (jobs requeued with progress saved), rebooted, then soaked. If the upgraded nodes benchmark slower or fault more than the baseline, the rollout halts and rolls back automatically.
## Warps and occupancy
- A warp is 32 threads executing the same instruction (SIMD in Flynn's terms). An SM holds up to 64 warps; **occupancy** is how many it actually holds, limited by registers, shared memory and blocks per SM.
- **Coalescing**: a warp's loads are served in 32-byte sectors; strided or scattered access wastes bandwidth.""",
        live=["canary", "rack"],
        sections=[Section("occ", "Occupancy & coalescing inspector", M.b12_occupancy, [
            S("arch", "Architecture", "H100 (sm_90)", [[a, a] for a in M.ARCH]), R("threads", "Threads per block", 256, 32, 1024, 32),
            R("regs", "Registers per thread", 64, 16, 255, 1), R("smem_kb", "Shared memory per block (KB)", 16, 0, 227, 1),
            R("stride", "Access stride (elements)", 1, 1, 32, 1), S("elem_bytes", "Element size", 4, [[1, "1 B"], [2, "2 B"], [4, "4 B"], [8, "8 B"], [16, "16 B"]])])]),
    Module(
        "b13", 13, 5, "FINOPS, SECURITY & ESG", "ROI/TCO, TEE Security & Carbon Scheduling",
        "Multi-year TCO/ROI forecasting, confidential computing (TEE) with encrypted interconnects, audit logs, and "
        "low-carbon grid job shifting.",
        "TCO Forecast Curve, TEE Enclave Toggle, Carbon Grid Window Scheduler, Audit log export.",
        """## FinOps
- TCO = capex + energy (IT power × PUE) + operations over the system's life; ROI compares it with the value of the GPU-hours actually used — utilisation is the biggest lever.
## Confidential computing
- TEEs encrypt GPU memory traffic and interconnects to isolate tenants. Modelled cost here: ~3% compute overhead, ~5% more for multi-node jobs (encrypted NVLink/IB). Toggle it on the live cluster.
- The audit log (JSON Lines) records every operator and agent decision.
## Carbon-aware scheduling
- Grid carbon intensity changes through the day; deferrable batch training can move into the cleanest window that still meets its deadline.""",
        live=["tee", "cost"],
        sections=[
            Section("tco", "TCO / ROI forecast", M.b13_tco, [
                R("gpus", "GPUs", 512, 8, 16384, 8), R("capex_per_gpu", "Capex per GPU ($)", 40000, 5000, 80000, 1000),
                R("years", "Years", 5, 1, 8, 1), R("depreciation_years", "Depreciation (years)", 4, 1, 8, 1),
                R("utilization", "Utilisation", 0.7, 0.1, 1, 0.05), R("value_per_gpu_h", "Value per GPU-hour ($)", 2.5, 0.5, 10, 0.1),
                R("pue", "PUE", 1.3, 1.05, 2, 0.05), R("energy_price", "Energy ($/kWh)", 0.10, 0.02, 0.4, 0.01)]),
            Section("carbon", "Carbon window scheduler", M.b13_carbon, [
                S("region", "Grid", list(M.GRID)[0], [[k, k] for k in M.GRID]), R("job_hours", "Job length (h)", 6, 1, 24, 1),
                R("window_hours", "Deadline window (h)", 24, 1, 48, 1), R("gpus", "GPUs", 64, 8, 4096, 8)]),
        ]),
    Module(
        "b14", 14, 5, "PRIVACY, DR & REGISTRY", "Federated DP, Geo-DR & Model Registry",
        "Differential-privacy budgets for federated training, cross-region disaster-recovery drills, and a model "
        "registry with promotion gates.",
        "Epsilon Privacy Slider, Region Outage Drill, Model Promotion Gates.",
        """## Differential privacy
- DP-SGD clips each example's gradient and adds Gaussian noise; a smaller ε (stronger privacy) or more training steps need more noise, which costs accuracy.
## Disaster recovery
- **RPO** = data lost (0 with synchronous replication, the replication lag with asynchronous). **RTO** = time until service resumes: detection + failover + scaling the standby.
## Model registry
- Every candidate carries its lineage (parent) and evaluation results; promotion gates (accuracy, safety, latency, regression vs production) decide what ships.""",
        live=[],
        sections=[
            Section("dp", "Privacy budget", M.b14_privacy, [
                R("epsilon", "ε (epsilon)", 3, 0.25, 10, 0.25), R("delta_exp", "δ = 10^-x", 5, 3, 9, 1),
                R("sample_rate", "Sampling rate q", 0.01, 0.001, 0.1, 0.001), R("steps", "Training steps", 10000, 100, 100000, 100)]),
            Section("dr", "Region outage drill", M.b14_georeplication, [
                S("replication", "Replication", "async", [["sync", "synchronous"], ["async", "asynchronous"]]),
                R("lag_s", "Replication lag (s)", 30, 0, 600, 5), R("detect_s", "Detection (s)", 60, 5, 600, 5),
                R("failover_s", "Failover (s)", 180, 10, 1800, 10), R("warm_capacity", "Warm standby capacity", 0.5, 0, 1, 0.05),
                R("scale_up_min", "Scale-up to 100% (min)", 20, 1, 120, 1)]),
            Section("gates", "Promotion gates", M.b14_registry, [
                R("min_accuracy", "Min accuracy", 0.8, 0.5, 0.95, 0.005), R("max_toxicity", "Max toxicity", 0.02, 0, 0.1, 0.001),
                R("max_p95_ms", "Max p95 latency (ms)", 250, 50, 1000, 10), R("max_regression", "Max regression vs prod", 0.01, -0.05, 0.05, 0.005)]),
        ]),
    Module(
        "b15", 15, 5, "AI FACTORY & REPLAY", "RLHF, Speculative Decoding & Incident Replay",
        "RLHF multi-pool orchestration, speculative decoding draft/target pairing, Prometheus metrics, and an "
        "incident timeline scrubber for post-mortems.",
        "RLHF Pool Allocator, Speculative Draft-Model Pairing, Post-Mortem Scrubber, /metrics endpoint.",
        """## RLHF (PPO) pools
- Each step: the **actor** generates (decode, memory-bound), the **reward**, **reference** and **critic** models score (forward passes), then actor and critic **train**. Splitting GPUs between a generation pool and a training pool balances the phases (LLNL: functional decomposition and load balancing).
## Speculative decoding
- A small draft model proposes k tokens; the target verifies them in one forward pass. Expected speedup (Leviathan et al. 2023) = (1 − α^(k+1)) / ((1 − α)(k·c + 1)); co-locate the draft in the target's NVLink domain.
## Post-mortems
- The scrubber replays the cluster's recorded GPU map, KPIs and events at any moment. Metrics are also exported in Prometheus format at `/metrics`.""",
        live=["replay"],
        sections=[
            Section("rlhf", "RLHF pool allocator", M.b15_rlhf, [
                R("actor_b", "Actor (B)", 70, 1, 405, 1), R("critic_b", "Critic (B)", 70, 1, 405, 1), R("reward_b", "Reward (B)", 70, 1, 405, 1),
                R("ref_b", "Reference (B)", 70, 1, 405, 1), R("gpus", "GPUs", 256, 16, 4096, 8), R("prompts", "Prompts per step", 1024, 64, 8192, 64),
                R("gen_tokens", "Generated tokens", 1024, 64, 8192, 64), R("gen_share", "Generation pool share", 0.5, 0.05, 0.95, 0.05),
                R("max_seqs", "Max sequences per replica", 32, 4, 256, 4)]),
            Section("spec", "Speculative decoding", M.b15_speculative, [
                R("acceptance", "Acceptance rate α", 0.7, 0.1, 0.95, 0.01), R("draft_tokens", "Draft tokens k", 4, 1, 12, 1),
                R("cost_ratio", "Draft/target cost c", 0.05, 0.01, 0.5, 0.01)]),
        ]),
]

BY_ID = {m.id: m for m in MODULES}


def registry() -> dict:
    return {"phases": [{"n": n, "title": t, "color": c} for n, t, c in PHASES],
            "modules": [m.to_dict() for m in MODULES],
            "profiles": list(WORKLOAD_PROFILES)}


def coerce(inp: Inp, raw: str):
    if inp.kind == "check":
        return raw in ("1", "true", "on", "yes")
    if inp.kind == "select":
        opts = [o[0] for o in inp.options]
        for o in opts:
            if str(o) == raw:
                return o
        raise ValueError(f"{inp.key}: {raw!r} is not one of {opts}")
    v = float(raw)
    v = min(inp.hi, max(inp.lo, v))
    return int(v) if float(inp.step).is_integer() and float(inp.default).is_integer() else v


def run_section(module_id: str, section_id: str, query: dict) -> dict:
    mod = BY_ID[module_id]
    sec = next(s for s in mod.sections if s.id == section_id)
    kwargs = {}
    for inp in sec.inputs:
        kwargs[inp.key] = coerce(inp, query[inp.key]) if inp.key in query else inp.default
    return sec.fn(**kwargs)
