"""Analytical models behind the dashboard's concept modules.

Every function takes plain keyword arguments (the module's inputs) and returns a
"result" dict the front end renders generically:

    {"metrics": [{"label", "value", "sub", "status"}],
     "charts":  [{"type": "line"|"bar"|"heat"|"gantt"|"grid"|"mig", ...}],
     "tables":  [{"title", "columns", "rows"}],
     "notes":   ["..."]}

These are first-order models (alpha-beta communication costs, roofline, Young/Daly,
Korthikanti activation memory, Leviathan speculative decoding, ...). Each one states its
assumptions in its notes; they are for reasoning about trade-offs, not for sizing purchases.
"""
from __future__ import annotations

import math
import random

from ..live.backend import power_perf
from ..mig import GPU_MODELS as MIG_MODELS, pack as mig_pack

C = {"blue": "#2563eb", "teal": "#0d9488", "purple": "#7c3aed", "orange": "#d97706", "red": "#dc2626",
     "green": "#16a34a", "slate": "#64748b", "pink": "#db2777", "cyan": "#0891b2", "lime": "#65a30d"}
SERIES = [C["blue"], C["orange"], C["teal"], C["purple"], C["red"], C["green"], C["pink"], C["cyan"]]

GPUS = {  # dense BF16 TFLOPS, HBM GB/s, memory GB
    "H100 SXM": {"tflops": 989.0, "bw": 3350.0, "mem": 80.0},
    "A100 SXM 80GB": {"tflops": 312.0, "bw": 2039.0, "mem": 80.0},
    "H200": {"tflops": 989.0, "bw": 4800.0, "mem": 141.0},
}


def metric(label, value, sub="", status="info"):
    return {"label": label, "value": value, "sub": sub, "status": status}


def fmt_s(seconds: float) -> str:
    if seconds < 1e-3:
        return f"{seconds * 1e6:,.1f} µs"
    if seconds < 1:
        return f"{seconds * 1e3:,.2f} ms"
    if seconds < 120:
        return f"{seconds:,.2f} s"
    if seconds < 7200:
        return f"{seconds / 60:,.1f} min"
    return f"{seconds / 3600:,.1f} h"


def fmt_bytes(b: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if b < 1024 or unit == "TB":
            return f"{b:,.1f} {unit}"
        b /= 1024


# ============================================================ Build 01: parallel OS models
LAT_LOCAL = 90.0  # ns


def latency_matrix(memory: str, sockets: int, busy_cores: int = 0) -> list[list[float]]:
    """ns per memory access from socket i to memory homed on socket j."""
    out = []
    for i in range(sockets):
        row = []
        for j in range(sockets):
            hops = min(abs(i - j), sockets - abs(i - j))
            if memory == "uma":  # one shared bus: same for everyone, but it saturates
                row.append(100.0 * (1 + 0.012 * busy_cores))
            elif memory == "numa":
                row.append(LAT_LOCAL + 70.0 * hops)
            else:  # norma: no remote load/store; remote data needs a message (MPI)
                row.append(LAT_LOCAL if i == j else 2500.0 + 300.0 * hops)
        out.append(row)
    return out


def parallel_os(control="smp", memory="numa", cores=16, sockets=4, load=0.8, remote_frac=0.3,
                affinity=True, ticks=5000, seed=1):
    """Tick simulation (1 tick = 10 ns) of three OS control models on one memory architecture.

    Each task does 100 ticks of compute plus 50 memory accesses. Its data is homed on one
    socket; `remote_frac` of its accesses go to data on other sockets.
    - SMP: one ready queue behind one kernel lock (dispatch holds it 6 ticks; waiting cores spin).
    - AMP: core 0 is the master: it runs the scheduler (8 ticks per dispatch) and all I/O
      (4 ticks per task) and runs no user work.
    - Separate supervisor: one OS + queue per socket (dispatch 2 ticks, no global lock);
      tasks queue at their home socket; idle sockets steal work by message (60 ticks).
    """
    cores, sockets = int(cores), max(1, min(int(sockets), int(cores)))
    rng = random.Random(seed)
    per = cores // sockets
    sock_of = [min(c // per, sockets - 1) for c in range(cores)]
    workers = list(range(1, cores)) if control == "amp" else list(range(cores))
    base_lat = latency_matrix(memory, sockets)

    def service(core_sock: int, home: int, busy: int) -> int:
        lat = latency_matrix(memory, sockets, busy) if memory == "uma" else base_lat
        others = [lat[core_sock][j] for j in range(sockets) if j != home] or [lat[core_sock][home]]
        avg = (1 - remote_frac) * lat[core_sock][home] + remote_frac * sum(others) / len(others)
        return int(100 + 50 * avg / 100.0)

    ideal = len(workers) / service(0, 0, 0)
    lam = load * ideal
    queues = [[] for _ in range(sockets if control == "sep" else 1)]
    busy_until = [0] * cores
    busy_ticks = [0] * cores
    lock_free_at = 0
    master_free_at = 0
    master_busy = 0
    lock_wait = 0
    done, resp, mem_lat = 0, [], []
    qlen = []
    for t in range(int(ticks)):
        # arrivals (Bernoulli approximation of Poisson for small lam)
        n_arr = (1 if rng.random() < lam - int(lam) else 0) + int(lam)
        for _ in range(n_arr):
            home = rng.randrange(sockets)
            (queues[home] if control == "sep" else queues[0]).append((t, home))
        busy_now = sum(1 for c in workers if busy_until[c] > t)
        idle = [c for c in workers if busy_until[c] <= t]
        if control == "smp":
            want = [c for c in idle if queues[0]]
            if want and lock_free_at > t:
                lock_wait += len(want)
            if want and lock_free_at <= t:
                if affinity:
                    home = queues[0][0][1]
                    c = next((c for c in want if sock_of[c] == home), want[0])
                else:
                    c = want[0]
                arr, home = queues[0].pop(0)
                s = service(sock_of[c], home, busy_now)
                lock_free_at = t + 6
                busy_until[c] = t + 6 + s
                busy_ticks[c] += 6 + s
                resp.append(t + 6 + s - arr)
                mem_lat.append((s - 100) * 2)
                done += 1
        elif control == "amp":
            if master_free_at <= t and idle and queues[0]:
                arr, home = queues[0].pop(0)
                c = next((c for c in idle if sock_of[c] == home), idle[0]) if affinity else idle[0]
                s = service(sock_of[c], home, busy_now)
                master_free_at = t + 12
                master_busy += 12
                busy_until[c] = t + 12 + s
                busy_ticks[c] += s
                resp.append(t + 12 + s - arr)
                mem_lat.append((s - 100) * 2)
                done += 1
        else:  # separate supervisor
            for c in idle:
                sk = sock_of[c]
                q = queues[sk]
                steal = 0
                if not q:
                    donor = max(range(sockets), key=lambda k: len(queues[k]))
                    if len(queues[donor]) > 2:
                        q, steal = queues[donor], 60
                    else:
                        continue
                arr, home = q.pop(0)
                s = service(sk, home if not steal else home, busy_now)
                busy_until[c] = t + 2 + steal + s
                busy_ticks[c] += 2 + steal + s
                resp.append(t + 2 + steal + s - arr)
                mem_lat.append((s - 100) * 2)
                done += 1
        if t % 50 == 0:
            qlen.append([t * 10 / 1000.0, sum(len(q) for q in queues)])
    util = [100.0 * min(1.0, b / ticks) for b in busy_ticks]
    if control == "amp":
        util[0] = 100.0 * min(1.0, master_busy / ticks)
    thr = done / (ticks * 10e-9) / 1e6  # million tasks/s
    return {"util": util, "done": done, "throughput": thr, "resp_us": (sum(resp) / len(resp) * 0.01) if resp else 0.0,
            "lock_wait_pct": 100.0 * lock_wait / max(1, ticks * len(workers)), "qlen": qlen,
            "master_pct": 100.0 * master_busy / ticks, "mem_ns": (sum(mem_lat) / len(mem_lat)) if mem_lat else 0.0,
            "backlog": sum(len(q) for q in queues), "sock_of": sock_of, "offered": lam / (ticks and 1)}


CTRL_NAMES = {"smp": "SMP (shared kernel, one queue)", "amp": "AMP (master-slave)", "sep": "Separate supervisor"}
MEM_NAMES = {"uma": "UMA", "numa": "NUMA", "norma": "NORMA"}


def b01_os(control="smp", memory="numa", cores=16, sockets=4, load=0.8, remote_frac=0.3, affinity=True):
    r = parallel_os(control, memory, cores, sockets, load, remote_frac, affinity)
    cells = []
    for c, u in enumerate(r["util"]):
        role = "master" if (control == "amp" and c == 0) else f"s{r['sock_of'][c]}"
        cells.append({"label": f"c{c}", "sub": f"{role} · {u:.0f}%", "value": u})
    compare = []
    for ctl in ("smp", "amp", "sep"):
        x = parallel_os(ctl, memory, cores, sockets, load, remote_frac, affinity, ticks=3000)
        compare.append([CTRL_NAMES[ctl], f"{x['throughput']:.2f}", f"{x['resp_us']:.2f}", x["backlog"],
                        f"{x['lock_wait_pct']:.1f}%" if ctl == "smp" else ("master " + f"{x['master_pct']:.0f}%" if ctl == "amp" else "—")])
    lat = latency_matrix(memory, int(sockets), int(cores) // 2)
    stable = r["backlog"] < 0.05 * r["done"] + 10
    return {
        "metrics": [
            metric("Throughput", f"{r['throughput']:.2f} M tasks/s", f"{r['done']} tasks in 50 µs"),
            metric("Mean response", f"{r['resp_us']:.2f} µs", "queueing + service"),
            metric("Backlog at end", str(r["backlog"]), "stable" if stable else "queue growing: overloaded",
                   "ok" if stable else "bad"),
            metric("Avg memory latency", f"{r['mem_ns']:.0f} ns", MEM_NAMES[memory]),
            metric("Kernel lock contention" if control == "smp" else ("Master busy" if control == "amp" else "Model"),
                   f"{r['lock_wait_pct']:.1f}%" if control == "smp" else (f"{r['master_pct']:.0f}%" if control == "amp" else "per-socket OS"),
                   "core-ticks spent waiting for the lock" if control == "smp" else ("bottleneck when ~100%" if control == "amp" else "work stealing by message"),
                   "warn" if (control == "smp" and r["lock_wait_pct"] > 5) or (control == "amp" and r["master_pct"] > 90) else "info"),
        ],
        "charts": [
            {"type": "grid", "title": "CPU core grid (utilisation)", "cells": cells, "cols": max(4, int(cores) // int(sockets)),
             "lo": 0, "hi": 100},
            {"type": "line", "title": "Ready-queue length", "xlabel": "time (µs)", "ylabel": "tasks",
             "series": [{"name": "queued tasks", "color": C["blue"], "points": r["qlen"]}]},
            {"type": "heat", "title": f"Memory latency matrix (ns) — {MEM_NAMES[memory]}",
             "rows": [f"socket {i}" for i in range(int(sockets))], "cols": [f"s{j}" for j in range(int(sockets))],
             "values": lat, "unit": "ns"},
        ],
        "tables": [{"title": "Same workload under the three control models",
                    "columns": ["Control model", "M tasks/s", "Mean response µs", "Backlog", "Bottleneck"],
                    "rows": compare}],
        "notes": ["1 tick = 10 ns; each task = 100 ticks compute + 50 memory accesses.",
                  "SMP saturates its single kernel lock as cores grow; AMP saturates the master; the separate "
                  "supervisor scales but pays for imbalance with message-based work stealing.",
                  "NORMA remote accesses are messages (µs), so locality (affinity / domain decomposition) dominates."],
    }


def amdahl(p: float, n: float) -> float:
    return 1.0 / (p / n + (1 - p))


def b01_amdahl(parallel_fraction=0.95, processors=1024):
    p, n = float(parallel_fraction), int(processors)
    ns = [2 ** k for k in range(0, 18)]
    series = [{"name": f"P = {pp}", "color": SERIES[i], "points": [[x, amdahl(pp, x)] for x in ns]}
              for i, pp in enumerate((0.5, 0.9, 0.95, 0.99))]
    series.append({"name": f"your P = {p}", "color": "#111827", "dash": True, "points": [[x, amdahl(p, x)] for x in ns]})
    gus = [{"name": f"Gustafson (P = {p})", "color": C["teal"], "points": [[x, x - (1 - p) * (x - 1)] for x in ns]},
           {"name": f"Amdahl (P = {p})", "color": C["orange"], "points": [[x, amdahl(p, x)] for x in ns]}]
    rows = [[f"{nn:,}"] + [f"{amdahl(pp, nn):.2f}" for pp in (0.5, 0.9, 0.95, 0.99)] for nn in (10, 100, 1000, 10000, 100000)]
    return {
        "metrics": [metric("Speedup (Amdahl)", f"{amdahl(p, n):.2f}×", f"P={p}, N={n:,}"),
                    metric("Upper bound 1/(1−P)", "∞" if p >= 1 else f"{1 / (1 - p):.1f}×", "infinite processors"),
                    metric("Efficiency", f"{100 * amdahl(p, n) / n:.1f}%", "speedup / N",
                           "ok" if amdahl(p, n) / n > 0.5 else "warn"),
                    metric("Scaled speedup (Gustafson)", f"{n - (1 - p) * (n - 1):,.0f}×", "weak scaling")],
        "charts": [{"type": "line", "title": "Strong scaling: speedup = 1 / (P/N + S)", "xlabel": "processors N",
                    "ylabel": "speedup", "logx": True, "logy": True, "series": series},
                   {"type": "line", "title": "Strong (Amdahl) vs weak (Gustafson) scaling", "xlabel": "processors N",
                    "ylabel": "speedup", "logx": True, "logy": True, "series": gus}],
        "tables": [{"title": "Amdahl's law (same table as the LLNL tutorial)",
                    "columns": ["N", "P = .50", "P = .90", "P = .95", "P = .99"], "rows": rows}],
        "notes": ["A 95%-parallel code never beats ~20x, however many GPUs (LLNL).",
                  "Weak scaling (Gustafson): grow the problem with N to keep efficiency."],
    }


# ============================================================ Build 03: fabric & MIG
INTRA = {"NVLink 4 / NVSwitch (450 GB/s/dir)": (450.0, 2e-6), "NVLink 3 (300 GB/s/dir)": (300.0, 2e-6),
         "PCIe Gen5 x16 (64 GB/s/dir)": (64.0, 1.5e-6), "PCIe Gen4 x16 (32 GB/s/dir)": (32.0, 1.5e-6)}
INTER = {"InfiniBand NDR 400 Gb/s per GPU": (50.0, 5e-6), "InfiniBand HDR 200 Gb/s per GPU": (25.0, 5e-6),
         "RoCE 400 GbE per GPU": (50.0, 8e-6), "Ethernet 100 GbE per node": (12.5 / 8, 30e-6)}


def b03_fabric(intra="NVLink 4 / NVSwitch (450 GB/s/dir)", inter="InfiniBand NDR 400 Gb/s per GPU",
               gpus_per_node=8, nodes=16, payload_gb=10.0, gpudirect=True):
    g, n, size = int(gpus_per_node), int(nodes), float(payload_gb)
    bi, ai = INTRA[intra]
    be, ae = INTER[inter]
    pcie = 64.0
    # Hierarchical allreduce: intra reduce-scatter + allgather; inter allreduce of each 1/g shard.
    t_intra = 2 * (g - 1) / g * size / bi + 2 * (g - 1) * ai
    t_inter = (2 * (n - 1) / n * (size / g) / be + 2 * (n - 1) * ae) if n > 1 else 0.0
    t_host = 0.0 if gpudirect or n == 1 else 2 * (size / g) / pcie
    tiers = [("Intra-node (NVLink/PCIe)", t_intra), ("Inter-node (IB/RoCE/Ethernet)", t_inter),
             ("Host staging (no GPUDirect)", t_host)]
    total = sum(t for _, t in tiers)
    worst = max(tiers, key=lambda x: x[1])
    return {
        "metrics": [metric("AllReduce time", fmt_s(total), f"{size:g} GB across {g * n} GPUs"),
                    metric("Bottleneck", worst[0].split(" (")[0], f"{100 * worst[1] / total:.0f}% of the time" if total else "",
                           "warn"),
                    metric("Algorithm bandwidth", f"{size / total:,.1f} GB/s" if total else "—", "payload / time"),
                    metric("Bus bandwidth", f"{size / total * 2 * (g * n - 1) / (g * n):,.1f} GB/s" if total else "—",
                           "NCCL busbw convention")],
        "charts": [{"type": "bar", "title": "Where the time goes (bottleneck meter)", "labels": [t[0] for t in tiers],
                    "series": [{"name": "seconds", "color": C["blue"], "values": [t[1] for t in tiers]}], "unit": "s",
                    "horizontal": True},
                   {"type": "bar", "title": "Link bandwidth per direction (GB/s)",
                    "labels": ["NVLink 4", "NVLink 3", "PCIe 5", "PCIe 4", "IB NDR", "IB HDR", "RoCE 400", "Eth 100G/node"],
                    "series": [{"name": "GB/s", "color": C["teal"],
                                "values": [450, 300, 64, 32, 50, 25, 50, 12.5 / 8]}], "logy": True, "unit": "GB/s"}],
        "notes": ["Hierarchical ring allreduce: reduce-scatter + all-gather inside the node, then an allreduce of each "
                  "1/g shard across nodes (one NIC per GPU, rail-optimised).",
                  "Without GPUDirect RDMA the inter-node data is staged through host memory over PCIe twice.",
                  "Bandwidths are per direction, nominal; real links reach ~80-90% of them."],
    }


def b03_mig(model="A100 40GB", gpus=4, p7=0, p4=1, p3=2, p2=1, p1=3):
    prof = MIG_MODELS[model]
    names = sorted(prof, key=lambda k: -prof[k].compute)
    req = {name: int(cnt) for name, cnt in zip(names, (p7, p4, p3, p2, p1)) if int(cnt) > 0}
    plan = mig_pack(req, model, int(gpus))
    col = {7: C["blue"], 4: C["orange"], 3: C["green"], 2: C["red"], 1: C["teal"]}
    gl = [{"label": f"GPU {g.index}", "sub": f"{g.compute_used()}/7 SM",
           "slices": [{"start": s, "size": p.mem_slots, "label": lab, "color": col[p.compute]} for p, s, lab in g.instances]}
          for g in plan.gpus]
    used = max(1, plan.gpus_used)
    return {
        "metrics": [metric("GPUs used", f"{plan.gpus_used}/{len(plan.gpus)}"),
                    metric("Compute slices", f"{sum(g.compute_used() for g in plan.gpus)}/{used * 7}", "on used GPUs"),
                    metric("Memory slices", f"{sum(len(g.mem_used()) for g in plan.gpus)}/{used * 8}", "on used GPUs"),
                    metric("Unplaced", str(len(plan.unplaced)), ", ".join(l for _, l in plan.unplaced) or "all placed",
                           "bad" if plan.unplaced else "ok")],
        "charts": [{"type": "mig", "title": f"MIG layout — {model} (8 memory slices, valid start offsets)", "gpus": gl}],
        "notes": ["Valid starts: 7g@0 · 4g@0 · 3g@0/4 · 2g@0/2/4 · 1g@0–6; first-fit decreasing packing.",
                  "Each instance has dedicated SMs, L2 slices and memory controllers (QoS isolation)."],
    }


# ============================================================ Build 05: power cap curve
def b05_power(gpu="H100 SXM", tdp=700):
    spec = GPUS[gpu]
    caps = list(range(200, 701, 25))
    idle = 70.0

    def perf(cap):
        return power_perf(cap)

    pts = [[c, 100 * perf(c)] for c in caps]
    host = 150.0  # this GPU's share of CPU, memory, NICs and fans in the server

    def tpw(c):
        return spec["tflops"] * perf(c) / (c + host)

    eff = [[c, tpw(c)] for c in caps]
    best = max(caps, key=tpw)
    return {
        "metrics": [metric("Performance at cap", f"{100 * perf(tdp):.0f}%", f"{tdp} W of 700 W"),
                    metric("Efficiency", f"{tpw(tdp):.2f} TFLOPS/W", f"{gpu}, incl. {host:.0f} W server share"),
                    metric("Most efficient cap", f"{best} W", f"{tpw(best):.2f} TFLOPS/W", "ok"),
                    metric("Power saved", f"{100 * (1 - tdp / 700):.0f}%", f"for {100 * (1 - perf(tdp)):.0f}% less speed")],
        "charts": [{"type": "line", "title": "Relative performance vs power cap", "xlabel": "cap (W)", "ylabel": "% of full speed",
                    "series": [{"name": "performance", "color": C["blue"], "points": pts}], "vlines": [{"x": tdp, "label": "cap"}]},
                   {"type": "line", "title": "Energy efficiency vs power cap", "xlabel": "cap (W)", "ylabel": "TFLOPS/W",
                    "series": [{"name": "TFLOPS per W", "color": C["green"], "points": eff}], "vlines": [{"x": best, "label": "best"}]}],
        "notes": ["Clock ~ (dynamic power)^(1/3) above ~50% TDP (P ∝ f·V², V ∝ f); below that the voltage is at its floor and clock falls linearly; 70 W static GPU power; "
                  "efficiency counts 150 W of server power per GPU that a cap does not reduce.",
                  "The live cluster uses the same model: set the TDP slider and watch job speed, power and $/hr change."],
    }


# ============================================================ Build 06: storage I/O
def b06_io(gpus_per_node=8, gb_per_gpu_s=0.6, nvme_gbs=28.0, net_gbs=12.5, hit=0.8):
    demand = gpus_per_node * gb_per_gpu_s

    def supply(h):
        return 1.0 / (h / nvme_gbs + (1 - h) / max(0.01, net_gbs))

    curve = [[h * 100, 100 * min(1.0, supply(h) / demand)] for h in [i / 20 for i in range(21)]]
    s = supply(hit)
    return {
        "metrics": [metric("Demand per node", f"{demand:.1f} GB/s", f"{gpus_per_node} GPUs × {gb_per_gpu_s} GB/s"),
                    metric("Effective read bandwidth", f"{s:.1f} GB/s", f"{hit * 100:.0f}% NVMe cache hits"),
                    metric("GPU feed rate", f"{100 * min(1, s / demand):.0f}%", "100% = never starved",
                           "ok" if s >= demand else "bad"),
                    metric("Network-only", f"{100 * min(1, net_gbs / demand):.0f}%", "without the NVMe cache")],
        "charts": [{"type": "line", "title": "How fast GPUs can run vs NVMe cache hit ratio", "xlabel": "cache hit %",
                    "ylabel": "% of full speed", "series": [{"name": "feed rate", "color": C["teal"], "points": curve}],
                    "vlines": [{"x": hit * 100, "label": "now"}]}],
        "notes": ["Effective bandwidth = 1 / (hit/NVMe + (1−hit)/network): hits come from the local cache, misses from storage.",
                  "The live cluster applies the same model per node (Environment controls)."],
    }


# ============================================================ Build 07: NCCL
def nccl_times(p, nbytes, alpha, bw):
    ring = 2 * (p - 1) * alpha + 2 * (p - 1) / p * nbytes / bw
    tree = 2 * math.log2(max(2, p)) * alpha + 2 * nbytes / bw
    ag = (p - 1) * alpha + (p - 1) / p * nbytes / bw
    return ring, tree, ag


def b07_nccl(nodes=64, alpha_us=6.0, bw_gbs=50.0, message_mb=64):
    p, a, b = int(nodes), alpha_us * 1e-6, bw_gbs * 1e9
    sizes = [2 ** k for k in range(10, 33)]
    ring, tree = [], []
    cross = None
    for s in sizes:
        r, t, _ = nccl_times(p, s, a, b)
        ring.append([s, r])
        tree.append([s, t])
        if cross is None and r < t:
            cross = s
    ps = [2 ** k for k in range(1, 13)]
    nb = message_mb * 2 ** 20
    vs_p = [[q, nccl_times(q, nb, a, b)[0]] for q in ps]
    vs_pt = [[q, nccl_times(q, nb, a, b)[1]] for q in ps]
    r, t, ag = nccl_times(p, nb, a, b)
    return {
        "metrics": [metric("Ring AllReduce", fmt_s(r), f"{message_mb} MB, {p} nodes"),
                    metric("Tree AllReduce", fmt_s(t), "double binary tree"),
                    metric("Faster", "Ring" if r < t else "Tree", f"{abs(r - t) / max(r, t) * 100:.0f}% less time", "ok"),
                    metric("Crossover size", fmt_bytes(cross) if cross else "> 4 GB", "ring wins above this size")],
        "charts": [{"type": "line", "title": f"AllReduce time vs message size ({p} nodes)", "xlabel": "bytes",
                    "ylabel": "seconds", "logx": True, "logy": True,
                    "series": [{"name": "Ring", "color": C["blue"], "points": ring},
                               {"name": "Tree", "color": C["orange"], "points": tree}]},
                   {"type": "line", "title": f"AllReduce time vs node count ({message_mb} MB)", "xlabel": "nodes",
                    "ylabel": "seconds", "logx": True, "logy": True,
                    "series": [{"name": "Ring", "color": C["blue"], "points": vs_p},
                               {"name": "Tree", "color": C["orange"], "points": vs_pt}]}],
        "tables": [{"title": "Alpha-beta cost model", "columns": ["Collective", "Time"],
                    "rows": [["Ring AllReduce", "2(p−1)·α + 2(p−1)/p · n/B"], ["Tree AllReduce", "2·log2(p)·α + 2·n/B"],
                             ["Ring AllGather", f"(p−1)·α + (p−1)/p · n/B = {fmt_s(ag)}"]]}],
        "notes": ["Ring is bandwidth-optimal for large payloads; the tree's log(p) latency term wins for small "
                  "messages and large node counts (LLNL: latency vs bandwidth).",
                  "α = per-message latency, B = per-link bandwidth; NCCL's real tree pipelines chunks, so this is first-order."],
    }


# ============================================================ Build 08: checkpoint MTTR
def b08_mttr(params_b=70, bytes_per_param=16, storage_gbs=50.0, staging_gbs=200.0, interval_min=30,
             mtbf_h=8.0, restart_min=5.0, async_ckpt=True):
    state = params_b * 1e9 * bytes_per_param
    write = state / (storage_gbs * 1e9)
    stall = state / (staging_gbs * 1e9) if async_ckpt else write
    tau = interval_min * 60
    mtbf = mtbf_h * 3600

    def waste(interval, st):
        lost = interval / 2 + (write if async_ckpt else 0) / 2
        return 100 * (st / interval + (lost + restart_min * 60 + state / (storage_gbs * 1e9)) / mtbf)

    opt = math.sqrt(2 * stall * mtbf)
    xs = [m for m in range(2, 241, 2)]
    return {
        "metrics": [metric("Checkpoint size", fmt_bytes(state), f"{params_b}B params × {bytes_per_param} B"),
                    metric("Training stall per checkpoint", fmt_s(stall), "async: copy to host RAM" if async_ckpt else "sync: write to storage"),
                    metric("MTTR", fmt_s(restart_min * 60 + state / (storage_gbs * 1e9) + tau / 2),
                           "restart + reload + redo half an interval"),
                    metric("Total waste", f"{waste(tau, stall):.1f}%", "of GPU time", "ok" if waste(tau, stall) < 10 else "warn"),
                    metric("Optimal interval (Young)", fmt_s(opt), "√(2 × stall × MTBF)", "ok")],
        "charts": [{"type": "line", "title": "Wasted GPU time vs checkpoint interval", "xlabel": "interval (min)",
                    "ylabel": "% wasted", "series": [
                        {"name": "sync", "color": C["red"], "points": [[x, waste(x * 60, write)] for x in xs]},
                        {"name": "async", "color": C["green"], "points": [[x, waste(x * 60, state / (staging_gbs * 1e9))] for x in xs]}],
                    "vlines": [{"x": interval_min, "label": "now"}, {"x": opt / 60, "label": "Young"}]}],
        "notes": ["Waste = stall/interval + (lost work + restart + reload)/MTBF; lost work ≈ half an interval.",
                  "Async checkpoints stall only for the copy to host DRAM and flush in the background, so the "
                  "optimal interval shrinks and less work is lost per failure.",
                  "The live cluster has the same sync/async switch (Build 08 controls)."],
    }


# ============================================================ Build 09: 3D parallelism
def one_f_one_b(p: int, m: int, f: float = 1.0, b: float = 2.0):
    """1F1B pipeline schedule: each stage does warm-up forwards, then alternates F/B, then drains."""
    order = []
    for s in range(p):
        warm = min(p - s - 1, m)
        ops = [("F", i) for i in range(warm)]
        fi, bi = warm, 0
        while fi < m or bi < m:
            if fi < m:
                ops.append(("F", fi))
                fi += 1
            if bi < m:
                ops.append(("B", bi))
                bi += 1
        order.append(ops)
    end, free, idx, bars = {}, [0.0] * p, [0] * p, []
    progress = True
    while progress:
        progress = False
        for s in range(p):
            while idx[s] < len(order[s]):
                kind, i = order[s][idx[s]]
                if kind == "F":
                    dep = end.get(("F", i, s - 1)) if s > 0 else 0.0
                else:
                    dep = end.get(("B", i, s + 1)) if s < p - 1 else end.get(("F", i, s))
                if dep is None:
                    break
                st = max(free[s], dep)
                en = st + (f if kind == "F" else b)
                end[(kind, i, s)] = en
                free[s] = en
                idx[s] += 1
                progress = True
                bars.append({"lane": s, "start": st, "end": en, "label": f"{kind}{i}",
                             "color": "#2563eb" if kind == "F" else "#d97706"})
    return bars, max(free) if free else 0.0


def b09_3d(params_b=70, layers=80, hidden=8192, heads=64, seq=4096, global_batch=1024, micro_batch=1,
           dp=8, tp=8, pp=4, gpu_mem=80, zero=1, recompute=False, gpu="H100 SXM", mfu=0.45):
    P = params_b * 1e9
    dp, tp, pp, mb = int(dp), int(tp), int(pp), int(micro_batch)
    shard = P / (tp * pp)
    w = 2 * shard / (dp if zero >= 3 else 1)
    g = 2 * shard / (dp if zero >= 2 else 1)
    o = 12 * shard / (dp if zero >= 1 else 1)
    m = max(1, global_batch // (dp * mb))
    per_layer = seq * mb * hidden * (2 if recompute else (34 + 5 * heads * seq / hidden)) / tp
    in_flight = min(m, pp)
    act = per_layer * (layers / pp) * in_flight
    total = (w + g + o + act) / 1e9
    bubble = (pp - 1) / (m + pp - 1)
    ngpu = dp * tp * pp
    tokens = global_batch * seq
    flops = 6 * P * tokens * (4 / 3 if recompute else 1)
    t_compute = flops / (ngpu * GPUS[gpu]["tflops"] * 1e12 * mfu)
    t_step = t_compute / (1 - bubble)
    fits = total <= gpu_mem
    lanes = [f"stage {s}" for s in range(min(pp, 8))]
    mm = min(m, 12)
    bars, _ = one_f_one_b(len(lanes), mm)
    tp_bytes = 4 * 2 * seq * mb * hidden * (layers / pp) * m
    dp_bytes = 2 * shard
    return {
        "metrics": [metric("GPUs", f"{ngpu:,}", f"DP {dp} × TP {tp} × PP {pp}"),
                    metric("Memory per GPU", f"{total:.1f} GB", f"of {gpu_mem} GB", "ok" if fits else "bad"),
                    metric("Pipeline bubble", f"{100 * bubble:.1f}%", f"(PP−1)/(m+PP−1), m = {m} micro-batches",
                           "ok" if bubble < 0.1 else "warn"),
                    metric("Step time", fmt_s(t_step), f"MFU {mfu:.0%}, {tokens / t_step:,.0f} tokens/s"),
                    metric("TP within NVLink", "yes" if tp <= 8 else "NO", "TP all-reduces every layer",
                           "ok" if tp <= 8 else "bad")],
        "charts": [{"type": "bar", "title": "VRAM split per GPU (GB)", "labels": ["per GPU"], "stacked": True,
                    "horizontal": True, "limit": gpu_mem,
                    "series": [{"name": "weights", "color": C["blue"], "values": [w / 1e9]},
                               {"name": "gradients", "color": C["teal"], "values": [g / 1e9]},
                               {"name": "optimizer", "color": C["purple"], "values": [o / 1e9]},
                               {"name": "activations", "color": C["orange"], "values": [act / 1e9]}]},
                   {"type": "gantt", "title": f"1F1B pipeline schedule (first {mm} micro-batches; gaps = bubble)",
                    "lanes": lanes, "bars": bars, "xlabel": "time (forward = 1 unit, backward = 2)"}],
        "tables": [{"title": "Communication per step", "columns": ["Traffic", "Volume", "Where"],
                    "rows": [["TP all-reduce (activations)", fmt_bytes(tp_bytes), "inside a node (NVLink)"],
                             ["DP gradient all-reduce", fmt_bytes(dp_bytes), "across nodes"],
                             ["PP activations (point-to-point)", fmt_bytes(2 * seq * mb * hidden * m * 2), "stage boundaries"]]}],
        "notes": ["Memory: bf16 weights (2 B) + grads (2 B) + fp32 Adam state (12 B) per parameter, sharded by TP×PP; "
                  "ZeRO 1/2/3 also shards optimizer / grads / weights across DP.",
                  "Activations per layer = s·b·h·(34 + 5·a·s/h) / TP bytes (Korthikanti et al. 2022); full recompute keeps 2·s·b·h.",
                  "Step time = 6·P·tokens / (GPUs × peak × MFU) / (1 − bubble)."],
    }


# ============================================================ Build 10: inference + roofline
def b10_inference(params_b=70, gpu="H100 SXM", tp=4, replicas=4, prefill_share=0.5, rate=8.0, prompt=2000,
                  output=300, max_batch=64, kv_kb_per_token=320, disaggregated=True):
    spec = GPUS[gpu]
    P = params_b * 1e9
    peak, bw = spec["tflops"] * 1e12 * tp, spec["bw"] * 1e9 * tp

    def decode_step(b, ctx):
        return max(2 * P / bw + b * ctx * kv_kb_per_token * 1024 / bw, 2 * P * b / (peak * 0.5))

    t_prefill = 2 * P * prompt / (peak * 0.6)

    def evaluate(lam, disagg):
        if disagg:
            pre = max(1, round(replicas * prefill_share))
            dec = max(1, replicas - pre)
        else:
            pre = dec = replicas
        rho_p = lam * t_prefill / pre
        if rho_p >= 1:
            return None
        ttft = t_prefill * (1 + rho_p / (1 - rho_p))
        if disagg:
            ttft += prompt * kv_kb_per_token * 1024 / 50e9  # KV transfer between pools
        ctx = prompt + output / 2
        b = 1.0
        for _ in range(30):  # Little's law fixed point for the decode batch
            tp_ = decode_step(b, ctx)
            if not disagg:
                tp_ /= max(0.05, 1 - rho_p)
            b = min(max_batch, max(1.0, lam / dec * output * tp_))
        tpot = decode_step(b, ctx) / (1 if disagg else max(0.05, 1 - rho_p))
        cap = dec * max_batch / tpot / output
        if lam > cap:
            return None
        return {"ttft": ttft, "tpot": tpot, "batch": b, "rho_p": rho_p, "pre": pre, "dec": dec,
                "tok_s": lam * output}

    rates = [r / 2 for r in range(1, 81)]
    cur = evaluate(rate, disaggregated)
    s_ttft = {True: [], False: []}
    s_tpot = {True: [], False: []}
    for r in rates:
        for d in (True, False):
            e = evaluate(r, d)
            if e:
                s_ttft[d].append([r, e["ttft"]])
                s_tpot[d].append([r, e["tpot"] * 1000])
    ms = [metric("Prefill (one prompt)", fmt_s(t_prefill), f"{prompt} tokens, compute-bound")]
    if cur:
        ms += [metric("TTFT", fmt_s(cur["ttft"]), "time to first token", "ok" if cur["ttft"] < 2 else "warn"),
               metric("TPOT", f"{cur['tpot'] * 1000:.1f} ms", f"per output token, batch ≈ {cur['batch']:.0f}",
                      "ok" if cur["tpot"] < 0.05 else "warn"),
               metric("Throughput", f"{cur['tok_s']:,.0f} tok/s", f"prefill pool ρ = {cur['rho_p']:.2f}"),
               metric("Pools", f"{cur['pre']} prefill / {cur['dec']} decode" if disaggregated else f"{replicas} colocated",
                      f"TP {tp} each")]
    else:
        ms.append(metric("Overloaded", "queue grows", "lower the rate or add replicas", "bad"))
    return {
        "metrics": ms,
        "charts": [{"type": "line", "title": "Time to first token vs request rate", "xlabel": "requests/s", "ylabel": "seconds",
                    "series": [{"name": "disaggregated", "color": C["teal"], "points": s_ttft[True]},
                               {"name": "colocated", "color": C["red"], "points": s_ttft[False]}],
                    "vlines": [{"x": rate, "label": "now"}]},
                   {"type": "line", "title": "Time per output token vs request rate", "xlabel": "requests/s", "ylabel": "ms",
                    "series": [{"name": "disaggregated", "color": C["teal"], "points": s_tpot[True]},
                               {"name": "colocated", "color": C["red"], "points": s_tpot[False]}],
                    "vlines": [{"x": rate, "label": "now"}]}],
        "notes": ["Prefill = 2·P·prompt FLOPs (compute-bound); a decode step reads all weights plus the batch's KV cache "
                  "(memory-bound) — max of the two.",
                  "Colocated: prefills interrupt decoding, inflating TPOT by 1/(1−ρ_prefill). Disaggregated: separate pools, "
                  "plus a KV-cache transfer (50 GB/s) added to TTFT.",
                  "Continuous batching: decode batch from Little's law (concurrency = rate × output tokens × TPOT)."],
    }


KERNELS = [("GEMM 4096³ (prefill)", 1365.0), ("GEMM batch 64 (decode)", 64.0), ("GEMV batch 1 (decode)", 1.0),
           ("Attention decode (KV read)", 1.0), ("LayerNorm / softmax", 0.6), ("FlashAttention prefill", 250.0)]


def b10_roofline(gpu="H100 SXM", efficiency=0.7):
    spec = GPUS[gpu]
    peak, bw = spec["tflops"], spec["bw"] / 1000.0  # TFLOPS, TB/s
    ridge = peak / bw
    xs = [2 ** (k / 2) for k in range(-4, 26)]
    roof = [[x, min(peak, x * bw)] for x in xs]
    pts = [{"name": n, "color": SERIES[i % len(SERIES)], "points": [[ai, min(peak, ai * bw) * efficiency]], "marker": True}
           for i, (n, ai) in enumerate(KERNELS)]
    rows = [[n, f"{ai:g}", "compute" if ai >= ridge else "memory", f"{min(peak, ai * bw) * efficiency:,.1f}"] for n, ai in KERNELS]
    return {
        "metrics": [metric("Peak compute", f"{peak:,.0f} TFLOPS", "dense BF16"),
                    metric("HBM bandwidth", f"{bw:.2f} TB/s"),
                    metric("Ridge point", f"{ridge:.0f} FLOP/B", "below: memory-bound", "info")],
        "charts": [{"type": "line", "title": f"Roofline — {gpu}", "xlabel": "arithmetic intensity (FLOP/byte)",
                    "ylabel": "TFLOPS", "logx": True, "logy": True,
                    "series": [{"name": "roofline", "color": "#111827", "points": roof}] + pts,
                    "vlines": [{"x": ridge, "label": "ridge"}]}],
        "tables": [{"title": "Kernels", "columns": ["Kernel", "FLOP/byte", "Bound", "Attained TFLOPS"], "rows": rows}],
        "notes": ["Attainable = min(peak, intensity × bandwidth) (Williams et al. 2009); points assume "
                  f"{efficiency:.0%} of the roof.", "Decode is memory-bound at small batch: batching raises intensity."],
    }


# ============================================================ Build 12: occupancy & coalescing
ARCH = {"A100 (sm_80)": {"smem": 164 * 1024, "regs": 65536, "warps": 64, "blocks": 32},
        "H100 (sm_90)": {"smem": 228 * 1024, "regs": 65536, "warps": 64, "blocks": 32}}


def occupancy(arch, threads, regs, smem):
    a = ARCH[arch]
    warps = math.ceil(threads / 32)
    regs_per_warp = math.ceil(regs * 32 / 256) * 256
    lim = {"warps": a["warps"] // warps if warps else 0,
           "registers": a["regs"] // (regs_per_warp * warps) if regs_per_warp * warps else a["blocks"],
           "shared memory": a["smem"] // (smem + 1024) if smem else a["blocks"],
           "blocks per SM": a["blocks"]}
    blocks = max(0, min(lim.values()))
    return blocks, 100.0 * blocks * warps / a["warps"], min(lim, key=lim.get), lim


def b12_occupancy(arch="H100 (sm_90)", threads=256, regs=64, smem_kb=16, stride=1, elem_bytes=4):
    threads, regs, smem = int(threads), int(regs), int(smem_kb * 1024)
    blocks, occ, limiter, lim = occupancy(arch, threads, regs, smem)
    curve = [[t, occupancy(arch, t, regs, smem)[1]] for t in range(32, 1025, 32)]
    sectors = len({(i * int(stride) * int(elem_bytes)) // 32 for i in range(32)})
    eff = 100.0 * 32 * int(elem_bytes) / (sectors * 32)
    return {
        "metrics": [metric("Occupancy", f"{occ:.0f}%", f"{blocks} blocks × {math.ceil(threads / 32)} warps per SM",
                           "ok" if occ >= 50 else "warn"),
                    metric("Limiter", limiter, ", ".join(f"{k}: {v}" for k, v in lim.items())),
                    metric("Coalescing efficiency", f"{eff:.0f}%", f"{sectors} × 32-byte sectors per warp load",
                           "ok" if eff >= 80 else "bad")],
        "charts": [{"type": "line", "title": "Occupancy vs threads per block", "xlabel": "threads/block", "ylabel": "occupancy %",
                    "series": [{"name": f"{regs} regs/thread, {smem_kb} KB smem", "color": C["purple"], "points": curve}],
                    "vlines": [{"x": threads, "label": "now"}]}],
        "notes": ["Per SM: 64 warps, 32 blocks, 65,536 registers (allocated per warp in units of 256), "
                  f"{ARCH[arch]['smem'] // 1024} KB shared memory (+1 KB reserved per block).",
                  "A warp's 32 loads are served in 32-byte sectors: stride-1 access of 4-byte values = 4 sectors (100%)."],
    }


# ============================================================ Build 13: TCO, carbon
def b13_tco(gpus=512, capex_per_gpu=40000, years=5, depreciation_years=4, watts=700, server_overhead=0.35,
            pue=1.3, energy_price=0.10, utilization=0.7, value_per_gpu_h=2.5, opex_pct=8.0):
    capex = gpus * capex_per_gpu
    kw = gpus * watts * (1 + server_overhead) / 1000 * pue
    months = int(years * 12)
    cost, value, dep = [], [], []
    c = capex
    v = 0.0
    breakeven = None
    for m in range(months + 1):
        if m:
            c += kw * 730 * energy_price * (0.4 + 0.6 * utilization) + capex * opex_pct / 100 / 12
            v += gpus * 730 * utilization * value_per_gpu_h
        cost.append([m, c / 1e6])
        value.append([m, v / 1e6])
        dep.append([m, max(0.0, capex * (1 - m / (depreciation_years * 12))) / 1e6])
        if breakeven is None and v >= c:
            breakeven = m
    gpu_h = gpus * 730 * months * utilization
    return {
        "metrics": [metric("Capex", f"${capex / 1e6:,.1f} M", f"{gpus} GPUs"),
                    metric("TCO", f"${c / 1e6:,.1f} M", f"{years} years incl. energy & ops"),
                    metric("Cost per used GPU-hour", f"${c / gpu_h:,.2f}", f"at {utilization:.0%} utilisation"),
                    metric("ROI", f"{100 * (v - c) / c:,.0f}%", f"value ${v / 1e6:,.1f} M", "ok" if v > c else "bad"),
                    metric("Break-even", f"month {breakeven}" if breakeven is not None else "never", "", "ok" if breakeven else "bad")],
        "charts": [{"type": "line", "title": "Cumulative cost vs value ($M)", "xlabel": "month", "ylabel": "$M",
                    "series": [{"name": "cumulative TCO", "color": C["red"], "points": cost},
                               {"name": "cumulative value", "color": C["green"], "points": value},
                               {"name": "book value (straight-line depreciation)", "color": C["slate"], "points": dep, "dash": True}]}],
        "notes": ["Energy: GPUs × W × (1 + server overhead) × PUE, scaled by utilisation (idle ≈ 40% of busy power).",
                  "Value per GPU-hour is what the work is worth to you (cloud-equivalent price or internal chargeback)."],
    }


GRID = {"Solar-heavy (duck curve)": lambda h: 430 - 260 * max(0.0, math.sin(math.pi * (h - 7) / 12)) + 90 * math.exp(-((h - 19.5) ** 2) / 3),
        "Wind-heavy (windy nights)": lambda h: 380 - 150 * math.exp(-((h - 3) ** 2) / 8) + 60 * math.sin(math.pi * h / 12),
        "Flat (coal/gas baseload)": lambda h: 520 + 15 * math.sin(math.pi * h / 12)}


def b13_carbon(region="Solar-heavy (duck curve)", job_hours=6, window_hours=24, gpus=64, watts=700, pue=1.3):
    f = GRID[region]
    curve = [[h / 2, f((h / 2) % 24)] for h in range(0, 97)]
    kw = gpus * watts / 1000 * pue

    def emissions(start):
        steps = int(job_hours * 4)
        return sum(f(((start + i / 4) % 24)) for i in range(steps)) / steps * kw * job_hours / 1000.0

    starts = [s / 4 for s in range(0, int((window_hours - job_hours) * 4) + 1)] or [0.0]
    best = min(starts, key=emissions)
    now_e, best_e = emissions(0.0), emissions(best)
    return {
        "metrics": [metric("Start now", f"{now_e:,.0f} kg CO₂", f"{job_hours} h × {kw:,.0f} kW"),
                    metric("Best start", f"+{best:.1f} h", f"{best_e:,.0f} kg CO₂", "ok"),
                    metric("Saving", f"{100 * (now_e - best_e) / now_e:.0f}%" if now_e else "0%", "by shifting within the window")],
        "charts": [{"type": "line", "title": "Grid carbon intensity (gCO₂/kWh) — 48 h", "xlabel": "hours from now",
                    "ylabel": "gCO₂/kWh", "series": [{"name": region, "color": C["green"], "points": curve}],
                    "bands": [{"x0": best, "x1": best + job_hours, "label": "best window", "color": "#bbf7d0"},
                              {"x0": 0, "x1": job_hours, "label": "now", "color": "#fecaca"}]}],
        "notes": ["Synthetic daily intensity profiles; a carbon-aware scheduler shifts deferrable batch training into the "
                  "lowest-intensity window that still meets the deadline."],
    }


# ============================================================ Build 14: DP, geo-DR, registry
def b14_privacy(epsilon=3.0, delta_exp=5, sample_rate=0.01, steps=10000):
    delta = 10.0 ** (-delta_exp)

    def sigma(eps):  # moments-accountant style bound (Abadi et al. 2016), constant ~ 2
        return 2.0 * sample_rate * math.sqrt(steps * math.log(1 / delta)) / eps

    pts = [[e / 4, sigma(e / 4)] for e in range(1, 41)]
    s = sigma(epsilon)
    return {
        "metrics": [metric("Noise multiplier σ", f"{s:.2f}", f"ε = {epsilon}, δ = 1e-{delta_exp}",
                           "ok" if s < 2 else "warn"),
                    metric("Privacy", "strong" if epsilon <= 1 else ("moderate" if epsilon <= 8 else "weak"),
                           "smaller ε = stronger guarantee", "ok" if epsilon <= 8 else "warn"),
                    metric("Steps × sampling", f"{steps:,} × {sample_rate}", "more steps need more noise")],
        "charts": [{"type": "line", "title": "Noise needed vs privacy budget ε", "xlabel": "ε", "ylabel": "σ (noise multiplier)",
                    "series": [{"name": "σ", "color": C["purple"], "points": pts}], "vlines": [{"x": epsilon, "label": "ε"}]}],
        "notes": ["DP-SGD clips each example's gradient and adds Gaussian noise σ·C. σ ≈ 2·q·√(T·ln(1/δ))/ε is an "
                  "order-of-magnitude bound; use a real accountant (e.g. Opacus RDP) for guarantees."],
    }


def b14_georeplication(replication="async", lag_s=30.0, detect_s=60.0, failover_s=180.0, warm_capacity=0.5,
                       scale_up_min=20.0):
    rpo = 0.0 if replication == "sync" else lag_s
    t1, t2 = detect_s, detect_s + failover_s
    t3 = t2 + (1 - warm_capacity) * scale_up_min * 60
    bars = [{"lane": 0, "start": 0, "end": t1, "label": "detect", "color": C["red"]},
            {"lane": 1, "start": t1, "end": t2, "label": "DNS / traffic failover", "color": C["orange"]},
            {"lane": 2, "start": t2, "end": t3, "label": f"scale standby {warm_capacity:.0%}→100%", "color": C["blue"]},
            {"lane": 3, "start": -rpo, "end": 0, "label": "data lost (RPO)", "color": C["slate"]}]
    return {
        "metrics": [metric("RPO", fmt_s(rpo) if rpo else "0 s", "data lost", "ok" if rpo == 0 else "warn"),
                    metric("RTO (serving)", fmt_s(t2), "until traffic is served again", "ok" if t2 < 600 else "warn"),
                    metric("Full capacity", fmt_s(t3), f"standby kept warm at {warm_capacity:.0%}")],
        "charts": [{"type": "gantt", "title": "Region outage drill timeline", "lanes": ["detection", "failover", "capacity", "replication"],
                    "bars": bars, "xlabel": "seconds after the outage"}],
        "notes": ["Synchronous replication: no data loss but every write waits for the remote region; asynchronous: "
                  "loses up to the replication lag."],
    }


def b14_registry(min_accuracy=0.80, max_toxicity=0.02, max_p95_ms=250, max_regression=0.01):
    models = [("llm-7b-v3", "llm-7b-v2", 0.812, 0.011, 180, 0.004), ("llm-7b-v4-rc1", "llm-7b-v3", 0.835, 0.027, 175, -0.02),
              ("llm-7b-v4-rc2", "llm-7b-v3", 0.829, 0.014, 190, -0.017), ("llm-13b-v1", "base-13b", 0.851, 0.009, 310, -0.04),
              ("llm-7b-distill", "llm-13b-v1", 0.806, 0.012, 95, 0.006)]
    rows = []
    passed = 0
    for name, parent, acc, tox, lat, reg in models:
        checks = [acc >= min_accuracy, tox <= max_toxicity, lat <= max_p95_ms, reg <= max_regression]
        ok = all(checks)
        passed += ok
        rows.append([name, parent, f"{acc:.3f}", f"{tox:.3f}", f"{lat} ms", f"{reg:+.3f}",
                     "✅ promote" if ok else "⛔ blocked: " + ", ".join(n for n, c in zip(("accuracy", "toxicity", "latency", "regression"), checks) if not c)])
    return {
        "metrics": [metric("Candidates", str(len(models))), metric("Pass all gates", str(passed), "", "ok" if passed else "warn")],
        "tables": [{"title": "Model registry — promotion gates (lineage: parent)",
                    "columns": ["Model", "Parent", "Accuracy", "Toxicity", "p95 latency", "Regression vs prod", "Gate"], "rows": rows}],
        "charts": [], "notes": ["Example candidates; edit the thresholds to see which models a release gate would promote."],
    }


# ============================================================ Build 15: RLHF, speculative decoding
def b15_rlhf(actor_b=70, critic_b=70, reward_b=70, ref_b=70, gpus=256, prompts=1024, gen_tokens=1024,
             gen_share=0.5, max_seqs=32, gpu="H100 SXM"):
    spec = GPUS[gpu]
    peak, bw = spec["tflops"] * 1e12 * 0.45, spec["bw"] * 1e9 * 0.7
    tokens = prompts * gen_tokens

    def phase_times(gshare):
        g_gen = max(1, int(gpus * gshare))
        g_train = max(1, gpus - g_gen)
        replicas = max(1, g_gen // 8)
        batch = min(prompts / replicas, max_seqs)  # KV cache limits concurrent sequences per replica
        rounds = math.ceil(prompts / (replicas * batch))
        gen = rounds * gen_tokens * max(2 * actor_b * 1e9 / (8 * bw), 2 * actor_b * 1e9 * batch / (8 * peak))
        score = 2 * (critic_b + reward_b + ref_b) * 1e9 * tokens / (g_train * peak)
        train = 6 * (actor_b + critic_b) * 1e9 * tokens / (g_train * peak)
        return gen, score, train

    gen, score, train = phase_times(gen_share)
    shares = [s / 20 for s in range(1, 20)]
    totals = [[s * 100, sum(phase_times(s))] for s in shares]
    best = min(shares, key=lambda s: sum(phase_times(s)))
    t = 0.0
    bars = []
    for i, (lab, dur, col) in enumerate((("generate (actor)", gen, C["blue"]), ("score (reward+ref+critic)", score, C["orange"]),
                                         ("train (actor+critic)", train, C["purple"]))):
        bars.append({"lane": i, "start": t, "end": t + dur, "label": lab, "color": col})
        t += dur
    return {
        "metrics": [metric("Step time", fmt_s(gen + score + train), f"{prompts} prompts × {gen_tokens} tokens"),
                    metric("Bottleneck", max((("generation", gen), ("scoring", score), ("training", train)), key=lambda x: x[1])[0], "", "warn"),
                    metric("Best generation share", f"{best:.0%}", f"{fmt_s(sum(phase_times(best)))} per step", "ok")],
        "charts": [{"type": "gantt", "title": "One PPO step (phases run in sequence)", "lanes": ["generation pool", "scoring", "training pool"],
                    "bars": bars, "xlabel": "seconds"},
                   {"type": "line", "title": "Step time vs share of GPUs in the generation pool", "xlabel": "% GPUs generating",
                    "ylabel": "seconds", "series": [{"name": "step time", "color": C["blue"], "points": totals}],
                    "vlines": [{"x": gen_share * 100, "label": "now"}, {"x": best * 100, "label": "best"}]}],
        "notes": ["Generation is decode (memory-bound, TP=8 replicas, at most max_seqs sequences per replica "
                  "because of KV-cache memory); scoring is 3 forward passes; training is "
                  "forward+backward of actor and critic (6·P·tokens). 45% MFU, 70% of HBM bandwidth."],
    }


def b15_speculative(acceptance=0.7, draft_tokens=4, cost_ratio=0.05):
    a, k, c = float(acceptance), int(draft_tokens), float(cost_ratio)

    def speedup(alpha, kk):
        if alpha >= 1:
            return (kk + 1) / (kk * c + 1)
        return (1 - alpha ** (kk + 1)) / ((1 - alpha) * (kk * c + 1))

    series = [{"name": f"α = {al}", "color": SERIES[i], "points": [[kk, speedup(al, kk)] for kk in range(1, 13)]}
              for i, al in enumerate((0.5, 0.6, 0.7, 0.8, 0.9))]
    best = max(range(1, 13), key=lambda kk: speedup(a, kk))
    exp_tokens = (1 - a ** (k + 1)) / (1 - a) if a < 1 else k + 1
    return {
        "metrics": [metric("Speedup", f"{speedup(a, k):.2f}×", f"α = {a}, k = {k}, c = {c}", "ok" if speedup(a, k) > 1 else "bad"),
                    metric("Tokens per target pass", f"{exp_tokens:.2f}", "(1 − α^(k+1)) / (1 − α)"),
                    metric("Best k", str(best), f"{speedup(a, best):.2f}×")],
        "charts": [{"type": "line", "title": "Speculative decoding speedup vs draft length", "xlabel": "draft tokens k",
                    "ylabel": "speedup ×", "series": series, "vlines": [{"x": k, "label": "k"}]}],
        "notes": ["Leviathan et al. 2023: speedup = (1 − α^(k+1)) / ((1 − α)(k·c + 1)), α = acceptance rate, "
                  "c = draft/target cost ratio. Co-locate the draft in the target's NVLink domain to keep c small."],
    }
