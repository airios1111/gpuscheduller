"""Detailed explanations for every formula in the study book.

EXPLAIN maps a formula title (exactly as used in build_studybook.py) to:
    terms   [(symbol, meaning, unit / typical value)]
    why     where the formula comes from: derivation or intuition (HTML)
    moves   what changes the result, as bullets or a small computed table (HTML)
    limits  assumptions and when the formula stops being accurate (HTML)
Tables are computed from the project's models so they always agree with the software.
"""
from __future__ import annotations

import math

from gpusched.live.backend import power_perf
from gpusched.web import models as M


def _t(cols, rows) -> str:
    return "<table><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>" + \
        "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def _ul(items) -> str:
    return "<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


# ----------------------------------------------------------------- computed tables
def _mm1():
    return _t(["Utilisation ρ", "0.5", "0.7", "0.8", "0.9", "0.95", "0.99"],
              [["Response time T / s"] + [f"{1 / (1 - r):.0f}×" if 1 / (1 - r) >= 10 else f"{1 / (1 - r):.1f}×" for r in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)],
               ["Mean number in system L"] + [f"{r / (1 - r):.1f}" for r in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)]])


def _amdahl():
    return _t(["N", "P = 0.50", "P = 0.90", "P = 0.95", "P = 0.99", "P = 0.999"],
              [[f"{n:,}"] + [f"{M.amdahl(p, n):.1f}" for p in (0.5, 0.9, 0.95, 0.99, 0.999)] for n in (8, 64, 512, 4096, 32768)])


def _young():
    rows = []
    for per_h in (0.25, 0.5, 1, 2, 4, 8):
        m = 3600 / per_h
        tau = math.sqrt(2 * 30 * m)
        rows.append([f"{per_h:g}", f"{m / 60:.0f} min", f"{tau:.0f} s ({tau / 60:.1f} min)", f"{100 * (30 / tau + tau / (2 * m)):.1f}%"])
    return _t(["Interruptions per hour", "M", "τ<sub>opt</sub> = √(2·30 s·M)", "Waste at τ<sub>opt</sub> = √(2C/M)"], rows)


def _power():
    rows = []
    for c in (250, 300, 385, 400, 450, 500, 550, 600, 700):
        v = power_perf(c)
        rows.append([f"{c} W", f"{100 * v:.0f}%", f"{989 * v / (c + 150):.2f}", f"{100 * (1 - c / 700):.0f}%"])
    return _t(["Cap c", "Speed v(c)", "TFLOPS/W (with 150 W host)", "Power saved vs 700 W"], rows)


def _io():
    rows = []
    for h in (0.0, 0.5, 0.8, 0.9, 0.95, 1.0):
        b = 1 / (h / 28 + (1 - h) / 12.5)
        rows.append([f"{h:.0%}", f"{b:.1f} GB/s", f"{100 * min(1, b / 16):.0f}%"])
    return _t(["Hit ratio h", "B<sub>eff</sub> (28 / 12.5 GB/s)", "Feed rate for 8 GPUs × 2 GB/s"], rows)


def _bubble():
    rows = []
    for pp in (2, 4, 8, 16):
        rows.append([str(pp)] + [f"{100 * (pp - 1) / (m + pp - 1):.1f}%" for m in (4, 16, 64, 256)])
    return _t(["PP", "m = 4", "m = 16", "m = 64", "m = 256"], rows)


def _spec():
    def s(a, k, c=0.05):
        return (1 - a ** (k + 1)) / ((1 - a) * (k * c + 1))
    return _t(["α \\ k", "1", "2", "4", "6", "8"], [[f"{a}"] + [f"{s(a, k):.2f}×" for k in (1, 2, 4, 6, 8)] for a in (0.5, 0.7, 0.8, 0.9)])


def _crossover():
    a, b = 6e-6, 50e9
    rows = []
    for p in (8, 16, 64, 256, 1024):
        n = a * b * p * ((p - 1) - math.log2(p))
        rows.append([str(p), f"{n / 1e9:.3g} GB"])
    return _t(["Participants p", "Crossover n* = α·B·p·((p−1) − log₂p)"], rows)


def _occ_regs():
    rows = []
    for r in (32, 64, 96, 128, 168, 255):
        b, occ, lim, _ = M.occupancy("H100 (sm_90)", 256, r, 16 * 1024)
        rows.append([str(r), str(b), f"{occ:.0f}%", lim])
    return _t(["Registers/thread", "Blocks/SM", "Occupancy", "Limiter"], rows)


def _tco_util():
    rows = []
    for u in (0.4, 0.55, 0.7, 0.85):
        r = M.b13_tco(utilization=u)
        rows.append([f"{u:.0%}", next(m["value"] for m in r["metrics"] if m["label"] == "Cost per used GPU-hour"),
                     next(m["value"] for m in r["metrics"] if m["label"] == "ROI"),
                     next(m["value"] for m in r["metrics"] if m["label"] == "Break-even")])
    return _t(["Utilisation", "Cost per used GPU-hour", "ROI", "Break-even"], rows)


def _amdahl_eff():
    return _t(["N", "8", "64", "512", "4096"], [["Efficiency at P = 0.99"] + [f"{100 * M.amdahl(0.99, n) / n:.0f}%" for n in (8, 64, 512, 4096)]])


def _waste_mtbf():
    rows = []
    for h in (2, 4, 8, 24):
        r = M.b08_mttr(mtbf_h=h)
        rows.append([f"{h} h", next(m["value"] for m in r["metrics"] if m["label"] == "Total waste"),
                     next(m["value"] for m in r["metrics"] if m["label"] == "Optimal interval (Young)")])
    return _t(["MTBF", "Waste at τ = 30 min (async)", "Young's optimum (async)"], rows)


# ----------------------------------------------------------------- the explanations
EXPLAIN: dict[str, dict] = {
    # ---------------------------------------------------------------- chapter 1
    "Memory latency between sockets (Build 01 model)": dict(
        terms=[("<i>i</i>, <i>j</i>", "socket running the code, socket that owns (homes) the data", "0 … S−1"),
               ("<i>h</i>(<i>i</i>,<i>j</i>)", "hops between sockets on a ring interconnect", "0 … S/2"),
               ("90 ns", "local DRAM access", "typical 80–100 ns"),
               ("70 ns per hop", "extra cost of crossing one socket link (UPI / Infinity Fabric)", "50–120 ns"),
               ("<i>n</i><sub>busy</sub>", "cores competing for the single UMA bus", "0 … cores"),
               ("2,500 + 300·<i>h</i> ns", "NORMA remote access = a software message, not a load", "µs range")],
        why="Latency is the sum of fixed costs along the path. A local access pays the DRAM latency only. In NUMA every "
            "socket-to-socket link adds a fixed hop cost; the sockets form a ring, so the shortest way round is "
            "min(|i−j|, S−|i−j|) hops. In UMA all accesses share one bus: the latency is uniform, but queueing on the bus grows "
            "with the number of busy cores, modelled as +1.2% per busy core. In NORMA there is no hardware path at all: "
            "the remote node's CPU must receive a message and send the data back, which costs microseconds.",
        moves=_ul(["More sockets → more hops for random data → higher average latency.",
                   "UMA: latency grows with load (bus contention); NUMA: grows with distance; NORMA: dominated by the message cost.",
                   "Every one of these penalties disappears if the task runs where its data lives (affinity)."]),
        limits="A linear hop model ignores cache-coherence traffic, link bandwidth saturation and the real (often non-ring) socket topology. "
               "Real numbers: measure with tools like Intel MLC or <code>numactl --hardware</code>."),
    "Average memory latency of a task": dict(
        terms=[("<i>r</i>", "share of the task's accesses that go to remote data", "0–1 (default 0.3)"),
               ("<i>L</i>(<i>c</i>, home)", "latency from the running socket <i>c</i> to the data's home", "ns"),
               ("mean<sub><i>j</i>≠home</sub>", "average over the other sockets (remote data is spread evenly)", "ns")],
        why="It is an expected value. Each access goes to the home socket with probability 1 − <i>r</i> and to one of the other "
            "sockets with probability <i>r</i>, assumed uniformly spread. The expected latency is the probability-weighted sum. "
            "If the task runs on its home socket, the first term is the cheap local latency; without affinity, even the 'home' "
            "accesses are remote.",
        moves=_ul(["<i>r</i> → 0: the task approaches local latency (perfect data partitioning).",
                   "Running away from home multiplies the cost of the (1 − <i>r</i>) majority of accesses: affinity matters more than <i>r</i>."]),
        limits="Assumes remote data is uniformly spread and that latency, not bandwidth, limits the task. Caches hide much of the latency for data reused often."),
    # ---------------------------------------------------------------- chapter 2
    "Task service time": dict(
        terms=[("100 ticks", "pure compute per task (1 tick = 10 ns → 1 µs)", "fixed"),
               ("50 accesses", "memory accesses per task", "fixed"),
               ("50·<i>L̄</i>/100", "memory stall: 50 accesses × L̄ ns would be 5·L̄ ticks if done one by one; the model assumes about 10 accesses in flight at once (memory-level parallelism), giving L̄/2 ticks", "ticks")],
        why="A task's time is compute time plus time stalled on memory. The model charges 50·<i>L̄</i>/100 ticks of stall: with "
            "<i>L̄</i> = 90 ns that is 45 ticks (450 ns), comparable to the compute. Dispatch overheads (lock, master, stealing) are "
            "added on top by each control model, which is what makes the three OS designs differ.",
        moves=_ul(["Higher memory latency (NUMA distance, NORMA messages, UMA contention) lengthens every task.",
                   "The dispatch overhead per task decides throughput when tasks are short: 6 ticks under one global lock limits SMP to one dispatch per 6 ticks for the whole machine."]),
        limits="A deliberately simple, deterministic task model for comparing designs; real tasks vary in size and memory behaviour."),
    "Utilisation": dict(
        terms=[("<i>λ</i>", "arrival rate", "jobs/s"), ("<i>μ</i> = 1/<i>s</i>", "service rate of one server", "jobs/s"),
               ("<i>c</i>", "number of identical servers (cores, GPUs, replicas)", "integer"), ("<i>ρ</i>", "fraction of time servers are busy", "0–1")],
        why="Work arrives at λ·<i>s</i> server-seconds per second; the system can deliver <i>c</i> server-seconds per second. Their "
            "ratio is the long-run busy fraction. If ρ ≥ 1 more work arrives than can be served and the queue grows without bound: "
            "no scheduling policy can fix an overloaded system, only more capacity or less work.",
        moves=_ul(["Doubling arrivals or service time doubles ρ; doubling servers halves it.",
                   "Latency explodes as ρ → 1 (next formula), so latency-sensitive pools run well below 100%."]),
        limits="Long-run average; short bursts can exceed capacity even when ρ < 1, which is what queues absorb."),
    "Little's law": dict(
        terms=[("<i>L</i>", "average number of items in the system (queued + in service)", "items"),
               ("<i>λ</i>", "average arrival (= departure) rate", "items/s"),
               ("<i>W</i>", "average time an item spends in the system", "s")],
        why="Plot the number of items in the system over a long time <i>T</i>. The area under the curve equals the sum of all "
            "items' times in the system. Divide by <i>T</i>: the left side is the average number <i>L</i>; the right side is "
            "(items per unit time) × (average time per item) = λ·<i>W</i>. Nothing about arrival patterns or service order is assumed, "
            "only stability, which makes it one of the most useful laws in systems.",
        moves=_ul(["Know any two of L, λ, W and you get the third: e.g. requests in flight = rate × latency.",
                   "Chapter 17 uses it backwards: the number of requests decoding at once (the batch) = rate × decode time per request."]),
        limits="Averages only (no percentiles); requires a stable system observed long enough."),
    "Response time of a single queue (M/M/1)": dict(
        terms=[("<i>s</i>", "mean service time", "s"), ("<i>ρ</i>", "utilisation λ·s", "0–1"), ("<i>T</i>", "mean time in system (wait + service)", "s")],
        why="For Poisson arrivals and exponential service, the number in the system is geometrically distributed: "
            "P(n) = (1 − ρ)ρ<sup>n</sup>, whose mean is L = ρ/(1 − ρ). Little's law then gives T = L/λ = s/(1 − ρ). "
            "The waiting part alone is s·ρ/(1 − ρ). The (1 − ρ) in the denominator is the whole story of queueing: "
            "the last few percent of utilisation are paid for with very long waits.",
        moves=_mm1(),
        limits="Random (memoryless) arrivals and service; with more regular service (M/D/1) waits are about half; with several servers "
               "(M/M/c) waits are lower at the same ρ. The 1/(1 − ρ) blow-up holds qualitatively for all of them."),
    # ---------------------------------------------------------------- chapter 3
    "Amdahl's law (strong scaling)": dict(
        terms=[("<i>P</i>", "fraction of the single-processor runtime that can be parallelised", "0–1"),
               ("1 − <i>P</i>", "serial fraction: setup, I/O, synchronisation, non-parallel code", "0–1"),
               ("<i>N</i>", "number of processors", "≥ 1"), ("<i>S</i>(<i>N</i>)", "speedup = T(1)/T(N)", "×")],
        why="Normalise the single-processor time to 1. The serial part still takes 1 − <i>P</i>; the parallel part, split perfectly "
            "over <i>N</i> processors, takes <i>P</i>/<i>N</i>. So T(N) = (1 − P) + P/N and S = 1/T(N). As N → ∞ the parallel term "
            "vanishes and S → 1/(1 − P): the serial fraction is a ceiling no hardware can break.",
        moves=_amdahl(),
        limits="Assumes perfect division of the parallel part and no communication cost. Real codes do worse (overheads grow with N), "
               "but can also do better when the per-processor working set starts fitting in cache (superlinear speedup)."),
    "Parallel efficiency": dict(
        terms=[("<i>S</i>(<i>N</i>)", "speedup on N processors", "×"), ("<i>E</i>", "useful fraction of the purchased processor time", "0–1")],
        why="With N processors you pay for N processor-seconds per second. Speedup S means you get S seconds of single-processor work "
            "done per second, so S/N is the fraction of what you paid for that does useful work. It is the economic view of scaling: "
            "a GPU-hour spent waiting for a straggler or the network is a GPU-hour paid for and wasted.",
        moves=_amdahl_eff(),
        limits="Efficiency always falls under strong scaling; organisations pick N where E is still acceptable (often 50–80%)."),
    "Gustafson's law (weak scaling)": dict(
        terms=[("1 − <i>P</i>", "serial fraction measured <i>on the parallel machine</i>", "0–1"), ("<i>N</i>", "processors, problem grown with N", "≥ 1")],
        why="Fix the wall-clock time on N processors at 1: a serial part s = 1 − P plus a parallel part P. On one processor the same "
            "(bigger) problem would take s + N·P. The scaled speedup is s + N·P = N − s(N − 1). Because the problem grows with the "
            "machine, the serial part shrinks in relative terms and speedup grows almost linearly.",
        moves=_ul(["Training large models is weak scaling: bigger clusters train bigger models or use bigger global batches.",
                   "The two laws do not contradict each other: they answer different questions (same problem faster vs bigger problem in the same time)."]),
        limits="Assumes the serial part does not grow with the problem and that a bigger problem is actually useful (larger batches eventually stop improving training)."),
    # ---------------------------------------------------------------- chapter 4
    "Fragmentation (stranded free GPUs)": dict(
        terms=[("free<sub><i>n</i></sub>", "free GPUs on node n", "0 … G"),
               ("0 < free<sub><i>n</i></sub> < <i>G</i>", "node partly used: its free GPUs cannot host a whole-node pod", "condition"),
               ("<i>F</i>", "share of free GPUs that are stranded", "0–100%")],
        why="A free GPU on an otherwise empty node can serve any pod size up to G. A free GPU on a partly used node can only serve "
            "pods that fit in the leftover. The ratio measures how much of the free capacity is in the second, less useful, form. "
            "It is only counted when at least a node's worth of GPUs is free in total, because otherwise nothing large could start "
            "anyway and the ratio would just add noise to the supervisor's decisions.",
        moves=_ul(["Best-fit and topology-aware placement keep F low by filling partly used nodes first.",
                   "Spread placement drives F up: every node gets a little load.",
                   "F high while big jobs wait → the supervisor lowers the optimizer's order weight to pack harder (Rule 6)."]),
        limits="Counts GPUs, not shapes: 4 free GPUs on one node in two different NVLink domains still count as one block."),
    "Placement speed": dict(
        terms=[("0.05", "slowdown when a pod spans several NVLink domains (traffic over PCIe/NVSwitch hops)", "5%"),
               ("0.10", "slowdown when pods are on several nodes (network instead of NVLink)", "10%"),
               ("0.15", "slowdown when pods are in several racks (spine switches, more hops)", "15%"),
               ("slow<sub><i>g</i></sub>", "speed of the slowest GPU in the job (straggler)", "0–1")],
        why="Penalties multiply because each one slows the communication part of every step, and their causes are independent. "
            "The minimum over GPUs appears because synchronous jobs advance at the pace of their slowest member: every step ends "
            "with a collective that waits for all GPUs.",
        moves=_ul(["One straggler at 60% speed costs more than every topology penalty combined.",
                   "Keeping a job inside one rack avoids the largest single penalty (15%)."]),
        limits="Fixed percentages; the real cost depends on how communication-heavy the model is (Chapter 11) and on overlap of communication with compute."),
    # ---------------------------------------------------------------- chapter 5
    "EASY backfilling": dict(
        terms=[("head", "the first queued job that does not fit now", "job"),
               ("<i>t</i><sub>shadow</sub>", "earliest estimated time the head can start: its reservation", "time"),
               ("candidate", "a later job that fits now", "job")],
        why="EASY (Extensible Argonne Scheduling sYstem) protects only one job, the head, with a reservation. Releasing running "
            "jobs in order of estimated end on a scratch cluster finds the moment enough GPUs come free for the head. A later job "
            "may start now if, after simulating it, the head would still fit at that moment. Jobs that end before the shadow time "
            "can never delay the head; longer ones may use only GPUs the head will not need.",
        moves=_ul(["Accurate runtime estimates → more safe backfills and a reservation that holds.",
                   "Underestimates can delay the head (the backfilled job is still running at t<sub>shadow</sub>); overestimates waste backfill opportunities.",
                   "Conservative backfilling (reservations for every job) is fairer but backfills less."]),
        limits="Only the head is protected; the second job in the queue can still be delayed by backfilled work."),
    "Admission with quotas (one cohort)": dict(
        terms=[("usage(team)", "GPUs the team's running jobs hold", "GPUs"), ("quota(team)", "nominal guaranteed GPUs", "GPUs"),
               ("request", "GPUs the new job needs", "GPUs")],
        why="A quota is a guarantee, not a cap: within it a team's jobs are admitted normally. With borrowing, unused quota of other "
            "teams in the same cohort can be used, as long as the cohort as a whole stays within its total. Borrowed GPUs are a loan: "
            "when their owner needs them, borrowed jobs are preempted. This is the Kubernetes Kueue model.",
        moves=_ul(["Borrowing raises utilisation; preemption keeps the guarantees honest.",
                   "Without borrowing, idle quota is wasted; without preemption, guarantees can be broken by long-running borrowers."]),
        limits="One cohort and one resource (GPUs); real systems add CPU/memory and hierarchical cohorts."),
    # ---------------------------------------------------------------- chapter 6
    "An instance fits on a GPU if": dict(
        terms=[("<i>o</i>", "start offset in memory slices", "valid offsets per profile"), ("<i>m</i>", "memory slices of the profile", "1, 2, 4 or 8"),
               ("compute", "compute slices (out of 7 GPCs)", "1–7")],
        why="MIG hardware partitions a GPU along two axes: 8 memory slices (with their L2 and memory controllers) and 7 compute "
            "slices. A profile is a fixed pair, and the hardware only allows each profile at certain aligned offsets so that "
            "instances map onto whole memory controllers. A placement is valid if the memory range is free at an allowed offset "
            "and the total compute does not exceed 7.",
        moves=_ul(["First-fit decreasing places big profiles first, when the GPUs are still empty, the standard bin-packing heuristic.",
                   "Offsets matter: a 3g at offset 0 blocks a 4g, but a 3g at offset 4 leaves room for it."]),
        limits="Exact MIG rules differ slightly per GPU model and driver; reconfiguring MIG requires the GPU to be idle."),
    # ---------------------------------------------------------------- chapter 7
    "Entitlement of class c": dict(
        terms=[("<i>G</i><sub>usable</sub>", "GPUs that can run work now (not faulty, cordoned or off)", "GPUs"),
               ("<i>s</i><sub><i>c</i></sub>", "share parameter of class c", "0.05–0.8")],
        why="Shares are normalised so that they always divide the usable cluster exactly, even while the supervisor moves "
            "them. Using usable rather than installed GPUs means a fault or a drained node shrinks everyone's entitlement "
            "proportionally instead of silently breaking one class's guarantee.",
        moves=_ul(["Rule 2 moves the shares toward each class's smoothed demand.",
                   "Fewer usable GPUs → every entitlement shrinks; reclaim (Chapter 9) may then preempt borrowers."]),
        limits="Fractional entitlements are rounded down when computing the guaranteed remainder."),
    "Budget of a batch or long-running class": dict(
        terms=[("free", "free GPUs right now", "GPUs"), ("<i>E</i><sub><i>c</i></sub> − used<sub><i>c</i></sub>", "unused part of the guarantee", "GPUs"),
               ("free − <i>H</i>", "GPUs that may be borrowed without touching the headroom", "GPUs"), ("<i>H</i>", "interactive headroom", "GPUs")],
        why="A class may always use what it is guaranteed (the first term inside max), and may additionally borrow idle GPUs, "
            "but must leave H free so that an interactive job can start immediately. The outer min with free is a sanity bound. "
            "The starvation guard sets the budget to all free GPUs for a job that has waited longer than the reclaim wait: without "
            "it, a job larger than (cluster − H) could never start.",
        moves=_ul(["Raising H protects interactive latency but can leave GPUs idle while batch work waits; Rule 1 tunes this trade-off.",
                   "A class far below its entitlement can start jobs even when free ≤ H, because its guarantee wins."]),
        limits="Budgets are computed per scheduling pass; GPUs freed later in the same pass are picked up in the next iteration."),
    "Default headroom": dict(
        terms=[("<i>G</i>", "GPUs in the cluster", "GPUs"), ("⌊G/16⌋", "about 6% of the cluster", "GPUs"), ("⌊G/4⌋", "upper cap: a quarter of the cluster", "GPUs")],
        why="About 6% of a large cluster (at least 2 GPUs) absorbs a typical burst of interactive jobs. On small machines that "
            "minimum of 2 would be most or all of the GPUs, so batch work could never start; the cap at a quarter fixes that "
            "(0 on 1–3 GPUs, 1 on 4). The autopilot then adjusts it to the observed latency.",
        moves=_t(["GPUs", "1", "2", "4", "8", "16", "64", "256"],
                 [["H₀"] + [str(min(max(2, g // 16), g // 4)) for g in (1, 2, 4, 8, 16, 64, 256)]]),
        limits="A starting point only; the right headroom depends on the interactive arrival rate (Rule 1)."),
    # ---------------------------------------------------------------- chapter 8
    "Priority with aging": dict(
        terms=[("<i>π</i>", "base priority of the job", "interactive 80, batch 50, long 30"),
               ("<i>w</i><sub>age</sub>", "points gained per minute of waiting", "0–5, default 0.5"),
               ("<i>t</i><sub>wait</sub>", "time waited in the queue", "s")],
        why="Pure priority scheduling can starve low-priority jobs forever if high-priority work keeps arriving. Aging adds a "
            "term that grows without bound with waiting time, so every job eventually outranks every newcomer. A job of priority "
            "π<sub>lo</sub> catches up with fresh π<sub>hi</sub> work after (π<sub>hi</sub> − π<sub>lo</sub>)/w<sub>age</sub> minutes.",
        moves=_t(["Aging w<sub>age</sub>", "0.25", "0.5", "1", "2"],
                 [["Batch (50) catches up with interactive (80) after"] + [f"{30 / w:.0f} min" for w in (0.25, 0.5, 1, 2)],
                  ["Long (30) catches up with interactive (80) after"] + [f"{50 / w:.0f} min" for w in (0.25, 0.5, 1, 2)]]),
        limits="Linear aging is simple and predictable; it does not consider job size, so large aged jobs may still be hard to place."),
    "SRPT: shortest remaining processing time": dict(
        terms=[("<i>t̂</i><sub>remaining</sub>", "estimated remaining runtime", "s"), ("GPUs", "GPUs the job uses", "count")],
        why="On a single server, always running the job with the least remaining work minimises the mean response time "
            "(Schrage, 1968): finishing a short job first removes one waiting job sooner, which reduces the sum of all waits. "
            "Multiplying by GPUs turns 'work' into GPU-seconds, the resource a GPU cluster actually trades.",
        moves=_ul(["Bad estimates break the optimality: an underestimated long job jumps ahead of genuinely short ones.",
                   "Large jobs can starve under a steady stream of small ones; the starvation guard and aging compensate."]),
        limits="Optimal only for one server with exact sizes; with gangs and placement constraints it is a heuristic."),
    "Tiresias 2D-LAS (Gu et al., NSDI 2019)": dict(
        terms=[("attained", "GPU-seconds already received: GPUs × time run (the '2D' = space × time)", "GPU-s"),
               ("level", "priority queue index; 0 is served first", "0, 1, 2"),
               ("thresholds", "1 and 10 GPU-hours", "GPU-h")],
        why="Runtime estimates for deep-learning jobs are notoriously unreliable. Least-Attained-Service (LAS) needs none: a job "
            "that has received little service is probably short (most jobs are), so it goes first; a job that has received a lot "
            "is probably long and can wait. Discretising into a few levels with FIFO inside avoids constant reshuffling and "
            "preemption. Promoting jobs that waited an hour prevents starvation.",
        moves=_ul(["Short jobs finish while still in level 0: low mean JCT without estimates.",
                   "Long jobs sink to level 2 and are served FIFO there; the starvation promotion bounds their wait."]),
        limits="Works best with heavy-tailed job-size distributions (many short, few long), which GPU clusters typically have."),
    "Themis finish-time fairness (Mahajan et al., NSDI 2020)": dict(
        terms=[("<i>t</i><sub>now</sub> − <i>t</i><sub>submit</sub>", "time already spent in the shared cluster", "s"),
               ("<i>t̂</i><sub>remaining</sub>", "estimated time still needed", "s"),
               ("<i>t̂</i><sub>ideal</sub>", "runtime alone on a dedicated cluster (the estimate)", "s")],
        why="ρ compares the finish time a job will get in the shared cluster with the one it would get on its own 1/N share of "
            "a cluster. ρ = 1 means 'as good as dedicated'; ρ = 3 means the job finishes three times later than its ideal. "
            "Serving the highest ρ first equalises how unfairly jobs are treated, which is a different goal from minimising "
            "the average (SRPT) or protecting newcomers (aging).",
        moves=_ul(["A job that has waited a long time has a growing ρ and rises in the queue (built-in anti-starvation).",
                   "Short jobs get high ρ quickly when they wait, because their ideal runtime is small."]),
        limits="Needs runtime estimates; the original Themis also runs an auction among applications, which the lab does not model."),
    "Optimizer objective": dict(
        terms=[("<i>g</i><sub><i>j</i></sub>", "GPUs of job j", "GPUs"), ("<i>r</i><sub><i>j</i></sub>", "rank in the queue, 0 = head", "0 … K−1"),
               ("<i>K</i>", "window size", "10"), ("<i>w</i>", "order weight", "0–3, default 1")],
        why="Each started GPU is worth 1, plus a bonus that is larger the nearer the job is to the head of the queue. With w = 0 "
            "only the number of GPUs started matters: a pure packing problem (a multiple knapsack over the nodes). As w grows, "
            "jobs near the head dominate the value and the solution approaches strict queue order. One knob therefore spans the "
            "whole range between 'maximise utilisation' and 'respect the order'.",
        moves=_ul(["The supervisor lowers w when the cluster is fragmented and batch work waits (Rule 6), and lets it relax back to 1 otherwise.",
                   "A larger window K finds better packings but costs more search time."]),
        limits="The value is linear in rank; it does not include job runtimes or priorities, which the queue order already encodes."),
    "Pruning bound (fractional knapsack)": dict(
        terms=[("UB(<i>i</i>, cap)", "an optimistic value for everything still undecided", "value"), ("cap", "GPUs still available to the class", "GPUs")],
        why="Branch-and-bound explores 'start job i' / 'skip job i' decisions. A branch can be discarded when even the most "
            "optimistic completion cannot beat the best solution found. The fractional knapsack is such an optimistic bound: "
            "allow taking part of a job and ignore which node it fits on. It is a valid upper bound because jobs are visited in "
            "rank order, and in rank order the value per GPU, 1 + w(K − r), never increases, which is exactly the order in which "
            "the greedy fractional knapsack is optimal.",
        moves=_ul(["A tight bound prunes most of the 2<sup>K</sup> subsets; the search usually finishes far below its 20,000-node budget.",
                   "If the budget is reached the search returns the best solution so far (anytime algorithm)."]),
        limits="The bound ignores node boundaries, so it may be loose when fragmentation, not GPU count, is the binding constraint."),
    # ---------------------------------------------------------------- chapter 9
    "Work lost by preempting job j": dict(
        terms=[("progress<sub><i>j</i></sub>", "seconds of work done (at speed 1)", "s"), ("ckpt<sub><i>j</i></sub>", "progress saved at the last checkpoint", "s"),
               ("GPUs<sub><i>j</i></sub>", "GPUs the job holds", "count")],
        why="When a job is killed it restarts from its last checkpoint, so everything computed since then is redone, on all its "
            "GPUs. Multiplying by the GPU count turns it into GPU-seconds, the currency in which the cluster pays. Choosing "
            "victims by this cost (rather than by size or age) minimises the GPU time thrown away by each preemption.",
        moves=_ul(["Frequent checkpoints make every job a cheap victim (Rule 5 shortens the interval when interruptions are frequent).",
                   "A job that checkpointed seconds ago is almost free to preempt, however big."]),
        limits="Ignores restart overhead (reloading the checkpoint), which is roughly constant per victim."),
    # ---------------------------------------------------------------- chapter 10
    "Rule 1 · Interactive latency": dict(
        terms=[("<i>e</i>", "relative error of the interactive p95 wait", "e.g. 0.5 = 50% over"),
               ("<i>H</i>", "interactive headroom", "GPUs"), ("<i>t</i><sub>preempt</sub>", "wait after which interactive jobs may preempt", "s"),
               ("<i>k</i>", "step scale = max(1, GPUs/64)", "≥ 1")],
        why="Two actuators reduce interactive waiting: keep more GPUs free (H) and preempt sooner (t<sub>preempt</sub>). The step "
            "on H grows with the error, but is capped at 3·k per minute so a single bad sample cannot empty the cluster. "
            "Relaxing is slower (−0.5·k) and only happens when the headroom is actually costing something: GPUs idle while other "
            "work waits. The band −0.3 ≤ e ≤ 0 is a dead band: being slightly better than the target is not a reason to change.",
        moves=_ul(["e = 0.1 → +1.2·k GPUs; e = 0.5 → +2·k; e ≥ 1 → +3·k (capped).",
                   "Each violated minute also multiplies t<sub>preempt</sub> by 0.8: after 5 bad minutes it is 33% of its value."]),
        limits="Integral-style control without a model of the plant; the clamps (parameter bounds) prevent windup."),
    "Rule 2 · Shares follow demand": dict(
        terms=[("<i>d</i><sub><i>c</i></sub>", "demand: GPUs running + GPUs queued for class c", "GPUs"),
               ("<i>D</i><sub><i>c</i></sub>", "exponential moving average of demand", "GPUs"), ("<i>β</i>", "boost for starving long-running jobs", "0 or 0.05")],
        why="Demand is noisy (a batch upload of 50 jobs appears in one minute), so it is smoothed with an EMA of weight 0.3: "
            "the effective memory is about 1/0.3 ≈ 3 minutes. Shares then move only 5% of the way toward the demand mix per "
            "minute, a time constant of about 20 minutes, so guarantees change slowly and predictably. Each class keeps at "
            "least 5%.",
        moves=_ul(["A sustained shift in workload mix moves the shares within roughly half an hour.",
                   "Short spikes barely move them: a one-minute burst changes D by 30% and the share by 1.5% of that."]),
        limits="Shares follow demand, not value: a class that queues a lot gets more, which suits internal clusters but not strict multi-tenant contracts."),
    "Rule 3 · Preemption budget": dict(
        terms=[("preemptions/h", "preemptions and failures of running jobs per hour", "count/h"), ("target", "budget", "12/h")],
        why="Preemption has a cost (lost work, restart time) that latency KPIs do not show. When it exceeds its budget, both "
            "waits that trigger preemption grow by 30% per minute, making the system more patient until the rate falls.",
        moves=_ul(["Rule 1 and Rule 3 pull t<sub>preempt</sub> in opposite directions; the equilibrium balances interactive latency against wasted work."]),
        limits="Counts all preemptions equally, regardless of how much work each one lost."),
    "Rule 4 · Starvation of long jobs": dict(
        terms=[("long wait", "longest current wait of a queued long-running job", "s"), ("<i>w</i><sub>age</sub>", "priority aging", "pt/min")],
        why="Long-running jobs have the lowest base priority and the largest gangs, so they are the first to starve. When one has "
            "waited longer than the target, aging increases (all waiting jobs climb faster) and the reclaim wait shrinks (classes "
            "under their share take GPUs back sooner). Otherwise aging relaxes back to 0.5 with a 3% step per minute.",
        moves=_ul(["+0.25 pt/min per minute of violation: after 10 minutes aging is 3, six times faster than default."]),
        limits="Aging helps a job rise in the queue but cannot create a big enough hole; the reclaim and starvation guard do that."),
    "Rule 5 · Checkpoint interval (Young, 1974)": dict(
        terms=[("<i>C</i>", "time a checkpoint costs the job", "30 s"), ("<i>M</i>", "mean time between interruptions (failures + preemptions)", "s"),
               ("<i>τ</i><sub>opt</sub>", "checkpoint interval that minimises wasted time", "s")],
        why="See the derivation in the text: waste W(τ) = C/τ + τ/(2M) is the sum of a term that falls with τ (fewer checkpoints) "
            "and one that rises with τ (more work lost per interruption). Their sum is minimal where the two terms are equal, "
            "C/τ = τ/(2M), giving τ = √(2CM). At the optimum the total waste is √(2C/M). The supervisor measures M from the "
            "interruptions it observes and recomputes τ every minute.",
        moves=_young(),
        limits="First-order: assumes C ≪ M and interruptions as a Poisson process. Daly's refinement subtracts C; for C = 30 s it hardly matters."),
    "Rule 6 · Packing vs order": dict(
        terms=[("util", "GPU utilisation over the window", "%"), ("fragmentation", "F from Chapter 4", "%"), ("<i>w</i>", "optimizer order weight", "0–3")],
        why="Idle GPUs while batch work waits, in a fragmented cluster, means the queue order is preventing a better packing. "
            "Lowering w by 10% per minute lets the optimizer trade order for packing until utilisation recovers; afterwards w "
            "drifts back toward 1 (10% of the gap per minute).",
        moves=_ul(["After 5 violating minutes w = 0.59; after 10, 0.35."]),
        limits="Only acts on the batch agent (the one with the optimizer)."),
    # ---------------------------------------------------------------- chapter 11
    "α–β model of one message": dict(
        terms=[("<i>α</i>", "latency: software + NIC + switch time to start a message", "1–30 µs"),
               ("<i>n</i>", "message size", "bytes"), ("<i>B</i>", "bandwidth (often written 1/β)", "GB/s")],
        why="Every message pays a fixed start-up cost and then streams at the link rate. Small messages are latency-bound "
            "(α ≫ n/B); large ones are bandwidth-bound. The size where both are equal, n<sub>½</sub> = α·B, is the 'half-bandwidth "
            "point': for α = 6 µs and 50 GB/s it is 300 KB.",
        moves=_ul(["Batching small messages into large ones (gradient bucketing in PyTorch DDP) amortises α.",
                   "Faster links help only bandwidth-bound messages; for small ones, lower latency matters."]),
        limits="Ignores congestion, contention between flows and protocol switching (eager vs rendezvous)."),
    "Ring all-reduce": dict(
        terms=[("<i>p</i>", "participants in the ring", "count"), ("<i>n</i>", "bytes each participant contributes", "bytes")],
        why="The data is cut into p chunks. Reduce-scatter: in p − 1 steps each participant sends one chunk of n/p bytes to its "
            "neighbour and adds what it receives; afterwards each holds one fully reduced chunk. All-gather: p − 1 more steps "
            "pass the reduced chunks around. Total: 2(p − 1) messages of n/p bytes per participant, i.e. 2(p − 1)α + 2(p − 1)/p · n/B. "
            "The bandwidth term approaches 2n/B, independent of p: the ring is bandwidth-optimal.",
        moves=_ul(["Doubling p doubles the latency term but barely changes the bandwidth term.",
                   "For 1 GB on 8 GPUs at 100 GB/s: 2·7/8·10 ms = 17.5 ms + 14α."]),
        limits="Assumes every link in the ring has bandwidth B and the steps are perfectly pipelined."),
    "Tree all-reduce": dict(
        terms=[("log<sub>2</sub> <i>p</i>", "depth of a binary tree over p participants", "levels")],
        why="Data flows up a binary tree (reduce) and back down (broadcast): 2·log₂p latency steps instead of 2(p − 1). NCCL "
            "uses two complementary trees and pipelines chunks, so each byte crosses the busiest link about twice: 2n/B. The tree "
            "therefore wins when latency dominates. Setting the two formulas equal gives the crossover size "
            "n* = α·B·p·((p − 1) − log₂p): below it, tree; above it, ring.",
        moves=_crossover(),
        limits="The lab's chart samples powers of two, so it reports the first power of two above n* (2 GB for 64 nodes, where n* ≈ 1.1 GB)."),
    "All-gather (ring)": dict(
        terms=[("<i>n</i>", "total gathered size (each contributes n/p)", "bytes")],
        why="The second half of a ring all-reduce on its own: p − 1 steps of n/p bytes. ZeRO-3 and FSDP use all-gather to "
            "reassemble sharded weights before each layer, and reduce-scatter for the gradients, which together cost the same as one all-reduce.",
        moves=_ul(["Half the time of a ring all-reduce of the same size."]),
        limits="Same assumptions as the ring all-reduce."),
    "Hierarchical all-reduce": dict(
        terms=[("<i>g</i>", "GPUs per node", "8"), ("<i>N</i>", "nodes", "count"), ("<i>B</i><sub>intra</sub>", "NVLink bandwidth per GPU per direction", "450 GB/s"),
               ("<i>B</i><sub>inter</sub>", "NIC bandwidth per GPU", "50 GB/s (400 Gb/s)"), ("<i>B</i><sub>PCIe</sub>", "host staging bandwidth", "64 GB/s")],
        why="A flat ring over all g·N GPUs would push every byte through the slow network links. Instead: reduce-scatter inside "
            "each node over NVLink (each GPU ends up owning 1/g of the data), then all-reduce each 1/g shard across nodes in g "
            "parallel rings (one per NIC, 'rails'), then all-gather inside the node. The network only carries n/g per GPU, and "
            "all g NICs work at once.",
        moves=_ul(["Inter-node bandwidth dominates as soon as N > 1: 450 vs 50 GB/s.",
                   "Ethernet at 100 Gb/s per node gives each GPU only 1.6 GB/s: the inter-node term grows ~30×."]),
        limits="Assumes rail-optimised networking (one NIC per GPU) and no congestion in the spine."),
    "Bus bandwidth (NCCL convention)": dict(
        terms=[("<i>n</i>/<i>T</i>", "algorithm bandwidth: bytes reduced per second", "GB/s"), ("2(p − 1)/p", "ring correction factor", "→ 2")],
        why="Algorithm bandwidth depends on the collective and on p, which makes it hard to compare with the hardware. Because a "
            "ring all-reduce moves 2(p − 1)/p · n bytes over each link, multiplying by that factor gives the bandwidth each link "
            "actually sustained. nccl-tests reports this 'busbw' so that it can be compared directly with the link speed.",
        moves=_ul(["busbw close to the link speed → the collective is running at hardware speed; much lower → latency, congestion or a slow tier."]),
        limits="For hierarchical algorithms the factor is a convention, not the exact bytes per link."),
    # ---------------------------------------------------------------- chapter 12
    "Relative speed under a power cap (live simulator and Build 05)": dict(
        terms=[("<i>c</i>", "power cap", "W"), ("70 W", "idle (static) power: leakage, memory refresh", "W"),
               ("700 W", "TDP of an H100 SXM", "W"), ("<i>c</i><sub>knee</sub>", "below this the voltage cannot drop further", "385 W")],
        why="Dynamic power of CMOS is P = C<sub>eff</sub>·V²·f. Higher clocks need proportionally higher voltage (V ∝ f), so "
            "dynamic power grows as f³ and the clock as the cube root of dynamic power: f ∝ (c − 70)<sup>1/3</sup>. Below roughly "
            "half of TDP the voltage is already at its minimum, so further cuts only lower the clock: P ∝ f, linear. The two "
            "pieces meet at the knee (both equal 0.5<sup>1/3</sup> = 0.79), so the curve is continuous.",
        moves=_power(),
        limits="Real GPUs also hit memory-bandwidth limits, which do not slow down with the core clock; memory-bound jobs lose even less speed under a cap."),
    "Energy efficiency including the server": dict(
        terms=[("989 TFLOPS", "H100 dense BF16 peak", ""), ("150 W", "this GPU's share of the rest of the server", "W")],
        why="Efficiency is useful work per watt drawn from the wall. If only the GPU's own power counted, cutting the cap would "
            "always look better, because speed falls with the cube root while power falls linearly. The server's CPUs, memory, "
            "NICs and fans keep drawing power regardless, so very low caps stretch the job and waste that fixed power: the optimum "
            "lies in between, at 400 W here.",
        moves=_ul(["A larger fixed host share moves the optimum cap up; a smaller one moves it down.",
                   "If energy is the constraint (power-capped data centre), capping lets you run more GPUs within the same power budget."]),
        limits="Assumes the job is compute-bound at full speed; the real optimum must be measured per workload."),
    "GPU power and temperature (live simulator)": dict(
        terms=[("<i>u</i>", "utilisation", "0–1"), ("0.075 °C/W", "thermal resistance from the GPU to the cooling air", ""),
               ("25 °C", "inlet temperature", ""), ("Δ<sub>fan</sub>", "fan curve offset", "+10 / 0 / −8 °C"), ("30 s", "thermal time constant", "")],
        why="Power interpolates linearly between idle and the cap with utilisation. In steady state the temperature rise above "
            "inlet is power × thermal resistance (like Ohm's law: heat flow × resistance = temperature difference). The heat "
            "sink's thermal mass makes the temperature approach that target exponentially: each tick closes the fraction dt/30 "
            "of the gap, a first-order lag with a 30-second time constant (63% of a step change after 30 s).",
        moves=_ul(["700 W → 77.5 °C (balanced fans); quiet fans +10 °C → 87.5 °C → throttles.",
                   "A thermal spike (+25 °C) throttles any busy GPU within about half a minute."]),
        limits="One thermal resistance for all GPUs; real servers have hot spots (GPUs at the back of the chassis run hotter)."),
    "Thermal throttling with hysteresis": dict(
        terms=[("87 °C", "throttle threshold", ""), ("82 °C", "release threshold", ""), ("0.7", "speed while throttled", "")],
        why="A throttled GPU draws less power, so it cools; with a single threshold it would release immediately, heat up again "
            "and oscillate every few seconds. Two thresholds 5 °C apart give a stable on/off cycle. Because a gang job runs at "
            "its slowest member's pace, one throttled GPU slows the whole job by 30%.",
        moves=_ul(["Better cooling (performance fans) or a lower cap keeps GPUs below 87 °C."]),
        limits="Real GPUs throttle progressively in clock steps rather than with one fixed factor."),
    "Facility power and burn rate": dict(
        terms=[("PUE", "power usage effectiveness = facility power / IT power", "1.1–1.5"), ("1.15", "base overhead (power conversion, lighting, CRAH)", ""),
               ("<i>f</i><sub>fan</sub>", "cooling fans as a fraction of IT power", "0.02–0.10"), ("$2.50", "amortised hardware + operations per GPU-hour", ""),
               ("$0.12", "energy price per kWh", "")],
        why="Every watt the servers draw costs extra watts for cooling and power conversion: that multiplier is PUE. The hourly "
            "burn adds the GPU-hours you own (paid whether busy or idle: depreciation, maintenance, staff) to the energy you "
            "draw. Powered-off nodes stop both.",
        moves=_ul(["Energy is ~10% of the burn at these prices: utilisation, not power, dominates cost.",
                   "Quiet fans save cooling power but can throttle; performance fans cost 5 points of PUE."]),
        limits="Static prices; real energy prices vary by hour (Chapter 15's carbon section)."),
    # ---------------------------------------------------------------- chapter 13
    "Effective read bandwidth with a cache (harmonic mix)": dict(
        terms=[("<i>h</i>", "fraction of bytes served by the local NVMe cache", "0–1"), ("<i>B</i><sub>NVMe</sub>", "local NVMe read bandwidth per node", "28 GB/s"),
               ("<i>B</i><sub>net</sub>", "network/storage bandwidth per node", "12.5 GB/s")],
        why="Times add, not bandwidths. Reading one byte takes 1/B<sub>NVMe</sub> on a hit and 1/B<sub>net</sub> on a miss, so "
            "the expected time per byte is h/B<sub>NVMe</sub> + (1 − h)/B<sub>net</sub>, and bandwidth is its inverse. This weighted "
            "harmonic mean is always pulled toward the slower tier.",
        moves=_io(),
        limits="Assumes hits and misses are served one after another; with parallel prefetching both tiers can work at once and the result is closer to the sum."),
    "GPU feed rate": dict(
        terms=[("demand per GPU", "dataset bytes a GPU consumes per second at full speed", "batch 1.0, long 0.5, interactive 0.05 GB/s")],
        why="If storage delivers less than the GPUs consume, the GPUs wait for data: they run at the fraction of full speed "
            "that the supply allows. The min with 1 says extra bandwidth cannot make them faster than full speed.",
        moves=_ul(["Data-hungry jobs (vision, video) are the first to starve; LLM training reads little data per FLOP."]),
        limits="Ignores the data-loader's CPU cost (decoding, augmentation), often the real bottleneck."),
    # ---------------------------------------------------------------- chapter 14
    "Checkpoint size": dict(
        terms=[("<i>P</i>", "parameters", "count"), ("16 B", "2 bf16 weights + 2 bf16 gradients + 4 fp32 master weight + 4 + 4 fp32 Adam moments", "per parameter")],
        why="A resumable checkpoint must contain everything that changes during training: the weights and the optimizer state. "
            "Mixed-precision Adam keeps a full-precision copy of the weights and two moments (mean and variance of gradients), "
            "12 bytes, plus the bf16 weights. Gradients are usually not saved (they are recomputed), so production checkpoints are "
            "often ~14 B/param; the lab uses 16 as a round upper bound.",
        moves=_ul(["70B parameters → 1.12 TB; 7B → 112 GB.", "Weights-only exports for inference are 2 B/param."]),
        limits="Excludes data-loader state, RNG state and activations, which are small."),
    "Training stall per checkpoint": dict(
        terms=[("<i>B</i><sub>storage</sub>", "aggregate write bandwidth to shared storage", "50 GB/s"),
               ("<i>B</i><sub>staging</sub>", "copy bandwidth from GPU to host memory", "200 GB/s")],
        why="A synchronous checkpoint stops training until the whole state is on storage. An asynchronous checkpoint stops "
            "training only while the state is copied to host RAM (fast, local, parallel over all GPUs), then writes it to storage "
            "in the background while training continues.",
        moves=_ul(["1.12 TB: 22.4 s sync vs 5.6 s async.", "Sharded checkpoints write from every node in parallel, which raises B<sub>storage</sub>."]),
        limits="Async needs free host memory for the copy and must finish writing before the next checkpoint starts."),
    "Wasted GPU time": dict(
        terms=[("<i>τ</i>", "checkpoint interval", "s"), ("<i>C</i>", "stall per checkpoint", "s"), ("<i>M</i>", "MTBF of the job", "s"),
               ("<i>t</i><sub>restart</sub>", "time to restart the job after a failure", "300 s")],
        why="Two kinds of waste. Checkpoint overhead: C seconds out of every τ. Failure cost, once per M seconds: on average the "
            "failure happens halfway through an interval, so τ/2 of work is redone; plus the restart and reading the checkpoint "
            "back; plus, for async checkpoints, half of a background write that may not have finished. The optimum τ balances the "
            "first term against the τ/2M part of the second (Young's derivation).",
        moves=_waste_mtbf(),
        limits="Assumes failures arrive randomly at a constant rate and that a failure loses the whole job (true for synchronous training)."),
    "Mean time to recovery": dict(
        terms=[("<i>t</i><sub>restart</sub>", "rescheduling, process start, NCCL setup", "s"), ("<i>S</i>/<i>B</i><sub>storage</sub>", "reading the checkpoint back", "s"),
               ("<i>τ</i>/2", "expected work to redo", "s")],
        why="After a failure the job is back to where it was only when it has restarted, reloaded its state and recomputed "
            "everything since the last checkpoint. The expected recomputation is half an interval.",
        moves=_ul(["Shorter intervals cut the largest term; faster storage and warm spare nodes cut the others."]),
        limits="Excludes time to detect the failure, which can dominate when hangs are not detected quickly."),
    "Linear trend and time to failure": dict(
        terms=[("<i>y</i><sub><i>i</i></sub>", "correctable ECC count at sample time t<sub>i</sub>", "count"), ("<i>b</i>", "least-squares slope", "errors/s"),
               ("2,000", "count at which the simulator turns the stack into an uncorrectable failure", "count")],
        why="Least squares chooses the line y = a + b·t that minimises the sum of squared vertical distances to the samples. "
            "Setting the derivatives to zero gives b = Cov(t, y)/Var(t), the formula shown, and a = ȳ − b·t̄. Extrapolating that "
            "line to the threshold gives the expected time left. Only a positive slope triggers a forecast: a flat or falling count "
            "is not degrading.",
        moves=_ul(["Noisy counts → uncertain slope; the agent uses a window of recent samples to follow the current trend."]),
        limits="Assumes degradation is linear; real HBM failures often accelerate, so forecasts should be treated as upper bounds."),
    "Canary rollback rule": dict(
        terms=[("<i>v̄</i>", "mean benchmark TFLOPS over healthy GPUs", "TFLOPS"), ("0.95", "tolerated slowdown (5%)", ""), ("2 faults", "fault threshold during the soak", "")],
        why="A new driver is installed on a small wave first and observed under real load (the soak). Two independent signals "
            "detect a bad release: performance (a 5% margin is larger than benchmark noise) and stability (two faults, so a "
            "single random fault does not cause a rollback). Waves of 12.5%, 25%, 50% and 100% limit how much of the fleet a bad "
            "driver can reach.",
        moves=_ul(["Longer soaks catch rarer faults but slow every rollout."]),
        limits="Detects regressions the benchmark measures; workload-specific bugs need workload-specific canaries."),
    # ---------------------------------------------------------------- chapter 15
    "Scale up and down": dict(
        terms=[("8 GPUs", "backlog beyond free capacity that triggers a boot", ""), ("180 s", "boot time", ""), ("15 min", "idle time before power-off", ""),
               ("2 nodes", "minimum kept on", "")],
        why="Scale-up reacts to unmet demand; scale-down waits until a node has been idle for a while and the queue is empty. The "
            "asymmetry is hysteresis again: booting costs minutes, so powering off a node that will be needed soon wastes more "
            "than it saves.",
        moves=_ul(["Shorter idle timeout saves energy but causes more boot delays.", "The boot delay is why headroom is still needed with an autoscaler."]),
        limits="Reactive only; predictive scaling (time-of-day patterns) is not modelled."),
    "Spot price (geometric random walk with mean reversion)": dict(
        terms=[("<i>p</i>", "spot price", "$/GPU-h"), ("<i>Z</i>", "normal random shock", ""), ("0.02√(Δt/5)", "volatility per tick: 2% per 5 s", ""),
               ("0.002(3 − p)", "pull toward the long-run mean of $3", ""), ("[1.2, 9]", "price floor and cap", "$")],
        why="Multiplying by e<sup>Z</sup> makes changes proportional to the price and keeps it positive (a log-normal walk, as in "
            "the Black-Scholes model). Scaling the volatility with √Δt makes the walk independent of the tick size, like Brownian "
            "motion. The mean-reversion term (an Ornstein–Uhlenbeck-style drift) stops the price from wandering off forever.",
        moves=_ul(["Bursting is cheapest when the price is low; a smarter policy would wait for dips when deadlines allow."]),
        limits="Synthetic; real spot markets also have availability shocks (instances revoked), not modelled."),
    "Burst rule": dict(
        terms=[("120 s", "wait before a job may burst", ""), ("16 GPUs", "maximum cloud capacity", ""), ("20 s", "egress/data-staging delay before computing", "")],
        why="Bursting costs money and data transfer, so only jobs that have already waited go out, longest first, until the "
            "cloud capacity cap is reached.",
        moves=_ul(["Burst cost = GPUs × price × runtime; compare with the value of the waiting time."]),
        limits="Assumes the job can run in the cloud unchanged (data access, licences, security)."),
    "Monthly cost and value": dict(
        terms=[("<i>o</i>", "server overhead on top of GPU power", "0.35"), ("730 h", "hours per month", ""), ("0.4 + 0.6u", "power drawn relative to full load", ""),
               ("opex%", "yearly operations cost as % of capex", "8%"), ("<i>v</i>", "value of a used GPU-hour", "$2.50")],
        why="Capex is paid up front; energy and operations accrue monthly; value accrues only for GPU-hours actually used. Energy "
            "scales from about 40% at idle to 100% at full load. Break-even is the month in which cumulative value catches up "
            "with capex plus cumulative running cost.",
        moves=_tco_util(),
        limits="No financing cost, no residual value, constant prices and utilisation."),
    "Cost per used GPU-hour": dict(
        terms=[("TCO", "total cost over the period", "$"), ("<i>u</i>", "utilisation", "0–1")],
        why="Owning GPUs costs nearly the same whether they are busy or idle, so the cost of each useful hour is the total cost "
            "divided by the hours actually used. It is the number to compare with a cloud price.",
        moves=_ul(["Cost per used hour ∝ 1/u: at 35% utilisation a GPU costs twice as much per useful hour as at 70%."]),
        limits="Same assumptions as the TCO model."),
    "Emissions of a job started at s": dict(
        terms=[("<i>I</i>(<i>t</i>)", "grid carbon intensity", "gCO₂/kWh"), ("<i>d</i>", "job duration", "h"), ("<i>P</i><sub>kW</sub>", "facility power of the job", "kW")],
        why="Energy times intensity, integrated over the hours the job runs (the code samples every 15 minutes). Shifting a "
            "deferrable job inside its deadline window to the hours with the lowest intensity (solar noon, windy nights) "
            "reduces emissions without using less energy.",
        moves=_ul(["Only works for deferrable work (batch training, evaluation); interactive and serving work cannot wait."]),
        limits="Synthetic daily profiles; real schedulers use forecasts from grid operators."),
    # ---------------------------------------------------------------- chapter 16
    "Memory per GPU": dict(
        terms=[("<i>P</i>", "model parameters", "count"), ("TP·PP", "model-parallel GPUs that split the weights", ""), ("[DP]<sub>Z<i>k</i></sub>", "data-parallel sharding by ZeRO stage", ""),
               ("<i>A</i>", "activation memory", "bytes")],
        why="Tensor and pipeline parallelism split the model itself, so each GPU holds 1/(TP·PP) of every per-parameter quantity. "
            "Data parallelism normally replicates them, but ZeRO shards across replicas too: stage 1 the 12-byte optimizer state, "
            "stage 2 also the gradients, stage 3 also the weights. Activations are added separately because they depend on the "
            "batch, not the parameters.",
        moves=_ul(["70B on TP 8 × PP 4 = 32-way split: 16 B × 70e9 / 32 = 35 GB of state before ZeRO.",
                   "ZeRO-1 with DP 8: optimizer state shrinks 8× (26 GB → 3.3 GB per GPU)."]),
        limits="Ignores temporary buffers, fragmentation of the allocator and communication buffers (often 5–10 GB)."),
    "Activation memory (Korthikanti et al., 2022)": dict(
        terms=[("<i>s</i>", "sequence length", "tokens"), ("<i>b</i>", "micro-batch size", "sequences"), ("<i>h</i>", "hidden size", "e.g. 8192"),
               ("<i>a</i>", "attention heads", "e.g. 64"), ("<i>L</i>/PP", "layers per pipeline stage", "")],
        why="Backpropagation needs the inputs of every operation saved from the forward pass. Per transformer layer that is "
            "34·s·b·h bytes for the linear layers, layer norms, GeLU and dropout masks, plus 5·a·s²·b bytes for the attention "
            "scores, softmax and its dropout mask (quadratic in s). Writing it as s·b·h·(34 + 5as/h) shows when attention "
            "dominates: once 5as/h > 34. Tensor parallelism splits these tensors over TP GPUs.",
        moves=_ul(["Doubling the sequence length quadruples the attention part; FlashAttention avoids storing it, close to the 34·sbh term only.",
                   "Full recomputation keeps only the 2·sbh layer input and recomputes the rest, costing one extra forward pass (+33% FLOPs)."]),
        limits="Without sequence parallelism; with it the non-attention part is also divided by TP."),
    "Pipeline bubble": dict(
        terms=[("PP", "pipeline stages", ""), ("<i>m</i>", "micro-batches per step", "")],
        why="Each micro-batch passes through PP stages. The first stage cannot start backward passes until the first micro-batch "
            "has gone all the way through, and the last stages wait at the start: the schedule occupies m + PP − 1 time slots "
            "per stage, of which m are useful. The idle fraction is (PP − 1)/(m + PP − 1). 1F1B ordering does not change the "
            "bubble; it limits how many micro-batches' activations each stage holds (at most PP).",
        moves=_bubble(),
        limits="Assumes equal stage times; unbalanced stages add more idle time. Interleaved schedules divide the bubble by the number of virtual stages."),
    "Step time": dict(
        terms=[("6·<i>P</i>", "FLOPs per token: 2P forward (multiply + add per weight) + 4P backward (gradients w.r.t. inputs and weights)", ""),
               ("tokens", "global batch × sequence length", ""), ("MFU", "model FLOPs utilisation", "0.35–0.55")],
        why="Training cost is almost entirely matrix multiplies: each weight is used once per token for a multiply and an add "
            "forward, and twice that backward. Dividing total FLOPs by what the GPUs deliver (peak × MFU) gives the compute time; "
            "the pipeline bubble stretches it by 1/(1 − bubble).",
        moves=_ul(["Higher MFU (better kernels, overlap of communication) is the main lever after the GPU count.",
                   "Tokens per second = tokens per step / step time: 70B on 256 H100s at 45% MFU ≈ 265k tokens/s."]),
        limits="Ignores the attention FLOPs term (12·L·h·s per token), which matters for very long sequences."),
    # ---------------------------------------------------------------- chapter 17
    "Roofline (Williams et al., 2009)": dict(
        terms=[("<i>I</i>", "arithmetic intensity: FLOPs per byte moved to/from memory", "FLOP/B"), ("peak", "compute roof", "989 TFLOPS"),
               ("<i>B</i><sub>HBM</sub>", "memory roof", "3.35 TB/s"), ("<i>I</i>*", "ridge point", "295 FLOP/B")],
        why="A kernel cannot run faster than the compute units allow (peak) nor faster than memory can feed it (I × B: bytes per "
            "second × FLOPs per byte). Whichever is lower is the bound. On a log-log plot this is a slanted line (memory roof) "
            "meeting a flat line (compute roof) at the ridge. Kernels left of the ridge are memory-bound: optimise data movement "
            "(fusion, batching, quantisation). Kernels right of it are compute-bound: optimise the math.",
        moves=_ul(["Batching b requests multiplies decode intensity by b; quantising weights to 8 bits doubles it.",
                   "Newer GPUs raise peak faster than bandwidth, so the ridge moves right and more kernels become memory-bound."]),
        limits="Ignores caches (each cache level has its own roof) and latency effects for very small kernels."),
    "Prefill time": dict(
        terms=[("2·<i>P</i>", "FLOPs per prompt token", ""), ("0.6", "achieved fraction of peak during prefill", "")],
        why="Prefill processes all prompt tokens at once, so it is a large matrix multiply: high intensity, compute-bound. Its "
            "time is the FLOPs divided by the delivered FLOP rate of the TP group.",
        moves=_ul(["Linear in prompt length (ignoring attention's quadratic part); TP divides it."]),
        limits="For very long prompts the quadratic attention term becomes significant."),
    "Decode step time": dict(
        terms=[("<i>b</i>", "requests decoding together", ""), ("ctx", "average context length", "tokens"), ("kv", "KV-cache bytes per token", "320 KB for 70B with GQA")],
        why="Each decode step produces one token for each of b requests. It must read all weights once (2P bytes in bf16) plus each "
            "request's KV cache (ctx × kv bytes each): the memory term. It also performs 2P FLOPs per request: the compute term. "
            "The step takes as long as the slower of the two. At small b the memory term dominates and adding requests is "
            "almost free; at large b the KV reads or the compute catch up.",
        moves=_ul(["This is why continuous batching is so effective: up to the crossover, b requests cost about as much as one."]),
        limits="Ignores kernel launch overheads, which matter at batch 1 and are why CUDA graphs are used in serving."),
    "Batch size from Little's law (continuous batching)": dict(
        terms=[("<i>λ</i>", "request rate", "req/s"), ("output tokens", "tokens generated per request", ""), ("TPOT", "time per output token", "s")],
        why="Each request spends output × TPOT seconds decoding. By Little's law the number decoding at once is the arrival rate "
            "per replica times that time. But TPOT depends on the batch (previous formula), so the code iterates the two until "
            "they agree: a fixed point.",
        moves=_ul(["More traffic → bigger batches → slightly slower tokens but much higher throughput, until max batch or memory is reached."]),
        limits="Average behaviour; real batches fluctuate with arrivals."),
    "Time to first token": dict(
        terms=[("<i>ρ</i><sub>p</sub>", "utilisation of the prefill servers", "0–1"), ("KV transfer", "moving the prompt's KV cache to the decode pool", "s")],
        why="Requests queue for a prefill server; with random arrivals the expected wait is t<sub>prefill</sub>·ρ/(1 − ρ) "
            "(M/M/1, Chapter 2), plus the prefill itself. Disaggregated serving adds the KV-cache transfer: prompt × kv bytes over "
            "a 50 GB/s link. Colocated serving avoids the transfer but lets prefills interrupt decoding, which inflates TPOT by "
            "1/(1 − ρ<sub>p</sub>).",
        moves=_ul(["TTFT explodes as ρ<sub>p</sub> → 1: the prefill pool must be sized for the prompt load.",
                   "Disaggregation decouples the two SLOs: TTFT from the prefill pool size, TPOT from the decode pool size."]),
        limits="M/M/1 per pool approximates a multi-server queue; real systems also use chunked prefill to mix the phases."),
    # ---------------------------------------------------------------- chapter 18
    "Blocks per SM": dict(
        terms=[("<i>w</i>", "warps per block = ⌈threads/32⌉", ""), ("<i>r</i><sub>warp</sub>", "registers allocated per warp (granularity 256)", ""),
               ("65,536", "registers per SM", ""), ("64", "maximum resident warps per SM", ""), ("32", "maximum resident blocks per SM", "")],
        why="A block is resident on one SM until it finishes and needs all its resources at once. Each resource gives a limit "
            "on how many blocks fit: warp slots, registers, shared memory and the block-count limit. The smallest wins. Register "
            "allocation is rounded up per warp in units of 256, which is why 64 → 65 registers per thread can suddenly drop "
            "occupancy.",
        moves=_occ_regs(),
        limits="Simplified rules; the CUDA occupancy calculator (or Nsight Compute) gives exact numbers per architecture."),
    "Occupancy": dict(
        terms=[("blocks · <i>w</i>", "resident warps", ""), ("64", "maximum warps per SM", "")],
        why="While one warp waits hundreds of cycles for memory, the SM issues instructions from other resident warps. More "
            "resident warps hide more latency. Occupancy is the share of the 64 warp slots in use.",
        moves=_ul(["Higher is not always better: kernels with high instruction-level parallelism run well at 25–50%."]),
        limits="Theoretical occupancy; achieved occupancy can be lower due to tail effects and imbalance."),
    "Coalescing efficiency": dict(
        terms=[("32 B sector", "unit in which memory is fetched", ""), ("stride", "distance between consecutive threads' elements", "elements"),
               ("elem", "element size", "bytes")],
        why="When the 32 threads of a warp load memory, the hardware fetches every distinct 32-byte sector they touch. Consecutive "
            "4-byte loads touch 4 sectors (128 bytes) and use all of them. With stride 2 they touch 8 sectors and use half of "
            "each byte fetched. Efficiency = bytes used / bytes fetched.",
        moves=_t(["Stride (4-byte elements)", "1", "2", "4", "8", "≥ 8"],
                 [["Sectors per warp load"] + [str(len({(i * s * 4) // 32 for i in range(32)})) for s in (1, 2, 4, 8, 16)],
                  ["Efficiency"] + [f"{100 * 128 / (len({(i * s * 4) // 32 for i in range(32)}) * 32):.0f}%" for s in (1, 2, 4, 8, 16)]]),
        limits="Caches can recover some of the waste when neighbouring warps reuse the fetched sectors."),
    # ---------------------------------------------------------------- chapter 19
    "Phase times": dict(
        terms=[("rounds", "batches of generation needed = ⌈prompts/(replicas · b)⌉", ""), ("<i>b</i>", "sequences per replica, capped by KV-cache memory", "≤ max_seqs"),
               ("<i>T</i>", "generated tokens = prompts × tokens", ""), ("<i>G</i><sub>train</sub>", "GPUs in the training pool", "")],
        why="Generation is the actor decoding token by token: memory-bound (weights read per step) unless the batch is large "
            "enough to become compute-bound, the same max() as the decode formula, on TP-8 replicas. Scoring runs three forward "
            "passes (critic, reward, reference) over all tokens: 2·P FLOPs per token each. Training runs forward and backward "
            "for actor and critic: 6·P per token. The phases run one after another, so the step time is their sum and the slowest "
            "dominates.",
        moves=_ul(["More GPUs for generation shortens generation but lengthens scoring and training; the code searches the best split."]),
        limits="Ignores weight synchronisation between the training and generation pools after each step."),
    "Speedup (Leviathan et al., 2023)": dict(
        terms=[("<i>α</i>", "probability a draft token matches what the target would produce", "0–1"), ("<i>k</i>", "draft tokens per round", ""),
               ("<i>c</i>", "cost of one draft step relative to one target step", "≈ 0.02–0.1")],
        why="Each round the draft proposes k tokens; the target checks them in one pass and accepts a prefix. Token i is accepted "
            "only if all previous ones were, with probability α<sup>i</sup>, and the target always adds one token of its own. "
            "Expected tokens per round = 1 + α + α² + … + α<sup>k</sup> = (1 − α<sup>k+1</sup>)/(1 − α) (a geometric series). "
            "The round costs k draft steps plus one target step = k·c + 1 target-step equivalents. Speedup = tokens per round / cost per round.",
        moves=_spec(),
        limits="Assumes the target's verification pass costs the same as one normal decode step, true while decode is memory-bound."),
    # ---------------------------------------------------------------- chapter 20
    "Noise needed (order-of-magnitude bound after Abadi et al., 2016)": dict(
        terms=[("<i>σ</i>", "noise multiplier (noise std / clipping norm)", ""), ("<i>q</i>", "sampling rate = batch / dataset", ""),
               ("<i>T</i>", "training steps", ""), ("<i>δ</i>", "probability the guarantee fails", "10⁻⁵"), ("<i>ε</i>", "privacy budget", "1–8 typical")],
        why="Each step leaks a little about the examples in it; sampling (q) means each example is only seen in a fraction of "
            "steps, which amplifies privacy. Composing T steps grows the total leak roughly with √T (the moments accountant). "
            "To keep the total at ε, the per-step noise must grow as q·√(T·ln(1/δ))/ε.",
        moves=_ul(["Halving ε doubles σ; quadrupling the steps doubles σ.", "More noise → slower convergence and lower accuracy: the privacy/utility trade-off."]),
        limits="An order-of-magnitude bound for intuition only; real guarantees need a numerical accountant (RDP / PRV)."),
    "Recovery point and time objectives": dict(
        terms=[("RPO", "maximum data loss, measured in time", "s"), ("RTO", "time until service is restored", "s"),
               ("warm", "fraction of production capacity kept running in the standby region", "0–1")],
        why="With synchronous replication every write is confirmed by both regions, so nothing is lost (RPO = 0) at the price of "
            "slower writes. Asynchronous replication lags, and that lag is what is lost. Service returns after the outage is "
            "detected and traffic is moved; full capacity returns only after the standby has scaled up the part that was not kept warm.",
        moves=_ul(["Faster detection is often the cheapest RTO improvement.", "A warmer standby cuts the time to full capacity but costs idle capacity."]),
        limits="Assumes the standby region has the data and capacity it needs; real drills often discover it does not."),
    "TEE overhead in the live simulator": dict(
        terms=[("0.97", "single-node confidential-computing overhead (memory encryption, bounce buffers)", ""), ("0.95", "extra for encrypted inter-node traffic", "")],
        why="Confidential computing encrypts data leaving the trusted boundary. Inside one GPU this costs little; traffic between "
            "CPU and GPU, and between nodes, must be encrypted and decrypted, which slows communication-heavy, multi-node jobs more.",
        moves=_ul(["Multi-node jobs lose about 8% (0.97 × 0.95); single-node jobs 3%."]),
        limits="Illustrative numbers; real overheads depend heavily on the workload's I/O and communication."),
    # ---------------------------------------------------------------- chapter 21
    "Progress seen by the scheduler": dict(
        terms=[("progress<sub>pod</sub>", "fraction done reported in progress.json", "0–1"), ("work", "job length in seconds at full speed", "s")],
        why="A gang job is finished only when every pod is, and it can resume only from a step every pod has saved, so both "
            "progress and checkpoint are the minimum over pods.",
        moves=_ul(["One slow or stuck pod holds back the whole job's reported progress, which makes stragglers visible on the dashboard."]),
        limits="Relies on the job reporting honestly and regularly; a job that never writes progress.json shows 0%."),
    "Achieved throughput of a matrix multiply": dict(
        terms=[("<i>n</i>", "size of the square matrices (4,096 in the notebook)", "—"),
               ("2<i>n</i>³", "floating-point operations: n² outputs, each n multiplies and n adds", "FLOP"),
               ("<i>t</i>", "measured time, <b>after</b> torch.cuda.synchronize()", "s"),
               ("peak", "the GPU's datasheet rate for that precision (T4: 8.1 TFLOP/s fp32, 65 fp16 on tensor cores)", "FLOP/s")],
        why="Each of the n² output elements is a dot product of length n: n multiplications and n additions. Dividing the work "
            "by the time gives the rate actually achieved; dividing by the peak shows how much of the hardware was used.",
        moves=_ul(["Larger n raises efficiency: work grows as n³ but data only as n², so the arithmetic intensity (2n³ / 12n² "
                   "FLOP per byte in fp32) climbs past the roofline ridge (Chapter 11).",
                   "fp16 or bf16 uses the tensor cores: up to 8× the fp32 peak on a T4.",
                   "Leaving out synchronize() measures only the launch, giving absurd values above the peak."]),
        limits="Datasheet peaks assume boost clocks; a shared or hot cloud GPU runs slower. The first call is slower still "
               "(library loading), which is why the notebook warms up first."),
}
