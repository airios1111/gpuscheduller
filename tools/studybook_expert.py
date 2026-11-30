"""Expert problem set: Appendix G (problems) and H (solutions) of the study book, and a stand-alone exam.

    python tools/studybook_expert.py      # writes docs/expert-exam.html/.pdf (problems, then solutions)

Every number in the solutions is computed below; the EASY-backfill and MIG answers are also
checked against the project's own simulator and MIG packer (tests/test_studybook.py).
"""
from __future__ import annotations

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gpusched.live.backend import power_perf  # noqa: E402
from gpusched.mig import pack  # noqa: E402
from gpusched.model import ClusterConfig, Job  # noqa: E402
from gpusched.simulator import SchedulerConfig, simulate  # noqa: E402
import studybook_expert_explain  # noqa: E402


def _f(x, d=1):
    return f"{x:,.{d}f}"


def _pct(x, d=1):
    return f"{100 * x:.{d}f} %"


# ============================================================== computations
def erlang_c(c: int, a: float) -> float:
    top = a ** c / math.factorial(c) * c / (c - a)
    return top / (sum(a ** k / math.factorial(k) for k in range(c)) + top)


def p1():
    lam, s = 60 / 3600, 90.0
    a, mu = lam * s, 1 / s
    cs2 = math.exp(0.7 ** 2) - 1
    rows = []
    for c in range(2, 6):
        C = erlang_c(c, a)
        r = c * mu - lam
        wq = C / r
        rows.append(dict(c=c, C=C, p30=C * math.exp(-r * 30), wq=wq, p95=max(0.0, math.log(C / 0.05) / r) if C > 0.05 else 0.0,
                         wq_g=wq * (1 + cs2) / 2))
    choice = next(r for r in rows if r["p95"] <= 30)
    return dict(a=a, cs2=cs2, rows=rows, choice=choice, idle=(choice["c"] - a) * 24)


def p2():
    jobs = [Job("R", 6, duration=10, arrival=0), Job("A", 8, duration=10, arrival=1),
            Job("B", 10, duration=15, arrival=2), Job("C", 2, duration=100, arrival=3)]
    out = {}
    for mode in ("strict", "backfill"):
        r = simulate(ClusterConfig(1, 10), jobs, SchedulerConfig(blocking=mode))
        starts = {k: v.first_start for k, v in r.jobs.items()}
        waits = {k: v.wait for k, v in r.jobs.items()}
        out[mode] = dict(starts=starts, waits=waits, mean_wait=sum(waits.values()) / 4, makespan=r.metrics["Makespan"])
    return out


def p3():
    G, Cpu = 32, 256
    a, b = (2, 4), (1, 24)
    dA, dB = max(a[0] / G, a[1] / Cpu), max(b[0] / G, b[1] / Cpu)
    ratio = dB / dA  # xA = ratio * xB equalises dominant shares
    xB = min(G / (a[0] * ratio + b[0]), Cpu / (a[1] * ratio + b[1]))
    xA = ratio * xB
    # GPU-only fair share: 16 GPUs each
    gA = min(16 // a[0], Cpu // a[1])
    gB = min(16 // b[0], (Cpu - gA * a[1]) // b[1])
    # B lies: claims 32 CPUs per task
    bl = (1, 32)
    dBl = max(bl[0] / G, bl[1] / Cpu)
    rl = dBl / dA
    xBl = min(G / (a[0] * rl + bl[0]), Cpu / (a[1] * rl + bl[1]))
    return dict(dA=dA, dB=dB, xA=xA, xB=xB, share=xA * dA, cpu_used=a[1] * xA + b[1] * xB, gA=gA, gB=gB,
                xBl=xBl, xAl=rl * xBl)


def p4():
    n, mtbf_gpu = 16384, 50000.0
    M = mtbf_gpu / n * 3600
    out = dict(M=M)
    for key, C, R in (("disk", 120.0, 600.0), ("mem", 10.0, 180.0)):
        young = math.sqrt(2 * C * M)
        daly = young * (1 + math.sqrt(C / (2 * M)) / 3 + C / (18 * M)) - C
        eff = 1 - C / young - (young / 2 + R) / M
        out[key] = dict(C=C, R=R, young=young, daly=daly, eff=eff)
    C, R = 120.0, 600.0
    out["hourly"] = 1 - C / 3600 - (1800 + R) / M
    return out


def p5():
    n = 2e9
    a_in, a_ex, B_in, B_ex = 1e-6, 5e-6, 450e9, 50e9
    p, g = 64, 8
    nodes = p // g
    flat = 2 * (p - 1) / p * n / B_ex + 2 * (p - 1) * a_ex
    rs = (g - 1) / g * n / B_in + (g - 1) * a_in
    inter = 2 * (nodes - 1) / nodes * (n / g) / B_ex + 2 * (nodes - 1) * a_ex
    hier = 2 * rs + inter
    nstar = p * B_ex * a_ex * (p - 1 - math.log2(p))
    return dict(flat=flat, rs=rs, inter=inter, hier=hier, speedup=flat / hier, nstar=nstar)


def p6():
    kv_tok = 2 * 80 * 8 * 128 * 2  # K and V, 80 layers, 8 KV heads, head dim 128, bf16
    ctx, W, tp, bw, peak = 4096, 140e9, 4, 3.35e12, 989e12
    kv_req = kv_tok * ctx
    free = 0.9 * tp * 80e9 - W
    out = dict(kv_tok=kv_tok, kv_req=kv_req, free=free)
    for key, f in (("bf16", 1.0), ("fp8", 0.5)):
        b = int(free // (kv_req * f))
        mem = (W + b * kv_req * f) / (tp * bw)
        comp = 2 * 70e9 * b / (tp * peak * 0.5)
        out[key] = dict(b=b, mem=mem, comp=comp, tps=b / mem)
    out["kv_vs_compute"] = (kv_req / (tp * bw)) / (2 * 70e9 / (tp * peak * 0.5))
    return out


def p7():
    P, dp = 13e9, 8
    base = 16 * P
    z = {"ZeRO-1": 2 + 2 + 12 / dp, "ZeRO-2": 2 + (2 + 12) / dp, "ZeRO-3": 16 / dp}
    s, h, L, heads = 4096, 5120, 40, 40
    full = s * h * (34 + 5 * heads * s / h) * L
    flash = s * h * 34 * L
    recompute = 2 * s * h * L
    zb = {k: v * P for k, v in z.items()}
    acts = {"no recompute": full, "FlashAttention": flash, "full recompute": recompute}
    rows = "".join(f"<tr><td>{zk}</td><td>{ak}</td><td>{(zv + av) / 1e9:.1f} GB</td><td>{'✓' if zv + av <= 72e9 else '✗'}</td></tr>"
                   for zk, zv in zb.items() for ak, av in acts.items())
    fit_table = f"<table><tr><th>Model states</th><th>Activations</th><th>Total</th><th>Fits</th></tr>{rows}</table>"
    return dict(base=base, z=zb, full=full, flash=flash, recompute=recompute, fit_table=fit_table)


def p8():
    p = 8
    m1 = math.ceil((p - 1) * (1 - 0.05) / 0.05)
    v = 4
    m4 = math.ceil(((p - 1) * (1 - 0.05) / 0.05) / v)
    return dict(p=p, m1=m1, v=v, m4=m4, b64=(p - 1) / (64 + p - 1), b64v=(p - 1) / (v * 64 + p - 1))


def p9():
    al, c = 0.8, 0.05
    rows = []
    for g in range(1, 11):
        E = (1 - al ** (g + 1)) / (1 - al)
        rows.append(dict(g=g, E=E, s=E / (g * c + 1), sc=E / ((g + 1) + g * c)))
    best = max(rows, key=lambda r: r["s"])
    lo, hi = 0.0, 1.0
    for _ in range(60):  # smallest alpha with speedup > 1 at gamma = 4
        mid = (lo + hi) / 2
        E = (1 - mid ** 5) / (1 - mid)
        lo, hi = (mid, hi) if E <= 1 + 4 * c else (lo, mid)
    return dict(rows=rows, best=best, amin=hi)


def p10():
    out = {}
    out["A"] = 64 * power_perf(30000 / 64)
    out["B"] = 48 * power_perf(625)
    out["all15"] = 64 * power_perf(15000 / 64)
    best = max(range(22, 65), key=lambda n: n * power_perf(min(700.0, 15000 / n)))
    out["n15"], out["s15"], out["P15"] = best, best * power_perf(min(700.0, 15000 / best)), 15000 / best

    def idle_case(n):
        P = 70 + (15000 - 64 * 70) / n
        return n * power_perf(min(700.0, P)) if P > 71 else 0.0

    out["all_idle"] = idle_case(64)
    out["n_knee_idle"] = math.ceil((15000 - 64 * 70) / (385 - 70))  # fewest GPUs that stay at or below the knee
    out["idle_fewer"] = idle_case(24)  # concentrating above the knee
    out["P_fewer"] = 70 + (15000 - 64 * 70) / 24
    out["knee"] = 70 + 0.5 * 630
    return out


OPTIMAL_MIG = [  # (profile, start) per GPU: a 5-GPU layout that first-fit decreasing misses
    [("3g.40gb", 4), ("2g.20gb", 0), ("2g.20gb", 2)],
    [("3g.40gb", 4), ("2g.20gb", 0), ("2g.20gb", 2)],
    [("3g.40gb", 4), ("2g.20gb", 0), ("2g.20gb", 2)],
    [("3g.40gb", 4), ("1g.10gb", 0), ("1g.10gb", 1), ("1g.10gb", 2), ("1g.10gb", 3)],
    [("1g.10gb", k) for k in range(6)],
]


def check_mig_layout(layout) -> dict:
    """Place a hand-made layout with the lab's MIG rules; returns counts per profile (raises if invalid)."""
    from gpusched.mig import GPU_MODELS, MigGpu

    prof = GPU_MODELS["A100 / H100 80GB"]
    counts: dict = {}
    for i, insts in enumerate(layout):
        gpu = MigGpu(i)
        for name, start in insts:
            pr = prof[name]
            if start not in pr.starts or not gpu.can_place(pr, start):
                raise ValueError(f"GPU {i}: {name}@{start} is not a valid placement")
            gpu.instances.append((pr, start, name))
            counts[name] = counts.get(name, 0) + 1
    return counts


def p11():
    req = {"3g.40gb": 4, "2g.20gb": 6, "1g.10gb": 10}
    mem = 4 * 4 + 6 * 2 + 10 * 1
    comp = 4 * 3 + 6 * 2 + 10 * 1
    ffd = pack(req, max_gpus=8)
    assert check_mig_layout(OPTIMAL_MIG) == req
    return dict(req=req, mem=mem, comp=comp, ffd=ffd.gpus_used,
                ffd_layout=[[f"{p.name}@{s}" for p, s, _ in sorted(g.instances, key=lambda x: x[1])]
                            for g in ffd.gpus if g.instances],
                opt_layout=[[f"{n}@{st}" for n, st in g] for g in OPTIMAL_MIG])


def p12():
    short, long_, ps, rho = 1.0, 100.0, 0.9, 0.8
    ES = ps * short + (1 - ps) * long_
    ES2 = ps * short ** 2 + (1 - ps) * long_ ** 2
    lam = rho / ES
    Wq = lam * ES2 / (2 * (1 - rho))
    fcfs = {"short": Wq + short, "long": Wq + long_}

    def fb(x):
        m1 = ps * min(short, x) + (1 - ps) * min(long_, x)
        m2 = ps * min(short, x) ** 2 + (1 - ps) * min(long_, x) ** 2
        rx = lam * m1
        return lam * m2 / (2 * (1 - rx) ** 2) + x / (1 - rx)

    las = {"short": fb(short), "long": fb(long_)}
    mean = lambda d: ps * d["short"] + (1 - ps) * d["long"]  # noqa: E731
    return dict(ES=ES, ES2=ES2, lam=lam, Wq=Wq, fcfs=fcfs, las=las, mf=mean(fcfs), ml=mean(las))


# ============================================================== content
def problems() -> list[dict]:
    return [
        dict(t="Sizing the interactive headroom", area="Queueing theory", pts=10, q="""
Interactive jobs arrive as a Poisson stream at 60 per hour. Each needs one GPU for an exponentially distributed
time with mean 90 s. They run on a dedicated pool of <i>c</i> GPUs (the headroom) and queue FCFS when all are busy.
<ol type="a"><li>(1) What is the offered load, and what is the smallest <i>c</i> for which the queue is stable?</li>
<li>(4) For <i>c</i> = 2 … 5 give the probability that a job waits at all, the probability that it waits more than
30 s, and the 95th-percentile wait. Which is the smallest <i>c</i> meeting a p95 target of 30 s?</li>
<li>(3) Service times are in fact lognormal with σ = 0.7 (same mean). Estimate the mean wait for your <i>c</i> with a
two-moment correction and say whether your choice changes. Why does variance matter more for small <i>c</i>?</li>
<li>(2) How many GPU-hours per day does your headroom leave idle, and what would an expert do about it?</li></ol>"""),
        dict(t="What EASY backfilling really guarantees", area="Batch scheduling", pts=10, q="""
One node has 10 GPUs. Job R (6 GPUs, 10 s) starts at t = 0. Then A (8 GPUs, 10 s) arrives at t = 1, B (10 GPUs, 15 s)
at t = 2, and C (2 GPUs, 100 s) at t = 3. Runtime estimates are exact.
<ol type="a"><li>(2) State precisely what EASY backfilling guarantees, and what it does not.</li>
<li>(4) Give every job's start time under strict FCFS and under EASY, the mean wait and the makespan of each.</li>
<li>(2) Which job does EASY delay, by how much, and why does that not violate its guarantee?</li>
<li>(2) Name a backfilling variant that never delays any queued job, and say what happens to C under it.</li></ol>"""),
        dict(t="Dominant Resource Fairness with GPUs and CPUs", area="Fair sharing", pts=10, q="""
A cluster has 32 GPUs and 256 CPU cores. User A's tasks each need ⟨2 GPUs, 4 CPUs⟩; user B's need ⟨1 GPU, 24 CPUs⟩.
Both have unlimited tasks; allocations may be fractional.
<ol type="a"><li>(4) Compute the DRF allocation: tasks per user, dominant shares, and what is left over.</li>
<li>(2) Compare with a GPU-only fair share (16 GPUs each, integral tasks). How many tasks run in total in each case?</li>
<li>(3) B claims its tasks need 32 CPUs. Recompute DRF. Does B gain? Which property of DRF does this illustrate?</li>
<li>(1) Why can the leftover CPUs in (a) not be used, and is that a defect of DRF?</li></ol>"""),
        dict(t="Checkpointing a 16,384-GPU training run", area="Reliability", pts=10, q="""
A pre-training job uses 16,384 GPUs. Each GPU (with its share of host and network) fails independently with an MTBF of
50,000 h; any single failure stops the job. Writing a checkpoint to the parallel file system takes C = 2 min and stalls
training; a restart (reschedule, reload, warm-up) takes R = 10 min.
<ol type="a"><li>(1) What is the job's mean time between failures M?</li>
<li>(3) Give the checkpoint interval by Young's formula and by Daly's higher-order formula.</li>
<li>(3) Estimate the fraction of machine time doing useful work at Young's interval, and with a habitual 1-hour interval.</li>
<li>(3) The team moves to in-memory checkpoints (C = 10 s, written to a neighbour's RAM) and hot spares (R = 3 min).
Recompute the interval and the efficiency. Which of the two changes mattered more, and why?</li></ol>"""),
        dict(t="Hierarchical all-reduce", area="Interconnects", pts=10, q="""
64 GPUs sit in 8 nodes of 8. Inside a node NVLink gives each GPU 450 GB/s with α = 1 µs per message; between nodes
each GPU has its own 400 Gb/s (50 GB/s) rail with α = 5 µs. Gradients are 2 GB per step. Use the α–β model.
<ol type="a"><li>(3) Time a flat ring all-reduce over all 64 GPUs (assume every hop costs the inter-node α and runs
at the slowest link's bandwidth).</li>
<li>(4) Time the hierarchical scheme: intra-node reduce-scatter, inter-node all-reduce per rail, intra-node all-gather.
What speed-up do you get, and where does it come from?</li>
<li>(3) A tree all-reduce costs about 2·log₂p·α + 2n/B. Above what message size n does the flat ring beat it on
the inter-node network? What does that imply for small (e.g. 10 MB) gradient buckets?</li></ol>"""),
        dict(t="Why long-context decoding never becomes compute-bound", area="LLM serving", pts=10, q="""
A 70B-parameter model with grouped-query attention (80 layers, 8 KV heads of dimension 128) is served in bf16 on
4 GPUs with tensor parallelism (80 GB, 3.35 TB/s and 989 TFLOP/s bf16 each; assume 50 % of peak is reachable in decode).
Every request has a 4,096-token context.
<ol type="a"><li>(2) How many bytes of KV cache does one token need, and one request?</li>
<li>(2) Using 90 % of HBM, what is the largest batch that fits?</li>
<li>(3) Write the decode step time as a function of batch size b and show that it is memory-bound for every b.
What single ratio decides this?</li>
<li>(3) Give the throughput at the largest batch, then with the KV cache in fp8. Why does a lossy KV format double
throughput while faster tensor cores would change nothing?</li></ol>"""),
        dict(t="Fitting a 13B model on 80 GB GPUs", area="LLM training memory", pts=10, q="""
A 13B-parameter model (40 layers, hidden 5,120, 40 heads) is trained with mixed-precision Adam on 8 data-parallel
80 GB GPUs, sequence length 4,096, micro-batch 1.
<ol type="a"><li>(3) Give the model-state memory per GPU without ZeRO and with ZeRO stages 1, 2 and 3.</li>
<li>(3) Give the activation memory per GPU without recomputation, with FlashAttention (no stored attention matrix),
and with full activation recomputation (Korthikanti et al.: about s·h·(34 + 5·a·s/h) bytes per layer).</li>
<li>(3) Which combinations fit in 80 GB with a realistic 10 % reserve? Rank them by cost.</li>
<li>(1) What does ZeRO-3 cost in communication compared with plain data parallelism?</li></ol>"""),
        dict(t="Pipeline bubbles", area="Parallel training", pts=10, q="""
A model is split into p = 8 pipeline stages and trained with micro-batches.
<ol type="a"><li>(3) With the 1F1B schedule, what fraction of time is idle (the bubble) as a function of the number of
micro-batches m? How large must m be for a bubble of at most 5 %?</li>
<li>(3) With the interleaved schedule and v = 4 model chunks per GPU, how large must m be for the same bubble?
What do you pay for it?</li>
<li>(2) With m = 64, compare both schedules' bubbles.</li>
<li>(2) Why does 1F1B need far less activation memory than GPipe for the same bubble?</li></ol>"""),
        dict(t="Speculative decoding", area="LLM serving", pts=10, q="""
A draft model proposes γ tokens; the target model verifies them in one forward pass and accepts each proposed token
independently with probability α = 0.8 (stopping at the first rejection, but always producing one token of its own).
A draft step costs c = 0.05 of a target step. Decoding is memory-bound, so verifying γ + 1 tokens costs one target step.
<ol type="a"><li>(3) Derive the expected number of tokens produced per round.</li>
<li>(3) Give the speed-up for γ = 4 and the γ that maximises it.</li>
<li>(2) For γ = 4, how low may α be before speculation stops paying off?</li>
<li>(2) At large batch sizes decoding becomes compute-bound and verification costs γ + 1 target steps. What happens
to the speed-up, and what does this mean for a serving system under heavy load?</li></ol>"""),
        dict(t="Spending a power budget", area="Power and facilities", pts=10, q="""
Use the lab's power model: a GPU drawing P watts runs at speed ((P − 70)/630)^(1/3) above the voltage knee at 385 W,
and linearly in P − 70 below it (continuous at the knee); 70 W is the idle floor; the maximum is 700 W. The cluster has
64 GPUs.
<ol type="a"><li>(3) The GPUs may draw 30 kW in total. Compare all 64 GPUs at an equal cap with 48 GPUs at 625 W and 16
switched off. Explain the result from the shape of the curve.</li>
<li>(4) The budget drops to 15 kW. Find the number of GPUs to run (the rest switched off) that maximises total speed.
What general rule do (a) and (b) together give?</li>
<li>(3) Now the idle GPUs cannot be switched off and draw 70 W each. Redo (b).</li></ol>"""),
        dict(t="Beating first-fit decreasing at MIG packing", area="GPU partitioning", pts=10, q="""
Use the lab's H100 80 GB MIG model: 3g.40gb uses 4 of the 8 memory slices and 3 of the 7 compute slices and may start
at slice 0 or 4; 2g.20gb uses 2 and 2 and starts at 0, 2 or 4; 1g.10gb uses 1 and 1 and starts at 0 … 6. Instances on
one GPU may not share memory slices and may use at most 7 compute slices in total.
Requests: 4 × 3g.40gb, 6 × 2g.20gb, 10 × 1g.10gb.
<ol type="a"><li>(2) Give the lower bounds on the number of GPUs from memory slices and from compute slices.</li>
<li>(2) The lab's packer (first-fit decreasing: largest first, each at the first GPU and the first valid start) needs
6 GPUs. Explain which slices it wastes.</li>
<li>(4) Find a layout on the minimum number of GPUs.</li>
<li>(2) What general lesson about start-offset constraints does this show, and how would you make the packer optimal
for requests of this size?</li></ol>"""),
        dict(t="Least-attained service vs FCFS with heavy tails", area="Queue policies", pts=10, q="""
Model the cluster as one M/G/1 server at load ρ = 0.8. 90 % of jobs need 1 minute, 10 % need 100 minutes.
<ol type="a"><li>(3) Give the mean response time of short jobs, long jobs and all jobs under FCFS.</li>
<li>(4) Under preemptive least-attained-service (LAS, the idea behind Tiresias), a job of size x has mean
response time T(x) = λ·E[min(S,x)²] / (2(1 − ρₓ)²) + x/(1 − ρₓ), with ρₓ = λ·E[min(S,x)]. Compute the same three numbers.</li>
<li>(3) Interpret the result. What does Tiresias add to plain LAS, and why does it need no runtime estimates?</li></ol>"""),
    ]


def solutions() -> list[str]:
    a, b, c, d, e, f, g, h, i, j, k, l = p1(), p2(), p3(), p4(), p5(), p6(), p7(), p8(), p9(), p10(), p11(), p12()
    GB = 1e9
    rows1 = "".join(f"<tr><td>{r['c']}</td><td>{_pct(r['C'])}</td><td>{_pct(r['p30'])}</td><td>{_f(r['p95'])} s</td>"
                    f"<td>{_f(r['wq'], 2)} s</td><td>{_f(r['wq_g'], 2)} s</td></tr>" for r in a["rows"])
    ch = a["choice"]
    s2, sb = b["strict"], b["backfill"]
    st = lambda m: ", ".join(f"{k} {v:g}" for k, v in m["starts"].items())  # noqa: E731
    rows9 = "".join(f"<tr><td>{r['g']}</td><td>{r['E']:.3f}</td><td>{r['s']:.2f}×</td><td>{r['sc']:.2f}×</td></tr>"
                    for r in i["rows"] if r["g"] in (1, 2, 4, 6, 8, 10))
    return [
        f"""<p><b>(a)</b> a = λ·s = (60/3600)·90 = <b>{a['a']:.1f} Erlang</b>; stability needs c &gt; a, so <b>c ≥ 2</b>.</p>
<p><b>(b)</b> Erlang C gives P(wait &gt; 0) = C(c, a); for M/M/c, P(W &gt; t) = C·e<sup>−(cμ−λ)t</sup>, so the p95 is
ln(C/0.05)/(cμ − λ) when C &gt; 5 %, else 0.</p>
<table><tr><th>c</th><th>P(wait)</th><th>P(W &gt; 30 s)</th><th>p95 wait</th><th>mean wait</th><th>mean wait, lognormal</th></tr>{rows1}</table>
<p>The smallest c with p95 ≤ 30 s is <b>c = {ch['c']}</b> (p95 {_f(ch['p95'])} s). c = 3 looks plausible from the mean
({_f(a['rows'][1]['wq'], 1)} s) but its p95 is {_f(a['rows'][1]['p95'])} s: sizing by the mean is the classic mistake.</p>
<p><b>(c)</b> Lognormal σ = 0.7 has C<sub>s</sub>² = e<sup>σ²</sup> − 1 = {a['cs2']:.3f}. The Allen–Cunneen approximation
scales the M/M/c wait by (1 + C<sub>s</sub>²)/2 = {(1 + a['cs2']) / 2:.3f}: c = {ch['c']} gives {_f(ch['wq_g'], 2)} s mean wait.
Variance is <i>lower</i> than exponential, so the choice stands. In small pools a single long job blocks a large fraction of
capacity, so the wait depends strongly on service variability; with many servers the pool averages it out.</p>
<p><b>(d)</b> Average idle headroom = c − a = {ch['c'] - a['a']:.1f} GPUs = <b>{_f(a['idle'])} GPU-h per day</b>. An expert lends it
to preemptible or checkpointed batch work (reclaimed within seconds when interactive jobs arrive) or lets a feedback
loop size it to the measured p95, as the lab's supervisor does, instead of a fixed reservation.</p>""",

        f"""<p><b>(a)</b> EASY gives a reservation only to the job at the head of the queue: a later job may start early
(backfill) only if it does not delay that reservation, judged by the runtime estimates. It promises nothing to the
other queued jobs, and with wrong estimates not even the head's reservation is exact.</p>
<p><b>(b)</b> (computed with the lab's simulator)</p>
<table><tr><th></th><th>Start times</th><th>Mean wait</th><th>Makespan</th></tr>
<tr><td>Strict FCFS</td><td>{st(s2)}</td><td>{s2['mean_wait']:.2f} s</td><td>{s2['makespan']:g} s</td></tr>
<tr><td>EASY</td><td>{st(sb)}</td><td>{sb['mean_wait']:.2f} s</td><td>{sb['makespan']:g} s</td></tr></table>
<p><b>(c)</b> At t = 3 the head A has its reservation at t = 10, when R ends; A needs 8 of 10 GPUs, so 2 GPUs are spare
during A's run. C needs exactly 2 and backfills: it cannot delay A. But C then holds 2 GPUs until t = 103, and B needs
all 10, so <b>B starts at {sb['starts']['B']:g} instead of {s2['starts']['B']:g}: delayed by {sb['starts']['B'] - s2['starts']['B']:g} s</b>.
B was not the head when C backfilled, so EASY never protected it. Makespan improved, but the mean wait got worse.</p>
<p><b>(d)</b> <b>Conservative backfilling</b> gives every queued job a reservation, in queue order, and lets a job
backfill only if it delays none of them. B's reservation is t = 20–35 on all 10 GPUs; C (100 s) would overlap it, so C is
reserved for t = 35, exactly as in FCFS here. Conservative is fairer and more predictable, but it backfills less and
costs more to compute.</p>""",

        f"""<p><b>(a)</b> Dominant shares per task: A: max(2/32, 4/256) = 1/16 (GPU); B: max(1/32, 24/256) = 3/32 (CPU).
DRF equalises dominant shares: x<sub>A</sub>/16 = 3x<sub>B</sub>/32, so x<sub>A</sub> = 1.5·x<sub>B</sub>. GPUs: 2x<sub>A</sub> + x<sub>B</sub> ≤ 32 gives
x<sub>B</sub> ≤ 8; CPUs: 4x<sub>A</sub> + 24x<sub>B</sub> ≤ 256 gives x<sub>B</sub> ≤ 8.53. So <b>x<sub>A</sub> = {c['xA']:g}, x<sub>B</sub> = {c['xB']:g}</b>,
both dominant shares are <b>{c['share']:.2f}</b>, all 32 GPUs are used and {c['cpu_used']:g} of 256 CPUs ({256 - c['cpu_used']:g} left).</p>
<p><b>(b)</b> GPU-only: A gets 16 GPUs = {c['gA']} tasks; B could use 16 GPUs but its CPUs run out at {c['gB']} tasks. Total
{c['gA'] + c['gB']} tasks with GPUs left idle, versus {c['xA'] + c['xB']:g} under DRF. Single-resource fairness wastes GPUs when
demands are heterogeneous.</p>
<p><b>(c)</b> With ⟨1, 32⟩ B's dominant share per task is 1/8: x<sub>A</sub> = 2x<sub>B</sub>; GPUs 5x<sub>B</sub> ≤ 32 and CPUs 40x<sub>B</sub> ≤ 256
both give x<sub>B</sub> = {c['xBl']:.1f}, so B gets <b>{c['xBl']:.1f} tasks instead of 8</b>. Lying hurts: DRF is
<b>strategy-proof</b> (also envy-free, Pareto-efficient and sharing-incentive; Ghodsi et al., NSDI 2011).</p>
<p><b>(d)</b> Every task of either user needs a GPU and none is left, so the CPUs cannot be used by these users. That is
Pareto efficiency, not a defect; a third user with CPU-only tasks could use them.</p>""",

        f"""<p><b>(a)</b> M = 50,000 h / 16,384 = <b>{d['M'] / 3600:.2f} h = {_f(d['M'], 0)} s</b>.</p>
<p><b>(b)</b> Young: τ = √(2CM) = <b>{_f(d['disk']['young'], 0)} s ({d['disk']['young'] / 60:.1f} min)</b>. Daly:
τ = √(2CM)·[1 + ⅓√(C/2M) + C/(18M)] − C = <b>{_f(d['disk']['daly'], 0)} s ({d['disk']['daly'] / 60:.1f} min)</b>.
The two agree within {abs(d['disk']['young'] - d['disk']['daly']) / d['disk']['young']:.0%} because C ≪ M.</p>
<p><b>(c)</b> Waste ≈ C/τ (writing) + (τ/2 + R)/M (lost work plus restart, per failure). At Young's τ: efficiency
≈ 1 − {d['disk']['C'] / d['disk']['young']:.3f} − {(d['disk']['young'] / 2 + d['disk']['R']) / d['M']:.3f} = <b>{_pct(d['disk']['eff'])}</b>. With a 1-hour
interval: <b>{_pct(d['hourly'])}</b>; the habit costs about {_pct(d['disk']['eff'] - d['hourly'])} of a 16k-GPU machine.</p>
<p><b>(d)</b> C = 10 s: τ = <b>{_f(d['mem']['young'], 0)} s ({d['mem']['young'] / 60:.1f} min)</b>, efficiency <b>{_pct(d['mem']['eff'])}</b>.
The checkpoint change mattered more: it shrinks both terms that scale with √C (the writing and the lost work), while R
only enters as R/M. At this scale restart time is the next target: it now costs {d['mem']['R'] / d['M']:.1%}.</p>""",

        f"""<p><b>(a)</b> Ring: 2(p−1)α + 2·(p−1)/p·n/B = 2·63·5 µs + 2·(63/64)·2 GB / 50 GB/s = <b>{e['flat'] * 1e3:.1f} ms</b>.</p>
<p><b>(b)</b> Reduce-scatter in the node: (7/8)·2 GB / 450 GB/s + 7 µs = {e['rs'] * 1e3:.2f} ms. Each GPU now owns 1/8 of the
gradient (250 MB) and all-reduces it with its peers on the same rail in the other 7 nodes: 2·(7/8)·0.25 GB / 50 GB/s
+ 14·5 µs = {e['inter'] * 1e3:.2f} ms. All-gather in the node: {e['rs'] * 1e3:.2f} ms. Total <b>{e['hier'] * 1e3:.1f} ms,
{e['speedup']:.1f}× faster</b>. The slow network now carries 1/8 of the data per GPU while all 8 rails work in parallel;
the fast NVLink takes the rest. That is why rail-optimised fabrics put GPU <i>k</i> of every node on rail <i>k</i>.</p>
<p><b>(c)</b> Setting the two equal: n* = p·B·α·(p − 1 − log₂p) = 64·50 GB/s·5 µs·57 = <b>{e['nstar'] / 1e6:.0f} MB</b>. Below that the
tree wins, because the ring's 2(p−1) latency steps dominate. A 10 MB bucket is far below n*: NCCL picks trees or
hierarchical algorithms for it, and bucket size is a real tuning knob between latency and overlap.</p>""",

        f"""<p><b>(a)</b> 2 (K and V) × 80 layers × 8 heads × 128 × 2 bytes = <b>{f['kv_tok']:,} bytes ≈ {f['kv_tok'] / 1024:.0f} KiB per token</b>;
× 4,096 = <b>{f['kv_req'] / GB:.2f} GB per request</b>.</p>
<p><b>(b)</b> 0.9 × 4 × 80 GB − 140 GB of weights = {f['free'] / GB:.0f} GB, so <b>b<sub>max</sub> = {f['bf16']['b']}</b>.</p>
<p><b>(c)</b> t(b) = max( (140 GB + b·{f['kv_req'] / GB:.2f} GB) / (4 × 3.35 TB/s), 2·70·10⁹·b / (4 × 989 TFLOP/s × 0.5) ).
Each extra request adds {f['kv_req'] / GB:.2f} GB / 13.4 TB/s = {f['kv_req'] / 13.4e12 * 1e3:.3f} ms of memory time but only
{2 * 70e9 / (4 * 989e12 * 0.5) * 1e3:.3f} ms of compute: the ratio is {f['kv_vs_compute']:.2f} &gt; 1. The memory term starts higher
(weights) <i>and</i> grows faster, so decode is memory-bound for every b. The deciding ratio is KV bytes per token × context
against FLOPs per token: attention over the KV cache does about 8 FLOPs per byte read (64 query heads share each of the 8
KV heads), far below the GPU's ridge of about 295 FLOP/byte, and the weights are shared by the batch while the KV cache is not.</p>
<p><b>(d)</b> At b = {f['bf16']['b']}: t = {f['bf16']['mem'] * 1e3:.1f} ms per step, <b>{_f(f['bf16']['tps'], 0)} tokens/s</b>
(compute would need only {f['bf16']['comp'] * 1e3:.1f} ms). With fp8 KV the cache halves: b = {f['fp8']['b']}, t = {f['fp8']['mem'] * 1e3:.1f} ms,
<b>{_f(f['fp8']['tps'], 0)} tokens/s</b>. Throughput doubles because both the capacity limit and the step time are set by bytes,
not FLOPs; faster tensor cores would only shrink a term that is already not the maximum.</p>""",

        f"""<p><b>(a)</b> Mixed-precision Adam needs 16 bytes per parameter: fp16 weights 2, fp16 gradients 2, fp32 master weights,
momentum and variance 12. Without ZeRO: <b>{g['base'] / GB:.0f} GB</b>, impossible. ZeRO-1 shards the optimizer
(2 + 2 + 12/8 bytes): <b>{g['z']['ZeRO-1'] / GB:.1f} GB</b>; ZeRO-2 also the gradients: <b>{g['z']['ZeRO-2'] / GB:.2f} GB</b>; ZeRO-3 also the
weights: <b>{g['z']['ZeRO-3'] / GB:.0f} GB</b>.</p>
<p><b>(b)</b> 5·a·s/h = 5·40·4096/5120 = 160, so without recomputation s·h·(34+160)·40 = <b>{g['full'] / GB:.0f} GB</b>. FlashAttention
removes the 160 term: <b>{g['flash'] / GB:.1f} GB</b>. Full recomputation keeps only each layer's input (2·s·h bytes):
<b>{g['recompute'] / GB:.2f} GB</b>.</p>
<p><b>(c)</b> Limit 72 GB (80 GB less a 10 % reserve for buffers and fragmentation):</p>
{g['fit_table']}
<p>Cheapest first among those that fit: ZeRO-3 + FlashAttention (about +50 % data-parallel traffic, usually overlapped with
compute), then ZeRO-2 + full recomputation (about +33 % compute for the second forward pass). Selective recomputation of
only the attention part sits in between.</p>
<p><b>(d)</b> Plain DP all-reduces 2Ψ bytes per step; ZeRO-3 all-gathers the weights in the forward and backward passes and
reduce-scatters the gradients: about <b>3Ψ, 1.5×</b>.</p>""",

        f"""<p><b>(a)</b> The bubble is (p − 1) stage-times at the start and end of each step, against m micro-batches of work:
fraction (p − 1)/(m + p − 1). For ≤ 5 %: m ≥ 19·(p − 1) = <b>{h['m1']}</b>.</p>
<p><b>(b)</b> Interleaving gives each GPU v chunks, so the fill and drain shrink by v: (p − 1)/(v·m + p − 1) ≤ 5 % needs
<b>m ≥ {h['m4']}</b>. The price is v times more pipeline messages (point-to-point sends between chunks) and somewhat more
activation memory; m must also be a multiple of p in Megatron's implementation.</p>
<p><b>(c)</b> m = 64: 1F1B {_pct(h['b64'])}, interleaved {_pct(h['b64v'])}.</p>
<p><b>(d)</b> GPipe runs all m forwards before any backward, so the first stage holds activations for m micro-batches.
1F1B starts backwards as soon as possible, so a stage never holds more than p: memory is bounded by the pipeline depth
instead of the batch size, with the same bubble.</p>""",

        f"""<p><b>(a)</b> The round yields k accepted tokens (k = 0 … γ) plus one token from the target. P(k ≥ j) = α<sup>j</sup>, so
E[tokens] = 1 + Σ<sub>j=1..γ</sub> α<sup>j</sup> = <b>(1 − α<sup>γ+1</sup>)/(1 − α)</b>.</p>
<p><b>(b)</b> A round costs γ·c + 1 target steps, so the speed-up is E/(γc + 1).</p>
<table><tr><th>γ</th><th>E[tokens]</th><th>speed-up (memory-bound)</th><th>speed-up (compute-bound)</th></tr>{rows9}</table>
<p>γ = 4 gives <b>{i['rows'][3]['s']:.2f}×</b>; the best is <b>γ = {i['best']['g']} ({i['best']['s']:.2f}×)</b>, with a flat optimum from 6 to 9.</p>
<p><b>(c)</b> Need (1 − α⁵)/(1 − α) &gt; 1.2: <b>α &gt; {i['amin']:.2f}</b>. Speculation is robust in the memory-bound regime because the
verification is almost free.</p>
<p><b>(d)</b> When verifying γ + 1 tokens costs γ + 1 steps, the speed-up becomes E/(γ + 1 + γc) &lt; 1 for every γ (last column):
speculation <i>slows</i> decoding. A serving system must turn it off or shorten γ as the batch grows, which vLLM and
TensorRT-LLM do adaptively.</p>""",

        f"""<p><b>(a)</b> Equal cap 30,000/64 = 469 W: total speed <b>{j['A']:.1f}</b> GPU-equivalents. 48 GPUs at 625 W: <b>{j['B']:.1f}</b>.
Above the knee speed is concave (cube root) in power, so by Jensen's inequality spreading power equally beats
concentrating it.</p>
<p><b>(b)</b> 15 kW over 64 GPUs is 234 W each, below the knee where speed is linear in P − 70: every running GPU wastes
70 W of fixed overhead. Total {j['all15']:.1f}. The optimum runs <b>{j['n15']} GPUs at {j['P15']:.0f} W</b> (just at the
{j['knee']:.0f} W knee): total <b>{j['s15']:.1f}</b>. Rule: <b>never cap below the knee; switch GPUs off until the rest run at
the knee or above, then spread equally.</b></p>
<p><b>(c)</b> Idle GPUs now burn 64 × 70 W = 4,480 W whatever you do, leaving 10,520 W of dynamic power, shared by n running GPUs
at P = 70 + 10,520/n. Below the knee speed is linear in P − 70, so the total is the same for <b>every n from
{j['n_knee_idle']} to 64: {j['all_idle']:.1f}</b>, and concentrating further pushes GPUs above the knee into the concave region and
loses (24 GPUs at {j['P_fewer']:.0f} W: {j['idle_fewer']:.1f}). The whole gain of (b), {j['s15'] - j['all15']:.1f} GPU-equivalents, came from
<i>switching GPUs off</i>, not from the cap. That is why powering off idle nodes (the lab's autoscaler) matters as much as
power capping.</p>""",

        f"""<p><b>(a)</b> Memory: {k['mem']} slices / 8 → ≥ 5 GPUs. Compute: {k['comp']} slices / 7 → ≥ 5 GPUs. Five GPUs offer 35
compute slices for 34 needed, so a 5-GPU layout may waste at most one compute slice in total.</p>
<p><b>(b)</b> The packer's layout: {'; '.join('GPU ' + str(n) + ': ' + ', '.join(x) for n, x in enumerate(k['ffd_layout']))}.
Largest first, it pairs the 3g instances: 3g@0 + 3g@4 fills all 8 memory slices but only <b>6 of 7 compute slices</b>, so two
GPUs each strand a compute slice. A 5-GPU layout may waste only one (35 − 34), so after pairing, a sixth GPU is
unavoidable. (The 2g GPUs also leave slice 7 empty, since neither 2g nor 1g may start there, but they use all 7 compute
slices.)</p>
<p><b>(c)</b> Put each 3g at slice <b>4</b> instead. Slices 0–3 then take two 2g (starts 0 and 2): 3 + 2 + 2 = 7 compute slices and
all 8 memory slices, nothing wasted. <b>5 GPUs</b>, meeting the lower bound:
{'; '.join('GPU ' + str(n) + ': ' + ', '.join(x) for n, x in enumerate(k['opt_layout']))} (checked against the lab's placement rules).</p>
<p><b>(d)</b> With two resources (memory and compute slices) and start-offset rules, greedy "largest first, first valid start"
optimises one dimension and strands the other: two 3g fill memory but not compute. Where an item goes inside a GPU
matters as much as which GPU: a 3g at slice 4 leaves the flexible low offsets free, a 3g at 0 leaves only the restricted
high ones. One GPU has only a few dozen valid layouts, so an exact solver is cheap: enumerate the layout patterns and solve
a small integer program over them (column generation, as in cutting-stock problems).</p>""",

        f"""<p><b>(a)</b> E[S] = {l['ES']:.1f} min, E[S²] = {l['ES2']:.1f} min², λ = ρ/E[S] = {l['lam']:.4f}/min. Pollaczek–Khinchine:
W<sub>q</sub> = λE[S²]/(2(1 − ρ)) = <b>{l['Wq']:.1f} min</b> for everyone. Response: short <b>{l['fcfs']['short']:.1f}</b>, long
<b>{l['fcfs']['long']:.1f}</b>, mean <b>{l['mf']:.1f} min</b>.</p>
<p><b>(b)</b> Short jobs (x = 1): ρ₁ = λ·1 = {l['lam']:.4f}, so T(1) = <b>{l['las']['short']:.2f} min</b>. Long jobs (x = 100): ρ₁₀₀ = ρ = 0.8,
T(100) = <b>{l['las']['long']:.0f} min</b>. Mean <b>{l['ml']:.1f} min</b>.</p>
<p><b>(c)</b> LAS makes short jobs see an almost empty system ({l['fcfs']['short'] / l['las']['short']:.0f}× faster) and cuts the mean by
{1 - l['ml'] / l['mf']:.0%}, but long jobs take {l['las']['long'] / l['fcfs']['long']:.1f}× longer: they are starved whenever short work arrives.
LAS needs only attained service, which the scheduler measures, so it works without runtime estimates. Tiresias
discretises it into a few priority levels (so jobs are not preempted at every tick), uses attained GPU-time for
multi-GPU jobs (2D-LAS), and promotes jobs that have waited too long, bounding the starvation that (b) shows.</p>""",
    ]


def to_html(with_solutions: bool = True) -> str:
    probs = problems()
    table = "".join(f"<tr><td>{n}</td><td>{p['t']}</td><td>{p['area']}</td><td>{p['pts']}</td></tr>"
                    for n, p in enumerate(probs, 1))
    head = f"""<section class="brk" id="appG"><div class="chnum">Appendix G</div><h2 class="ch">Expert problem set</h2>
<p>Twelve problems for someone who claims expertise in GPU cluster scheduling and large-scale ML systems. Each needs
several ideas from this book combined with judgement; most have a trap that a formula-only answer falls into. Allow
three hours, closed book except a calculator. 10 points each; 85 of 120 is expert level, 60 is solid. Worked solutions
are in Appendix H; every number there is computed, and the EASY and MIG answers are checked against the lab's simulator
and MIG packer.</p>
<table><tr><th>#</th><th>Problem</th><th>Area</th><th>Points</th></tr>{table}</table>"""
    body = "".join(f"<h3>G.{n}. {p['t']} <span style='font-weight:400;color:#64748b'>({p['area']}, {p['pts']} points)</span></h3>{p['q']}"
                   for n, p in enumerate(probs, 1))
    out = head + body + "</section>"
    if with_solutions:
        explained = studybook_expert_explain.explanations(sys.modules[__name__])
        sols = "".join(f"<h3>H.{n}. {p['t']}</h3>{s}{studybook_expert_explain.to_html(x)}"
                       for n, (p, s, x) in enumerate(zip(probs, solutions(), explained), 1))
        out += (f'<section class="brk" id="appH"><div class="chnum">Appendix H</div><h2 class="ch">Solutions to the expert problems</h2>'
                f"<p>Each solution is followed by an explanation: the idea in plain words, how to work it out step by step, "
                f"the trap, and a quick check of the answer.</p>{sols}</section>")
    return out


def exam_html() -> str:
    from build_studybook import CSS

    body = to_html().replace(">Appendix G<", ">GPU Scheduler Lab<").replace(">Appendix H<", ">GPU Scheduler Lab<").replace(
        "Worked solutions\nare in Appendix H;", "Worked solutions with\nexplanations follow the problems, on their own pages: "
        "to sit the exam, print only the problems;")
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Expert problem set, with solutions</title>'
            f'<style>{CSS}</style></head><body><div class="wrap">{body}</div></body></html>')


def main() -> None:
    from build_docs import to_pdf

    path = os.path.join(ROOT, "docs", "expert-exam.html")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(exam_html())
    print(f"wrote {path} and {to_pdf(path)}")


if __name__ == "__main__":
    main()
