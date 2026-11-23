"""Build the storyboard document and the dashboard tutorial (HTML, PDF and Markdown).

    python tools/build_docs.py            # writes docs/storyboard.{html,pdf}, docs/dashboard-tutorial.{html,pdf,md}

The PDFs are printed with headless Microsoft Edge or Google Chrome if one is installed.
All numbers quoted in the tutorial come from the deterministic simulator and models;
tests/test_docs.py re-computes them so the tutorial cannot silently go stale.
"""
from __future__ import annotations

import html
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DOCS = os.path.join(ROOT, "docs")

from gpusched.web.modules import MODULES, PHASES  # noqa: E402

COLORS = {"blue": "#2563eb", "teal": "#0d9488", "purple": "#7c3aed", "orange": "#d97706", "red": "#dc2626", "slate": "#475569"}

CSS = """
@page { size: A4; margin: 14mm 12mm; }
* { box-sizing: border-box; }
body { font: 13px/1.45 "Helvetica Neue", Helvetica, Arial, sans-serif; color: #0f172a; margin: 0; background: #fff; }
.wrap { max-width: 1100px; margin: 0 auto; padding: 24px; }
.hero { background: #0f172a; color: #fff; border-radius: 10px; padding: 22px 26px; margin-bottom: 18px; }
.hero h1 { margin: 0 0 6px; font-size: 25px; } .hero p { margin: 0; color: #cbd5e1; font-size: 13.5px; }
.phase { background: #e2e8f0; border-left: 5px solid #2563eb; padding: 9px 16px; font-weight: 700; font-size: 15px; margin: 22px 0 12px;
  border-radius: 0 4px 4px 0; break-after: avoid; }
.cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
.cards.two { grid-template-columns: repeat(2, 1fr); }
.card { border: 1px solid #cbd5e1; border-radius: 8px; padding: 14px 14px 0; display: flex; flex-direction: column; break-inside: avoid; background: #fff; }
.badge { display: inline-block; align-self: flex-start; color: #fff; font-size: 10.5px; font-weight: 700; padding: 3px 8px; border-radius: 4px;
  letter-spacing: .3px; text-transform: uppercase; }
.card h3 { margin: 9px 0 5px; font-size: 15px; } .card p { margin: 0 0 9px; color: #475569; font-size: 12.2px; }
.card .shot { border: 1px solid #e2e8f0; border-radius: 6px; height: 150px; overflow: hidden; margin: 0 0 9px; background: #f1f5f9; }
.card .shot img { width: 100%; display: block; }
.card .look { font-size: 12px; color: #1e3a8a; background: #eff6ff; border-radius: 5px; padding: 6px 8px; margin: 0 0 10px; }
.card .foot { margin: auto -14px 0; background: #f8fafc; border-top: 1px solid #e2e8f0; padding: 8px 14px 10px; font-size: 11.5px; color: #475569;
  border-radius: 0 0 8px 8px; } .card .foot b { color: #334155; }
.fig { border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px; margin: 10px 0 16px; break-inside: avoid; text-align: center; }
.fig img { max-width: 100%; } .fig .cap { font-size: 12px; color: #64748b; margin-top: 4px; text-align: left; }
.take { background: #f8fafc; border-left: 4px solid #2563eb; padding: 12px 16px; border-radius: 0 6px 6px 0; color: #334155; margin: 18px 0; break-inside: avoid; }
.brk { break-before: page; }
table { border-collapse: collapse; width: 100%; font-size: 12.5px; margin: 6px 0 12px; }
th { text-align: left; background: #f8fafc; border-bottom: 1px solid #cbd5e1; padding: 6px 8px; } td { border-bottom: 1px solid #e2e8f0; padding: 5px 8px; vertical-align: top; }
code { background: #e2e8f0; padding: 0 4px; border-radius: 4px; font-size: 12px; }
pre { background: #0f172a; color: #e2e8f0; padding: 10px 14px; border-radius: 8px; font-size: 12px; overflow: auto; }
.lesson { border: 1px solid #cbd5e1; border-radius: 10px; margin: 0 0 18px; break-inside: auto; overflow: hidden; }
.lesson .lh { padding: 12px 16px; border-bottom: 1px solid #e2e8f0; background: #f8fafc; }
.lesson .lh h2 { margin: 7px 0 2px; font-size: 18px; } .lesson .lh .meta { color: #64748b; font-size: 12px; }
.lesson .lb { padding: 6px 16px 12px; }
.lesson h4 { margin: 12px 0 5px; font-size: 13px; color: #1d4ed8; text-transform: uppercase; letter-spacing: .4px; }
.lesson ol, .lesson ul { margin: 0; padding-left: 20px; } .lesson li { margin: 3px 0; }
.expect li::marker { content: "✔  "; color: #16a34a; }
.check { background: #fffbeb; border-left: 4px solid #d97706; padding: 8px 12px; border-radius: 0 6px 6px 0; margin-top: 10px; }
.check details summary { cursor: pointer; font-weight: 600; }
.lesson .img { border: 1px solid #e2e8f0; border-radius: 6px; margin: 10px 0 4px; overflow: hidden; }
.lesson .img img { width: 100%; display: block; }
.toc { columns: 2; font-size: 13px; } .toc a { color: #1d4ed8; text-decoration: none; }
@media print { .wrap { padding: 0; max-width: none; } a { color: inherit; } .check details { display: block; } .check details > * { display: block; } }
"""


def e(s) -> str:
    return html.escape(str(s))


def page(title: str, body: str) -> str:
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{e(title)}</title>
<style>{CSS}</style></head><body><div class="wrap">{body}</div></body></html>"""


# ===================================================================== storyboard
MILESTONES = [
    ("MILESTONE 1 · FOUNDATION", "slate", "Replay Simulator & Desktop Lab",
     "Discrete-event GPU scheduling simulator with spread/bin-pack/topology placement, gang scheduling, Kueue-style "
     "quotas, EASY backfill and MIG packing; tkinter GUI with an interactive tutorial reproducing the lab recipes.",
     "images/sim_topo.png", "Spread placement strands 8 free GPUs and delays the 6-GPU job to t=100; bin-packing starts it at t=1.",
     "Presets, placement & queue policies, gang/quotas toggles, Compare tab, MIG planner (commit 865fb19)."),
    ("MILESTONE 2 · AGENTS", "slate", "Live Agent-Driven Allocator",
     "A continuously running cluster: supervisor feedback loop, class agents (interactive / batch / long-running) with "
     "Tiresias, Themis, SRPT and a branch-and-bound optimizer, node agents, and a local simulation environment.",
     "images/live_annotated.png", "In an interactive storm the supervisor grows the headroom from 4 to 21 GPUs and p95 wait recovers in ~11 min.",
     "Interrupt, kill, checkpoint, protect, allocate, priority, timestamp, dump/restore, benchmark (commit b1efd27)."),
    ("MILESTONE 3 · STORYBOARD", "slate", "Web Control Dashboard & Facility Agents",
     "The 15-build storyboard as a web dashboard: live controls plus analytical models and LLNL-based theory per build; "
     "facility agents for power, cost, autoscaling, cloud bursting, chaos, canaries and predictive maintenance.",
     "images/web_home.png", "Every card opens a working module; the header runs the cluster for all of them.",
     "python main.py --web — storyboard home, live cluster, architecture page, guided tour (commit ec33e5e)."),
    ("MILESTONE 4 · REAL GPUs", "slate", "Real GPU Backend & Node Daemons",
     "The same agents drive NVIDIA GPUs: per-pod processes with CUDA_VISIBLE_DEVICES, nvidia-smi telemetry, a "
     "checkpoint/resume file protocol and token-protected node daemons for multi-node clusters, plus a dry-run mode.",
     "images/diagram_system_architecture.svg", "Interrupt writes a checkpoint and stops the process; resume continues from it on other GPUs.",
     "--backend dry-run | local | remote, python -m gpusched.real.daemon (commit ec33e5e)."),
]

LOOK = {
    "b01": "SMP at 64 cores spends 48% of core time waiting for the kernel lock; the separate supervisor delivers 2.3× the throughput.",
    "b02": "Select a job on the map, then Suspend: its GPUs free up and it waits as 'suspended' with its progress saved.",
    "b03": "With Ethernet between nodes the 10 GB all-reduce takes 1.54 s instead of 86 ms — the bottleneck meter moves to the network.",
    "b04": "A link drop restarts only the multi-node jobs on that node; single-node jobs keep running.",
    "b05": "Quiet fans push busy GPUs past 87 °C: a 🔥 appears and the whole job slows to 70%.",
    "b06": "With no NVMe cache and 2 GB/s storage, data loaders feed GPUs at only 42% of full speed.",
    "b07": "Tree all-reduce wins below 2 GB for 64 nodes; ring wins above.",
    "b08": "Async checkpoints cut the stall from 22.4 s to 5.6 s and halve Young's optimal interval.",
    "b09": "70B on DP8×TP8×PP4 fits in 77 GB with a 2.3% bubble; micro-batch 4 needs recompute, not ZeRO.",
    "b10": "Colocating prefill and decode lowers TTFT but raises TPOT; disaggregation does the opposite.",
    "b11": "Waiting interactive jobs overflow to the cloud spot pool; the ticker and spend move in real time.",
    "b12": "A faulty driver is caught in the first wave's soak and every node rolls back automatically.",
    "b13": "At 70% utilisation the cluster breaks even in month 43; at 40% it never does.",
    "b14": "Halving ε triples the DP noise; synchronous replication brings RPO to zero.",
    "b15": "Scrub the timeline back to the moment an alert fired and replay the GPU map.",
}


def storyboard() -> str:
    b = ['<div class="hero"><h1>GPU Scheduler Lab — Evolution Storyboard</h1>'
         '<p>Visual &amp; architectural progression: from a replay simulator to an agent-driven control plane for real GPUs — '
         '4 milestones and 15 dashboard builds across 5 phases.</p></div>']
    b.append('<div class="phase" style="border-color:#475569">PART A · PROJECT EVOLUTION (Milestones 1–4)</div><div class="cards two">')
    for badge, col, title, desc, img, look, ctl in MILESTONES:
        b.append(f'<div class="card"><span class="badge" style="background:{COLORS[col]}">{e(badge)}</span><h3>{e(title)}</h3>'
                 f'<p>{e(desc)}</p><div class="shot"><img src="{img}"></div><div class="look">👁 {e(look)}</div>'
                 f'<div class="foot"><b>Interactive Controls:</b> {e(ctl)}</div></div>')
    b.append("</div>")
    b.append('<div class="fig brk"><img src="images/diagram_hierarchy.svg"><div class="cap"><b>The agent hierarchy.</b> The supervisor '
             'runs a feedback loop every simulated minute and gives each class agent a GPU budget; facility agents act on the '
             'infrastructure; node agents report health; the backend is simulated or real.</div></div>')
    b.append('<div class="fig"><img src="images/diagram_feedback_loop.svg"><div class="cap"><b>The feedback loop.</b> Measure KPIs → '
             'compare with targets → adjust headroom, preemption wait, shares, aging, checkpoint interval and optimizer weight → '
             'agents schedule with the new parameters.</div></div>')
    b.append('<div class="phase brk" style="border-color:#475569">PART B · DASHBOARD BUILDS (python main.py --web)</div>')
    for n, title, col in PHASES:
        mods = [m for m in MODULES if m.phase == n]
        b.append(f'<div class="phase{" brk" if n > 1 else ""}" style="border-color:{COLORS[col]}">PHASE {n}: {e(title)} '
                 f'(Builds {mods[0].build}–{mods[-1].build})</div><div class="cards">')
        for m in mods:
            b.append(f'<div class="card"><span class="badge" style="background:{COLORS[col]}">BUILD {m.build:02d} · {e(m.tag)}</span>'
                     f'<h3>{e(m.title)}</h3><p>{e(m.summary)}</p><div class="shot"><img src="images/sb_{m.id}.png"></div>'
                     f'<div class="look">👁 {e(LOOK[m.id])}</div><div class="foot"><b>Interactive Controls:</b> {e(m.controls)}</div></div>')
        b.append("</div>")
    b.append('<div class="take"><b>Architectural takeaway:</b> modern GPU cluster orchestration unifies classic operating-system '
             'primitives — scheduling, memory hierarchy management and fault isolation — with distributed networking, '
             'thermodynamic limits and specialised machine-learning execution pipelines. This project makes each of them '
             'something you can switch on, break, measure and compare.</div>')
    b.append('<p style="color:#64748b;font-size:12px">Run it: <code>python main.py --web</code> (simulated cluster) · '
             '<code>python main.py --web --backend local</code> (NVIDIA GPUs) · hands-on steps: dashboard-tutorial.pdf · '
             'theory: LLNL “Introduction to Parallel Computing” (B. Barney, D. Frederick).</p>')
    return page("GPU Scheduler Lab — Evolution Storyboard", "".join(b))


# ===================================================================== tutorial
LESSONS = [
    {"id": 0, "badge": "START", "color": "slate", "title": "Set up and find your way", "time": "5 min", "where": "Storyboard home",
     "goal": "Start the dashboard and learn its layout and colour code.",
     "steps": ["Run `python main.py --web`. A browser opens at http://127.0.0.1:8050 (the server only listens on your machine).",
               "Read the header from left to right: backend (SIMULATOR), health banner, clock, ▶ Run, +10 min, speed, scenario, ⟲ reset, ⏱ timestamp, 💾 snapshot, 🔔 alerts.",
               "The left menu has the storyboard, ⚡ Live cluster, 🧭 Architecture & diagrams, 📘 Guided tour, and the 15 builds by phase.",
               "Learn the colours: orange = interactive, blue = batch, green = long-running, grey = free; tiles turn amber/red when a target is missed."],
     "expect": ["The storyboard shows 5 phase bands with 3 build cards each, like the Evolution Storyboard."],
     "img": "images/web_home.png",
     "check": ("Which colour is a long-running training job?", "Green.")},
    {"id": 1, "badge": "LIVE", "color": "slate", "title": "Run the cluster and read the KPIs", "time": "10 min", "where": "⚡ Live cluster",
     "goal": "Advance the simulated cluster to a reproducible moment and read its state.",
     "steps": ["Choose scenario **Steady mix** and press ⟲ to start from t = 0.",
               "Press **+10 min** six times (do not press ▶ Run yet — stepping makes the result reproducible).",
               "Read the KPI tiles, then the GPU map: racks, nodes, dashed NVLink domains."],
     "expect": ["The clock shows t = 01:00:01 and the banner ALL TARGETS MET.",
                "GPU utilisation 64%, interactive p95 wait 5 s, burn rate $164/h, 1.32 TFLOPS/W.",
                "Two long-running jobs are running: L-0001 on 16 GPUs (n4 + n5) and L-0002 on n6; all queues are empty.",
                "Their green GPUs are striped ▨: both jobs are writing their scheduled 30-minute checkpoint at exactly t = 1:00."],
     "img": "images/tut_l1_live.png",
     "check": ("Why does L-0001 occupy two whole nodes?", "It is a gang job of 2 pods × 8 GPUs; the long-running agent uses topology-aware placement and keeps both pods in one rack (rack 1).")},
    {"id": 2, "badge": "AGENTS", "color": "slate", "title": "Watch the agents decide", "time": "10 min", "where": "🧭 Architecture, ⚡ Live cluster",
     "goal": "Understand the hierarchy and read the reasons behind decisions.",
     "steps": ["Open **🧭 Architecture & diagrams**: diagram 1 is the live agent hierarchy (colours follow the cluster).",
               "Go back to ⚡ Live cluster → **Agent decisions & events**, tick **decisions only**.",
               "Press ▶ Run at 60×, then press 🌪 *Interactive storm* in Build 11 (or Lifecycle → *Interactive burst ×20* a few times) and watch the log."],
     "expect": ["After lesson 1 the first supervisor decision reads: *Optimizer order weight: 1.00 → 0.90 (fragmentation 33% with batch waiting)*.",
                "During a burst you see *Interactive headroom: a → b (interactive p95 …s > 30s)* and *Interactive preempt after* shrinking."],
     "img": "images/diagram_hierarchy.svg",
     "check": ("Which agent decides how many GPUs batch work may borrow?", "The supervisor: it computes each class agent's budget from its share and the interactive headroom.")},
    {"id": 3, "badge": "BUILD 02", "color": "blue", "title": "Control a job's lifecycle", "time": "10 min", "where": "Build 02 · GPU Adaptation",
     "goal": "Use Allocate, Suspend, Resume, Checkpoint, Protect, Priority, Terminate, Benchmark and Snapshot.",
     "steps": ["Pause the clock. Click a green GPU on n4: the job (L-0001) is selected and outlined.",
               "**💾 Checkpoint** → its GPUs show ▨ for ~30 s. **🛡 Protect** → a gold dot appears.",
               "**⏸ Suspend** → its 16 GPUs become free and the job appears as *suspended* at the top of the jobs table.",
               "**▶ Resume** → it re-queues and restarts from its saved progress. Set priority 90 → **Set**.",
               "Select a queued job and press **⚡ Allocate + preempt**; click a GPU and press **⚡ Benchmark GPU**; press **📸 Snapshot**."],
     "expect": ["Suspend keeps progress (no lost work); Terminate asks for confirmation and discards progress.",
                "Benchmark of a healthy, uncapped GPU reports ≈ 975–989 TFLOPS BF16 and ≈ 3,300 GB/s.",
                "Snapshot writes dumps/live_<date>_t<time>.json and reports its path."],
     "img": "images/sb_b02.png",
     "check": ("What is the difference between Suspend and a preemption?", "Suspend saves progress first; a preemption rolls the job back to its last checkpoint.")},
    {"id": 4, "badge": "BUILD 01", "color": "blue", "title": "Parallel OS models and Amdahl's law", "time": "15 min", "where": "Build 01 · Parallel OS Control",
     "goal": "See why SMP, AMP and a separate supervisor scale differently, and why memory locality matters (LLNL).",
     "steps": ["Read *Concepts & theory*: Flynn's taxonomy, control models, UMA/NUMA/NORMA, Amdahl/Gustafson.",
               "Simulator: Control **SMP**, Memory **NUMA**, **Cores 64**, **Offered load 1.0**.",
               "Switch Control to **AMP**, then **Separate supervisor** (or read the comparison table).",
               "Set Control **Separate supervisor**, Cores 16, Memory **NORMA**, Remote accesses **0.5**.",
               "Amdahl section: keep P = 0.95, N = 1024."],
     "expect": ["SMP: 16.68 M tasks/s, kernel-lock contention 48.2%, backlog 1,181 — the lock is the bottleneck.",
                "AMP: 8.34 M tasks/s with the master 100% busy. Separate supervisor: 38.76 M tasks/s, backlog 77.",
                "NORMA with 50% remote data: average memory latency 1,546 ns (vs ~120 ns on NUMA).",
                "Amdahl: 19.64× speedup on 1,024 processors, bound 20×, efficiency 1.9%; Gustafson's scaled speedup 973×."],
     "img": "images/sb_b01.png",
     "check": ("Why does the separate-supervisor model avoid the SMP bottleneck?", "Each socket runs its own OS and queue, so there is no single kernel lock; imbalance is fixed by work stealing via messages.")},
    {"id": 5, "badge": "BUILD 03", "color": "blue", "title": "Interconnects and MIG", "time": "10 min", "where": "Build 03 · Fabric & Slicing",
     "goal": "Find the bottleneck tier of a hierarchical all-reduce and pack MIG slices.",
     "steps": ["Keep the defaults (NVLink 4, IB NDR, 8 × 16 GPUs, 10 GB).",
               "Change *Inter-node fabric* to **Ethernet 100 GbE per node**; then back, and untick **GPUDirect RDMA**.",
               "MIG: model **A100 40GB**, 4 GPUs, set 4g = 4 and 3g = 4 (others 0). Then 1 GPU with 4g = 2."],
     "expect": ["Defaults: 85.94 ms, bottleneck inter-node, 116.4 GB/s algorithm bandwidth.",
                "Ethernet: 1.54 s (18× slower). Without GPUDirect: 125.00 ms.",
                "4 × 4g + 4 × 3g fill exactly 4 GPUs (28/28 compute slices); two 4g never share one GPU (1 unplaced)."],
     "img": "images/sb_b03.png",
     "check": ("Why can't two 4g instances share a GPU?", "4g may only start at memory slice 0, so the second one has no valid offset.")},
    {"id": 6, "badge": "BUILD 04", "color": "teal", "title": "Inject faults and watch recovery", "time": "10 min", "where": "Build 04 · Fault Tolerance",
     "goal": "Trigger thermal, ECC, link and straggler faults and observe checkpoint recovery.",
     "steps": ["Run the clock. In the Fault trigger panel pick a node that runs a long job (e.g. n4) and press **🔥 Thermal throttle**.",
               "Press **✕ ECC error**, then **⛓ Link drop** on the same node.",
               "Set *Auto-recovery* to 2 min; switch the *workload profile* to **Inference serving**."],
     "expect": ["Throttled GPUs show 🔥 and their whole job runs at ~70% (Speed column).",
                "The ECC fault marks the GPU ✕ and restarts its job from the last checkpoint (Lost work rises).",
                "The link drop fails only multi-node jobs on that node; the node shows *link down* until it recovers."],
     "img": "images/sb_b04.png",
     "check": ("Why does one hot GPU slow a 16-GPU job?", "Synchronous training waits for the slowest pod at every step (LLNL: the slowest task sets the pace).")},
    {"id": 7, "badge": "BUILDS 05–06", "color": "teal", "title": "Power, thermal, cost and storage", "time": "15 min", "where": "Builds 05 and 06",
     "goal": "Trade speed for energy, cause throttling, and starve the data loaders.",
     "steps": ["Build 05 model: set the power cap to **400 W**.",
               "Live: drag the **TDP cap** to 400 W, then set the **fan curve** to *quiet* and add a thermal spike.",
               "Build 06 model: set the cache hit ratio to **0** and network storage to **2 GB/s**; try the same on the live sliders."],
     "expect": ["400 W runs at 81% speed with 1.45 TFLOPS/W — the most efficient cap (43% less power).",
                "Quiet fans run busy GPUs ~10 °C hotter; with a spike they exceed 87 °C and throttle; the alert *GPU(s) thermally throttled* appears.",
                "Starved storage feeds GPUs at 42% of full speed; live batch jobs slow down and $/h per useful GPU-hour rises."],
     "img": "images/sb_b05.png",
     "check": ("Why is 400 W more efficient than 700 W?", "Clock speed grows only with the cube root of power above the voltage knee, so the last 300 W buy just 19% speed.")},
    {"id": 8, "badge": "BUILD 07", "color": "purple", "title": "Collectives and autoscaling", "time": "10 min", "where": "Build 07 · Scaling & NCCL",
     "goal": "Choose ring vs tree, and let the autoscaler power nodes on and off.",
     "steps": ["NCCL model defaults (64 nodes, α 6 µs, 50 GB/s, 64 MB); then set the message to **4 MB**.",
               "Live: tick **Enable queue-depth autoscaling**, set *Power off after idle* to 2 min, run the clock with a quiet cluster, then press *Batch upload ×50* (Build 02)."],
     "expect": ["64 MB: ring 3.40 ms vs tree 2.76 ms; crossover 2.0 GB (ring wins above).",
                "4 MB: tree 239.8 µs vs ring 921.2 µs — latency dominates small messages.",
                "Idle nodes turn *off* (grey, dashed); the batch upload boots them (*booting*) and they rejoin after the spin-up delay."],
     "img": "images/sb_b07.png",
     "check": ("Why does the tree win for small messages?", "It has ~2·log₂(p) latency steps instead of 2(p−1); the bandwidth term is similar.")},
    {"id": 9, "badge": "BUILD 08", "color": "purple", "title": "Checkpointing and MTTR", "time": "10 min", "where": "Build 08 · Rack & MTTR",
     "goal": "Compare sync and async checkpoints and find the optimal interval.",
     "steps": ["Model defaults (70B, 16 B/param, async). Then untick **Asynchronous**.",
               "Live: switch *Checkpoint mode* to async and watch the ▨ stripes get shorter on long jobs."],
     "expect": ["Async: 1.0 TB state, 5.60 s stall, 4.6% waste, Young's optimum 9.5 min.",
                "Sync: 22.40 s stall, 5.5% waste, optimum 18.9 min."],
     "img": "images/sb_b08.png",
     "check": ("What does Young's formula optimise?", "The interval that minimises checkpoint overhead plus expected lost work: √(2 × cost × MTBF).")},
    {"id": 10, "badge": "BUILD 09", "color": "purple", "title": "Plan 3D parallelism", "time": "15 min", "where": "Build 09 · 3D Parallelism",
     "goal": "Size DP × TP × PP for a 70B model and read the 1F1B schedule.",
     "steps": ["Defaults: 70B, DP 8, TP 8, PP 4, micro-batch 1, global batch 1024.",
               "Set micro-batch **4**; then ZeRO **3**; then tick **Activation recompute** instead.",
               "Set TP **16**. Watch the HBM table: a GPU you degraded in lesson 6 shows its forecast."],
     "expect": ["Defaults: 256 GPUs, 77.1 GB per GPU, bubble 2.3% (128 micro-batches), step 15.82 s.",
                "Micro-batch 4: bubble 8.6% and activations overflow; ZeRO-3 still needs 264.8 GB (activations dominate); recompute fits in 14.7 GB.",
                "TP 16: *TP within NVLink: NO* — tensor parallelism would cross nodes."],
     "img": "images/sb_b09.png",
     "check": ("Why doesn't ZeRO-3 fix the overflow?", "ZeRO shards weights, gradients and optimizer state; the overflow is activations, which recompute removes.")},
    {"id": 11, "badge": "BUILD 10", "color": "orange", "title": "Inference serving and the roofline", "time": "10 min", "where": "Build 10 · Inference & Roofline",
     "goal": "Compare colocated and disaggregated prefill/decode; read the roofline.",
     "steps": ["Defaults (70B, H100, TP 4, 4 replicas, 8 req/s, disaggregated). Untick **Disaggregated**.",
               "Tick it again and set the rate to **16 req/s**.",
               "Roofline: find which kernels sit left of the ridge point. Press **Generate report**."],
     "expect": ["Disaggregated: TTFT 236 ms, TPOT 11.2 ms. Colocated: TTFT 154 ms, TPOT 14.3 ms.",
                "16 req/s: the prefill pool saturates — TTFT 2.11 s.",
                "Ridge point 295 FLOP/B; decode GEMV and attention are memory-bound."],
     "img": "images/sb_b10.png",
     "check": ("Why does disaggregation raise TTFT here?", "Half the replicas do prefill (more queueing) and the KV cache must be transferred; in exchange decoding is never interrupted.")},
    {"id": 12, "badge": "BUILDS 11–12", "color": "orange", "title": "Chaos, cloud bursting, canaries and warps", "time": "15 min", "where": "Builds 11 and 12",
     "goal": "Stress the cluster, overflow to the cloud, and roll out a driver safely.",
     "steps": ["Build 11: tick **Burst waiting jobs to the cloud**, threshold 1 min; press **🌪 Interactive storm**; tick **Chaos schedule**.",
               "Build 12: press **▶ Start rollout with a faulty driver** and run the clock; then **Reset** and **▶ Start rollout**.",
               "Occupancy model: defaults, then registers **128**, then stride **8**."],
     "expect": ["Cloud GPUs, bursts and spend rise; the spot ticker moves.",
                "The faulty driver is detected after the first wave's soak (slower benchmark and/or faults): status *rolled back*, critical alert, all nodes back on 550.54. The good driver reaches *done*.",
                "Occupancy 50% (limited by registers); 128 registers → 25%; stride 8 → coalescing efficiency 12%."],
     "img": "images/sb_b12.png",
     "check": ("Why roll out to one node first?", "A canary limits the blast radius: a regression is caught on 1 node instead of the fleet.")},
    {"id": 13, "badge": "BUILDS 13–14", "color": "red", "title": "FinOps, carbon, privacy and DR", "time": "10 min", "where": "Builds 13 and 14",
     "goal": "Read TCO/ROI, shift work into clean hours, size DP noise and run a DR drill.",
     "steps": ["Build 13 TCO defaults; then utilisation **0.4**. Carbon defaults. Toggle **TEE** live and watch job speeds.",
               "Build 14: ε **3** then **1**; DR async then **synchronous**; promotion gates defaults."],
     "expect": ["TCO $30.9 M over 5 years, ROI 27%, break-even month 43; at 40% utilisation ROI −26% and never breaks even.",
                "Carbon: start +10 h saves 54%.",
                "σ = 2.26 at ε = 3 and 6.79 at ε = 1. DR async: RPO 30 s, RTO 4.0 min; sync: RPO 0. 3 of 5 models pass the gates."],
     "img": "images/sb_b14.png",
     "check": ("What is the biggest lever on ROI?", "Utilisation — the same hardware either pays back or never does.")},
    {"id": 14, "badge": "BUILD 15", "color": "red", "title": "Post-training and post-mortems", "time": "10 min", "where": "Build 15 · AI Factory & Replay",
     "goal": "Balance RLHF pools, tune speculative decoding, replay an incident.",
     "steps": ["RLHF defaults; then generation share **0.3**.", "Speculative decoding defaults; then α **0.9**.",
               "Drag the **timeline scrubber** back to an alert (e.g. the canary rollback) and press ▶ play."],
     "expect": ["RLHF: 38.48 s per step, bottleneck training; at 30% generation GPUs 47.06 s, bottleneck generation.",
                "Speculative: 2.31× at α 0.7, k 4 (best k 6); α 0.9 → 3.41× (best k 12).",
                "The scrubber shows the GPU map, KPIs and events at that moment."],
     "img": "images/sb_b15.png",
     "check": ("Why does the best draft length grow with α?", "Higher acceptance means more drafted tokens survive, so longer drafts pay off.")},
    {"id": 15, "badge": "OPERATE", "color": "slate", "title": "Export, restore and run on real GPUs", "time": "10 min", "where": "Build 10/13 exports, command line",
     "goal": "Get data out and drive real processes.",
     "steps": ["Download the report (Build 10), the audit log (Build 13), and open http://127.0.0.1:8050/metrics.",
               "Stop the server; run `python main.py --web --backend dry-run --dry-run-gpus 8`.",
               "Submit a batch job (Lifecycle → Submit) of 1 minute; suspend and resume it."],
     "expect": ["The header shows *real · dry run*; the clock runs in real time.",
                "The job runs as a real process (runs/<job>/pod0/output.log), checkpoints on suspend and resumes from it.",
                "On a GPU machine use `--backend local`; for several servers start `python -m gpusched.real.daemon --token …` on each (see real-backend.md)."],
     "img": "images/diagram_system_architecture.svg",
     "check": ("Why are custom commands disabled by default?", "Anyone who can reach the dashboard could run programs on your GPU servers; enable them only with --allow-commands on trusted networks.")},
]


def md_inline(s: str) -> str:
    out = e(s)
    import re
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    out = re.sub(r"\*(.+?)\*", r"<i>\1</i>", out)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", out)


def tutorial_html() -> str:
    b = ['<div class="hero"><h1>GPU Cluster Dashboard — Hands-on Tutorial</h1>'
         '<p>16 lessons (about 3 hours) from first launch to real GPUs. Every expected value below was produced by the '
         'deterministic simulator and models, so you should see the same numbers.</p></div>',
         '<h3>Contents</h3><div class="toc">' + "".join(f'<div><a href="#l{l["id"]}">{l["id"]}. {e(l["title"])}</a> · {l["time"]}</div>' for l in LESSONS) + "</div>"]
    for l in LESSONS:
        q, a = l["check"]
        b.append(f'<div class="lesson{" brk" if l["id"] else ""}" id="l{l["id"]}"><div class="lh"><span class="badge" style="background:{COLORS[l["color"]]}">'
                 f'LESSON {l["id"]} · {e(l["badge"])}</span><h2>{e(l["title"])}</h2><div class="meta">⏱ {l["time"]} · 📍 {e(l["where"])}</div></div>'
                 f'<div class="lb"><h4>Goal</h4><div>{md_inline(l["goal"])}</div><h4>Steps</h4><ol>' +
                 "".join(f"<li>{md_inline(s)}</li>" for s in l["steps"]) + '</ol><h4>What you should see</h4><ul class="expect">' +
                 "".join(f"<li>{md_inline(x)}</li>" for x in l["expect"]) + "</ul>" +
                 f'<div class="img"><img src="{l["img"]}"></div><div class="check"><b>Check yourself:</b> {md_inline(q)}'
                 f'<div style="margin-top:4px;color:#92400e"><b>Answer:</b> {md_inline(a)}</div></div></div></div>')
    b.append('<div class="take"><b>Where next:</b> docs/web-dashboard.md (reference), docs/diagrams.md (all diagrams), '
             'docs/real-backend.md (real GPUs), docs/live-control.md (the feedback loop in depth).</div>')
    return page("GPU Cluster Dashboard — Hands-on Tutorial", "".join(b))


def tutorial_md() -> str:
    out = ["# GPU Cluster Dashboard — Hands-on Tutorial", "",
           "16 lessons (about 3 hours) from first launch to real GPUs. Every expected value was produced by the "
           "deterministic simulator and models, so you should see the same numbers. A printable version with the same "
           "content is [dashboard-tutorial.pdf](dashboard-tutorial.pdf); the visual overview is [storyboard.pdf](storyboard.pdf).", "",
           "| # | Lesson | Time | Where |", "|---|---|---|---|"]
    out += [f"| {l['id']} | [{l['title']}](#lesson-{l['id']}--{l['title'].lower().replace(' ', '-').replace(',', '').replace("'", '')}) | {l['time']} | {l['where']} |" for l in LESSONS]
    for l in LESSONS:
        q, a = l["check"]
        out += ["", "---", "", f"## Lesson {l['id']} — {l['title']}", "",
                f"**{l['badge']}** · ⏱ {l['time']} · 📍 {l['where']}", "", f"**Goal:** {l['goal']}", "", "**Steps**", ""]
        out += [f"{i}. {s}" for i, s in enumerate(l["steps"], 1)]
        out += ["", "**What you should see**", ""] + [f"- ✔ {x}" for x in l["expect"]]
        out += ["", f"![{l['title']}]({l['img']})", "", f"<details><summary><b>Check yourself:</b> {q}</summary>", "", a, "", "</details>"]
    out += ["", "---", "", "Where next: [web-dashboard.md](web-dashboard.md) · [diagrams.md](diagrams.md) · "
            "[real-backend.md](real-backend.md) · [live-control.md](live-control.md)", ""]
    return "\n".join(out)


def browser() -> str | None:
    for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if os.path.exists(p):
            return p
    return shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("msedge")


def to_pdf(html_path: str) -> str | None:
    exe = browser()
    if not exe:
        return None
    pdf = html_path[:-5] + ".pdf"
    url = "file:///" + os.path.abspath(html_path).replace("\\", "/")
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=5000",
                    f"--print-to-pdf={pdf}", url], capture_output=True, timeout=120)
    return pdf if os.path.exists(pdf) else None


def main() -> None:
    files = {"storyboard.html": storyboard(), "dashboard-tutorial.html": tutorial_html()}
    for name, text in files.items():
        path = os.path.join(DOCS, name)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        pdf = to_pdf(path)
        print("wrote", path, "and", pdf or "(no browser for PDF)")
    with open(os.path.join(DOCS, "dashboard-tutorial.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(tutorial_md())
    print("wrote docs/dashboard-tutorial.md")


if __name__ == "__main__":
    main()
