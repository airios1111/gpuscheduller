"""Tutorial lessons for the Live control tab (lessons 11-17).

Each action opens the Live control tab, loads a scenario, fast-forwards it and arranges
the panels, so the learner sees exactly the state the lesson talks about.
`!img path` lines embed a screenshot (paths are relative to the project root).
"""
from __future__ import annotations


def live(scenario, minutes=0, bottom=None, panel=None, colour=None, select=None, run=False, setup=None):
    def action(app):
        app.select_tab("live")
        d = app.live
        d.set_running(False)
        d.scenario.set(scenario)
        d.do_reset()
        if setup:
            setup(d)
        if minutes:
            d.env.step(minutes * 60)
        if colour:
            d.color_mode.set(colour)
        if select:
            jid = select(d.ctrl)
            if jid:
                d.select_job(jid)
        if panel:
            d.show_panel(panel)
        d.show_bottom(bottom or "queues")
        d.refresh(full=True)
        if run:
            d.set_running(True)
    return action


def first(cls, state="running"):
    def pick(ctrl):
        jobs = [j for j in ctrl.jobs.values() if j.cls == cls and j.state == state]
        return jobs[0].id if jobs else None
    return pick


def live_bench(scenario):
    def action(app):
        live(scenario, bottom="bench")(app)
        app.live.bench.sc.set(scenario)
        app.live.bench.run()
    return action


LIVE_LESSONS = [
    {
        "title": "11 · Live control: the agent hierarchy",
        "text": """# A self-tuning GPU allocator you can watch
The Live control tab runs a GPU cluster continuously, not as a replay. The GPUs are simulated on your machine (no hardware needed), and the same controller could later drive real GPUs through its Backend interface.
!img docs/images/tut_annotated.png
## The numbered areas
- 1 Clock and run controls. ▶ Run / ⏸ Pause, Step 1 min, and the speed (60x means one simulated minute per second). The banner shows whether all targets are met.
- 2 Timestamp, dump, restore and reset, plus the scenario picker.
- 3 The agent hierarchy (supervisor, class agents, node agents).
- 4 KPI tiles, each with its target.
- 5 The GPU map. Right-click a GPU for faults, cordon and drain.
- 6 Parameters, algorithms, workload and environment panels.
- 7 Commands for the selected job.
- 8 Queues, jobs, the decision log, trends and the benchmark.
## The hierarchy
- Supervisor: the cluster-level agent. Every simulated minute it reads the KPIs, compares them with the targets and tunes the parameters (the feedback loop). It also splits the cluster between workload classes and decides preemptions.
- Class agents: one each for interactive, batch and long-running work. Each owns a queue and has its own algorithms: queue order, placement and an optional optimizer.
- Node agents: one per node. They watch health and telemetry and cordon a node when its GPUs fail.
## The three workload types
- Interactive (orange): 1-2 GPUs for about 1.5 minutes. Notebooks, debugging and short inference. They need low latency.
- Batch (blue): 1-8 GPUs for about 15 minutes. Sweeps, evaluation and uploads of many jobs at once. They need throughput.
- Long-running (green): 8-32 GPU gang jobs for hours. Pre-training. They need to make progress without starving and to checkpoint regularly.
## Try it
Press the button below. It opens the dashboard and starts the clock. The space bar pauses and resumes when the dashboard runs in its own window (python main.py --live).""",
        "actions": [("Open Live control and run", live("Steady mix", run=True))],
    },
    {
        "title": "12 · Reading the dashboard: colours and KPIs",
        "text": """# Everything is colour-coded the same way
!img docs/images/tut_map.png
- Workload colours are used everywhere (map, queues, hierarchy, trends): orange is interactive, blue is batch, green is long-running. Each job gets its own shade.
- Status colours: green means the target is met, amber means it is close, red means it is missed. The banner next to the clock summarises them.
## The GPU map
- Each box is a node and each square is a GPU. Dashed boxes are NVLink domains. The node border shows its node agent's status (green ok, blue busy, orange hot, red degraded, grey cordoned).
- Marks on a GPU: a white diagonal means the job is writing a checkpoint, a gold dot means the job is protected from preemption, a red X is a failed GPU and a turtle is a throttled (straggler) GPU.
- 'Colour by' switches the map to live telemetry: utilisation, temperature, memory or priority.
- Hover a GPU to see its telemetry. Click it to select its job (it gets a black outline).
## The hierarchy and the KPI tiles (left)
!img docs/images/tut_left.png
Each tile shows the value now and its target. The tile border turns amber or red when the target is missed.
## Queues (bottom)
There is one queue per class, in that class's own order. 'Why waiting' explains each job, for example: class budget, fragmented, behind the head job, preempted or not chosen by the optimizer. Rows turn amber, then red, as a job waits longer.""",
        "actions": [("Busy cluster (batch flood, t=50 min)", live("Batch flood", minutes=50, select=first("long"))),
                    ("Colour by temperature", live("Batch flood", minutes=50, colour="Temperature °C")),
                    ("Colour by utilisation", live("Batch flood", minutes=50, colour="Utilisation %"))],
    },
    {
        "title": "13 · Operator controls, step by step",
        "text": """# Interrupt, kill, checkpoint, protect, allocate, prioritise
The button row above the tables acts on the selected job. Select a job by clicking a GPU on the map or a row in any table.
!img docs/images/tut_controls.png
## Walk-through (press 'Set up' first: the clock is paused on a busy cluster and a long job is selected)
- 1. 💾 Checkpoint: preserves the job's progress now. The job pauses about 30 s while the checkpoint is written (white diagonal on its GPUs). A later preemption or GPU fault only loses work done since this point.
- 2. 🛡 Protect: a gold dot appears. Neither the supervisor nor 'Allocate + preempt' will evict this job.
- 3. ⏸ Interrupt: suspends the job gracefully. Its progress is saved, its GPUs are freed and it waits on hold (Jobs tab, state 'suspended').
- 4. ▶ Resume: puts it back in its queue. It continues from where it stopped.
- 5. Priority: type a value from 0 to 100 and press Set, or use +10 / −10. Queues re-sort immediately.
- 6. ⚡ Allocate now: starts a queued or suspended job immediately if it fits, ignoring the shares and the headroom. 'Allocate + preempt' also evicts lower-priority, unprotected jobs to make room. Those jobs are rolled back to their last checkpoint.
- 7. ✖ Kill: terminates the job after a confirmation. Its progress is lost.
## Whole-system controls (toolbar)
- ⏱ Timestamp: marks this moment with a note. Marks appear on the Trends chart and in the log, with the wall-clock time.
- 💾 Dump state: writes everything (jobs, GPUs, parameters, history, log) to dumps/*.json.
- 📂 Restore: loads a dump and continues from exactly that moment, which makes experiments reproducible.
- Right-click a GPU: inject a fault, throttle the GPU, cordon its node (no new jobs) or drain its node (requeue its jobs with progress saved).
Every command appears in the 'Agent decisions & events' tab, marked as operator.""",
        "actions": [("Set up (paused, long job selected)", live("Batch flood", minutes=50, select=first("long"), bottom="jobs")),
                    ("Show the decision log", live("Batch flood", minutes=50, bottom="log"))],
    },
    {
        "title": "14 · The feedback loop in action",
        "text": """# Watch the supervisor tune itself during an interactive storm
Scenario 'Interactive storm': a busy cluster, then 10x the usual interactive arrivals from t=1h to t=2h.
!img docs/images/tut_trends.png
## What the loop measures every minute
Interactive p95 wait, utilisation, the longest wait of a long-running job, preemptions per hour, fragmentation and per-class demand.
## What it changes, and why
- Interactive headroom: free GPUs that batch and long jobs may not borrow. It grows quickly when interactive p95 wait is above target, and shrinks only when idle headroom is holding back waiting work.
- Interactive preempt after: how long an interactive job waits before it may preempt lower-priority work. It shortens when interactive is slow and lengthens when preemptions get too frequent.
- Class shares: follow each class's smoothed demand. Long-running gets a boost when its jobs starve.
- Priority aging and reclaim wait: rise when long jobs wait past their target.
- Checkpoint interval: Young's formula, sqrt(2 x checkpoint cost x mean time between interruptions), using the interruptions actually observed.
- Optimizer order weight: lower (pack harder) when GPUs sit idle on fragmented nodes while batch work waits.
## Read the result
In the Trends tab, the middle panel is interactive p95 wait against the dashed target line, and the bottom panel shows the parameters moving. Timestamps mark the start and end of the storm. The 'Agent decisions' tab gives the reason for each change in words:
!img docs/images/tut_decisions.png
## Your turn
Untick Autopilot, or untick Auto next to a single parameter, and drag its slider. That parameter is now yours. Compare the trends.""",
        "actions": [("Run the storm to t=2h, show Trends", live("Interactive storm", minutes=120, bottom="trends")),
                    ("Show the supervisor's decisions", live("Interactive storm", minutes=120, bottom="log")),
                    ("Run it live from the start", live("Interactive storm", run=True))],
    },
    {
        "title": "15 · Allocation algorithms",
        "text": """# Each class agent has its own algorithms (right panel → Algorithms)
!img docs/images/tut_algorithms.png
## Queue order: who goes next
- Priority + aging: highest priority first. Waiting jobs gain points every minute, so nothing starves. Default for interactive and long-running.
- FIFO: arrival order.
- SRPT: shortest remaining GPU-time (estimate x GPUs) first. Gives the lowest average wait when estimates are good. Default for batch.
- Tiresias 2D-LAS (Gu et al., NSDI 2019): the job that has received the least GPU-time goes first. Needs no runtime estimates, which users often get wrong.
- Themis finish-time fairness (Mahajan et al., NSDI 2020): the job whose completion is most stretched, compared with running alone, goes first.
## Placement: where it runs
Best-fit, first-fit, spread or topology-aware. In this environment, placement changes speed: a job across NVLink domains, nodes or racks runs slower (Environment panel), so the Speed column in the Jobs tab shows the quality of each placement.
## Lookahead optimizer (batch, on by default)
A branch-and-bound search over the first 10 queued jobs finds the subset that fills the most GPUs, weighted by queue position ('Optimizer order weight'). Where greedy starts a 6-GPU job and leaves 2 GPUs idle, the optimizer starts two 4-GPU jobs.
## Strict order (long-running, on by default)
The class stops at its first blocked job, so a 32-GPU gang job is not overtaken forever by smaller ones.""",
        "actions": [("Open the Algorithms panel", live("Steady mix", minutes=30, panel="algorithms")),
                    ("Benchmark all configurations", live_bench("Steady mix"))],
    },
    {
        "title": "16 · The simulation environment",
        "text": """# Test on your machine instead of on the GPUs
The dashboard talks to the cluster through a Backend interface. SimBackend, the one used here, is a local simulation environment:
- Simulated GPUs report utilisation, memory, temperature and power, which drive the colour modes and hover details.
- Placement-dependent speed: a pod that spans NVLink domains runs about 5% slower, a job spread across nodes about 10% slower and one spread across racks about 15% slower. You can change these factors.
- Faults: random GPU failures (Xid) at a rate you choose, with automatic repair after a delay. A failure restarts the job from its last checkpoint.
- Stragglers: throttle any GPU to 50%. The whole job then runs at the speed of its slowest GPU.
- Scenarios: scripted situations (storm, batch flood, long-haul, flaky hardware) for reproducible experiments.
!img docs/images/tut_faults.png
## Try it
- Press 'Flaky hardware'. Faulty GPUs show a red X, and node agents cordon a node with two or more failures (grey border, CORDONED), then uncordon it after repair.
- Right-click any GPU to inject a fault yourself, then watch the job restart in the log.
- Colour by temperature: busy long-running GPUs run hot, idle ones cool down.""",
        "actions": [("Flaky hardware (t=3h)", live("Flaky hardware", minutes=180, panel="environment", bottom="log")),
                    ("Same, coloured by temperature", live("Flaky hardware", minutes=180, colour="Temperature °C", panel="environment"))],
    },
    {
        "title": "17 · Benchmarks and the command line",
        "text": """# Compare allocation strategies with numbers
The Benchmark tab, or the command line, runs every configuration headless on the same simulated workload: several hours of cluster time take a second or two per run.
!img docs/images/tut_benchmark.png
## Configurations compared
- Baseline: FIFO with best-fit and no agents, which is what a plain scheduler does.
- Agents with fixed parameters (the feedback loop off).
- Agents with the autopilot (default), and the same with Tiresias or Themis ordering for batch and long jobs.
## Command line
- python main.py --live opens this dashboard in its own window.
- python main.py --bench --scenario "Interactive storm" --hours 6 --seeds 3
- python main.py --list-scenarios
## What to expect
The agents keep interactive p95 wait near or below its target in every scenario. In 'Interactive storm' (6 hours, 3 seeds), the baseline makes interactive users wait about 5 minutes (p95) and the autopilot about 18 s. The price is a few points of utilisation and longer batch waits. It is a policy choice, and the targets in the Parameters panel let you set it. docs/live-control.md has the full tables.""",
        "actions": [("Run the benchmark (Interactive storm)", live_bench("Interactive storm"))],
    },
]
