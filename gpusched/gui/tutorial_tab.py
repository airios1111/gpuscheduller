"""Interactive tutorial: lessons with one-click actions that set up and run scenarios.

The lessons follow the 'GPU Allocation Lab' recipes (Track A) and the
'GPU Allocation Algorithms' notes. docs/tutorial.md has the same content in prose.
"""
from __future__ import annotations

import os
import tkinter as tk
from tkinter import ttk

from .live_lessons import LIVE_LESSONS

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FRAG = "Recipe 2/3: fragmentation (spread vs bin-pack)"
QUOTA = "Recipe 4: Kueue quota + all-or-nothing admission"
GANG = "Gang scheduling vs partial-allocation deadlock"
BACKFILL = "EASY backfill"
TOPO = "Topology: NVLink quads, 2 racks"
TENANT = "Multi-tenant quotas with borrowing and preemption"
MIX = "Random training mix (8 nodes)"


def _run(preset, tab="sim", **sched):
    def action(app):
        app.sidebar.load_preset(preset)
        if sched:
            s = app.sidebar.sched_config()
            for k, v in sched.items():
                setattr(s, k, v)
            app.sidebar.apply_sched(s)
        app.run_simulation(show_tab=tab)
    return action


def _compare(preset, **vary):
    def action(app):
        app.sidebar.load_preset(preset)
        for k, var in app.compare.vary.items():
            var.set(vary.get(k, False))
        app.select_tab("compare")
        app.compare.run()
    return action


def _mig(example):
    def action(app):
        app.select_tab("mig")
        app.mig._quick(example)
    return action


def _goto(tab):
    return lambda app: app.select_tab(tab)


LESSONS = [
    {
        "title": "0 · Welcome",
        "text": """# Welcome to the GPU scheduling lab
This tool simulates how a cluster scheduler hands out GPUs. No GPU, Docker or Kubernetes is needed: the cluster, the jobs and the scheduler are all simulated, so you can replay the lab recipes in seconds and try policies a real cluster would make expensive.
## How the window is organised
- Left panel: pick a scenario, then set the cluster (nodes, GPUs per node, NVLink topology, racks) and the scheduler (placement, queue order, backfill, gang scheduling, team quotas). Press Run simulation.
- ⚡ Live control tab (lessons 11-17): a continuously running, self-tuning agent system with a real-time dashboard and operator controls.
- Workload tab: the job list. Each job has pods x GPUs per pod, a runtime and an arrival time. Edit, generate, load or save it as JSON.
- Simulation tab: replay the run step by step. Each box is a node and each square a GPU, coloured by the job that holds it. The blue curve above is GPUs allocated, the orange curve is jobs waiting.
- Compare tab: run the same workload under many configurations and rank them.
- MIG planner: pack MIG slices onto A100/H100 GPUs.
## How to use the lessons
Each lesson has buttons at the bottom. They load the scenario, set the scheduler and run it for you. Read what to look for, press the button, then look at the Simulation tab.""",
        "actions": [],
    },
    {
        "title": "1 · Fragmentation (Recipe 2)",
        "text": """# Free capacity is not usable capacity
Two nodes with 8 GPUs each. Four 2-GPU training pods arrive at t=0, then a 6-GPU pod called big at t=1.
The default Kubernetes scorer (LeastAllocated) spreads pods onto the emptiest node. Here that is the spread placement policy.
## Run it
Press the button below, then in the Simulation tab step to t=1 with the ▶ button.
## What to look for
- Each node holds two small pods, so 4 + 4 = 8 GPUs are free, yet big stays pending. Its note says 'fragmented: 8 GPUs free but no placement fits'.
- big only starts at t=100, when the small pods finish. Makespan is 150.
- In Metrics, 'Jobs blocked by fragmentation' is 1 and 'Stranded free GPUs %' is high: most free GPUs sat on partly used nodes.""",
        "actions": [("Run with spread placement", _run(FRAG, placement="spread"))],
    },
    {
        "title": "2 · Bin-packing (Recipe 3)",
        "text": """# Fix fragmentation by packing
Same workload, but with best-fit bin-packing (Kubernetes MostAllocated with a heavy GPU weight). Each pod goes to the fullest node that still fits it.
## What to look for
- All four small pods land on n0, filling it to 8/8. n1 stays empty.
- big starts at t=1 on n1. Average wait drops from about 20 to 0 and makespan from 150 to 100.
## The lesson
For training clusters, pack. Spreading suits inference replicas that need failure isolation. Volcano, KAI and Kueue apply the same idea to racks and NVLink domains, which lesson 5 covers.""",
        "actions": [("Run with bin-pack placement", _run(FRAG, placement="binpack")),
                    ("Compare all placement policies", _compare(FRAG, placement=True))],
    },
    {
        "title": "3 · Gang scheduling and deadlock",
        "text": """# All pods or none
Two distributed jobs each need 4 pods x 2 GPUs, and one node has 8 GPUs.
Without gang scheduling, pods are placed one at a time, round-robin, like the default kube-scheduler. Each job grabs 2 of its 4 pods, the node is full, and neither job can ever start: a deadlock.
## Run without gang scheduling
- The GPUs are hatched, which means they are held by pods whose job is not running.
- The event log ends with DEADLOCK/STARVATION and Jobs completed is 0/2.
## Then turn gang scheduling on
- ddp-A gets all 8 GPUs at t=0 and ddp-B runs at t=50. Both finish by t=100.
- Tools that give this guarantee: Volcano, Kueue with waitForPodsReady, the coscheduling plugin and Slurm.""",
        "actions": [("Run WITHOUT gang scheduling", _run(GANG, gang=False)),
                    ("Run WITH gang scheduling", _run(GANG, gang=True))],
    },
    {
        "title": "4 · Quotas and whole-job admission (Recipe 4)",
        "text": """# Kueue-style quotas
team-a has a quota of 8 GPUs. Three jobs each need 2 pods x 4 GPUs, which is the whole quota.
## What to look for
- One job is admitted at a time. The others wait whole, with note 'waiting for quota', instead of starting half their pods.
- The jobs run at t=0, 60 and 120. Makespan is 180 even though the cluster has 16 GPUs, because quota, not hardware, is the limit.
## Try
Turn off 'Enforce quotas' in the left panel and run again. Two jobs now run at once and makespan drops to 120. Quotas trade utilisation for isolation between teams, and borrowing (lesson 6) wins some of it back.""",
        "actions": [("Run with an 8-GPU team quota", _run(QUOTA))],
    },
    {
        "title": "5 · Backfill",
        "text": """# Using the gaps without hurting the big job
long-6 holds 6 of 8 GPUs until t=100. full-8 needs the whole node and is at the head of the queue. Two 2-GPU jobs arrive behind it: short-2 (runtime 40) and long-2 (runtime 200).
## Three behaviours
- Strict FIFO: nothing jumps the queue. short-2 waits until t=150, and 2 GPUs sit idle for 100 time units.
- Skip blocked (greedy): both small jobs run right away. long-2 holds 2 GPUs until t=242, so full-8 starves until t=242.
- EASY backfill: full-8 gets a reservation at t=100. short-2 is backfilled because it ends at t=42, before the reservation. long-2 is held back because it would delay full-8, which starts on time at t=100.
Backfill relies on runtime estimates. Generate a workload with 'Estimate error' in the Workload tab to see how bad estimates hurt it.""",
        "actions": [("Strict FIFO", _run(BACKFILL, blocking="strict")),
                    ("Greedy", _run(BACKFILL, blocking="skip")),
                    ("EASY backfill", _run(BACKFILL, blocking="backfill"))],
    },
    {
        "title": "6 · Topology-aware placement",
        "text": """# NVLink domains and racks
Each node here is wired as two NVLink quads (GPUs 0-3 and 4-7, the dashed boxes). There are 2 nodes per rack. A 4-GPU pod split across both quads communicates over PCIe instead of NVLink.
Topology-aware bin-packing:
- places a multi-pod job inside one rack when it can
- prefers the tightest NVLink domain that fits a pod, keeping whole quads and whole nodes free
## What to look for
Compare 'Pods split across NVLink domains', which counts only pods that could have fitted in one domain, and 'Multi-node / multi-rack runs' between topology-aware and plain bin-pack.
Better locality does not always win on wait time. Topology constraints are one more thing to pack around, which is the trade-off in the Algorithms notes.""",
        "actions": [("Run topology-aware", _run(TOPO, placement="topology")),
                    ("Compare placements", _compare(TOPO, placement=True))],
    },
    {
        "title": "7 · Multi-tenant: borrowing and preemption",
        "text": """# Hierarchical quotas
Three teams have quotas of 8, 8 and 16 GPUs on a 32-GPU cluster. Queue order is fair share, so the team using least of its quota goes first.
- Borrowing: a team may use idle quota of other teams, as with a Kueue cohort.
- Preemption: when a team within its quota needs GPUs that a borrower holds, the newest borrowing jobs are evicted and requeued. Their completed work is kept, as if checkpointed.
## What to look for
- With borrowing and preemption, notes show 'borrowed quota' and the event log shows preemptions.
- Use Compare with 'Preemption on/off' to see the trade-off: preemption cuts the wait for teams under quota, at the cost of evicting borrowers.
- With 'Borrow idle quota' off, utilisation drops sharply because idle quota stays idle.""",
        "actions": [("Run with borrowing + preemption", _run(TENANT)),
                    ("Run with borrowing, no preemption", _run(TENANT, preemption=False)),
                    ("Run without borrowing", _run(TENANT, borrowing=False, preemption=False))],
    },
    {
        "title": "8 · Compare policies at scale",
        "text": """# Rank every configuration
The random mix has 60 jobs of 1 to 32 GPUs on 8 nodes. The Compare tab runs every combination of the settings you tick and ranks them on the chosen metric.
## How to read it
- The best row is highlighted green. Click a column header to rank by that metric.
- Configurations that leave jobs stuck always rank last and are flagged.
- Double-click a row to replay that configuration in the Simulation tab.
## Things to try
- Average wait vs P95 wait: greedy often has a good average and a bad tail, because big jobs starve.
- Rank by 'Useful GPU %' with 'Gang on/off' ticked: without gang, GPUs are held by pods that cannot run yet.""",
        "actions": [("Compare placement x blocking", _compare(MIX, placement=True, blocking=True))],
    },
    {
        "title": "9 · MIG partitioning (Recipe 7)",
        "text": """# Hardware slices inside one GPU
MIG splits an A100/H100 into isolated instances. There are 8 memory slices and 7 compute slices, and each profile may only start at fixed offsets:
- 7g at 0 · 4g at 0 · 3g at 0 or 4 · 2g at 0, 2 or 4 · 1g at 0 to 6
Placement is therefore a packing problem of its own.
## Try the examples
- 'Hard case': four 4g + four 3g fit on exactly 4 GPUs, because each GPU takes one 4g at offset 0 and one 3g at offset 4.
- 'Inference farm': 14 x 1g need 2 GPUs. Memory slice 7 can never hold a 1g, so each GPU tops out at 7.
- Mixed requests show how small slices can block big ones. That is why the notes say to choose a node's profile mix to match the workload mix.""",
        "actions": [("Open MIG planner (hard case)", _mig("Hard case: 4 x 4g + 4 x 3g")),
                    ("Mixed example", _mig("Mixed: 2 x 3g + 3 x 2g + 4 x 1g"))],
    },
    *LIVE_LESSONS,
    {
        "title": "18 · Next steps",
        "text": """# Build your own experiments
- Workload tab: add jobs by hand, or generate one with a seed, team names and estimate error. Save it as JSON to share or reuse.
- Change the cluster: more GPUs per node, PCIe-only topology, smaller racks.
- Command line: python main.py --cli --preset "EASY backfill" --blocking skip prints the metrics without the GUI. Run python main.py --help for every option.
- Reference: docs/algorithms.md explains every policy and metric, and docs/tutorial.md is this tutorial as a document.
## What the simulator does not model
Real network bandwidth, runtime slowdown from bad placement, elastic jobs (Pollux, Sia), heterogeneous GPU types (Gavel), MPS or time-slicing contention, and inference KV-cache memory. Results show how policies behave, not exact production numbers.""",
        "actions": [("Open Workload tab", _goto("workload"))],
    },
]


class TutorialTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master, padding=8)
        self.app = app
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        self.list = tk.Listbox(self, width=42, activestyle="none", font=("Segoe UI", 10), exportselection=False)
        for lesson in LESSONS:
            self.list.insert("end", lesson["title"])
        self.list.grid(row=0, column=0, rowspan=2, sticky="ns", padx=(0, 8))
        self.list.bind("<<ListboxSelect>>", lambda e: self.show(self.list.curselection()[0])
                       if self.list.curselection() else None)

        tf = ttk.Frame(self)
        tf.grid(row=0, column=1, sticky="nsew")
        tf.columnconfigure(0, weight=1)
        tf.rowconfigure(0, weight=1)
        self.text = tk.Text(tf, wrap="word", font=("Segoe UI", 10), padx=14, pady=10, relief="flat",
                            background="#fcfcfd", state="disabled", cursor="arrow")
        self.text.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.text.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.text.configure(yscrollcommand=sb.set)
        self.text.tag_configure("h1", font=("Segoe UI", 15, "bold"), spacing3=8)
        self.text.tag_configure("h2", font=("Segoe UI", 11, "bold"), spacing1=10, spacing3=4)
        self.text.tag_configure("p", spacing3=6)
        self.text.tag_configure("li", lmargin1=14, lmargin2=28, spacing3=3)

        self.actions = ttk.Frame(self)
        self.actions.grid(row=1, column=1, sticky="ew", pady=(8, 0))
        self.show(0)

    def _insert_image(self, rel: str) -> None:
        """Embed a screenshot, shrunk by an integer factor to fit the text width."""
        path = os.path.join(ROOT, rel)
        try:
            img = tk.PhotoImage(file=path)
        except tk.TclError:
            return
        self.text.update_idletasks()
        avail = max(self.text.winfo_width(), 600) - 50
        # Tk can only zoom/subsample by integers, so use the largest of a few ratios that fits.
        for num, den in ((1, 1), (5, 6), (3, 4), (2, 3), (1, 2), (1, 3)):
            if img.width() * num / den <= avail:
                break
        if (num, den) != (1, 1):
            img = img.zoom(num).subsample(den) if num > 1 else img.subsample(den)
        self._images.append(img)
        self.text.image_create("end", image=img, padx=4, pady=6)
        self.text.insert("end", "\n", "p")

    def show(self, i: int) -> None:
        self.index = i
        self.list.selection_clear(0, "end")
        self.list.selection_set(i)
        lesson = LESSONS[i]
        t = self.text
        t.configure(state="normal")
        t.delete("1.0", "end")
        self._images = []
        for line in lesson["text"].strip().splitlines():
            if line.startswith("!img "):
                self._insert_image(line[5:].strip())
            elif line.startswith("## "):
                t.insert("end", line[3:] + "\n", "h2")
            elif line.startswith("# "):
                t.insert("end", line[2:] + "\n", "h1")
            elif line.startswith("- "):
                t.insert("end", "•  " + line[2:] + "\n", "li")
            elif line.strip():
                t.insert("end", line + "\n", "p")
        t.configure(state="disabled")

        for w in self.actions.winfo_children():
            w.destroy()
        for label, fn in lesson["actions"]:
            if fn is None:
                continue
            ttk.Button(self.actions, text=label, command=lambda fn=fn: fn(self.app)).pack(side="left", padx=(0, 6))
        if i + 1 < len(LESSONS):
            ttk.Button(self.actions, text="Next lesson →", command=lambda: self.show(self.index + 1)).pack(side="right")
        if i > 0:
            ttk.Button(self.actions, text="← Previous", command=lambda: self.show(self.index - 1)).pack(side="right", padx=6)
