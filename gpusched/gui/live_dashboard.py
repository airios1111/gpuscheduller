"""Live control dashboard: real-time view of the agent hierarchy, GPUs, queues and parameters."""
from __future__ import annotations

import os
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from ..live.controller import LiveController, fmt_time
from ..live.env import SCENARIOS, SimEnvironment
from ..live.jobs import CLASS_COLORS, CLASS_LABELS, CLASSES
from .live_panels import (HEAT, STATUS, AlgorithmsPanel, BenchmarkPanel, EnvironmentPanel, ParamsPanel,
                          TrendsChart, WorkloadPanel, mix, ramp)

SPEEDS = {"1x (real time)": 1, "10x": 10, "60x (1 min/s)": 60, "300x (5 min/s)": 300, "900x (15 min/s)": 900}
TICK_MS = 200
GAP = 3
NODE_STATUS = {"ok": "#2e9d57", "busy": "#3b6fb6", "hot": "#e8743b", "degraded": "#d64541", "cordoned": "#8a8f98",
               "off": "#4b5563", "booting": "#8b5cf6", "link down": "#b91c1c", "upgrading": "#0ea5e9"}
SRC_COLORS = {"supervisor": "#7b3fa0", "operator": "#111111", "backend": "#c0392b", "environment": "#8a6d00",
              "node agent": "#555555"}
COLOR_MODES = ["Workload class", "Utilisation %", "Temperature °C", "Memory GB", "Priority"]


class Tooltip:
    def __init__(self, root):
        self.root, self.win = root, None

    def bind(self, widget, text: str) -> None:
        widget.bind("<Enter>", lambda e: self.show(e, text), add="+")
        widget.bind("<Leave>", lambda e: self.hide(), add="+")

    def show(self, e, text: str) -> None:
        self.hide()
        self.win = tw = tk.Toplevel(self.root)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{e.x_root + 12}+{e.y_root + 12}")
        tk.Label(tw, text=text, background="#ffffe0", relief="solid", borderwidth=1, wraplength=320,
                 justify="left", font=("Segoe UI", 8)).pack()

    def hide(self) -> None:
        if self.win:
            self.win.destroy()
            self.win = None


def shade(color: str, key: str) -> str:
    h = sum(ord(ch) * (i + 1) for i, ch in enumerate(key))
    return mix(color, "#ffffff" if h % 2 else "#000000", (h % 5) * 0.07)


class LiveDashboard(ttk.Frame):
    def __init__(self, master, scenario: str = "Steady mix"):
        super().__init__(master, padding=4)
        self.bg = ttk.Style(self).lookup("TFrame", "background") or "#f0f0f0"
        self.tooltip = Tooltip(self)
        self.env = SimEnvironment(scenario)
        self.running = False
        self.sel_job: str | None = None
        self.hover: tuple | None = None
        self.tick_n = 0
        self.last_seq = -1
        self.cells: dict = {}
        self.cell = 24

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self._toolbar()
        vpane = ttk.PanedWindow(self, orient="vertical")
        vpane.grid(row=1, column=0, sticky="nsew")
        top = ttk.PanedWindow(vpane, orient="horizontal")
        vpane.add(top, weight=3)
        bottom = ttk.Frame(vpane)
        vpane.add(bottom, weight=2)

        # Left: hierarchy + KPIs.
        left = ttk.Frame(top, width=330)
        top.add(left, weight=0)
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.hier = tk.Canvas(left, width=330, height=250, background="white", highlightthickness=1,
                              highlightbackground="#ccc")
        self.hier.grid(row=0, column=0, sticky="nsew")
        self.kpi_frame = ttk.Frame(left)
        self.kpi_frame.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.kpi_tiles: dict = {}

        # Centre: GPU map.
        centre = ttk.Frame(top)
        top.add(centre, weight=3)
        centre.columnconfigure(0, weight=1)
        centre.rowconfigure(1, weight=1)
        mbar = ttk.Frame(centre)
        mbar.grid(row=0, column=0, sticky="ew")
        ttk.Label(mbar, text="GPU map · colour by").pack(side="left")
        self.color_mode = tk.StringVar(value=COLOR_MODES[0])
        cb = ttk.Combobox(mbar, textvariable=self.color_mode, values=COLOR_MODES, state="readonly", width=16)
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self.draw_map())
        self.legend = tk.Canvas(mbar, height=18, background=self.bg, highlightthickness=0)
        self.legend.pack(side="left", padx=6, fill="x", expand=True)
        self.map = tk.Canvas(centre, background="white", highlightthickness=1, highlightbackground="#ccc")
        self.map.grid(row=1, column=0, sticky="nsew")
        self.map.bind("<Motion>", self._map_hover)
        self.map.bind("<Leave>", lambda e: self._set_hover(None))
        self.map.bind("<Button-1>", self._map_click)
        self.map.bind("<Button-3>", self._map_menu)
        self.map.bind("<Configure>", lambda e: self.draw_map())
        self.hover_lbl = ttk.Label(centre, text="Hover a GPU for live telemetry · click to select its job · "
                                                "right-click for faults, cordon and drain", foreground="#555")
        self.hover_lbl.grid(row=2, column=0, sticky="w")

        # Right: control panels.
        right = ttk.Notebook(top, width=370)
        top.add(right, weight=0)
        self.params = ParamsPanel(right, self)
        self.algos = AlgorithmsPanel(right, self)
        self.workload = WorkloadPanel(right, self)
        self.envpanel = EnvironmentPanel(right, self)
        right.add(self.params, text="Parameters")
        right.add(self.algos, text="Algorithms")
        right.add(self.workload, text="Workload")
        right.add(self.envpanel, text="Environment")
        self.right = right

        # Bottom: job controls + tables.
        bottom.columnconfigure(0, weight=1)
        bottom.rowconfigure(1, weight=1)
        self._job_bar(bottom)
        self.bnb = ttk.Notebook(bottom)
        self.bnb.grid(row=1, column=0, sticky="nsew")
        self._queues_tab()
        self._jobs_tab()
        self._log_tab()
        self.trends = TrendsChart(self.bnb, self)
        self.bnb.add(self.trends, text="  Trends  ")
        self.bench = BenchmarkPanel(self.bnb, self)
        self.bnb.add(self.bench, text="  Benchmark  ")

        self.refresh(full=True)
        self._after = self.after(TICK_MS, self._tick)
        self.bind("<Destroy>", self._on_destroy, add="+")

    def _on_destroy(self, e) -> None:
        if e.widget is self and getattr(self, "_after", None):
            try:
                self.after_cancel(self._after)
            except tk.TclError:
                pass
            self._after = None

    # ------------------------------------------------------------------ navigation (used by the tutorial)
    def show_panel(self, name: str) -> None:
        panels = {"params": self.params, "algorithms": self.algos, "workload": self.workload, "environment": self.envpanel}
        self.right.select(panels[name])

    def show_bottom(self, name: str) -> None:
        tabs = dict(zip(("queues", "jobs", "log", "trends", "bench"), self.bnb.tabs()))
        self.bnb.select(tabs[name])
        self.refresh(full=True)
        if name == "trends":
            self.update_idletasks()
            self.trends.draw()

    def set_running(self, on: bool) -> None:
        if self.running != on:
            self.toggle_run()

    # ------------------------------------------------------------------ properties
    @property
    def ctrl(self) -> LiveController:
        return self.env.ctrl

    def tip(self, widget, text: str) -> None:
        self.tooltip.bind(widget, text)

    def flash(self, text: str, bad: bool = False) -> None:
        self.msg.configure(text=text, foreground="#b00020" if bad else "#1d6b35")

    # ------------------------------------------------------------------ toolbar
    def _toolbar(self) -> None:
        bar = ttk.Frame(self)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        self.run_btn = ttk.Button(bar, text="▶ Run", width=9, command=self.toggle_run)
        self.run_btn.pack(side="left")
        b = ttk.Button(bar, text="Step 1 min", command=lambda: self._advance(60))
        b.pack(side="left", padx=2)
        self.tip(b, "Advance the simulated clock by one minute")
        ttk.Label(bar, text=" Speed").pack(side="left")
        self.speed = tk.StringVar(value="60x (1 min/s)")
        ttk.Combobox(bar, textvariable=self.speed, values=list(SPEEDS), state="readonly", width=14).pack(side="left", padx=2)
        self.clock = tk.Label(bar, text="00:00:00", font=("Consolas", 15, "bold"), bg=self.bg)
        self.clock.pack(side="left", padx=10)
        self.health = tk.Label(bar, text=" HEALTH ", font=("Segoe UI", 9, "bold"), fg="white", bg=STATUS["ok"], padx=6)
        self.health.pack(side="left")
        self.tip(self.health, "Supervisor health: green = all targets met, amber = one target missed, red = several")
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=8)
        for text, cmd, tip in (("⏱ Timestamp", self.do_timestamp, "Mark this moment (shown on Trends and in the log)"),
                               ("💾 Dump state", self.do_dump, "Write the complete state to a JSON file (dumps/)"),
                               ("📂 Restore", self.do_restore, "Load a dump and continue from it"),
                               ("⟲ Reset", self.do_reset, "Restart the selected scenario from t=0")):
            b = ttk.Button(bar, text=text, command=cmd)
            b.pack(side="left", padx=2)
            self.tip(b, tip)
        ttk.Label(bar, text="  Scenario").pack(side="left")
        self.scenario = tk.StringVar(value=self.env.scenario.name)
        cb = ttk.Combobox(bar, textvariable=self.scenario, values=list(SCENARIOS), state="readonly", width=18)
        cb.pack(side="left", padx=2)
        cb.bind("<<ComboboxSelected>>", lambda e: self.do_reset())
        self.scenario_tip = ttk.Label(bar, text="ⓘ", foreground="#1f5fbf", cursor="question_arrow")
        self.scenario_tip.pack(side="left")
        self.tip(self.scenario_tip, "Pick a scenario to restart with it. Hover here after loading to read what it shows.")

    def _job_bar(self, parent) -> None:
        bar = ttk.Frame(parent)
        bar.grid(row=0, column=0, sticky="ew", pady=(4, 2))
        self.sel_lbl = tk.Label(bar, text="No job selected", font=("Segoe UI", 9, "bold"), width=34, anchor="w", bg=self.bg)
        self.sel_lbl.pack(side="left")
        buttons = (("⏸ Interrupt", lambda j: self.ctrl.interrupt(j), "Suspend: save progress, free the GPUs, keep the job on hold"),
                   ("▶ Resume", lambda j: self.ctrl.resume(j), "Put a suspended job back in its queue"),
                   ("✖ Kill", self._kill, "Terminate the job; its progress is lost"),
                   ("💾 Checkpoint", lambda j: self.ctrl.checkpoint(j), "Preserve progress now (the job pauses while the checkpoint is written)"),
                   ("🛡 Protect", lambda j: self.ctrl.protect(j), "Toggle protection from preemption"),
                   ("⚡ Allocate now", lambda j: self.ctrl.allocate_now(j), "Start a queued/suspended job now if it fits, ignoring shares and headroom"),
                   ("⚡ Allocate + preempt", lambda j: self.ctrl.allocate_now(j, preempt=True), "Start it now, preempting lower-priority unprotected jobs if needed"))
        for text, fn, tip in buttons:
            b = ttk.Button(bar, text=text, command=lambda fn=fn: self._job_cmd(fn))
            b.pack(side="left", padx=1)
            self.tip(b, tip)
        ttk.Label(bar, text="  Priority").pack(side="left")
        self.prio = tk.IntVar(value=50)
        ttk.Spinbox(bar, from_=0, to=100, textvariable=self.prio, width=5).pack(side="left")
        ttk.Button(bar, text="Set", width=4, command=lambda: self._job_cmd(lambda j: self.ctrl.set_priority(j, self.prio.get()))).pack(side="left")
        ttk.Button(bar, text="+10", width=4, command=lambda: self._bump(10)).pack(side="left")
        ttk.Button(bar, text="−10", width=4, command=lambda: self._bump(-10)).pack(side="left")
        self.msg = ttk.Label(bar, text="", foreground="#1d6b35")
        self.msg.pack(side="left", padx=8)

    # ------------------------------------------------------------------ bottom tabs
    def _tree(self, parent, cols, widths, height=8):
        frame = ttk.Frame(parent)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        tree = ttk.Treeview(frame, columns=cols, show="headings", height=height, selectmode="browse")
        for c, w in zip(cols, widths):
            tree.heading(c, text=c)
            tree.column(c, width=w, anchor="w" if w > 90 else "center", stretch=w > 150)
        sb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        tree.bind("<<TreeviewSelect>>", lambda e, t=tree: self._tree_select(t))
        for name, color in (("warn", "#fff4d6"), ("bad", "#fde2e1"), ("sel", "#dbe9ff")):
            tree.tag_configure(name, background=color)
        for cls in CLASSES:
            tree.tag_configure(cls, foreground=mix(CLASS_COLORS[cls], "#000000", 0.35))
        return frame, tree

    def _queues_tab(self) -> None:
        tab = ttk.Frame(self.bnb)
        self.bnb.add(tab, text="  Queues  ")
        self.qtrees = {}
        cols = ("Job", "GPUs", "Prio", "Wait", "Est.", "Why waiting")
        for i, cls in enumerate(CLASSES):
            tab.columnconfigure(i, weight=1)
            tab.rowconfigure(1, weight=1)
            head = tk.Label(tab, text="", fg="white", bg=CLASS_COLORS[cls], font=("Segoe UI", 9, "bold"), anchor="w", padx=6)
            head.grid(row=0, column=i, sticky="ew", padx=2)
            f, t = self._tree(tab, cols, (60, 42, 42, 60, 52, 230))
            f.grid(row=1, column=i, sticky="nsew", padx=2)
            self.qtrees[cls] = (head, t)

    def _jobs_tab(self) -> None:
        tab = ttk.Frame(self.bnb)
        self.bnb.add(tab, text="  Jobs  ")
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)
        bar = ttk.Frame(tab)
        bar.grid(row=0, column=0, sticky="ew")
        ttk.Label(bar, text="Show").pack(side="left")
        self.job_filter = tk.StringVar(value="running + suspended")
        cb = ttk.Combobox(bar, textvariable=self.job_filter, state="readonly", width=22,
                          values=["running + suspended", "running", "suspended", "queued", "done", "killed", "all"])
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self.refresh_jobs())
        cols = ("Job", "Class", "State", "GPUs", "Placement", "Progress", "Speed", "Ckpt age", "Prio", "Flags", "Note")
        f, self.jobs_tree = self._tree(tab, cols, (60, 80, 80, 42, 160, 70, 50, 65, 42, 60, 260))
        f.grid(row=1, column=0, sticky="nsew")

    def _log_tab(self) -> None:
        tab = ttk.Frame(self.bnb)
        self.bnb.add(tab, text="  Agent decisions & events  ")
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)
        bar = ttk.Frame(tab)
        bar.grid(row=0, column=0, sticky="ew")
        self.log_decisions = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Decisions only (supervisor, node agents, operator, faults)",
                        variable=self.log_decisions, command=self._reload_log).pack(side="left")
        cols = ("Time", "Source", "Kind", "Message")
        f, self.log_tree = self._tree(tab, cols, (70, 170, 80, 900))
        f.grid(row=1, column=0, sticky="nsew")
        for src, color in SRC_COLORS.items():
            self.log_tree.tag_configure(src, foreground=color)
        self.log_tree.tag_configure("decision", font=("Segoe UI", 9, "bold"))

    # ------------------------------------------------------------------ clock
    def toggle_run(self) -> None:
        self.running = not self.running
        self.run_btn.configure(text="⏸ Pause" if self.running else "▶ Run")

    def _advance(self, dt: float) -> None:
        self.env.step(dt)
        self.refresh()

    def _tick(self) -> None:
        try:
            if self.running:
                self.env.step(SPEEDS[self.speed.get()] * TICK_MS / 1000.0)
                self.tick_n += 1
                self.refresh(full=self.tick_n % 3 == 0)
        finally:
            if getattr(self, "_after", None):
                self._after = self.after(TICK_MS, self._tick)

    # ------------------------------------------------------------------ operator actions
    def do_timestamp(self) -> None:
        note = simpledialog.askstring("Timestamp", "Note for this moment (optional):", parent=self)
        if note is None:
            return
        m = self.ctrl.timestamp(note)
        self.flash(f"⏱ marked {fmt_time(m['t'])} — {m['note']}")
        self.refresh(full=True)

    def do_dump(self) -> None:
        path = self.ctrl.dump()
        self.flash(f"💾 state written to {os.path.abspath(path)}")
        self.refresh(full=True)

    def do_restore(self) -> None:
        path = filedialog.askopenfilename(parent=self, title="Restore a dump", initialdir=os.path.abspath("dumps"),
                                          filetypes=[("Live dump", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.env.ctrl = LiveController.restore(path)
            self.env._script = []
        except (OSError, ValueError, KeyError) as e:
            messagebox.showerror("Cannot restore", str(e), parent=self)
            return
        self._rebuild()
        self.flash(f"📂 restored {os.path.basename(path)} at {fmt_time(self.ctrl.now)}")

    def do_reset(self) -> None:
        self.env = SimEnvironment(self.scenario.get())
        self._rebuild()
        self.tooltip.hide()
        self.tip(self.scenario_tip, self.env.scenario.description)
        self.flash(f"⟲ scenario '{self.env.scenario.name}' loaded — press ▶ Run")

    def _rebuild(self) -> None:
        self.sel_job, self.last_seq = None, -1
        self.log_tree.delete(*self.log_tree.get_children())
        for p in (self.params, self.algos, self.workload, self.envpanel):
            p.build()
        self.refresh(full=True)

    def _job_cmd(self, fn) -> None:
        if not self.sel_job:
            self.flash("select a job first (click it in a table or on the GPU map)", bad=True)
            return
        try:
            msg = fn(self.sel_job)
        except KeyError as e:
            msg = str(e)
        bad = any(w in str(msg) for w in ("not", "only", "already", "does"))
        self.flash(str(msg), bad=bad)
        self.ctrl.advance(0.001)  # let the scheduler react immediately
        self.refresh(full=True)

    def _kill(self, job_id: str) -> str:
        if not messagebox.askyesno("Kill job", f"Kill {job_id}? Its progress will be lost.", parent=self):
            return "kill cancelled"
        return self.ctrl.kill(job_id)

    def _bump(self, d: int) -> None:
        if self.sel_job and self.sel_job in self.ctrl.jobs:
            self.prio.set(self.ctrl.jobs[self.sel_job].priority + d)
            self._job_cmd(lambda j: self.ctrl.set_priority(j, self.prio.get()))

    def select_job(self, job_id: str | None) -> None:
        self.sel_job = job_id
        if job_id and job_id in self.ctrl.jobs:
            self.prio.set(self.ctrl.jobs[job_id].priority)
        self.refresh_selection()
        self.draw_map()

    def _tree_select(self, tree) -> None:
        sel = tree.selection()
        if sel and sel[0] != self.sel_job and sel[0] in self.ctrl.jobs:
            self.select_job(sel[0])

    # ------------------------------------------------------------------ refresh
    def refresh(self, full: bool = False) -> None:
        c = self.ctrl
        self.clock.configure(text=f"t = {fmt_time(c.now)}")
        h = c.sup.health
        self.health.configure(bg=STATUS[h], text={"ok": " ALL TARGETS MET ", "warn": " 1 TARGET MISSED ",
                                                  "bad": " TARGETS MISSED "}[h])
        self.draw_map()
        self.draw_hierarchy()
        self.params.refresh()
        self.refresh_selection()
        self.refresh_log()
        if full:
            self.draw_kpis()
            self.refresh_queues()
            self.refresh_jobs()
            if self.bnb.select() == str(self.trends):
                self.trends.draw()

    def refresh_selection(self) -> None:
        j = self.ctrl.jobs.get(self.sel_job) if self.sel_job else None
        if not j:
            self.sel_lbl.configure(text="No job selected", fg="#555")
            return
        pct = f"{100 * j.progress / j.work:.0f}%"
        flags = (" 🛡" if j.protected else "") + (" 💾" if j.checkpointing(self.ctrl.now) else "")
        self.sel_lbl.configure(text=f"{j.id} · {CLASS_LABELS[j.cls]} · {j.state} · {pct}{flags}",
                               fg=mix(CLASS_COLORS[j.cls], "#000000", 0.3))

    def draw_kpis(self) -> None:
        k = self.ctrl.kpis()
        t = self.ctrl.sup.targets

        def lvl(ok: bool, near: bool) -> str:
            return "ok" if ok else ("warn" if near else "bad")

        tiles = [
            ("GPU utilisation", f"{k['util_now']:.0f}%", f"avg {k['util']:.0f}% · target ≥{t['util']:.0f}%",
             lvl(k["util"] >= t["util"] or k["queued_gpus"] == 0, k["util"] >= t["util"] - 15)),
            ("Interactive p95 wait", f"{k['interactive_p95']:.0f}s", f"target ≤{t['interactive_p95']:.0f}s",
             lvl(k["interactive_p95"] <= t["interactive_p95"], k["interactive_p95"] <= 2 * t["interactive_p95"])),
            ("Batch avg wait", f"{k['batch_wait'] / 60:.1f}m", f"{k['queued']['batch']} queued", "ok" if k["batch_wait"] < 1800 else "warn"),
            ("Long max wait", f"{k['long_wait'] / 60:.0f}m", f"target ≤{t['long_wait'] / 60:.0f}m",
             lvl(k["long_wait"] <= t["long_wait"], k["long_wait"] <= 1.5 * t["long_wait"])),
            ("Preemptions / h", f"{k['preempt_per_h']:.1f}", f"target ≤{t['preempt_per_h']:.0f}",
             lvl(k["preempt_per_h"] <= t["preempt_per_h"], k["preempt_per_h"] <= 2 * t["preempt_per_h"])),
            ("Lost work", f"{k['lost_gpu_h']:.1f}", "GPU-hours", "ok" if k["lost_gpu_h"] < 5 else "warn"),
            ("Fragmentation", f"{k['fragmentation']:.0f}%", "free GPUs on part-used nodes", "ok" if k["fragmentation"] < 50 else "warn"),
            ("Jobs done", f"{sum(k['done'].values())}", " · ".join(f"{c[0].upper()}{k['done'][c]}" for c in CLASSES), "ok"),
        ]
        if not self.kpi_tiles:
            for i, (name, *_r) in enumerate(tiles):
                f = tk.Frame(self.kpi_frame, bg="#ffffff", highlightthickness=2, highlightbackground="#ccc")
                f.grid(row=i // 2, column=i % 2, sticky="ew", padx=2, pady=2)
                self.kpi_frame.columnconfigure(i % 2, weight=1)
                a = tk.Label(f, text=name, bg="#ffffff", fg="#555", font=("Segoe UI", 8))
                b = tk.Label(f, text="", bg="#ffffff", font=("Segoe UI", 14, "bold"))
                cc = tk.Label(f, text="", bg="#ffffff", fg="#777", font=("Segoe UI", 7))
                a.pack(anchor="w", padx=4)
                b.pack(anchor="w", padx=4)
                cc.pack(anchor="w", padx=4)
                self.kpi_tiles[name] = (f, b, cc)
        for name, value, sub, level in tiles:
            f, b, cc = self.kpi_tiles[name]
            f.configure(highlightbackground=STATUS[level])
            b.configure(text=value, fg=STATUS[level] if level != "ok" else "#222")
            cc.configure(text=sub)

    # ------------------------------------------------------------------ hierarchy
    def draw_hierarchy(self) -> None:
        cv, c = self.hier, self.ctrl
        cv.delete("all")
        w = max(cv.winfo_width(), 320)
        sup = c.sup
        # Supervisor.
        cv.create_rectangle(10, 8, w - 10, 64, fill=mix(STATUS[sup.health], "#ffffff", 0.82), outline=STATUS[sup.health], width=2)
        cv.create_text(18, 16, anchor="nw", text="Supervisor · feedback loop " + ("(autopilot)" if sup.autopilot else "(manual)"),
                       font=("Segoe UI", 9, "bold"))
        cv.create_text(18, 34, anchor="nw", width=w - 36, text=sup.last_decision, font=("Segoe UI", 8), fill="#333")
        # Class agents.
        ent = sup.entitlement(c)
        bw = (w - 20 - 12) / 3
        for i, cls in enumerate(CLASSES):
            x0 = 10 + i * (bw + 6)
            y0 = 92
            cv.create_line(w / 2, 64, x0 + bw / 2, y0, fill="#999")
            col = CLASS_COLORS[cls]
            cv.create_rectangle(x0, y0, x0 + bw, y0 + 78, fill=mix(col, "#ffffff", 0.85), outline=col, width=2)
            a = c.agents[cls]
            used, q = c.usage(cls), len(c.queued(cls))
            cv.create_text(x0 + 5, y0 + 4, anchor="nw", text=CLASS_LABELS[cls], font=("Segoe UI", 8, "bold"), fill=col)
            cv.create_text(x0 + 5, y0 + 20, anchor="nw", font=("Segoe UI", 7), fill="#333",
                           text=f"{a.queue_policy} · {a.placement}{' · opt' if a.optimizer else ''}")
            cv.create_text(x0 + 5, y0 + 34, anchor="nw", font=("Segoe UI", 8), text=f"queue {q} · {used} GPUs")
            # usage vs entitlement bar
            bx0, bx1, by = x0 + 5, x0 + bw - 5, y0 + 54
            total = max(1, c.cfg.total_gpus)
            cv.create_rectangle(bx0, by, bx1, by + 10, fill="#eee", outline="")
            cv.create_rectangle(bx0, by, bx0 + (bx1 - bx0) * min(1, used / total), by + 10, fill=col, outline="")
            ex = bx0 + (bx1 - bx0) * min(1, ent[cls] / total)
            cv.create_line(ex, by - 3, ex, by + 13, fill="#000", width=2)
            cv.create_text(x0 + 5, y0 + 66, anchor="nw", font=("Segoe UI", 7), fill="#555",
                           text=f"share {ent[cls]:.0f} GPUs" + (" · borrowing" if used > ent[cls] + 1e-9 else ""))
        # Node agents.
        n = len(c.node_agents)
        y0 = 196
        cw = min(36, (w - 20) / max(1, n) - 4)
        cv.create_text(10, y0 - 12, anchor="w", text="Node agents", font=("Segoe UI", 8, "bold"), fill="#444")
        for i, na in enumerate(c.node_agents):
            x0 = 10 + i * (cw + 4)
            cv.create_rectangle(x0, y0, x0 + cw, y0 + 26, fill=NODE_STATUS[na.status], outline="")
            cv.create_text(x0 + cw / 2, y0 + 13, text=f"n{i}", fill="white", font=("Segoe UI", 8, "bold"))
        x = 10
        for k, col in NODE_STATUS.items():
            cv.create_rectangle(x, y0 + 36, x + 9, y0 + 45, fill=col, outline="")
            cv.create_text(x + 12, y0 + 40, anchor="w", text=k, font=("Segoe UI", 7), fill="#555")
            x += 18 + 6 * len(k)

    # ------------------------------------------------------------------ GPU map
    def _node_geom(self):
        """Choose node columns and a cell size that fill the canvas."""
        specs = self.ctrl.cluster.specs
        n, gpn = len(specs), specs[0].gpus
        per_row = 4 if gpn % 4 == 0 and gpn > 4 else min(gpn, 8)
        grid_rows = (gpn + per_row - 1) // per_row
        W, H = max(self.map.winfo_width(), 300), max(self.map.winfo_height(), 200)
        best = (0, 1)
        for cols in range(1, n + 1):
            rows = (n + cols - 1) // cols
            cw = ((W - 10) / cols - 10 - 16) / per_row - GAP
            ch = ((H - 10) / rows - 10 - 30) / grid_rows - GAP
            cell = min(cw, ch)
            if cell > best[0]:
                best = (cell, cols)
        self.cell = int(max(14, min(46, best[0])))
        cols = best[1]
        nw = per_row * (self.cell + GAP) + 16
        nh = grid_rows * (self.cell + GAP) + 30
        return per_row, nw, nh, cols

    def draw_map(self) -> None:
        cv, c = self.map, self.ctrl
        cv.delete("all")
        self.cells = {}
        mode = self.color_mode.get()
        per_row, nw, nh, cols = self._node_geom()
        now = c.now
        sel = self.sel_job
        for n, spec in enumerate(c.cluster.specs):
            x0 = 10 + (n % cols) * (nw + 10)
            y0 = 10 + (n // cols) * (nh + 10)
            na = c.node_agents[n]
            stat = NODE_STATUS[na.status]
            cv.create_rectangle(x0, y0, x0 + nw, y0 + nh, outline=stat, width=2,
                                fill="#f4f4f4" if n in c.cordoned else "white")
            used = sum(1 for o in c.cluster.owner[n] if o is not None)
            cv.create_text(x0 + 6, y0 + 4, anchor="nw", font=("Segoe UI", 8, "bold"),
                           text=f"n{n} · rack {spec.rack} · {used}/{spec.gpus}" + (" · CORDONED" if n in c.cordoned else ""),
                           fill=stat if na.status != "ok" else "#333")
            for g in range(spec.gpus):
                gx = x0 + 8 + (g % per_row) * (self.cell + GAP)
                gy = y0 + 22 + (g // per_row) * (self.cell + GAP)
                owner = c.cluster.owner[n][g]
                tel = c.backend.telemetry(n, g)
                job = c.jobs.get(owner) if owner else None
                if mode == "Workload class":
                    fill = shade(CLASS_COLORS[job.cls], job.id) if job else "#eceff3"
                elif mode == "Utilisation %":
                    fill = ramp(tel["util"], 0, 100)
                elif mode == "Temperature °C":
                    fill = ramp(tel["temp_c"], 30, 90, HEAT)
                elif mode == "Memory GB":
                    fill = ramp(tel["mem_gb"], 0, 80, ("#f7f4f9", "#c994c7", "#ce1256", "#67001f"))
                else:
                    fill = ramp(job.priority, 0, 100, ("#f7fcf5", "#74c476", "#006d2c")) if job else "#eceff3"
                outline, width = "#c3c8ce", 1
                if job and job.id == sel:
                    outline, width = "#000000", 3
                cv.create_rectangle(gx, gy, gx + self.cell, gy + self.cell, fill=fill, outline=outline, width=width)
                if tel["fault"]:
                    cv.create_line(gx + 4, gy + 4, gx + self.cell - 4, gy + self.cell - 4, fill="#d64541", width=3)
                    cv.create_line(gx + 4, gy + self.cell - 4, gx + self.cell - 4, gy + 4, fill="#d64541", width=3)
                elif tel["slow"] < 1.0:
                    cv.create_text(gx + self.cell / 2, gy + self.cell / 2, text="🐢", font=("Segoe UI", 9))
                if job and job.checkpointing(now):
                    cv.create_line(gx, gy + self.cell, gx + self.cell, gy, fill="white", width=3)
                if job and job.protected:
                    cv.create_oval(gx + self.cell - 8, gy + 2, gx + self.cell - 2, gy + 8, fill="#f1c40f", outline="")
                self.cells[(n, g)] = (gx, gy)
            # NVLink domains (dashed)
            if len(spec.domains) > 1:
                for dom in spec.domains:
                    xs = [x0 + 8 + (g % per_row) * (self.cell + GAP) for g in dom]
                    ys = [y0 + 22 + (g // per_row) * (self.cell + GAP) for g in dom]
                    cv.create_rectangle(min(xs) - 2, min(ys) - 2, max(xs) + self.cell + 2, max(ys) + self.cell + 2,
                                        outline="#9aa5b1", dash=(2, 2))
        self._draw_legend(mode)

    def _draw_legend(self, mode: str) -> None:
        lg = self.legend
        lg.delete("all")
        x = 2
        if mode == "Workload class":
            items = [(CLASS_COLORS[c], CLASS_LABELS[c]) for c in CLASSES] + [("#eceff3", "free")]
            for col, label in items:
                lg.create_rectangle(x, 4, x + 12, 16, fill=col, outline="#aaa")
                lg.create_text(x + 16, 10, anchor="w", text=label, font=("Segoe UI", 8))
                x += 24 + len(label) * 6
            lg.create_text(x, 10, anchor="w", font=("Segoe UI", 8),
                           text="╱ checkpoint  ● protected  ✕ fault  🐢 slow  ┆ NVLink")
        else:
            lo, hi, stops = {"Utilisation %": (0, 100, None), "Temperature °C": (30, 90, HEAT),
                             "Memory GB": (0, 80, ("#f7f4f9", "#c994c7", "#ce1256", "#67001f")),
                             "Priority": (0, 100, ("#f7fcf5", "#74c476", "#006d2c"))}[mode]
            lg.create_text(x, 10, anchor="w", text=f"{lo}", font=("Segoe UI", 8))
            for i in range(40):
                v = lo + (hi - lo) * i / 39
                col = ramp(v, lo, hi, stops) if stops else ramp(v, lo, hi)
                lg.create_rectangle(x + 20 + i * 5, 4, x + 25 + i * 5, 16, fill=col, outline="")
            lg.create_text(x + 226, 10, anchor="w", text=f"{hi} {mode.split()[-1]}", font=("Segoe UI", 8))

    def _cell_at(self, x, y):
        for key, (gx, gy) in self.cells.items():
            if gx <= x <= gx + self.cell and gy <= y <= gy + self.cell:
                return key
        return None

    def _set_hover(self, key) -> None:
        self.hover = key
        if key is None:
            return
        n, g = key
        c = self.ctrl
        t = c.backend.telemetry(n, g)
        owner = c.cluster.owner[n][g]
        job = c.jobs.get(owner) if owner else None
        who = (f"{job.id} ({CLASS_LABELS[job.cls]}, prio {job.priority}, {100 * job.progress / job.work:.0f}% done, "
               f"speed {job.speed:.2f})") if job else "free"
        state = "FAULT" if t["fault"] else ("throttled" if t["slow"] < 1 else "healthy")
        self.hover_lbl.configure(text=f"n{n}/gpu{g} · {who} · util {t['util']:.0f}% · {t['mem_gb']:.0f} GB · "
                                      f"{t['temp_c']:.0f}°C · {t['power_w']:.0f} W · {state}")

    def _map_hover(self, e) -> None:
        self._set_hover(self._cell_at(e.x, e.y))

    def _map_click(self, e) -> None:
        key = self._cell_at(e.x, e.y)
        if key:
            owner = self.ctrl.cluster.owner[key[0]][key[1]]
            self.select_job(owner if owner in self.ctrl.jobs else None)

    def _map_menu(self, e) -> None:
        key = self._cell_at(e.x, e.y)
        if not key:
            return
        n, g = key
        c = self.ctrl
        m = tk.Menu(self, tearoff=0)
        t = c.backend.telemetry(n, g)
        if t["fault"]:
            m.add_command(label=f"Repair GPU n{n}/{g}", command=lambda: self._env(lambda: c.backend.repair(n, g), f"n{n}/{g} repaired"))
        else:
            m.add_command(label=f"Inject fault on GPU n{n}/{g}", command=lambda: self._env(lambda: c.inject_fault(n, g), f"fault injected on n{n}/{g}"))
        if t["slow"] < 1:
            m.add_command(label="Restore full speed", command=lambda: self._env(lambda: c.backend.set_slow(n, g, 1.0), f"n{n}/{g} at full speed"))
        else:
            m.add_command(label="Throttle to 50% (straggler)", command=lambda: self._env(lambda: c.backend.set_slow(n, g, 0.5), f"n{n}/{g} throttled"))
        m.add_separator()
        if n in c.cordoned:
            m.add_command(label=f"Uncordon node n{n}", command=lambda: self._env(lambda: c.cordon(n, False), f"n{n} uncordoned"))
        else:
            m.add_command(label=f"Cordon node n{n} (no new jobs)", command=lambda: self._env(lambda: c.cordon(n, True), f"n{n} cordoned"))
            m.add_command(label=f"Drain node n{n} (requeue its jobs)", command=lambda: self._env(lambda: c.drain(n), None))
        m.tk_popup(e.x_root, e.y_root)

    def _env(self, fn, msg) -> None:
        out = fn()
        self.flash(msg or str(out))
        self.ctrl._dirty = True
        self.ctrl.advance(0.001)
        self.refresh(full=True)

    # ------------------------------------------------------------------ tables
    def _fill(self, tree, rows) -> None:
        """rows: list of (iid, values, tags). Keeps scroll position and selection."""
        y = tree.yview()[0]
        tree.delete(*tree.get_children())
        for iid, values, tags in rows:
            tree.insert("", "end", iid=iid, values=values, tags=tags)
        if self.sel_job and tree.exists(self.sel_job):
            tree.selection_set(self.sel_job)
        tree.yview_moveto(y)

    def refresh_queues(self) -> None:
        c = self.ctrl
        now, tgt = c.now, c.sup.targets
        limit = {"interactive": tgt["interactive_p95"], "batch": 1800.0, "long": tgt["long_wait"]}
        from ..live.algorithms import eff_priority
        for cls in CLASSES:
            head, tree = self.qtrees[cls]
            q = c.agents[cls].queue(c)
            head.configure(text=f" {CLASS_LABELS[cls]} queue — {len(q)} waiting · {c.agents[cls].queue_policy} order")
            rows = []
            for j in q[:200]:
                w = j.wait(now)
                tag = "bad" if w > limit[cls] else ("warn" if w > limit[cls] / 2 else "")
                rows.append((j.id, (j.id, j.total_gpus, f"{eff_priority(j, now, c.sup.p('aging')):.0f}",
                                    fmt_time(w)[3:] if w < 3600 else fmt_time(w), f"{j.estimate / 60:.0f}m",
                                    j.note or "waiting for the next scheduling pass"), (cls, tag) if tag else (cls,)))
            self._fill(tree, rows)

    def refresh_jobs(self) -> None:
        c, f = self.ctrl, self.job_filter.get()
        states = {"running + suspended": ("running", "suspended"), "all": None}.get(f, (f,))
        jobs = [j for j in c.jobs.values() if states is None or j.state in states]
        order = {"suspended": 0, "running": 1, "queued": 2}
        jobs.sort(key=lambda j: (order.get(j.state, 3), j.cls, j.id))
        rows = []
        for j in jobs[-400:]:
            where = " ".join(f"n{n}:{len(g)}" for n, g in j.placement)
            ck = fmt_time(c.now - j.last_ckpt)[3:] if j.state == "running" and j.cls == "long" else ""
            flags = ("🛡" if j.protected else "") + ("💾" if j.checkpointing(c.now) else "") + (f"↺{j.preemptions}" if j.preemptions else "")
            tag = "warn" if j.state == "suspended" else ""
            rows.append((j.id, (j.id, CLASS_LABELS[j.cls], j.state, j.total_gpus, where,
                                f"{100 * j.progress / j.work:.0f}%", f"{j.speed:.2f}" if j.state == "running" else "",
                                ck, j.priority, flags, j.note), (j.cls, tag) if tag else (j.cls,)))
        self._fill(self.jobs_tree, rows)

    def refresh_log(self) -> None:
        events = self.ctrl.events
        if not events:
            return
        new = [e for e in events if e.get("seq", -1) > self.last_seq]
        if not new:
            return
        only = self.log_decisions.get()
        if only:
            new = [e for e in new if e["src"].startswith(("supervisor", "node agent", "operator"))
                   or e["kind"] in ("fault", "repair", "timestamp")]
        self.last_seq = events[-1]["seq"]
        for e in new[-800:]:  # after a long fast-forward, only the newest entries matter
            self.last_seq = e["seq"]
            src = e["src"]
            decision = src.startswith(("supervisor", "node agent", "operator")) or e["kind"] in ("fault", "repair", "timestamp")
            if only and not decision:
                continue
            key = next((k for k in SRC_COLORS if src.startswith(k)), "")
            tags = tuple(t for t in (key, "decision" if decision else "") if t)
            self.log_tree.insert("", 0, values=(fmt_time(e["t"]), src, e["kind"], e["msg"]), tags=tags)
        kids = self.log_tree.get_children()
        if len(kids) > 1500:
            self.log_tree.delete(*kids[1500:])

    def _reload_log(self) -> None:
        self.log_tree.delete(*self.log_tree.get_children())
        self.last_seq = -1
        self.refresh_log()


class LiveWindow(tk.Tk):
    """Stand-alone window: python main.py --live"""

    def __init__(self, scenario: str = "Steady mix"):
        super().__init__()
        self.title("GPU Allocation Control — live agent dashboard (simulated backend)")
        self.geometry("1600x980")
        self.minsize(1200, 760)
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Treeview", rowheight=20)
        self.dash = LiveDashboard(self, scenario)
        self.dash.pack(fill="both", expand=True)
        self.bind("<space>", lambda e: None if isinstance(e.widget, (tk.Entry, ttk.Entry, ttk.Spinbox))
                  else self.dash.toggle_run())


def main(scenario: str = "Steady mix") -> None:
    LiveWindow(scenario).mainloop()
