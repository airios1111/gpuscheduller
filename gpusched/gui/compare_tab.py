"""Compare tab: run the current workload under many scheduler configurations."""
from __future__ import annotations

import itertools
import math
import tkinter as tk
from dataclasses import replace
from tkinter import messagebox, ttk

from ..placement import PLACEMENTS
from ..simulator import BLOCKING_MODES, LOWER_IS_BETTER, NUMERIC_METRICS, QUEUE_ORDERS, simulate
from .common import fmt, inverse

TABLE_METRICS = ["Jobs completed", "Makespan", "Avg wait", "P95 wait", "Avg JCT", "GPU allocation %",
                 "Useful GPU %", "Jobs blocked by fragmentation", "Preemptions", "Stuck (deadlock/starved)"]


class CompareTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master, padding=8)
        self.app = app
        self.rows = []  # (sched, metrics)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)
        self.rowconfigure(3, weight=1)

        opts = ttk.LabelFrame(self, text="Vary these settings (everything else comes from the left panel)", padding=6)
        opts.grid(row=0, column=0, sticky="ew")
        self.vary = {
            "placement": tk.BooleanVar(value=True),
            "blocking": tk.BooleanVar(value=True),
            "order": tk.BooleanVar(value=False),
            "gang": tk.BooleanVar(value=False),
            "preemption": tk.BooleanVar(value=False),
        }
        labels = {"placement": "Placement policy", "blocking": "Blocking / backfill", "order": "Queue order",
                  "gang": "Gang on/off", "preemption": "Preemption on/off (needs quotas)"}
        for i, (k, v) in enumerate(self.vary.items()):
            ttk.Checkbutton(opts, text=labels[k], variable=v).grid(row=0, column=i, sticky="w", padx=(0, 12))
        ttk.Button(opts, text="Run comparison", command=self.run).grid(row=0, column=len(self.vary), padx=8)
        self.progress = ttk.Progressbar(opts, length=160, mode="determinate")
        self.progress.grid(row=0, column=len(self.vary) + 1)

        bar = ttk.Frame(self)
        bar.grid(row=1, column=0, sticky="ew", pady=(8, 2))
        ttk.Label(bar, text="Chart metric:").pack(side="left")
        self.metric = tk.StringVar(value="Avg wait")
        cb = ttk.Combobox(bar, textvariable=self.metric, values=NUMERIC_METRICS, state="readonly", width=30)
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: (self._sort_rows(), self._fill(), self._draw_chart()))
        ttk.Label(bar, text="Double-click a row to open that configuration in the Simulation tab.",
                  foreground="#555").pack(side="right")

        tf = ttk.Frame(self)
        tf.grid(row=2, column=0, sticky="nsew")
        tf.columnconfigure(0, weight=1)
        tf.rowconfigure(0, weight=1)
        cols = ["config"] + TABLE_METRICS
        self.tree = ttk.Treeview(tf, columns=cols, show="headings")
        self.tree.heading("config", text="Configuration")
        self.tree.column("config", width=380, anchor="w")
        for m in TABLE_METRICS:
            self.tree.heading(m, text=m, command=lambda m=m: self._sort_by(m))
            self.tree.column(m, width=86, anchor="e")
        self.tree.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.tag_configure("best", background="#e3f4e1")
        self.tree.bind("<Double-1>", self._open)

        self.chart = tk.Canvas(self, background="white", highlightthickness=1, highlightbackground="#ccc")
        self.chart.grid(row=3, column=0, sticky="nsew", pady=(6, 0))
        self.chart.bind("<Configure>", lambda e: self._draw_chart())

    def run(self) -> None:
        jobs = self.app.jobs
        if not jobs:
            messagebox.showinfo("No jobs", "Load a scenario or add jobs first.", parent=self)
            return
        try:
            cfg = self.app.sidebar.cluster_config()
            base = self.app.sidebar.sched_config()
        except ValueError as e:
            messagebox.showerror("Invalid settings", str(e), parent=self)
            return
        axes = {
            "placement": list(PLACEMENTS.values()) if self.vary["placement"].get() else [base.placement],
            "blocking": list(BLOCKING_MODES.values()) if self.vary["blocking"].get() else [base.blocking],
            "order": list(QUEUE_ORDERS.values()) if self.vary["order"].get() else [base.order],
            "gang": [True, False] if self.vary["gang"].get() else [base.gang],
            "preemption": [False, True] if (self.vary["preemption"].get() and base.quotas) else [base.preemption],
        }
        combos = list(itertools.product(*axes.values()))
        self.progress.configure(maximum=len(combos), value=0)
        self.rows = []
        for i, values in enumerate(combos):
            sched = replace(base, **dict(zip(axes, values)))
            res = simulate(cfg, jobs, sched)
            self.rows.append((sched, res.metrics))
            self.progress.configure(value=i + 1)
            self.update_idletasks()
        self._sort_rows()
        self._fill()
        self._draw_chart()

    def _label(self, s) -> str:
        parts = [inverse(PLACEMENTS, s.placement).split(" (")[0], inverse(BLOCKING_MODES, s.blocking).split(" (")[0]]
        if self.vary["order"].get():
            parts.append(inverse(QUEUE_ORDERS, s.order).split(" (")[0])
        if self.vary["gang"].get() or not s.gang:
            parts.append("gang" if s.gang else "NO gang")
        if self.vary["preemption"].get() and s.quotas:
            parts.append("preempt" if s.preemption else "no preempt")
        return " · ".join(parts)

    @staticmethod
    def _key(value, lower_better: bool):
        if isinstance(value, str) or value is None or (isinstance(value, float) and math.isnan(value)):
            return math.inf
        return value if lower_better else -value

    def _sort_rows(self, metric: str | None = None) -> None:
        m = metric or self.metric.get()
        lower = m in LOWER_IS_BETTER
        # Configurations that leave jobs stuck always rank last.
        self.rows.sort(key=lambda r: (r[1]["Stuck (deadlock/starved)"] > 0, self._key(r[1][m], lower)))

    def _sort_by(self, metric: str) -> None:
        if metric in NUMERIC_METRICS:
            self.metric.set(metric)
        self._sort_rows(metric)
        self._fill()
        self._draw_chart()

    def _fill(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for i, (s, m) in enumerate(self.rows):
            self.tree.insert("", "end", iid=str(i), values=[self._label(s)] + [fmt(m[k]) for k in TABLE_METRICS],
                             tags=("best",) if i == 0 else ())

    def _open(self, _event=None) -> None:
        sel = self.tree.selection()
        if sel:
            self.app.sidebar.apply_sched(self.rows[int(sel[0])][0])
            self.app.run_simulation()

    def _draw_chart(self) -> None:
        cv = self.chart
        cv.delete("all")
        if not self.rows:
            cv.create_text(12, 20, anchor="w", fill="#888",
                           text="Run a comparison to see each configuration ranked on the chosen metric.")
            return
        m = self.metric.get()
        vals = [r[1][m] for r in self.rows]
        finite = [v for v in vals if isinstance(v, (int, float)) and not math.isnan(v)]
        vmax = max(finite) if finite else 1
        vmax = vmax if vmax > 0 else 1
        w = max(cv.winfo_width(), 300)
        h = max(cv.winfo_height(), 100)
        n = len(self.rows)
        bar_h = max(6, min(22, (h - 30) / n - 3))
        label_w = 330
        cv.create_text(8, 6, anchor="nw", font=("Segoe UI", 9, "bold"),
                       text=f"{m} — {'lower' if m in LOWER_IS_BETTER else 'higher'} is better (best highlighted)")
        for i, ((s, metrics), v) in enumerate(zip(self.rows, vals)):
            y = 26 + i * (bar_h + 3)
            if y + bar_h > h:
                break
            stuck = metrics["Stuck (deadlock/starved)"] > 0
            cv.create_text(label_w - 6, y + bar_h / 2, anchor="e", font=("Segoe UI", 8),
                           text=self._label(s) + ("  ⚠ stuck" if stuck else ""), fill="#b00020" if stuck else "#222")
            if isinstance(v, (int, float)) and not math.isnan(v):
                bw = (w - label_w - 80) * v / vmax
                color = "#59a14f" if i == 0 else ("#e15759" if stuck else "#4e79a7")
                cv.create_rectangle(label_w, y, label_w + bw, y + bar_h, fill=color, outline="")
                cv.create_text(label_w + bw + 4, y + bar_h / 2, anchor="w", font=("Segoe UI", 8), text=fmt(float(v)))
            else:
                cv.create_text(label_w + 4, y + bar_h / 2, anchor="w", font=("Segoe UI", 8), text="—")
