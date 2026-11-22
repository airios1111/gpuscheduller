"""Side panels of the live dashboard: parameters, algorithms, workload, environment, trends, benchmark."""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from ..live.agents import TARGET_LABELS
from ..live.algorithms import QUEUE_POLICIES
from ..live.env import CONFIGS, SCENARIOS, benchmark
from ..live.jobs import CLASS_COLORS, CLASS_LABELS, CLASSES, DEFAULT_PRIORITY
from ..placement import PLACEMENTS
from .common import inverse

AUTO_FG = "#1f5fbf"
FLASH_BG = "#ffe8a3"


# ---------------------------------------------------------------- colour helpers
def _hex(c: str) -> tuple:
    return int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)


def mix(a: str, b: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    ra, ga, ba = _hex(a)
    rb, gb, bb = _hex(b)
    return f"#{round(ra + (rb - ra) * t):02x}{round(ga + (gb - ga) * t):02x}{round(ba + (bb - ba) * t):02x}"


def ramp(v: float, lo: float, hi: float, stops=("#f1f5fb", "#9ecae1", "#3182bd", "#08306b")) -> str:
    t = 0.0 if hi <= lo else max(0.0, min(1.0, (v - lo) / (hi - lo)))
    seg = t * (len(stops) - 1)
    i = min(int(seg), len(stops) - 2)
    return mix(stops[i], stops[i + 1], seg - i)


HEAT = ("#3b6fb6", "#8fc1a9", "#f3d35b", "#e8743b", "#c0392b")
STATUS = {"ok": "#2e9d57", "warn": "#e0a100", "bad": "#d64541"}


# ---------------------------------------------------------------- parameters
class ParamsPanel(ttk.Frame):
    def __init__(self, master, dash):
        super().__init__(master, padding=6)
        self.dash = dash
        self.rows: dict = {}
        self.dragging: set = set()
        self.columnconfigure(2, weight=1)
        self.autopilot = tk.BooleanVar(value=True)
        ttk.Checkbutton(self, text="Autopilot (feedback loop tunes parameters marked Auto)",
                        variable=self.autopilot, command=self._autopilot).grid(row=0, column=0, columnspan=4, sticky="w")
        ttk.Label(self, text="Parameter", font=("Segoe UI", 8, "bold")).grid(row=1, column=0, sticky="w")
        ttk.Label(self, text="Auto", font=("Segoe UI", 8, "bold")).grid(row=1, column=1)
        self.body_row = 2
        self.targets_box = ttk.LabelFrame(self, text="Targets (SLOs) the feedback loop aims for", padding=6)
        self.target_vars: dict = {}
        self.build()

    def build(self) -> None:
        for w in list(self.grid_slaves()):
            if int(w.grid_info()["row"]) >= self.body_row and w is not self.targets_box:
                w.destroy()
        for w in self.targets_box.winfo_children():
            w.destroy()
        sup = self.dash.ctrl.sup
        self.autopilot.set(sup.autopilot)
        self.rows = {}
        r = self.body_row
        for key, p in sup.params.items():
            lbl = ttk.Label(self, text=p.label)
            lbl.grid(row=r, column=0, sticky="w")
            auto = tk.BooleanVar(value=p.auto)
            ttk.Checkbutton(self, variable=auto, command=lambda k=key, v=auto: self._set_auto(k, v)).grid(row=r, column=1)
            var = tk.DoubleVar(value=p.value)
            sc = ttk.Scale(self, from_=p.lo, to=p.hi, variable=var, command=lambda _v, k=key: self._drag(k))
            sc.grid(row=r, column=2, sticky="ew", padx=4)
            sc.bind("<ButtonPress-1>", lambda e, k=key: self.dragging.add(k))
            sc.bind("<ButtonRelease-1>", lambda e, k=key: self.dragging.discard(k))
            val = tk.Label(self, text=p.text(), width=11, anchor="e", font=("Consolas", 9))
            val.grid(row=r, column=3, sticky="e")
            for w in (lbl, sc, val):
                self.dash.tip(w, p.help)
            self.rows[key] = {"auto": auto, "var": var, "val": val, "last": p.value, "flash": 0}
            r += 1
        self.targets_box.grid(row=r, column=0, columnspan=4, sticky="ew", pady=(10, 0))
        self.target_vars = {}
        for i, (key, (label, unit)) in enumerate(TARGET_LABELS.items()):
            ttk.Label(self.targets_box, text=label).grid(row=i, column=0, sticky="w")
            v = tk.DoubleVar(value=sup.targets[key])
            sp = ttk.Spinbox(self.targets_box, from_=0, to=100000, increment=5, textvariable=v, width=8,
                             command=lambda k=key, v=v: self._target(k, v))
            sp.grid(row=i, column=1, padx=4, pady=1)
            sp.bind("<Return>", lambda e, k=key, v=v: self._target(k, v))
            sp.bind("<FocusOut>", lambda e, k=key, v=v: self._target(k, v))
            ttk.Label(self.targets_box, text=unit).grid(row=i, column=2, sticky="w")
            self.target_vars[key] = v
        ttk.Label(self, foreground="#666", wraplength=330, justify="left",
                  text="Blue values are tuned by the autopilot; they flash yellow when it changes them. Drag a "
                       "slider to take manual control of that parameter (Auto unticks). See the Agent decisions "
                       "tab for the reason behind every change.").grid(row=r + 1, column=0, columnspan=4,
                                                                       sticky="w", pady=6)

    def _autopilot(self) -> None:
        self.dash.ctrl.sup.autopilot = self.autopilot.get()
        self.dash.ctrl.log("operator", "autopilot", f"autopilot {'on' if self.autopilot.get() else 'off'}")

    def _set_auto(self, key, var) -> None:
        self.dash.ctrl.sup.params[key].auto = var.get()

    def _drag(self, key) -> None:
        p = self.dash.ctrl.sup.params[key]
        row = self.rows[key]
        p.set(row["var"].get())
        if p.auto:
            p.auto = False
            row["auto"].set(False)
        row["last"] = p.value
        row["val"].configure(text=p.text())

    def _target(self, key, var) -> None:
        try:
            self.dash.ctrl.sup.targets[key] = float(var.get())
        except (tk.TclError, ValueError):
            pass

    def refresh(self) -> None:
        for key, p in self.dash.ctrl.sup.params.items():
            row = self.rows.get(key)
            if not row:
                continue
            if abs(p.value - row["last"]) > 1e-9:
                row["flash"] = 6
                row["last"] = p.value
            if key not in self.dragging:
                row["var"].set(p.value)
            row["auto"].set(p.auto)
            bg = FLASH_BG if row["flash"] > 0 else self.dash.bg
            row["flash"] = max(0, row["flash"] - 1)
            row["val"].configure(text=p.text(), fg=AUTO_FG if (p.auto and self.dash.ctrl.sup.autopilot) else "#222",
                                 bg=bg)


# ---------------------------------------------------------------- algorithms
ALGO_HELP = {
    "priority": "Highest priority first; waiting jobs gain 'aging' points per minute, so nothing starves.",
    "fifo": "First come, first served.",
    "srpt": "Shortest remaining GPU-time first (estimate x GPUs). Lowest average wait; big jobs can starve.",
    "tiresias": "Tiresias 2D-LAS: least GPU-time received goes first, FIFO within a bucket; needs no runtime estimates.",
    "themis": "Themis finish-time fairness: the job whose finish time is most stretched versus running alone goes first.",
}


class AlgorithmsPanel(ttk.Frame):
    def __init__(self, master, dash):
        super().__init__(master, padding=6)
        self.dash = dash
        self.vars: dict = {}
        self.build()

    def build(self) -> None:
        for w in self.winfo_children():
            w.destroy()
        for i, cls in enumerate(CLASSES):
            a = self.dash.ctrl.agents[cls]
            box = tk.LabelFrame(self, text=f" {CLASS_LABELS[cls]} agent ", fg=CLASS_COLORS[cls],
                                font=("Segoe UI", 9, "bold"), padx=6, pady=4, bg=self.dash.bg)
            box.grid(row=i, column=0, sticky="ew", pady=3)
            box.columnconfigure(1, weight=1)
            qv = tk.StringVar(value=inverse(QUEUE_POLICIES, a.queue_policy))
            pv = tk.StringVar(value=inverse(PLACEMENTS, a.placement))
            ov, sv = tk.BooleanVar(value=a.optimizer), tk.BooleanVar(value=a.strict)
            ttk.Label(box, text="Queue order").grid(row=0, column=0, sticky="w")
            cq = ttk.Combobox(box, textvariable=qv, values=list(QUEUE_POLICIES), state="readonly", width=34)
            cq.grid(row=0, column=1, sticky="ew")
            ttk.Label(box, text="Placement").grid(row=1, column=0, sticky="w")
            cp = ttk.Combobox(box, textvariable=pv, values=list(PLACEMENTS), state="readonly", width=34)
            cp.grid(row=1, column=1, sticky="ew")
            ttk.Checkbutton(box, text="Lookahead optimizer (branch & bound)", variable=ov).grid(row=2, column=0, columnspan=2, sticky="w")
            ttk.Checkbutton(box, text="Strict order (protect the head job)", variable=sv).grid(row=3, column=0, columnspan=2, sticky="w")
            help_lbl = ttk.Label(box, text=ALGO_HELP[a.queue_policy], foreground="#555", wraplength=320, justify="left")
            help_lbl.grid(row=4, column=0, columnspan=2, sticky="w")

            def apply(_e=None, cls=cls, qv=qv, pv=pv, ov=ov, sv=sv, help_lbl=help_lbl):
                ag = self.dash.ctrl.agents[cls]
                ag.queue_policy, ag.placement = QUEUE_POLICIES[qv.get()], PLACEMENTS[pv.get()]
                ag.optimizer, ag.strict = ov.get(), sv.get()
                help_lbl.configure(text=ALGO_HELP[ag.queue_policy])
                self.dash.ctrl.log("operator", "algorithm", f"{ag.name}: {qv.get()} · {pv.get()}"
                                   + (" · optimizer" if ag.optimizer else "") + (" · strict" if ag.strict else ""))
                self.dash.ctrl._dirty = True

            cq.bind("<<ComboboxSelected>>", apply)
            cp.bind("<<ComboboxSelected>>", apply)
            for v in (ov, sv):
                v.trace_add("write", lambda *_a, f=apply: f())
        ttk.Label(self, foreground="#666", wraplength=340, justify="left",
                  text="The optimizer searches subsets of the first 10 queued jobs for the set that fills the "
                       "most GPUs (weighted by queue position, see 'Optimizer order weight'). Strict order "
                       "stops a class at its first blocked job, so big gang jobs are not overtaken forever."
                  ).grid(row=3, column=0, sticky="w", pady=6)


# ---------------------------------------------------------------- workload
class WorkloadPanel(ttk.Frame):
    def __init__(self, master, dash):
        super().__init__(master, padding=6)
        self.dash = dash
        self.build()

    def build(self) -> None:
        for w in self.winfo_children():
            w.destroy()
        gen = self.dash.ctrl.gen
        rates = ttk.LabelFrame(self, text="Arrival rates (jobs per simulated hour)", padding=6)
        rates.grid(row=0, column=0, sticky="ew")
        self.on = tk.BooleanVar(value=gen.enabled)
        ttk.Checkbutton(rates, text="Generator on", variable=self.on,
                        command=lambda: setattr(self.dash.ctrl.gen, "enabled", self.on.get())).grid(row=0, column=0, columnspan=2, sticky="w")
        for i, cls in enumerate(CLASSES, start=1):
            tk.Label(rates, text=CLASS_LABELS[cls], fg=CLASS_COLORS[cls], bg=self.dash.bg,
                     font=("Segoe UI", 9, "bold")).grid(row=i, column=0, sticky="w")
            v = tk.DoubleVar(value=gen.rates[cls])
            sp = ttk.Spinbox(rates, from_=0, to=2000, increment=1 if cls != "long" else 0.1, textvariable=v, width=8)
            sp.grid(row=i, column=1, sticky="w", padx=4, pady=1)

            def setrate(*_a, cls=cls, v=v):
                try:
                    self.dash.ctrl.gen.rates[cls] = max(0.0, float(v.get()))
                except (tk.TclError, ValueError):
                    pass
            v.trace_add("write", setrate)

        bursts = ttk.LabelFrame(self, text="Submit now", padding=6)
        bursts.grid(row=1, column=0, sticky="ew", pady=6)
        for i, (label, cls, n) in enumerate((("Interactive burst x20", "interactive", 20),
                                              ("Batch upload x50", "batch", 50),
                                              ("Submit 1 long job", "long", 1))):
            ttk.Button(bursts, text=label, command=lambda c=cls, n=n: self._burst(c, n)).grid(row=0, column=i, padx=2, sticky="ew")

        custom = ttk.LabelFrame(self, text="Submit a custom job", padding=6)
        custom.grid(row=2, column=0, sticky="ew")
        self.c_cls = tk.StringVar(value="batch")
        self.c_pods, self.c_gpp = tk.IntVar(value=1), tk.IntVar(value=4)
        self.c_min, self.c_prio = tk.DoubleVar(value=20), tk.IntVar(value=50)
        rows = (("Class", ttk.Combobox(custom, textvariable=self.c_cls, values=list(CLASSES), state="readonly", width=12)),
                ("Pods", ttk.Spinbox(custom, from_=1, to=64, textvariable=self.c_pods, width=6)),
                ("GPUs per pod", ttk.Spinbox(custom, from_=1, to=16, textvariable=self.c_gpp, width=6)),
                ("Runtime (min)", ttk.Spinbox(custom, from_=0.5, to=10000, increment=5, textvariable=self.c_min, width=8)),
                ("Priority 0-100", ttk.Spinbox(custom, from_=0, to=100, textvariable=self.c_prio, width=6)))
        for i, (label, w) in enumerate(rows):
            ttk.Label(custom, text=label).grid(row=i, column=0, sticky="w")
            w.grid(row=i, column=1, sticky="w", pady=1)
        rows[0][1].bind("<<ComboboxSelected>>", lambda e: self.c_prio.set(DEFAULT_PRIORITY[self.c_cls.get()]))
        ttk.Button(custom, text="Submit", command=self._custom).grid(row=len(rows), column=0, columnspan=2, sticky="ew", pady=4)

    def _burst(self, cls: str, n: int) -> None:
        if n == 1:
            j = self.dash.ctrl.submit_new(cls)
            self.dash.flash(f"submitted {j.id}" if j else "rejected")
        else:
            self.dash.flash(f"{self.dash.ctrl.burst(cls, n)} {cls} jobs submitted")

    def _custom(self) -> None:
        try:
            work = float(self.c_min.get()) * 60
            j = self.dash.ctrl.submit_new(self.c_cls.get(), pods=int(self.c_pods.get()),
                                          gpus_per_pod=int(self.c_gpp.get()), work=work,
                                          priority=int(self.c_prio.get()))
        except (tk.TclError, ValueError) as e:
            messagebox.showerror("Invalid job", str(e), parent=self)
            return
        self.dash.flash(f"submitted {j.id}" if j else "rejected: that job can never fit this cluster")
        if j:
            self.dash.select_job(j.id)


# ---------------------------------------------------------------- environment
class EnvironmentPanel(ttk.Frame):
    def __init__(self, master, dash):
        super().__init__(master, padding=6)
        self.dash = dash
        self.build()

    def build(self) -> None:
        for w in self.winfo_children():
            w.destroy()
        be, sup = self.dash.ctrl.backend, self.dash.ctrl.sup
        ttk.Label(self, text=f"Backend: {be.name} — {len(be.specs)} nodes, no real GPUs needed",
                  font=("Segoe UI", 9, "bold")).grid(row=0, column=0, columnspan=2, sticky="w")
        fields = (("GPU faults per 1000 GPU-hours", "fault_rate", 0, 500, 5),
                  ("Repair time (s)", "repair_time", 60, 7200, 60),
                  ("Slowdown: pod spans NVLink domains", "penalty_domain", 0, 0.9, 0.01),
                  ("Slowdown: job spans nodes", "penalty_node", 0, 0.9, 0.01),
                  ("Slowdown: job spans racks", "penalty_rack", 0, 0.9, 0.01))
        for i, (label, attr, lo, hi, inc) in enumerate(fields, start=1):
            ttk.Label(self, text=label).grid(row=i, column=0, sticky="w")
            v = tk.DoubleVar(value=getattr(be, attr))
            ttk.Spinbox(self, from_=lo, to=hi, increment=inc, textvariable=v, width=8).grid(row=i, column=1, sticky="w", pady=1)

            def set_attr(*_a, attr=attr, v=v):
                try:
                    setattr(self.dash.ctrl.backend, attr, float(v.get()))
                except (tk.TclError, ValueError):
                    pass
            v.trace_add("write", set_attr)
        self.cordon = tk.BooleanVar(value=sup.auto_cordon)
        ttk.Checkbutton(self, text="Node agents cordon a node with 2+ faulty GPUs", variable=self.cordon,
                        command=lambda: setattr(self.dash.ctrl.sup, "auto_cordon", self.cordon.get())
                        ).grid(row=len(fields) + 1, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Label(self, foreground="#555", wraplength=330, justify="left",
                  text="Right-click any GPU on the map to inject a fault, throttle it (straggler), repair it, or "
                       "cordon / drain its node. A fault restarts the job on it from its last checkpoint. Jobs "
                       "placed across NVLink domains, nodes or racks run slower by the factors above, so "
                       "placement quality shows up in throughput."
                  ).grid(row=len(fields) + 2, column=0, columnspan=2, sticky="w")


# ---------------------------------------------------------------- trends chart
class TrendsChart(tk.Canvas):
    def __init__(self, master, dash):
        super().__init__(master, background="white", highlightthickness=0)
        self.dash = dash
        self.span = tk.DoubleVar(value=4.0)
        self.bind("<Configure>", lambda e: self.draw())

    def draw(self) -> None:
        self.delete("all")
        c = self.dash.ctrl
        hist = c.history
        w, h = max(self.winfo_width(), 300), max(self.winfo_height(), 200)
        if len(hist) < 2:
            self.create_text(12, 16, anchor="w", fill="#888", text="Trends appear once the clock runs.")
            return
        t1 = hist[-1]["t"]
        t0 = max(hist[0]["t"], t1 - self.span.get() * 3600)
        pts = [x for x in hist if x["t"] >= t0]
        L, R = 54, 178
        panels = 3
        ph = (h - 20) / panels
        x = lambda t: L + (w - L - R) * (t - t0) / max(1.0, t1 - t0)

        def frame(i, title, ymax, unit):
            y0, y1 = 8 + i * ph, 8 + (i + 1) * ph - 14
            self.create_rectangle(L, y0, w - R, y1, outline="#ddd")
            self.create_text(L - 4, y0, anchor="ne", text=f"{ymax:,.0f}{unit}", fill="#777", font=("Segoe UI", 7))
            self.create_text(L - 4, y1, anchor="se", text="0", fill="#777", font=("Segoe UI", 7))
            return y0, y1

        def title(i, text):
            y0 = 8 + i * ph
            t = self.create_text(L + 4, y0 + 2, anchor="nw", text=text, fill="#333", font=("Segoe UI", 8, "bold"))
            x0b, y0b, x1b, y1b = self.bbox(t)
            r = self.create_rectangle(x0b - 2, y0b - 1, x1b + 2, y1b + 1, fill="white", outline="")
            self.tag_raise(t, r)

        def line(y0, y1, ymax, values, color, label, slot, dash=None, width=2):
            coords = []
            for p, v in zip(pts, values):
                coords += [x(p["t"]), y1 - (y1 - y0) * min(1.0, v / ymax if ymax else 0)]
            if len(coords) >= 4:
                self.create_line(*coords, fill=color, width=width, dash=dash)
            self.create_line(w - R + 8, y0 + 10 + slot * 14, w - R + 24, y0 + 10 + slot * 14, fill=color, width=2, dash=dash)
            self.create_text(w - R + 28, y0 + 10 + slot * 14, anchor="w", text=label, fill="#333", font=("Segoe UI", 8))

        # 1) GPUs in use, stacked by class.
        total = c.cfg.total_gpus
        y0, y1 = frame(0, "GPUs in use by class", total, "")
        base = [0.0] * len(pts)
        for slot, cls in enumerate(("long", "batch", "interactive")):
            top = [b + p["used"][cls] for b, p in zip(base, pts)]
            poly = []
            for p, v in zip(pts, top):
                poly += [x(p["t"]), y1 - (y1 - y0) * v / total]
            for p, v in reversed(list(zip(pts, base))):
                poly += [x(p["t"]), y1 - (y1 - y0) * v / total]
            if len(poly) >= 6:
                self.create_polygon(*poly, fill=mix(CLASS_COLORS[cls], "#ffffff", 0.25), outline="")
            self.create_rectangle(w - R + 8, y0 + 6 + slot * 14, w - R + 24, y0 + 14 + slot * 14,
                                  fill=CLASS_COLORS[cls], outline="")
            self.create_text(w - R + 28, y0 + 10 + slot * 14, anchor="w", text=CLASS_LABELS[cls], font=("Segoe UI", 8))
            base = top
        # 2) Waits vs targets.
        tgt = c.sup.targets
        ymax = max(tgt["interactive_p95"] * 3, max(p["interactive_p95"] for p in pts) * 1.1, 1.0)
        y0, y1 = frame(1, "Interactive p95 wait (s) vs target", ymax, "s")
        ty = y1 - (y1 - y0) * tgt["interactive_p95"] / ymax
        self.create_line(L, ty, w - R, ty, fill=STATUS["bad"], dash=(4, 3))
        line(y0, y1, ymax, [p["interactive_p95"] for p in pts], CLASS_COLORS["interactive"], "interactive p95", 0)
        self.create_line(w - R + 8, y0 + 24, w - R + 24, y0 + 24, fill=STATUS["bad"], dash=(4, 3))
        self.create_text(w - R + 28, y0 + 24, anchor="w", text="target", font=("Segoe UI", 8))
        # 3) Parameters (normalised to their range).
        y0, y1 = frame(2, "Autopilot parameters (0 = min, top = max of range)", 1, "")
        colors = ["#8e44ad", "#16a085", "#c0392b", "#2c3e50", "#d35400"]
        for slot, key in enumerate(("reserve", "preempt_wait", "share_long", "aging", "ckpt_interval")):
            prm = c.sup.params[key]
            vals = [(p["params"][key] - prm.lo) / (prm.hi - prm.lo) for p in pts]
            line(y0, y1, 1.0, vals, colors[slot], prm.label, slot, width=1)
        title(0, "GPUs in use by class")
        title(1, "Interactive p95 wait (s) vs target")
        title(2, "Autopilot parameters (bottom = min, top = max of range)")
        # Markers (timestamps) across all panels.
        for m in c.markers:
            if t0 <= m["t"] <= t1:
                mx = x(m["t"])
                self.create_line(mx, 8, mx, h - 12, fill="#555", dash=(2, 3))
                self.create_text(mx + 3, h - 12, anchor="sw", text=m["note"][:28], fill="#333", font=("Segoe UI", 7))
        # Time axis.
        from ..live.controller import fmt_time
        for i in range(5):
            t = t0 + (t1 - t0) * i / 4
            self.create_text(x(t), h - 2, anchor="s", text=fmt_time(t), fill="#777", font=("Segoe UI", 7))


# ---------------------------------------------------------------- benchmark
class BenchmarkPanel(ttk.Frame):
    COLS = ["GPU util %", "Interactive p95 wait s", "Batch avg wait s", "Long max wait min", "Preemptions",
            "Lost GPU-h", "Useful GPU-h"]

    def __init__(self, master, dash):
        super().__init__(master, padding=6)
        self.dash = dash
        self.q: queue.Queue = queue.Queue()
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        bar = ttk.Frame(self)
        bar.grid(row=0, column=0, sticky="ew")
        ttk.Label(bar, text="Scenario").pack(side="left")
        self.sc = tk.StringVar(value="Steady mix")
        ttk.Combobox(bar, textvariable=self.sc, values=list(SCENARIOS), state="readonly", width=20).pack(side="left", padx=4)
        ttk.Label(bar, text="Hours").pack(side="left")
        self.hours = tk.DoubleVar(value=6)
        ttk.Spinbox(bar, from_=1, to=72, textvariable=self.hours, width=5).pack(side="left", padx=4)
        ttk.Label(bar, text="Seeds").pack(side="left")
        self.seeds = tk.IntVar(value=2)
        ttk.Spinbox(bar, from_=1, to=10, textvariable=self.seeds, width=4).pack(side="left", padx=4)
        self.btn = ttk.Button(bar, text="Run benchmark (headless)", command=self.run)
        self.btn.pack(side="left", padx=6)
        self.status = ttk.Label(bar, text="Runs every configuration on the same simulated workload; the live clock is not affected.",
                                foreground="#555")
        self.status.pack(side="left", padx=6)
        self.tree = ttk.Treeview(self, columns=["Config"] + self.COLS, show="headings", height=6)
        self.tree.heading("Config", text="Configuration")
        self.tree.column("Config", width=260, anchor="w")
        for col in self.COLS:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=110, anchor="e")
        self.tree.grid(row=1, column=0, sticky="nsew", pady=4)
        self.tree.tag_configure("best", background="#e3f4e8")

    def run(self) -> None:
        sc, hours, n = self.sc.get(), float(self.hours.get()), int(self.seeds.get())
        self.btn.state(["disabled"])
        self.tree.delete(*self.tree.get_children())

        def work():
            try:
                rows = benchmark([sc], list(CONFIGS), hours=hours, seeds=list(range(1, n + 1)),
                                 progress=lambda s: self.q.put(("progress", s)))
                self.q.put(("done", rows))
            except Exception as e:  # pragma: no cover - surfaced in the UI
                self.q.put(("error", str(e)))

        threading.Thread(target=work, daemon=True).start()
        self.after(200, self._poll)

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "progress":
                    self.status.configure(text=f"running {payload} …")
                elif kind == "error":
                    self.status.configure(text=f"error: {payload}")
                    self.btn.state(["!disabled"])
                    return
                else:
                    self._show(payload)
                    self.btn.state(["!disabled"])
                    return
        except queue.Empty:
            pass
        self.after(200, self._poll)

    def _show(self, rows) -> None:
        best_p95 = min(r["Interactive p95 wait s"] for r in rows)
        for r in rows:
            tag = ("best",) if r["Interactive p95 wait s"] == best_p95 else ()
            self.tree.insert("", "end", values=[r["Config"]] + [f"{r[c]:,.1f}" for c in self.COLS], tags=tag)
        self.status.configure(text=f"done: {self.sc.get()}, {self.hours.get():g} h x {self.seeds.get()} seed(s). "
                                   "Lower is better except utilisation and useful GPU-h.")
