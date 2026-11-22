"""Simulation tab: animated GPU map, timeline, job table, event log and metrics."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

from ..simulator import SimResult
from .common import FREE_COLOR, FREE_OUTLINE, fmt, job_color

CELL = 26
GAP = 4
PAD = 8
HEADER = 20
PER_ROW = 8
DOM_GAP = 8  # extra space between NVLink domains


class SimulationTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master, padding=6)
        self.app = app
        self.result: SimResult | None = None
        self.idx = 0
        self.playing = False
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        # --- toolbar ------------------------------------------------------
        bar = ttk.Frame(self)
        bar.grid(row=0, column=0, sticky="ew")
        ttk.Button(bar, text="⏮", width=3, command=lambda: self.show(0)).pack(side="left")
        ttk.Button(bar, text="◀", width=3, command=lambda: self.show(self.idx - 1)).pack(side="left")
        self.play_btn = ttk.Button(bar, text="▶ Play", width=8, command=self.toggle_play)
        self.play_btn.pack(side="left", padx=2)
        ttk.Button(bar, text="▶", width=3, command=lambda: self.show(self.idx + 1)).pack(side="left")
        ttk.Button(bar, text="⏭", width=3, command=lambda: self.show(len(self.frames) - 1)).pack(side="left")
        ttk.Label(bar, text="  Speed").pack(side="left")
        self.speed = tk.IntVar(value=60)
        ttk.Scale(bar, from_=1, to=100, variable=self.speed, length=110).pack(side="left")
        self.time_lbl = ttk.Label(bar, text="Run a simulation from the left panel.", font=("Segoe UI", 10, "bold"))
        self.time_lbl.pack(side="left", padx=12)
        self.config_lbl = ttk.Label(bar, text="", foreground="#555")
        self.config_lbl.pack(side="right")

        # --- timeline -----------------------------------------------------
        self.timeline = tk.Canvas(self, height=86, background="white", highlightthickness=1,
                                  highlightbackground="#ccc")
        self.timeline.grid(row=1, column=0, sticky="ew", pady=4)
        self.timeline.bind("<Button-1>", self._seek)
        self.timeline.bind("<B1-Motion>", self._seek)
        self.timeline.bind("<Configure>", lambda e: self._draw_timeline())

        # --- main split ----------------------------------------------------
        pane = ttk.PanedWindow(self, orient="vertical")
        pane.grid(row=2, column=0, sticky="nsew")

        mapframe = ttk.Frame(pane)
        mapframe.columnconfigure(0, weight=1)
        mapframe.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(mapframe, background="white", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vs = ttk.Scrollbar(mapframe, orient="vertical", command=self.canvas.yview)
        vs.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(yscrollcommand=vs.set)
        self.canvas.bind("<Configure>", lambda e: self._draw_map())
        self.canvas.bind("<Motion>", self._hover)
        self.canvas.bind("<MouseWheel>", lambda e: self.canvas.yview_scroll(-int(e.delta / 120), "units"))
        self.hover_lbl = ttk.Label(mapframe, text="Hover a GPU for details. Solid = running, "
                                                  "hatched = pods placed but job not running (no gang), "
                                                  "dashed boxes = NVLink domains.", foreground="#555")
        self.hover_lbl.grid(row=1, column=0, columnspan=2, sticky="w")
        pane.add(mapframe, weight=3)

        lower = ttk.PanedWindow(pane, orient="horizontal")
        pane.add(lower, weight=2)

        jf = ttk.LabelFrame(lower, text="Jobs at this moment", padding=2)
        cols = ("job", "team", "state", "gpus", "arrival", "start", "end", "note")
        self.jobs_tree = ttk.Treeview(jf, columns=cols, show="headings", height=8)
        for c, w in zip(cols, (90, 70, 80, 50, 60, 60, 60, 320)):
            self.jobs_tree.heading(c, text=c.capitalize())
            self.jobs_tree.column(c, width=w, anchor="w" if c in ("job", "note") else "center", stretch=c == "note")
        js = ttk.Scrollbar(jf, orient="vertical", command=self.jobs_tree.yview)
        self.jobs_tree.configure(yscrollcommand=js.set)
        self.jobs_tree.pack(side="left", fill="both", expand=True)
        js.pack(side="right", fill="y")
        for state, color in (("running", "#1b7f3b"), ("pending", "#b35c00"), ("partial", "#a01010"),
                             ("done", "#888888"), ("not arrived", "#aaaaaa"), ("rejected", "#a01010"),
                             ("stuck", "#a01010")):
            self.jobs_tree.tag_configure(state, foreground=color)
        lower.add(jf, weight=3)

        right = ttk.Notebook(lower)
        ev = ttk.Frame(right)
        self.events = tk.Text(ev, width=46, height=8, wrap="word", font=("Consolas", 9), state="disabled")
        es = ttk.Scrollbar(ev, orient="vertical", command=self.events.yview)
        self.events.configure(yscrollcommand=es.set)
        self.events.pack(side="left", fill="both", expand=True)
        es.pack(side="right", fill="y")
        self.events.tag_configure("now", foreground="#000", font=("Consolas", 9, "bold"))
        self.events.tag_configure("past", foreground="#777")
        self.events.tag_configure("bad", foreground="#b00020", font=("Consolas", 9, "bold"))
        right.add(ev, text="Event log")
        mf = ttk.Frame(right)
        self.metrics = ttk.Treeview(mf, columns=("metric", "value"), show="headings", height=8)
        self.metrics.heading("metric", text="Metric (whole run)")
        self.metrics.heading("value", text="Value")
        self.metrics.column("metric", width=210)
        self.metrics.column("value", width=90, anchor="e")
        self.metrics.pack(fill="both", expand=True)
        right.add(mf, text="Metrics")
        self.right_nb = right
        lower.add(right, weight=2)

        self.cells = {}  # canvas item -> (node, gpu)

    # ----------------------------------------------------------------- api
    @property
    def frames(self):
        return self.result.frames if self.result else []

    def set_result(self, result: SimResult) -> None:
        self.stop()
        self.result = result
        self.config_lbl.configure(text=result.sched.describe())
        self.metrics.delete(*self.metrics.get_children())
        for k, v in result.metrics.items():
            self.metrics.insert("", "end", values=(k, fmt(v)))
        self._draw_timeline()
        self.show(0)

    def show(self, idx: int) -> None:
        if not self.frames:
            return
        self.idx = max(0, min(idx, len(self.frames) - 1))
        f = self.frames[self.idx]
        r = self.result
        used = sum(1 for row in f.owners for o in row if o is not None)
        self.time_lbl.configure(
            text=f"t = {f.time:,.1f}   ·   step {self.idx + 1}/{len(self.frames)}   ·   "
                 f"GPUs used {used}/{r.cluster.total_gpus}   ·   running {len(f.running)}   ·   "
                 f"queued {len(f.pending) + len(f.partial)}")
        self._draw_map()
        self._draw_cursor()
        self._fill_jobs(f)
        self._fill_events()

    def toggle_play(self) -> None:
        if self.playing:
            self.stop()
            return
        if not self.frames:
            return
        if self.idx >= len(self.frames) - 1:
            self.show(0)
        self.playing = True
        self.play_btn.configure(text="⏸ Pause")
        self._tick()

    def stop(self) -> None:
        self.playing = False
        self.play_btn.configure(text="▶ Play")

    def _tick(self) -> None:
        if not self.playing:
            return
        if self.idx >= len(self.frames) - 1:
            self.stop()
            return
        self.show(self.idx + 1)
        delay = int(1000 - 9.8 * float(self.speed.get()))
        self.after(max(20, delay), self._tick)

    # ----------------------------------------------------------- drawing
    def _node_geometry(self):
        spec = self.result.cluster.specs[0]
        per_row = min(PER_ROW, spec.gpus)
        rows = math.ceil(spec.gpus / per_row)
        self._dom = len(spec.domains[0])
        w = PAD * 2 + per_row * (CELL + GAP) - GAP + self._dom_offset(per_row - 1)
        h = HEADER + PAD + rows * (CELL + GAP) - GAP + PAD
        return per_row, w, h

    def _dom_offset(self, col: int) -> int:
        d = getattr(self, "_dom", 1)
        return (col // d) * DOM_GAP if 1 < d < PER_ROW else 0

    def _cell_xy(self, ox, oy, gpu, per_row):
        r, c = divmod(gpu, per_row)
        x = ox + PAD + c * (CELL + GAP) + self._dom_offset(c)
        y = oy + HEADER + r * (CELL + GAP)
        return x, y

    def _draw_map(self) -> None:
        cv = self.canvas
        cv.delete("all")
        self.cells.clear()
        if not self.result or not self.frames:
            return
        f = self.frames[self.idx]
        r = self.result
        partial = set(f.partial)
        per_row, nw, nh = self._node_geometry()
        width = max(cv.winfo_width(), nw + 20)
        cols = max(1, (width - 10) // (nw + 14))
        for n, spec in enumerate(r.cluster.specs):
            row, col = divmod(n, cols)
            ox = 10 + col * (nw + 14)
            oy = 10 + row * (nh + 14)
            owners = f.owners[n]
            busy = sum(1 for o in owners if o is not None)
            fill = "#f8f9fa" if busy < spec.gpus else "#eef6ee"
            cv.create_rectangle(ox, oy, ox + nw, oy + nh, outline="#9aa1a8", fill=fill)
            cv.create_text(ox + PAD, oy + 4, anchor="nw", font=("Segoe UI", 8, "bold"),
                           text=f"{spec.name} · rack {spec.rack} · {busy}/{spec.gpus}")
            for g in range(spec.gpus):
                x, y = self._cell_xy(ox, oy, g, per_row)
                o = owners[g]
                if o is None:
                    item = cv.create_rectangle(x, y, x + CELL, y + CELL, fill=FREE_COLOR, outline=FREE_OUTLINE)
                else:
                    st = r.jobs[o]
                    kw = {"stipple": "gray50"} if o in partial else {}
                    item = cv.create_rectangle(x, y, x + CELL, y + CELL, fill=job_color(st.seq),
                                               outline="#333", **kw)
                    label = o.split("-")[-1][:4]
                    cv.create_text(x + CELL / 2, y + CELL / 2, text=label, font=("Segoe UI", 7), fill="#111")
                self.cells[item] = (n, g)
            if len(spec.domains) > 1 and any(len(d) > 1 for d in spec.domains):
                for dom in spec.domains:
                    xs, ys = zip(*(self._cell_xy(ox, oy, g, per_row) for g in dom))
                    cv.create_rectangle(min(xs) - 2, min(ys) - 2, max(xs) + CELL + 2, max(ys) + CELL + 2,
                                        outline="#5b6ee1", dash=(3, 2))
        rows = math.ceil(len(r.cluster.specs) / cols)
        cv.configure(scrollregion=(0, 0, width, 20 + rows * (nh + 14)))

    def _hover(self, event) -> None:
        if not self.result:
            return
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        for item in self.canvas.find_overlapping(x, y, x, y):
            if item in self.cells:
                n, g = self.cells[item]
                spec = self.result.cluster.specs[n]
                o = self.frames[self.idx].owners[n][g]
                where = f"{spec.name} GPU {g} (NVLink domain {spec.domain_of(g)}, rack {spec.rack})"
                if o is None:
                    self.hover_lbl.configure(text=f"{where}: free")
                else:
                    j = self.result.jobs[o].job
                    self.hover_lbl.configure(
                        text=f"{where}: {o} · team {j.team} · {j.pods} pod(s) x {j.gpus_per_pod} GPUs · "
                             f"runtime {j.duration:g} · arrived {j.arrival:g}")
                return

    def _timeline_x(self, t: float) -> float:
        w = max(self.timeline.winfo_width(), 100)
        end = self.frames[-1].time if self.frames and self.frames[-1].time > 0 else 1.0
        return 40 + (w - 50) * t / end

    def _draw_timeline(self) -> None:
        tl = self.timeline
        tl.delete("all")
        if not self.frames:
            tl.create_text(10, 40, anchor="w", text="Timeline appears here after a run.", fill="#888")
            return
        h = int(tl.winfo_height() or 86)
        top, bottom = 8, h - 18
        total = self.result.cluster.total_gpus
        max_q = max(1, max(len(f.pending) + len(f.partial) for f in self.frames))
        tl.create_text(4, top, anchor="nw", text=f"{total}", fill="#4e79a7", font=("Segoe UI", 7))
        tl.create_text(4, bottom, anchor="sw", text="0", fill="#4e79a7", font=("Segoe UI", 7))
        tl.create_line(40, bottom, self._timeline_x(self.frames[-1].time), bottom, fill="#ccc")
        used_pts, q_pts = [], []
        for i, f in enumerate(self.frames):
            nxt = self.frames[i + 1].time if i + 1 < len(self.frames) else f.time
            used = sum(1 for row in f.owners for o in row if o is not None)
            q = len(f.pending) + len(f.partial)
            yu = bottom - (bottom - top) * used / total
            yq = bottom - (bottom - top) * q / max_q
            x0, x1 = self._timeline_x(f.time), self._timeline_x(nxt)
            used_pts += [x0, yu, x1, yu]
            q_pts += [x0, yq, x1, yq]
        if len(used_pts) >= 4:
            tl.create_polygon(*used_pts, used_pts[-2], bottom, used_pts[0], bottom, fill="#d6e4f2", outline="")
            tl.create_line(*used_pts, fill="#4e79a7", width=2)
            tl.create_line(*q_pts, fill="#f28e2b", width=1.5)
        tl.create_text(44, h - 2, anchor="sw", font=("Segoe UI", 8), fill="#555",
                       text=f"■ GPUs allocated (blue)   ■ jobs queued (orange, max {max_q})   "
                            f"· click or drag to seek · end t={self.frames[-1].time:,.1f}")
        self._draw_cursor()

    def _draw_cursor(self) -> None:
        tl = self.timeline
        tl.delete("cursor")
        if not self.frames:
            return
        x = self._timeline_x(self.frames[self.idx].time)
        tl.create_line(x, 2, x, int(tl.winfo_height() or 86) - 16, fill="#e15759", width=2, tags="cursor")

    def _seek(self, event) -> None:
        if not self.frames:
            return
        best = min(range(len(self.frames)), key=lambda i: abs(self._timeline_x(self.frames[i].time) - event.x))
        self.show(best)

    # ------------------------------------------------------------- tables
    def _fill_jobs(self, f) -> None:
        t = f.time
        running, pending, partial = set(f.running), set(f.pending), set(f.partial)
        stuck = set(self.result.stuck) if self.idx == len(self.frames) - 1 else set()
        rank = {"running": 0, "partial": 1, "pending": 2, "stuck": 1, "rejected": 3, "done": 4, "not arrived": 5}
        rows = []
        for s in self.result.jobs.values():
            j = s.job
            note = ""
            if s.id in running:
                state = "running"
                seg = next((h for h in reversed(s.history) if h[0] <= t + 1e-9), None)
                start = seg[0] if seg else s.first_start
                end = seg[1] if seg and seg[1] is not None else s.end_time
                note = "borrowed quota" if s.borrowed else ""
                if s.preemptions:
                    note = (note + "; " if note else "") + f"preempted {s.preemptions}x in total"
            elif s.id in partial or s.id in pending:
                state = "stuck" if s.id in stuck else ("partial" if s.id in partial else "pending")
                start, end = None, None
                note = f.reasons.get(s.id) or "queued"
            elif s.status == "unschedulable" and j.arrival <= t + 1e-9:
                state, start, end, note = "rejected", None, None, s.reason
            elif j.arrival > t + 1e-9:
                state, start, end = "not arrived", None, None
            else:
                state, start, end = "done", s.first_start, s.end_time
                note = f"waited {s.wait:,.1f}, JCT {s.jct:,.1f}" if s.jct is not None else ""
            rows.append((rank[state], s.seq, s.id, j.team, state, j.total_gpus, j.arrival, start, end, note))
        rows.sort()
        self.jobs_tree.delete(*self.jobs_tree.get_children())
        for _, _, jid, team, state, gpus, arr, start, end, note in rows:
            self.jobs_tree.insert("", "end", values=(
                jid, team, state, gpus, fmt(float(arr)),
                "" if start is None else fmt(float(start)), "" if end is None else fmt(float(end)), note),
                tags=(state,))

    def _fill_events(self) -> None:
        tx = self.events
        tx.configure(state="normal")
        tx.delete("1.0", "end")
        lo = max(0, self.idx - 30)
        for i in range(lo, self.idx + 1):
            f = self.frames[i]
            tag = "now" if i == self.idx else "past"
            for e in f.events:
                tx.insert("end", f"t={f.time:>8,.1f}  {e}\n", "bad" if "DEADLOCK" in e or "rejected" in e else tag)
        tx.configure(state="disabled")
        tx.see("end")
