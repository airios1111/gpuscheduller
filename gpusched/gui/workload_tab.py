"""Workload tab: view, edit, generate, load and save the job list."""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from ..model import Job
from ..workloads import generate, load_jobs, save_jobs
from .common import fmt

COLUMNS = ("id", "team", "pods", "gpus_per_pod", "total", "duration", "estimate", "arrival")
HEADINGS = ("Job", "Team", "Pods", "GPUs/pod", "Total GPUs", "Runtime", "Estimate", "Arrival")


class WorkloadTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master, padding=8)
        self.app = app
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        bar = ttk.Frame(self)
        bar.grid(row=0, column=0, sticky="ew")
        self.summary = ttk.Label(bar, text="")
        self.summary.pack(side="left")
        ttk.Button(bar, text="Save JSON…", command=self.save).pack(side="right")
        ttk.Button(bar, text="Load JSON…", command=self.load).pack(side="right", padx=4)

        frame = ttk.Frame(self)
        frame.grid(row=1, column=0, sticky="nsew", pady=6)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(frame, columns=COLUMNS, show="headings", selectmode="extended")
        for col, head in zip(COLUMNS, HEADINGS):
            self.tree.heading(col, text=head)
            self.tree.column(col, width=90, anchor="center")
        self.tree.column("id", width=130, anchor="w")
        self.tree.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        bottom = ttk.Frame(self)
        bottom.grid(row=2, column=0, sticky="ew")
        bottom.columnconfigure(0, weight=1)
        bottom.columnconfigure(1, weight=1)

        # --- single job editor -----------------------------------------
        ed = ttk.LabelFrame(bottom, text="Add / edit a job", padding=6)
        ed.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.f = {k: tk.StringVar() for k in ("id", "team", "pods", "gpus_per_pod", "duration", "estimate", "arrival")}
        fields = (("Job id", "id"), ("Team", "team"), ("Pods", "pods"), ("GPUs per pod", "gpus_per_pod"),
                  ("Runtime", "duration"), ("Estimate (optional)", "estimate"), ("Arrival time", "arrival"))
        for i, (label, key) in enumerate(fields):
            r, c = divmod(i, 2)
            ttk.Label(ed, text=label).grid(row=r, column=c * 2, sticky="w", padx=(0, 4))
            ttk.Entry(ed, textvariable=self.f[key], width=14).grid(row=r, column=c * 2 + 1, sticky="w", pady=1)
        self.f["team"].set("team-a")
        self.f["pods"].set("1")
        self.f["gpus_per_pod"].set("1")
        self.f["duration"].set("60")
        self.f["arrival"].set("0")
        btns = ttk.Frame(ed)
        btns.grid(row=4, column=0, columnspan=4, sticky="w", pady=(6, 0))
        ttk.Button(btns, text="Add / update", command=self.add_or_update).pack(side="left")
        ttk.Button(btns, text="Remove selected", command=self.remove).pack(side="left", padx=4)
        ttk.Button(btns, text="Clear all", command=self.clear).pack(side="left")

        # --- generator --------------------------------------------------
        gen = ttk.LabelFrame(bottom, text="Generate a random workload", padding=6)
        gen.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        self.g = {
            "seed": tk.StringVar(value="1"), "n": tk.StringVar(value="50"),
            "inter": tk.StringVar(value="3"), "dur": tk.StringVar(value="60"),
            "teams": tk.StringVar(value="team-a, team-b"), "err": tk.StringVar(value="0"),
        }
        gfields = (("Seed", "seed"), ("Jobs", "n"), ("Mean inter-arrival", "inter"),
                   ("Mean runtime", "dur"), ("Teams", "teams"), ("Estimate error ±", "err"))
        for i, (label, key) in enumerate(gfields):
            r, c = divmod(i, 2)
            ttk.Label(gen, text=label).grid(row=r, column=c * 2, sticky="w", padx=(0, 4))
            ttk.Entry(gen, textvariable=self.g[key], width=14).grid(row=r, column=c * 2 + 1, sticky="w", pady=1)
        ttk.Label(gen, text="Sizes are powers of two up to the cluster size; jobs larger than a node\n"
                            "become multi-pod gang jobs. Estimate error 0.3 = runtime estimates ±30%.",
                  foreground="#666").grid(row=3, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Button(gen, text="Generate (replaces jobs)", command=self.generate).grid(
            row=4, column=0, columnspan=4, sticky="w", pady=(6, 0))

    # ---------------------------------------------------------------- data
    def refresh(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for j in self.app.jobs:
            self.tree.insert("", "end", iid=j.id, values=(
                j.id, j.team, j.pods, j.gpus_per_pod, j.total_gpus, fmt(float(j.duration)),
                fmt(float(j.estimate)) if j.est_duration is not None else "=runtime", fmt(float(j.arrival))))
        n = len(self.app.jobs)
        gpus = sum(j.total_gpus for j in self.app.jobs)
        work = sum(j.total_gpus * j.duration for j in self.app.jobs)
        teams = sorted({j.team for j in self.app.jobs})
        self.summary.configure(text=f"{n} jobs · {gpus} GPUs requested in total · "
                                    f"{work:,.0f} GPU-time units of work · teams: {', '.join(teams) or '—'}")

    def _on_select(self, _event=None) -> None:
        sel = self.tree.selection()
        if len(sel) != 1:
            return
        j = next(j for j in self.app.jobs if j.id == sel[0])
        self.f["id"].set(j.id)
        self.f["team"].set(j.team)
        self.f["pods"].set(str(j.pods))
        self.f["gpus_per_pod"].set(str(j.gpus_per_pod))
        self.f["duration"].set(f"{j.duration:g}")
        self.f["estimate"].set("" if j.est_duration is None else f"{j.est_duration:g}")
        self.f["arrival"].set(f"{j.arrival:g}")

    def add_or_update(self) -> None:
        try:
            est = self.f["estimate"].get().strip()
            job = Job(
                id=self.f["id"].get().strip() or f"job-{len(self.app.jobs):03d}",
                team=self.f["team"].get().strip() or "default",
                pods=int(self.f["pods"].get()),
                gpus_per_pod=int(self.f["gpus_per_pod"].get()),
                duration=float(self.f["duration"].get()),
                arrival=float(self.f["arrival"].get()),
                est_duration=float(est) if est else None,
            )
        except ValueError as e:
            messagebox.showerror("Invalid job", str(e), parent=self)
            return
        jobs = [j for j in self.app.jobs if j.id != job.id]
        existing = [i for i, j in enumerate(self.app.jobs) if j.id == job.id]
        if existing:
            jobs.insert(existing[0], job)
        else:
            jobs.append(job)
        self.app.set_jobs(jobs)
        self.tree.selection_set(job.id)
        self.tree.see(job.id)

    def remove(self) -> None:
        sel = set(self.tree.selection())
        self.app.set_jobs([j for j in self.app.jobs if j.id not in sel])

    def clear(self) -> None:
        self.app.set_jobs([])

    def generate(self) -> None:
        try:
            cfg = self.app.sidebar.cluster_config()
            teams = tuple(t.strip() for t in self.g["teams"].get().split(",") if t.strip()) or ("default",)
            jobs = generate(
                seed=int(self.g["seed"].get()), n_jobs=int(self.g["n"].get()),
                mean_interarrival=float(self.g["inter"].get()), mean_duration=float(self.g["dur"].get()),
                teams=teams, max_gpus=cfg.total_gpus, gpus_per_node=cfg.gpus_per_node,
                estimate_error=float(self.g["err"].get()),
            )
        except ValueError as e:
            messagebox.showerror("Invalid generator settings", str(e), parent=self)
            return
        self.app.set_jobs(jobs)

    def load(self) -> None:
        path = filedialog.askopenfilename(parent=self, filetypes=[("Workload JSON", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.app.set_jobs(load_jobs(path))
        except (OSError, ValueError, KeyError, TypeError) as e:
            messagebox.showerror("Could not load workload", str(e), parent=self)

    def save(self) -> None:
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".json",
                                            filetypes=[("Workload JSON", "*.json")])
        if path:
            save_jobs(path, self.app.jobs)
