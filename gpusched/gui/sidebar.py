"""Left-hand settings panel: scenario presets, cluster and scheduler settings."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from ..model import TOPOLOGIES, ClusterConfig
from ..placement import PLACEMENTS
from ..simulator import BLOCKING_MODES, QUEUE_ORDERS, SchedulerConfig
from ..workloads import PRESETS, Scenario
from .common import format_quotas, inverse, parse_quotas


class Sidebar(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master, padding=8)
        self.app = app
        self.columnconfigure(0, weight=1)

        # --- scenario ---------------------------------------------------
        box = ttk.LabelFrame(self, text="Scenario", padding=6)
        box.grid(row=0, column=0, sticky="ew")
        box.columnconfigure(0, weight=1)
        self.preset = tk.StringVar(value=next(iter(PRESETS)))
        cb = ttk.Combobox(box, textvariable=self.preset, values=list(PRESETS), state="readonly", width=38)
        cb.grid(row=0, column=0, sticky="ew")
        ttk.Button(box, text="Load", command=self.load_preset).grid(row=0, column=1, padx=(4, 0))
        self.desc = ttk.Label(box, text="", wraplength=300, foreground="#444", justify="left")
        self.desc.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))

        # --- cluster ----------------------------------------------------
        box = ttk.LabelFrame(self, text="Cluster", padding=6)
        box.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        box.columnconfigure(1, weight=1)
        self.nodes = tk.IntVar(value=2)
        self.gpus = tk.IntVar(value=8)
        self.npr = tk.IntVar(value=4)
        self.topology = tk.StringVar(value=next(iter(TOPOLOGIES)))
        self._spin(box, 0, "Nodes", self.nodes, 1, 128)
        self._spin(box, 1, "GPUs per node", self.gpus, 1, 16)
        self._spin(box, 2, "Nodes per rack", self.npr, 1, 128)
        ttk.Label(box, text="Intra-node topology").grid(row=3, column=0, sticky="w")
        ttk.Combobox(box, textvariable=self.topology, values=list(TOPOLOGIES), state="readonly",
                     width=22).grid(row=3, column=1, sticky="ew", pady=1)

        # --- scheduler --------------------------------------------------
        box = ttk.LabelFrame(self, text="Scheduler", padding=6)
        box.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        box.columnconfigure(1, weight=1)
        self.placement = tk.StringVar(value=next(iter(PLACEMENTS)))
        self.order = tk.StringVar(value=next(iter(QUEUE_ORDERS)))
        self.blocking = tk.StringVar(value=next(iter(BLOCKING_MODES)))
        for r, (label, var, values) in enumerate((
            ("Placement", self.placement, PLACEMENTS),
            ("Queue order", self.order, QUEUE_ORDERS),
            ("When head is blocked", self.blocking, BLOCKING_MODES),
        )):
            ttk.Label(box, text=label).grid(row=r, column=0, sticky="w")
            ttk.Combobox(box, textvariable=var, values=list(values), state="readonly",
                         width=26).grid(row=r, column=1, sticky="ew", pady=1)
        self.gang = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Gang scheduling (all pods or none)", variable=self.gang).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))

        # --- quotas -----------------------------------------------------
        box = ttk.LabelFrame(self, text="Team quotas (Kueue-style)", padding=6)
        box.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        box.columnconfigure(0, weight=1)
        self.quotas_on = tk.BooleanVar(value=False)
        self.quotas = tk.StringVar(value="team-a=8, team-b=8")
        self.borrowing = tk.BooleanVar(value=True)
        self.preemption = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text="Enforce quotas", variable=self.quotas_on).grid(row=0, column=0, sticky="w")
        ttk.Entry(box, textvariable=self.quotas).grid(row=1, column=0, sticky="ew", pady=2)
        ttk.Label(box, text="team=GPUs, comma separated. Teams not listed get 0.",
                  foreground="#666").grid(row=2, column=0, sticky="w")
        ttk.Checkbutton(box, text="Borrow idle quota from other teams", variable=self.borrowing).grid(
            row=3, column=0, sticky="w")
        ttk.Checkbutton(box, text="Preempt borrowers to reclaim quota", variable=self.preemption).grid(
            row=4, column=0, sticky="w")

        # --- run --------------------------------------------------------
        style = ttk.Style(self)
        style.configure("Run.TButton", font=("Segoe UI", 11, "bold"), padding=6)
        ttk.Button(self, text="▶  Run simulation", style="Run.TButton", command=app.run_simulation).grid(
            row=4, column=0, sticky="ew", pady=(12, 0))
        self.status = ttk.Label(self, text="", foreground="#555", wraplength=300, justify="left")
        self.status.grid(row=5, column=0, sticky="ew", pady=(6, 0))

    @staticmethod
    def _spin(box, row, label, var, lo, hi):
        ttk.Label(box, text=label).grid(row=row, column=0, sticky="w")
        ttk.Spinbox(box, from_=lo, to=hi, textvariable=var, width=8).grid(row=row, column=1, sticky="w", pady=1)

    # ---------------------------------------------------------------- api
    def load_preset(self, name: str | None = None) -> Scenario:
        if name:
            self.preset.set(name)
        sc = PRESETS[self.preset.get()]()
        self.apply_scenario(sc)
        self.app.set_jobs(sc.jobs)
        return sc

    def apply_scenario(self, sc: Scenario) -> None:
        self.desc.configure(text=sc.description)
        c = sc.cluster
        self.nodes.set(c.nodes)
        self.gpus.set(c.gpus_per_node)
        self.npr.set(c.nodes_per_rack)
        self.topology.set(inverse(TOPOLOGIES, c.topology))
        self.apply_sched(sc.sched)

    def apply_sched(self, s: SchedulerConfig) -> None:
        self.placement.set(inverse(PLACEMENTS, s.placement))
        self.order.set(inverse(QUEUE_ORDERS, s.order))
        self.blocking.set(inverse(BLOCKING_MODES, s.blocking))
        self.gang.set(s.gang)
        self.quotas_on.set(bool(s.quotas))
        if s.quotas:
            self.quotas.set(format_quotas(s.quotas))
        self.borrowing.set(s.borrowing)
        self.preemption.set(s.preemption)

    def cluster_config(self) -> ClusterConfig:
        return ClusterConfig(
            nodes=int(self.nodes.get()),
            gpus_per_node=int(self.gpus.get()),
            topology=TOPOLOGIES[self.topology.get()],
            nodes_per_rack=int(self.npr.get()),
        )

    def sched_config(self) -> SchedulerConfig:
        return SchedulerConfig(
            placement=PLACEMENTS[self.placement.get()],
            order=QUEUE_ORDERS[self.order.get()],
            blocking=BLOCKING_MODES[self.blocking.get()],
            gang=bool(self.gang.get()),
            quotas=parse_quotas(self.quotas.get()) if self.quotas_on.get() else None,
            borrowing=bool(self.borrowing.get()),
            preemption=bool(self.preemption.get()),
        )
