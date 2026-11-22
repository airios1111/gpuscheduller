"""Main window."""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from ..simulator import simulate
from .compare_tab import CompareTab
from .live_dashboard import LiveDashboard
from .mig_tab import MigTab
from .sidebar import Sidebar
from .simulation_tab import SimulationTab
from .tutorial_tab import TutorialTab
from .workload_tab import WorkloadTab


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("GPU Scheduler Lab — cluster allocation simulator")
        self.geometry("1440x900")
        self.minsize(1100, 700)
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        elif "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Treeview", rowheight=20)

        self.jobs = []
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        self.sidebar = Sidebar(self, self)
        self.sidebar.grid(row=0, column=0, sticky="ns")
        self.nb = ttk.Notebook(self)
        self.nb.grid(row=0, column=1, sticky="nsew", padx=(0, 6), pady=6)

        self.tutorial = TutorialTab(self.nb, self)
        self.workload = WorkloadTab(self.nb, self)
        self.sim = SimulationTab(self.nb, self)
        self.compare = CompareTab(self.nb, self)
        self.mig = MigTab(self.nb, self)
        self.live = LiveDashboard(self.nb)
        self.tabs = {"tutorial": self.tutorial, "workload": self.workload, "sim": self.sim,
                     "compare": self.compare, "mig": self.mig, "live": self.live}
        for key, label in (("tutorial", "  Tutorial  "), ("workload", "  Workload  "), ("sim", "  Simulation  "),
                           ("compare", "  Compare  "), ("mig", "  MIG planner  "), ("live", "  ⚡ Live control  ")):
            self.nb.add(self.tabs[key], text=label)

        self.nb.bind("<<NotebookTabChanged>>", self._tab_changed)
        self.bind("<F5>", lambda e: self.run_simulation())
        self.bind("<space>", lambda e: self._space(e))
        self.sidebar.load_preset()

    def _tab_changed(self, _event=None) -> None:
        # The scenario sidebar drives the replay simulator; the Live tab has its own controls.
        if self.nb.select() == str(self.live):
            self.sidebar.grid_remove()
            self.nb.grid_configure(padx=6)
        else:
            self.sidebar.grid()
            self.nb.grid_configure(padx=(0, 6))

    def _space(self, event) -> None:
        if self.nb.select() == str(self.sim) and not isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Text)):
            self.sim.toggle_play()

    def select_tab(self, key: str) -> None:
        self.nb.select(self.tabs[key])

    def set_jobs(self, jobs) -> None:
        self.jobs = list(jobs)
        self.workload.refresh()

    def run_simulation(self, show_tab: str = "sim") -> None:
        if not self.jobs:
            messagebox.showinfo("No jobs", "Load a scenario or add jobs in the Workload tab first.", parent=self)
            return
        try:
            cfg = self.sidebar.cluster_config()
            sched = self.sidebar.sched_config()
            result = simulate(cfg, self.jobs, sched)
        except (ValueError, RuntimeError, tk.TclError) as e:
            messagebox.showerror("Cannot run simulation", str(e), parent=self)
            return
        m = result.metrics
        status = (f"Last run: {m['Jobs completed']} jobs done · makespan {m['Makespan']:,.1f} · "
                  f"avg wait {m['Avg wait']:,.1f} · GPU allocation {m['GPU allocation %']:,.0f}%")
        if result.deadlocked:
            status += f"\n⚠ {len(result.stuck)} job(s) stuck: deadlock or starvation"
        self.sidebar.status.configure(text=status, foreground="#b00020" if result.deadlocked else "#555")
        self.sim.set_result(result)
        if show_tab:
            self.select_tab(show_tab)


def main() -> None:
    App().mainloop()
