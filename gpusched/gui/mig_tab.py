"""MIG planner tab: pack MIG instances onto GPUs with valid start offsets."""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from ..mig import COMPUTE_SLOTS, GPU_MODELS, MEM_SLOTS, pack

PROFILE_COLORS = {7: "#4e79a7", 4: "#f28e2b", 3: "#59a14f", 2: "#e15759", 1: "#76b7b2"}

QUICK = {
    "Inference farm: 14 x 1g": {1: 14},
    "Mixed: 2 x 3g + 3 x 2g + 4 x 1g": {3: 2, 2: 3, 1: 4},
    "Hard case: 4 x 4g + 4 x 3g": {4: 4, 3: 4},
    "Fragmenting: 5 x 2g + 5 x 1g": {2: 5, 1: 5},
}


class MigTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master, padding=8)
        self.app = app
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        left = ttk.Frame(self)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 8))
        ttk.Label(left, text="GPU model").grid(row=0, column=0, sticky="w")
        self.model = tk.StringVar(value=next(iter(GPU_MODELS)))
        cb = ttk.Combobox(left, textvariable=self.model, values=list(GPU_MODELS), state="readonly", width=20)
        cb.grid(row=0, column=1, sticky="w")
        cb.bind("<<ComboboxSelected>>", lambda e: self._build_profiles())
        ttk.Label(left, text="GPUs available").grid(row=1, column=0, sticky="w")
        self.max_gpus = tk.IntVar(value=4)
        ttk.Spinbox(left, from_=1, to=64, textvariable=self.max_gpus, width=6).grid(row=1, column=1, sticky="w", pady=2)
        self.prof_box = ttk.LabelFrame(left, text="Instances requested", padding=6)
        self.prof_box.grid(row=2, column=0, columnspan=2, sticky="ew", pady=6)
        self.counts: dict = {}
        self._build_profiles()
        ttk.Button(left, text="Pack", command=self.run).grid(row=3, column=0, columnspan=2, sticky="ew")
        qb = ttk.LabelFrame(left, text="Quick examples", padding=6)
        qb.grid(row=4, column=0, columnspan=2, sticky="ew", pady=6)
        for name in QUICK:
            ttk.Button(qb, text=name, command=lambda n=name: self._quick(n)).pack(fill="x", pady=1)
        info = ("A MIG GPU has 8 memory slices and 7 compute slices.\n"
                "Each profile may only start at fixed offsets:\n"
                "  7g: 0   4g: 0   3g: 0,4\n  2g: 0,2,4   1g: 0–6\n"
                "So 1g instances can never use slice 7, and a 4g\n"
                "blocks a second 4g. Packing is first-fit\n"
                "decreasing over those valid offsets.")
        ttk.Label(left, text=info, foreground="#555", justify="left").grid(row=5, column=0, columnspan=2, sticky="w")

        self.canvas = tk.Canvas(self, background="white", highlightthickness=1, highlightbackground="#ccc")
        self.canvas.grid(row=0, column=1, sticky="nsew")
        self.canvas.bind("<Configure>", lambda e: self._draw())
        self.summary = ttk.Label(self, text="", justify="left")
        self.summary.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.plan = None

    def _build_profiles(self) -> None:
        for w in self.prof_box.winfo_children():
            w.destroy()
        self.counts = {}
        for i, name in enumerate(GPU_MODELS[self.model.get()]):
            var = tk.IntVar(value=0)
            self.counts[name] = var
            ttk.Label(self.prof_box, text=name, width=10).grid(row=i, column=0, sticky="w")
            ttk.Spinbox(self.prof_box, from_=0, to=64, textvariable=var, width=6).grid(row=i, column=1, pady=1)
        self.plan = None
        self._draw()

    def _quick(self, name: str) -> None:
        by_compute = QUICK[name]
        for pname, var in self.counts.items():
            var.set(by_compute.get(GPU_MODELS[self.model.get()][pname].compute, 0))
        self.run()

    def run(self) -> None:
        try:
            req = {k: int(v.get()) for k, v in self.counts.items()}
            self.plan = pack(req, self.model.get(), int(self.max_gpus.get()))
        except (ValueError, tk.TclError) as e:
            messagebox.showerror("Invalid request", str(e), parent=self)
            return
        p = self.plan
        compute = sum(g.compute_used() for g in p.gpus)
        mem = sum(len(g.mem_used()) for g in p.gpus)
        used = max(1, p.gpus_used)
        text = (f"GPUs used: {p.gpus_used}/{len(p.gpus)}   ·   compute slices used {compute}/{used * COMPUTE_SLOTS} "
                f"on used GPUs   ·   memory slices {mem}/{used * MEM_SLOTS}")
        if p.unplaced:
            text += f"\nCould NOT place {len(p.unplaced)}: " + ", ".join(lbl for _, lbl in p.unplaced) + \
                    "  → add GPUs or choose smaller profiles."
        self.summary.configure(text=text, foreground="#b00020" if p.unplaced else "#222")
        self._draw()

    def _draw(self) -> None:
        cv = getattr(self, "canvas", None)
        if cv is None:  # called while the tab is still being built
            return
        cv.delete("all")
        if not getattr(self, "plan", None):
            cv.create_text(12, 20, anchor="w", fill="#888", text="Choose instance counts and press Pack.")
            return
        w = max(cv.winfo_width(), 400)
        left, slot_w = 70, (w - 140) / MEM_SLOTS
        cv.create_text(left, 8, anchor="nw", font=("Segoe UI", 8), fill="#555",
                       text="memory slice →  " + "   ".join(str(i) for i in range(MEM_SLOTS)))
        for row, g in enumerate(self.plan.gpus):
            y = 28 + row * 44
            cv.create_text(8, y + 16, anchor="w", text=f"GPU {g.index}", font=("Segoe UI", 9, "bold"))
            for s in range(MEM_SLOTS):
                cv.create_rectangle(left + s * slot_w, y, left + (s + 1) * slot_w, y + 32,
                                    fill="#f1f3f5", outline="#d0d4d9")
            for prof, start, label in g.instances:
                x0 = left + start * slot_w
                x1 = left + (start + prof.mem_slots) * slot_w
                cv.create_rectangle(x0 + 2, y + 2, x1 - 2, y + 30, fill=PROFILE_COLORS[prof.compute], outline="#333")
                cv.create_text((x0 + x1) / 2, y + 16, text=label, font=("Segoe UI", 8, "bold"), fill="white")
            cv.create_text(w - 8, y + 16, anchor="e", font=("Segoe UI", 8), fill="#555",
                           text=f"{g.compute_used()}/7 SM")
