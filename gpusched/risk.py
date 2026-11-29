"""How likely is a plan to meet its deadlines when run times are uncertain?

A plan fixes shapes, priority order and scheduler settings, then assumes every job takes exactly its
estimated time. Real run times scatter. `assess` re-runs the plan many times with run times drawn
around the estimates and reports, per workload, the probability of meeting its deadline and the
p50 / p90 finish times; and for the plan, the probability that every deadline is met.

Run times are drawn from a lognormal distribution with mean 1 and coefficient of variation
`cv` (planning.duration_cv, default 0.2) around the *nominal* estimate, that is the planned time
divided by planning.duration_margin: the margin is the cushion being tested. Each job draws its
own factor. Services and the placeholders for unavailable nodes are not perturbed.

    python main.py --plan desc.json --risk 300
"""
from __future__ import annotations

import math
import random
from dataclasses import replace

from . import planner as P
from .simulator import simulate


def _factor(rng: random.Random, cv: float) -> float:
    if cv <= 0:
        return 1.0
    sigma = math.sqrt(math.log(1 + cv * cv))
    return math.exp(rng.gauss(-sigma * sigma / 2, sigma))  # mean exactly 1


def _pct(xs: list, q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return math.nan
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def assess(plan: P.Plan, samples: int = 200, cv=None, seed: int = 0) -> dict:
    spec, cand = plan.spec, plan.candidate
    cv = spec.duration_cv if cv is None else cv
    rng = random.Random(seed)
    base_jobs = P.build_jobs(spec, cand)
    sched = P.sched_config(spec, cand)
    ends: dict = {w.name: [] for w in spec.workloads if not w.service}
    all_met = 0
    makespans = []
    for _ in range(samples):
        jobs = []
        for j in base_jobs:
            if j.duration >= P.SERVICE_HOURS / 2 or "+peak" in j.id:  # services, peaks, down-node placeholders
                jobs.append(j)
            else:
                jobs.append(replace(j, duration=max(1e-4, j.duration / spec.duration_margin * _factor(rng, cv))))
        o = P.evaluate(spec, cand, simulate(spec.cluster, jobs, sched, record_frames=False))
        met = True
        for w in spec.workloads:
            if w.service:
                continue
            end = o.per_workload[w.name]["end"]
            end = math.inf if end is None else end
            ends[w.name].append(end)
            if w.deadline_h is not None and end > w.deadline_h + 1e-9:
                met = False
        all_met += met
        makespans.append(o.makespan)
    rows = []
    for w in spec.workloads:
        if w.service:
            continue
        e = ends[w.name]
        p = None if w.deadline_h is None else sum(x <= w.deadline_h + 1e-9 for x in e) / samples
        rows.append({"name": w.name, "deadline_h": w.deadline_h, "p_meet": p,
                     "p50_end_h": round(_pct(e, 0.5), 3), "p90_end_h": round(_pct(e, 0.9), 3)})
    return {"samples": samples, "cv": cv, "margin": spec.duration_margin,
            "p_all_deadlines": all_met / samples, "makespan_p50_h": round(_pct(makespans, 0.5), 3),
            "makespan_p90_h": round(_pct(makespans, 0.9), 3), "workloads": rows}


def render(r: dict) -> str:
    out = [f"Risk: {r['samples']} runs with run times scattered by {r['cv']:.0%} (cv) around the estimates, "
           f"planned with a x{r['margin']:g} margin",
           f"  every deadline met in {r['p_all_deadlines']:.0%} of runs; makespan p50 {r['makespan_p50_h']:.1f} h, "
           f"p90 {r['makespan_p90_h']:.1f} h", "",
           f"  {'WORKLOAD':<18} {'DEADLINE':>8} {'P(MEET)':>8} {'P50 END':>8} {'P90 END':>8}"]
    for w in r["workloads"]:
        if w["deadline_h"] is None:
            continue
        flag = "  <- at risk" if w["p_meet"] < 0.9 else ""
        out.append(f"  {w['name'][:18]:<18} {w['deadline_h']:>8.1f} {w['p_meet']:>8.0%} {w['p50_end_h']:>8.1f} "
                   f"{w['p90_end_h']:>8.1f}{flag}")
    return "\n".join(out)
