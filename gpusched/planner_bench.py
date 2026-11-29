"""Benchmark the workload planner against standard scheduling policies and against the optimum.

Two questions, answered on randomly generated workload descriptions (seeded, reproducible):

1. **Against production-style policies.** A batch scheduler such as Slurm or Kueue runs each
   job at the size the user asked for, in a fixed queue order. We model five such policies,
   each with "sensible" user-requested sizes (the scaling knee of every elastic job):

       fifo             submission order, strict FIFO (no backfill)
       fifo+backfill    submission order, EASY backfill (Slurm's default behaviour)
       priority+bf      highest priority first, EASY backfill
       edf+bf           earliest deadline first, EASY backfill
       sjf+bf           shortest job first, EASY backfill

   and compare them with the planner, which also chooses the sizes.

2. **Against the optimum.** On small instances (at most 5 workloads) we enumerate *every*
   allocation in the planner's decision space (every shape, every priority order, every
   placement policy and blocking mode) and report how far the planner's score is from the best.

All plans are scored with planner.evaluate: unfinished workloads first, then weighted lateness,
then the description's objective.

    python -m gpusched.planner_bench                 # both benchmarks, default sizes
    python -m gpusched.planner_bench --instances 40 --small 30 --budget 300
"""
from __future__ import annotations

import argparse
import itertools
import math
import random
import statistics
import sys
import time
from typing import Optional

from . import planner as P

POLICIES = ("fifo", "fifo+backfill", "priority+bf", "edf+bf", "sjf+bf")


# --------------------------------------------------------------------------- instances
def random_description(seed: int, size: str = "medium") -> dict:
    """A random but valid workload description. size: 'small' (<= 5 workloads) or 'medium'."""
    rng = random.Random(seed)
    small = size == "small"
    nodes = rng.randint(1, 2) if small else rng.randint(2, 6)
    n = rng.randint(3, 5) if small else rng.randint(8, 16)
    topo = rng.choice(["nvswitch", "nvswitch", "quads", "pcie"])
    cluster = {"nodes": nodes, "gpus_per_node": 8, "gpu": "H100-80GB", "topology": topo,
               "nodes_per_rack": 2, "price_per_gpu_hour": 2.5}
    cap = nodes * 8
    workloads, has_service = [], False
    for i in range(n):
        d: dict = {"name": f"w{i:02d}"}
        r = rng.random()
        if r < 0.08 and not has_service and not small and nodes >= 2:
            has_service = True
            d.update(kind="inference", params_b=rng.choice([1, 8]), precision="fp8",
                     qps=rng.choice([10, 20, 40]), output_tokens=200)
        elif r < 0.45:
            d.update(kind="training", gpu_hours=round(rng.uniform(4, 6 * cap), 1),
                     parallel_fraction=rng.choice([0.99, 0.995, 0.999]))
            if rng.random() < 0.3:
                d["min_gpus"] = rng.choice([2, 4, 8])
        elif r < 0.6 and not small:
            d.update(kind="training", params_b=rng.choice([7, 8, 13]), tokens_b=round(rng.uniform(0.05, 0.6), 2),
                     method=rng.choice(["lora", "lora", "full"]))
        else:
            d.update(kind="batch", gpus=rng.choice([1, 1, 2, 4, 8]), hours=round(rng.uniform(0.5, 4), 1),
                     count=rng.randint(1, 4 if small else 8))
        if d["kind"] != "inference":
            if rng.random() < 0.4:
                d["submit_h"] = round(rng.uniform(0, 6), 1)
            if rng.random() < 0.6:
                lo, hi = (1, 10) if small else (2, 24)
                d["deadline_h"] = round(d.get("submit_h", 0) + rng.uniform(lo, hi), 1)
            d["priority"] = rng.choice([1, 1, 1, 2, 3])
        workloads.append(d)
    return {"cluster": cluster, "objective": "deadlines", "workloads": workloads}


def random_spec(seed: int, size: str = "medium") -> P.PlanSpec:
    """The first valid description drawn from seed, seed + 10007, ... (some draws do not fit)."""
    for k in range(100):
        try:
            spec = P.parse_spec(random_description(seed + 10007 * k, size))
        except P.SpecError:
            continue
        if not spec.warnings:  # skip jobs that could only start after a service ends
            return spec
    raise RuntimeError(f"no valid instance near seed {seed}")


# --------------------------------------------------------------------------- policies
def _knee(spec: P.PlanSpec) -> tuple:
    """Each job at its scaling knee, capped to what fits beside the services (what a user would ask for)."""
    room = spec.cluster.total_gpus - sum(w.shapes[0].total_gpus for w in spec.workloads if w.service)
    out = []
    for w, k in zip(spec.workloads, P._shape_seeds(spec)["scaling knee"]):
        while k > 0 and not w.service and w.shapes[k].gpus > room:
            k -= 1
        out.append(k)
    return tuple(out)


def policy_candidate(spec: P.PlanSpec, name: str) -> P.Candidate:
    """A production-style allocation: user-requested sizes, a fixed queue order and EASY backfill."""
    shapes = _knee(spec)
    orders = P._orders(spec, shapes)
    order, blocking = {
        "fifo": (orders["as written"], "strict"),
        "fifo+backfill": (orders["as written"], "backfill"),
        "priority+bf": (orders["priority"], "backfill"),
        "edf+bf": (orders["earliest deadline"], "backfill"),
        "sjf+bf": (orders["shortest first"], "backfill"),
    }[name]
    return P.Candidate(shapes, order, "firstfit", blocking)


# --------------------------------------------------------------------------- exhaustive optimum
def decision_space_size(spec: P.PlanSpec) -> int:
    idx = [i for i, w in enumerate(spec.workloads) if not w.service]
    shapes = math.prod(len(w.shapes) for w in spec.workloads)
    return shapes * math.factorial(len(idx)) * len(P.PLACEMENT_OPTIONS) * len(P.BLOCKING_OPTIONS)


def exhaustive(spec: P.PlanSpec) -> P.Outcome:
    """The best outcome over the planner's whole decision space (every shape, order and policy)."""
    idx = [i for i, w in enumerate(spec.workloads) if not w.service]
    best: Optional[P.Outcome] = None
    for shapes in itertools.product(*(range(len(w.shapes)) for w in spec.workloads)):
        for order in itertools.permutations(idx):
            for pl in P.PLACEMENT_OPTIONS:
                for bl in P.BLOCKING_OPTIONS:
                    o = P.evaluate(spec, P.Candidate(shapes, order, pl, bl))
                    if best is None or o.score < best.score:
                        best = o
    return best


# --------------------------------------------------------------------------- runners
def _row(o: P.Outcome) -> dict:
    return {"score": o.score, "misses": o.misses, "late": o.tardiness, "jct": o.mean_jct,
            "makespan": o.makespan, "gpu_h": o.gpu_hours, "unfinished": o.unfinished}


def compare_policies(instances: int = 30, budget: int = 300, seed: int = 0, size: str = "medium") -> dict:
    """Run the planner and every policy on `instances` random descriptions."""
    rows = []
    for k in range(instances):
        spec = random_spec(1000 + seed * 100_000 + k, size)
        r = {p: _row(P.evaluate(spec, policy_candidate(spec, p))) for p in POLICIES}
        t0 = time.perf_counter()
        plan = P.optimize(spec, budget, seed=k, verify=False)
        r["planner"] = _row(plan.best)
        r["planner"]["seconds"] = time.perf_counter() - t0
        rows.append(r)
    return {"rows": rows, "summary": summarize(rows)}


def summarize(rows: list) -> dict:
    names = list(POLICIES) + ["planner"]
    out = {}
    for p in names:
        v = [r[p] for r in rows]
        best_policy = [min((r[q]["score"] for q in POLICIES)) for r in rows]
        out[p] = {
            "misses": sum(x["misses"] for x in v),
            "late": sum(x["late"] for x in v),
            "jct": statistics.mean(x["jct"] for x in v),
            "makespan": statistics.mean(x["makespan"] for x in v),
            "gpu_h": sum(x["gpu_h"] for x in v),
            "unfinished": sum(x["unfinished"] for x in v),
            # instances where this plan is at least as good as the best production policy
            "ties_or_beats_best_policy": sum(x["score"] <= b + 1e-6 for x, b in zip(v, best_policy)),
        }
    return out


def optimality_gap(instances: int = 20, budget: int = 300, seed: int = 0) -> dict:
    """Planner vs the exhaustive optimum on small instances."""
    rows = []
    for k in range(instances):
        spec = random_spec(5000 + seed * 100_000 + k, "small")
        if decision_space_size(spec) > 60_000:
            continue
        opt = exhaustive(spec)
        plan = P.optimize(spec, budget, seed=k, verify=False)
        rows.append({"space": decision_space_size(spec), "opt": opt.score, "planner": plan.best.score,
                     "opt_late": opt.tardiness, "planner_late": plan.best.tardiness,
                     "evaluations": plan.evaluations})
    optimal = sum(r["planner"] <= r["opt"] + 1e-6 for r in rows)
    gaps = [(r["planner"] - r["opt"]) / max(1e-9, abs(r["opt"])) for r in rows]
    return {"rows": rows, "instances": len(rows), "optimal": optimal,
            "mean_gap": statistics.mean(gaps) if gaps else 0.0, "max_gap": max(gaps, default=0.0),
            "late_found": sum(r["planner_late"] for r in rows), "late_optimal": sum(r["opt_late"] for r in rows)}


def report(cmp: dict, gap: dict) -> str:
    s = cmp["summary"]
    n = len(cmp["rows"])
    out = [f"Planner vs production-style policies on {n} random descriptions "
           "(user-requested sizes = each job's scaling knee):", "",
           f"{'policy':<15}{'misses':>8}{'w.late h':>10}{'mean JCT h':>12}{'makespan h':>12}{'GPU-h':>10}"
           f"{'unfin.':>8}{'>= best policy':>16}"]
    for p in list(POLICIES) + ["planner"]:
        x = s[p]
        out.append(f"{p:<15}{x['misses']:>8}{x['late']:>10.1f}{x['jct']:>12.2f}{x['makespan']:>12.2f}"
                   f"{x['gpu_h']:>10.0f}{x['unfinished']:>8}{x['ties_or_beats_best_policy']:>11}/{n}")
    out += ["", f"Planner vs the exhaustive optimum on {gap['instances']} small descriptions "
            "(every shape x order x placement x blocking):",
            f"  optimal on {gap['optimal']}/{gap['instances']}; mean score gap {gap['mean_gap']:.2%}, "
            f"max {gap['max_gap']:.2%}; weighted lateness found {gap['late_found']:.1f} h vs optimal "
            f"{gap['late_optimal']:.1f} h"]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gpusched.planner_bench", description=__doc__.split("\n")[0])
    ap.add_argument("--instances", type=int, default=30, help="random medium descriptions for the policy comparison")
    ap.add_argument("--small", type=int, default=20, help="random small descriptions for the optimality check")
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    cmp = compare_policies(args.instances, args.budget, args.seed)
    gap = optimality_gap(args.small, args.budget, args.seed)
    print(report(cmp, gap))
    print(f"\n({time.perf_counter() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
