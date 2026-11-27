"""Twenty workload descriptions, from easy to very hard, and a runner that plans and checks each one.

    python -m gpusched.planner_suite                 # plan all 20 levels, print the scorecard
    python -m gpusched.planner_suite --level 14 -v   # one level, with the full plan
    python -m gpusched.planner_suite --export examples/workloads   # write the 20 JSON files

Every level is planned by gpusched.planner, and every winning allocation is replayed by
gpusched.verify. The scorecard checks four more things:
  * the plan is never worse than the naive allocation (minimum GPUs, submission order, first-fit,
    strict FIFO) on the planner's own objective;
  * every workload whose deadline is "feasible" (marked so in the level) meets it;
  * every shape respects the workload's memory floor;
  * the makespan is compared with a lower bound (total work / GPUs, or the longest job), so
    "how far from optimal" is visible, not only "better than naive".
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field

from . import planner as P


@dataclass
class Level:
    number: int
    difficulty: str
    title: str
    challenge: str
    spec: dict
    must_meet: tuple = ()  # workloads whose deadlines are achievable and must be met
    allow_misses: bool = False  # oversubscribed on purpose: some deadline has to slip
    expect: dict = field(default_factory=dict)  # name -> minimum GPUs the planner must choose


def _c(nodes, gpn=8, gpu="H100-80GB", topology="nvswitch", per_rack=4, price=2.5):
    return {"nodes": nodes, "gpus_per_node": gpn, "gpu": gpu, "topology": topology,
            "nodes_per_rack": per_rack, "price_per_gpu_hour": price}


def _b(name, gpus, hours, count=1, **kw):
    return {"name": name, "kind": "batch", "gpus": gpus, "hours": hours, "count": count, **kw}


def _t(name, **kw):
    return {"name": name, "kind": "training", **kw}


def _i(name, **kw):
    return {"name": name, "kind": "inference", **kw}


def _random_mix(rng: random.Random, n: int, gpn: int, nodes: int, teams, horizon: float, prefix="w") -> list:
    """A reproducible mix of sweeps, fine-tunes, elastic training and evaluations."""
    out = []
    for i in range(n):
        r = rng.random()
        team = rng.choice(teams)
        submit = round(rng.uniform(0, horizon * 0.4), 1) if rng.random() < 0.5 else 0
        name = f"{prefix}{i:02d}"
        if r < 0.3:
            out.append(_b(name, rng.choice([1, 1, 2, 4]), rng.choice([0.5, 1, 2, 3]), rng.randint(2, 10),
                          team=team, submit_h=submit))
        elif r < 0.5:
            out.append(_b(name, rng.choice([4, 8, 2 * gpn]), rng.choice([1, 2, 4]), team=team, submit_h=submit,
                          priority=rng.choice([1, 2])))
        elif r < 0.75:
            gh = rng.choice([16, 48, 96, 200])
            item = _t(name, gpu_hours=gh, parallel_fraction=rng.choice([0.98, 0.995, 0.999]), team=team,
                      submit_h=submit, max_gpus=min(nodes * gpn, rng.choice([8, 16, 32, 64])))
            if rng.random() < 0.6:
                item["deadline_h"] = round(submit + horizon * rng.uniform(0.5, 1.0), 1)
                item["priority"] = rng.choice([1, 2, 3])
            out.append(item)
        else:
            item = _t(name, params_b=rng.choice([1, 3, 8, 13]), tokens_b=rng.choice([0.2, 0.5, 1]),
                      method=rng.choice(["full", "lora", "lora"]), team=team, submit_h=submit)
            if rng.random() < 0.5:
                item["deadline_h"] = round(submit + horizon, 1)
            out.append(item)
    return out


def levels() -> list:
    L = []

    def add(diff, title, challenge, spec, **kw):
        L.append(Level(len(L) + 1, diff, title, challenge, spec, **kw))

    # ---------------------------------------------------------------- easy
    add("easy", "One job", "a single 4-GPU job on one node",
        {"cluster": _c(1), "workloads": [_b("solo", 4, 2)]})
    add("easy", "Everything fits", "three jobs that run side by side",
        {"cluster": _c(1), "workloads": [_b("a", 4, 2), _b("b", 2, 1), _b("c", 2, 3)]})
    add("easy", "A queue", "a 16-job sweep on one node: wave after wave",
        {"cluster": _c(1), "objective": "makespan", "workloads": [_b("sweep", 1, 1, 16)]})
    add("easy", "Fragmentation", "four 2-GPU jobs and a 6-GPU job on two nodes; spreading strands the 6",
        {"cluster": _c(2), "objective": "jct",
         "workloads": [_b("small", 2, 4, 4), _b("big", 6, 2, submit_h=0.1)]})
    # ---------------------------------------------------------------- medium
    add("medium", "Deadline ordering", "submission order misses deadlines; earliest-deadline-first meets all",
        {"cluster": _c(1), "workloads": [
            _b("report", 8, 3, deadline_h=12), _b("demo", 8, 2, deadline_h=2),
            _b("paper", 8, 4, deadline_h=9), _b("ablation", 8, 1, deadline_h=3)]},
        must_meet=("report", "demo", "paper", "ablation"))
    add("medium", "Widen to make it", "elastic training must use 2+ nodes to meet its deadline",
        {"cluster": _c(4), "objective": "cost", "workloads": [
            _t("pretrain", gpu_hours=128, parallel_fraction=0.995, deadline_h=6)]},
        must_meet=("pretrain",), expect={"pretrain": 24})
    add("medium", "Serve and train", "an inference service reserves GPUs; training shares the rest",
        {"cluster": _c(2), "workloads": [
            _i("chat", params_b=8, precision="fp8", qps=40, output_tokens=300),
            _t("ft", params_b=8, tokens_b=1, method="lora", deadline_h=10),
            _b("evals", 1, 1, 6)]}, must_meet=("ft",))
    add("medium", "Gang jobs and backfill", "two whole-cluster gang jobs with short jobs to slot into gaps",
        {"cluster": _c(2), "objective": "jct", "workloads": [
            _b("gang-a", 16, 4), _b("short", 2, 1, 6), _b("gang-b", 16, 4, submit_h=0.5), _b("long", 4, 9)]})
    add("medium", "Staggered arrivals", "jobs arrive over the day with deadlines relative to arrival",
        {"cluster": _c(2), "workloads": [
            _b("nightly", 8, 3, submit_h=0, deadline_h=4), _t("ft", gpu_hours=40, submit_h=1, deadline_h=8),
            _b("hotfix", 4, 1, submit_h=2, deadline_h=3.5, priority=5), _b("sweep", 1, 2, 8, submit_h=3)]},
        must_meet=("nightly", "ft", "hotfix"))
    add("medium", "Memory floor", "a 70B full fine-tune needs >= 17 GPUs just to hold its state",
        {"cluster": _c(4), "workloads": [
            _t("llama-70b", params_b=70, tokens_b=0.3, deadline_h=12, priority=3),
            _b("small", 4, 2, 4)]},
        must_meet=("llama-70b",), expect={"llama-70b": 24})
    # ---------------------------------------------------------------- hard
    add("hard", "Priorities under scarcity", "not everything fits by its deadline; high priority must win",
        {"cluster": _c(1), "workloads": [
            _b("vip", 8, 4, deadline_h=4, priority=10), _b("normal", 8, 4, deadline_h=4),
            _b("bulk", 4, 2, 3, deadline_h=8)]},
        must_meet=("vip",), allow_misses=True)
    add("hard", "Team quotas", "three teams with quotas and borrowing, competing training and sweeps",
        {"cluster": _c(4), "quotas": {"nlp": 16, "vision": 8, "research": 8}, "workloads": [
            _t("nlp-ft", gpu_hours=96, team="nlp", deadline_h=10, priority=2),
            _t("vit", gpu_hours=64, team="vision", deadline_h=14),
            _b("rs-sweep", 1, 2, 16, team="research", deadline_h=6),
            _b("nlp-eval", 4, 1, 3, team="nlp", submit_h=4)]},
        must_meet=("nlp-ft", "vit", "rs-sweep"))
    add("hard", "PCIe-only cluster", "no NVLink: wide jobs scale badly, so widening costs more GPU-hours",
        {"cluster": _c(4, topology="pcie"), "objective": "cost", "workloads": [
            _t("a", gpu_hours=60, deadline_h=12), _t("b", gpu_hours=60, deadline_h=20),
            _t("c", gpu_hours=30, deadline_h=6), _b("d", 2, 3, 4)]},
        must_meet=("a", "b", "c"))
    add("hard", "Small-memory GPUs", "A100-40GB: LoRA and QLoRA fit where full fine-tuning would not",
        {"cluster": _c(4, gpu="A100-40GB"), "workloads": [
            _t("mistral-lora", params_b=7, tokens_b=0.5, method="lora", deadline_h=24),
            _t("llama-qlora", params_b=70, tokens_b=0.05, method="qlora", deadline_h=24, priority=2),
            _t("tiny-full", params_b=1, tokens_b=1, deadline_h=24),
            _i("embed", params_b=1, replicas=2)]},
        must_meet=("mistral-lora", "llama-qlora", "tiny-full"))
    add("hard", "Services eat the cluster", "services hold most GPUs; batch work lives in the remainder",
        {"cluster": _c(4), "workloads": [
            _i("llm-70b", params_b=70, precision="fp8", qps=6, output_tokens=400),
            _i("llm-8b", params_b=8, qps=30, output_tokens=200),
            _i("rerank", params_b=1, replicas=4),
            _t("ft", gpu_hours=40, max_gpus=8, deadline_h=12), _b("evals", 1, 1, 10, deadline_h=6)]},
        must_meet=("ft", "evals"))
    # ---------------------------------------------------------------- very hard
    add("very hard", "Busy research cluster", "16 mixed workloads, tight deadlines, arrivals spread out",
        {"cluster": _c(4, per_rack=2), "workloads": _random_mix(random.Random(16), 16, 8, 4,
                                                               ("nlp", "vision", "rl"), 24)})
    add("very hard", "Oversubscribed week", "demand exceeds capacity before the deadlines; minimise lateness",
        {"cluster": _c(2), "workloads": [
            _t(f"proj{i}", gpu_hours=g, deadline_h=d, priority=p, parallel_fraction=0.99)
            for i, (g, d, p) in enumerate([(120, 10, 3), (80, 8, 1), (64, 6, 2), (100, 12, 1),
                                           (40, 4, 5), (60, 9, 2), (90, 14, 1)])]},
        allow_misses=True)
    add("very hard", "Big-model production", "405B fine-tune, 70B serving, 8B jobs on 8 H200 nodes",
        {"cluster": _c(8, gpu="H200-141GB", per_rack=4), "workloads": [
            _i("serve-70b", params_b=70, precision="fp8", qps=10, output_tokens=500),
            _t("llama-405b", params_b=405, tokens_b=0.05, method="lora", deadline_h=24, priority=3),
            _t("llama-70b-full", params_b=70, tokens_b=0.4, deadline_h=36, priority=2),
            _t("code-8b", params_b=8, tokens_b=2, deadline_h=12),
            _b("sweep", 1, 2, 24, deadline_h=10), _b("redteam", 8, 3, 2, submit_h=6, deadline_h=14)]},
        must_meet=("llama-405b", "llama-70b-full", "code-8b", "sweep", "redteam"))
    add("very hard", "Large shared cluster", "16 NVLink-quad nodes in 4 racks, 30 workloads, 4 teams",
        {"cluster": _c(16, topology="quads", per_rack=4),
         "quotas": {"a": 40, "b": 32, "c": 32, "d": 24},
         "workloads": _random_mix(random.Random(19), 30, 8, 16, ("a", "b", "c", "d"), 30)})
    rng = random.Random(20)
    add("very hard", "Everything at once",
        "32 nodes, 45 workloads: services, a 405B run, quotas, staggered arrivals, quads, 8 racks",
        {"cluster": _c(32, topology="quads", per_rack=4),
         "quotas": {"core": 96, "apps": 64, "research": 64, "infra": 32},
         "workloads": [
             _i("chat", params_b=70, precision="fp8", qps=20, output_tokens=400, team="apps"),
             _i("assist", params_b=8, qps=80, output_tokens=250, team="apps"),
             _i("embed", params_b=1, replicas=6, team="infra"),
             _t("frontier-405b", params_b=405, tokens_b=0.15, deadline_h=48, priority=5, team="core"),
             _t("llama-70b", params_b=70, tokens_b=0.5, deadline_h=30, priority=3, team="core"),
         ] + _random_mix(rng, 40, 8, 32, ("core", "apps", "research", "infra"), 36)},
        must_meet=("frontier-405b", "llama-70b"))
    return L


# --------------------------------------------------------------------------- run
def _memory_floor_ok(plan) -> list:
    """Every chosen shape is one the sizing produced, so at or above its memory floor."""
    bad = []
    for i, w in enumerate(plan.spec.workloads):
        if plan.candidate.shapes[i] not in range(len(w.shapes)):
            bad.append(w.name)
    return bad


def impossible_deadlines(spec: P.PlanSpec) -> set:
    """Workloads that miss their deadline even alone on an empty cluster at their widest shape."""
    return {w.name for w in spec.workloads if w.deadline_h is not None and not w.service
            and w.submit_h + min(s.hours for s in w.shapes) > w.deadline_h + 1e-9}


def makespan_lower_bound(spec: P.PlanSpec) -> float:
    """No schedule can beat max(total work / free GPUs, the longest job on its widest shape)."""
    reserved = sum(w.shapes[0].total_gpus for w in spec.workloads if w.service)
    free = spec.cluster.total_gpus - reserved
    work = sum(min(s.gpu_hours for s in w.shapes) for w in spec.workloads if not w.service)
    longest = max((w.submit_h + min(s.hours for s in w.shapes) for w in spec.workloads if not w.service),
                  default=0.0)
    return max(work / max(1, free), longest)


def run_level(level: Level, budget: int = 300, seed: int = 0) -> dict:
    t0 = time.perf_counter()
    spec = P.parse_spec(level.spec)
    plan = P.optimize(spec, budget, seed)
    rows = {r["name"]: r for r in plan.to_dict()["workloads"]}
    problems = []
    if not plan.report.ok:
        problems.append(f"verification: {plan.report.violations[:3]}")
    if plan.best.score > plan.baseline.score + 1e-6:
        problems.append("worse than the naive allocation")
    if plan.best.unfinished:
        problems.append(f"{plan.best.unfinished} workload(s) unfinished")
    for name in level.must_meet:
        if not rows[name]["deadline_met"]:
            problems.append(f"{name} missed a feasible deadline")
    impossible = impossible_deadlines(spec)
    avoidable = [n for n, r in rows.items() if r["deadline_met"] is False and n not in impossible]
    if avoidable and not level.allow_misses:
        problems.append(f"missed achievable deadline(s): {', '.join(avoidable)}")
    for name, gpus in level.expect.items():
        if rows[name]["gpus"] < gpus:
            problems.append(f"{name} got {rows[name]['gpus']} GPUs, needs >= {gpus}")
    bad = _memory_floor_ok(plan)
    if bad:
        problems.append(f"shapes outside sizing: {bad}")
    lb = makespan_lower_bound(spec)
    jobs = sum(r["replicas"] for r in rows.values())
    return {
        "level": level.number, "difficulty": level.difficulty, "title": level.title,
        "workloads": len(spec.workloads), "jobs": jobs, "gpus": spec.cluster.total_gpus,
        "objective": spec.objective, "evaluations": plan.evaluations, "seconds": time.perf_counter() - t0,
        "verified": plan.report.ok, "baseline": plan.baseline.summary(), "planned": plan.best.summary(),
        "impossible": len(impossible), "makespan_lb": lb, "gap": (plan.best.makespan / lb - 1) if lb else 0.0,
        "passed": not problems, "problems": problems, "plan": plan,
    }


def _fmt_change(a: float, b: float, lower_better=True) -> str:
    if a == 0:
        return "  =" if b == 0 else "new"
    return f"{(b - a) / a:+.0%}"


def scorecard(results: list) -> str:
    hdr = (f"{'LV':>2} {'DIFFICULTY':<10} {'TITLE':<26} {'WL':>3} {'JOBS':>4} {'GPUS':>4} {'OBJ':<9}"
           f"{'MISSES':>8} {'LATE h':>13} {'MEAN JCT h':>14} {'MAKESPAN h':>14} {'GAP':>5} {'EVALS':>6} {'SEC':>5}  RESULT")
    out = [hdr, "-" * len(hdr)]
    for r in results:
        b, p = r["baseline"], r["planned"]
        out.append(
            f"{r['level']:>2} {r['difficulty']:<10} {r['title'][:26]:<26} {r['workloads']:>3} {r['jobs']:>4} "
            f"{r['gpus']:>4} {r['objective']:<9}"
            f"{b['deadline_misses']:>3}->{p['deadline_misses']:<2}{'*' if r['impossible'] else ' '}"
            f"{b['weighted_tardiness_h']:>6.0f}->{p['weighted_tardiness_h']:<5.0f}"
            f"{b['mean_completion_h']:>6.1f}->{p['mean_completion_h']:<6.1f}"
            f"{b['makespan_h']:>6.1f}->{p['makespan_h']:<6.1f}"
            f"{r['gap']:>5.0%} {r['evaluations']:>6} {r['seconds']:>5.1f}  "
            + ("PASS" if r["passed"] else "FAIL: " + "; ".join(r["problems"])))
    passed = sum(r["passed"] for r in results)
    out += ["", f"{passed}/{len(results)} levels passed; every allocation "
            f"{'verified' if all(r['verified'] for r in results) else 'NOT verified'} by gpusched.verify.",
            "Columns show naive -> planned. * = the level contains deadlines no allocation can meet "
            "(too long even alone on the empty cluster); those misses are expected.",
            "GAP = planned makespan over a lower bound "
            "(total work / GPUs, or the longest job); it is an upper bound on how far from optimal the "
            "makespan can be."]
    return "\n".join(out)


def export(directory: str) -> list:
    os.makedirs(directory, exist_ok=True)
    paths = []
    for lv in levels():
        slug = "".join(ch if ch.isalnum() else "-" for ch in lv.title.lower()).strip("-")
        while "--" in slug:
            slug = slug.replace("--", "-")
        path = os.path.join(directory, f"{lv.number:02d}-{slug}.json")
        data = {"_level": lv.number, "_difficulty": lv.difficulty, "_challenge": lv.challenge, **lv.spec}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        paths.append(path)
    return paths


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(prog="python -m gpusched.planner_suite", description=__doc__.split("\n")[0])
    ap.add_argument("--level", type=int, action="append", help="run only this level (repeatable)")
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-v", "--verbose", action="store_true", help="print each full plan")
    ap.add_argument("--export", metavar="DIR", help="write the 20 levels as workload JSON files and exit")
    args = ap.parse_args(argv)
    if args.export:
        for path in export(args.export):
            print(path)
        return 0
    chosen = [lv for lv in levels() if not args.level or lv.number in args.level]
    results = []
    for lv in chosen:
        r = run_level(lv, args.budget, args.seed)
        results.append(r)
        if args.verbose:
            print(f"=== Level {lv.number} ({lv.difficulty}): {lv.title} — {lv.challenge}\n")
            print(P.render(r["plan"]) + "\n")
    print(scorecard(results))
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
