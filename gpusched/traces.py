"""Replay real cluster job traces through the planner and the production-style policies.

The benchmark in planner_bench uses random workloads. This module takes jobs from a real trace
instead (submit time, GPUs, run time), turns a window of it into a workload description, and runs
the planner and the five queue policies on it, each at the GPU count the user asked for.

Formats (`--format`):

    generic   CSV with a header. Columns (aliases in brackets): submit_s [submit_time, submitted]
              or submit_h; gpus [gpu_num, num_gpus]; duration_s [duration, runtime] or hours;
              optional name [job_id], deadline_h, priority, team [user, vc]. Times may be seconds
              or "YYYY-MM-DD HH:MM:SS". The Helios (SenseTime) cluster_log.csv reads as generic.
    pai       Alibaba PAI 2020 pai_task_table.csv (no header): job_name, task_name, inst_num,
              status, start_time, end_time, plan_cpu, plan_mem, plan_gpu (percent), gpu_type.
              Only Terminated tasks; GPUs = ceil(inst_num x plan_gpu / 100).
    philly    Microsoft Philly cluster_job_log (JSON list): submitted_time, status, attempts with
              start_time, end_time and detail[].gpus. Only Pass jobs; the last attempt counts.

Traces carry no deadlines, so each job gets deadline = submit + slack x run time (`--slack`, default
2; 0 for none). With `--elastic`, jobs of 2+ GPUs become training jobs that may run on 1/2 to 2x
their GPUs (Amdahl scaling, parallel_fraction 0.99), so the planner may also resize them; the
policies still run them at the requested size.

    python -m gpusched.traces cluster_log.csv --nodes 16 --jobs 60
    python -m gpusched.traces pai_task_table.csv --format pai --nodes 32 --start-h 240 --jobs 80 --elastic
    python -m gpusched.traces trace.csv --nodes 8 --jobs 40 --describe-only -o week.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from typing import Optional

from . import planner as P
from .planner_bench import POLICIES

_ALIASES = {
    "submit": ("submit_s", "submit_time", "submitted", "submitted_time", "submit_h"),
    "gpus": ("gpus", "gpu_num", "num_gpus", "gpu"),
    "duration": ("duration_s", "duration", "runtime", "run_time", "hours"),
    "name": ("name", "job_id", "jobid", "job_name"),
    "team": ("team", "user", "vc"),
}


def _time_s(v) -> Optional[float]:
    if v is None or v == "" or v == "None":
        return None
    try:
        return float(v)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
            try:
                return datetime.strptime(str(v)[:26], fmt).timestamp()
            except ValueError:
                pass
    return None


def _pick(row: dict, key: str):
    for k in _ALIASES[key]:
        if k in row and row[k] not in ("", None):
            return k, row[k]
    return None, None


def read_generic(path: str) -> list:
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            row = {k.strip().lower(): v for k, v in row.items() if k}
            ks, s = _pick(row, "submit")
            kd, d = _pick(row, "duration")
            _, g = _pick(row, "gpus")
            if s is None or d is None or g is None:
                continue
            submit = float(s) * 3600 if ks == "submit_h" else _time_s(s)
            dur = float(d) * 3600 if kd == "hours" else _time_s(d)
            try:
                gpus = int(float(g))
            except ValueError:
                continue
            if submit is None or not dur or gpus < 1:
                continue
            j = {"submit_s": submit, "duration_s": dur, "gpus": gpus, "name": _pick(row, "name")[1] or ""}
            team = _pick(row, "team")[1]
            if team:
                j["team"] = team
            for k in ("deadline_h", "priority"):
                if row.get(k):
                    j[k] = float(row[k])
            out.append(j)
    return out


def read_pai(path: str) -> list:
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.reader(f):
            if len(r) < 9 or r[3] != "Terminated":
                continue
            try:
                inst, start, end, plan_gpu = float(r[2] or 1), float(r[4]), float(r[5]), float(r[8] or 0)
            except ValueError:
                continue
            gpus = math.ceil(inst * plan_gpu / 100)
            if gpus < 1 or end <= start:
                continue
            out.append({"submit_s": start, "duration_s": end - start, "gpus": gpus, "name": f"{r[0]}.{r[1]}"})
    return out


def read_philly(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for j in data:
        if j.get("status") != "Pass" or not j.get("attempts"):
            continue
        a = j["attempts"][-1]
        s, st, en = _time_s(j.get("submitted_time")), _time_s(a.get("start_time")), _time_s(a.get("end_time"))
        gpus = sum(len(d.get("gpus", [])) for d in a.get("detail", []))
        if None in (s, st, en) or en <= st or gpus < 1:
            continue
        out.append({"submit_s": s, "duration_s": en - st, "gpus": gpus, "name": str(j.get("jobid", "")),
                    "team": j.get("vc", "default")})
    return out


READERS = {"generic": read_generic, "pai": read_pai, "philly": read_philly}


def to_description(jobs: list, nodes: int, gpus_per_node: int = 8, gpu: str = "H100-80GB", start_h: float = 0.0,
                   max_jobs: int = 50, window_h: Optional[float] = None, slack: float = 2.0,
                   elastic: bool = False, min_minutes: float = 5.0) -> tuple:
    """(description, report) for a window of the trace, rebased so the first job is submitted at 0 h."""
    total = nodes * gpus_per_node
    jobs = sorted(jobs, key=lambda j: j["submit_s"])
    if not jobs:
        raise ValueError("the trace has no usable GPU jobs")
    t0 = jobs[0]["submit_s"] + start_h * 3600
    picked, dropped = [], {"too_large": 0, "too_short": 0}
    for j in jobs:
        if j["submit_s"] < t0:
            continue
        if window_h is not None and j["submit_s"] > t0 + window_h * 3600:
            break
        g = j["gpus"]
        if g > gpus_per_node:
            g = math.ceil(g / gpus_per_node) * gpus_per_node  # whole nodes, as the planner requires
        if g > total:
            dropped["too_large"] += 1
            continue
        if j["duration_s"] < min_minutes * 60:
            dropped["too_short"] += 1
            continue
        picked.append(dict(j, gpus=g))
        if len(picked) == max_jobs:
            break
    if not picked:
        raise ValueError("no jobs in the window fit the cluster")
    base = picked[0]["submit_s"]
    workloads, seen = [], set()
    for k, j in enumerate(picked):
        name = f"j{k:03d}" + (f"-{j['name'][:20]}" if j.get("name") else "")
        while name in seen:
            name += "_"
        seen.add(name)
        sub, hrs = (j["submit_s"] - base) / 3600, j["duration_s"] / 3600
        w = {"name": name, "submit_h": round(sub, 4), "priority": j.get("priority", 1)}
        if j.get("team"):
            w["team"] = str(j["team"])
        if j.get("deadline_h") is not None:
            w["deadline_h"] = j["deadline_h"]
        elif slack > 0:
            w["deadline_h"] = round(sub + slack * hrs, 4)
        g = j["gpus"]
        if elastic and g >= 2:
            w.update(kind="training", gpus=g, hours=round(hrs, 4), parallel_fraction=0.99,
                     min_gpus=max(1, g // 2), max_gpus=min(total, 2 * g))
        else:
            w.update(kind="batch", gpus=g, hours=round(hrs, 4))
        workloads.append(w)
    desc = {"cluster": {"nodes": nodes, "gpus_per_node": gpus_per_node, "gpu": gpu}, "workloads": workloads}
    span = (picked[-1]["submit_s"] - base) / 3600
    load = sum(j["gpus"] * j["duration_s"] for j in picked) / 3600
    return desc, {"jobs": len(picked), "dropped": dropped, "submit_span_h": round(span, 2),
                  "gpu_hours": round(load, 1), "cluster_gpus": total}


def requested_candidate(spec: P.PlanSpec, policy: str, requested: list) -> P.Candidate:
    """A policy at the size each job asked for (the shape closest to the trace's GPU count)."""
    shapes = []
    for w, req in zip(spec.workloads, requested):
        shapes.append(min(range(len(w.shapes)), key=lambda k: (abs(w.shapes[k].gpus - req), k)))
    shapes = tuple(shapes)
    orders = P._orders(spec, shapes)
    order, blocking = {
        "fifo": (orders["arrival"], "strict"),
        "fifo+backfill": (orders["arrival"], "backfill"),
        "priority+bf": (orders["priority"], "backfill"),
        "edf+bf": (orders["earliest deadline"], "backfill"),
        "sjf+bf": (orders["shortest first"], "backfill"),
    }[policy]
    return P.Candidate(shapes, order, "firstfit", blocking)


def replay(desc: dict, budget: int = 300, time_limit: Optional[float] = None, seed: int = 0) -> dict:
    spec = P.parse_spec(desc)
    requested = [w["gpus"] for w in desc["workloads"]]
    rows = {}
    for pol in POLICIES:
        o = P.evaluate(spec, requested_candidate(spec, pol, requested))
        rows[pol] = o
    plan = P.optimize(spec, budget, seed=seed, time_limit=time_limit)
    rows["planner"] = plan.best

    def row(o):
        return {"misses": o.misses, "late_h": round(o.tardiness, 2), "mean_completion_h": round(o.mean_jct, 3),
                "makespan_h": round(o.makespan, 3), "gpu_hours": round(o.gpu_hours, 1), "unfinished": o.unfinished}
    return {"rows": {k: row(v) for k, v in rows.items()}, "verified": plan.report.ok, "seconds": round(plan.seconds, 2)}


def render(rep: dict, info: dict) -> str:
    out = [f"Trace replay: {info['jobs']} jobs over {info['submit_span_h']:.1f} h of submissions, "
           f"{info['gpu_hours']:,.0f} GPU-hours on {info['cluster_gpus']} GPUs "
           f"(dropped: {info['dropped']['too_large']} too large, {info['dropped']['too_short']} too short)", "",
           f"  {'POLICY':<15} {'MISSES':>6} {'LATE (h)':>9} {'MEAN DONE':>10} {'MAKESPAN':>9} {'GPU-H':>8}"]
    for k, r in rep["rows"].items():
        out.append(f"  {k:<15} {r['misses']:>6} {r['late_h']:>9,.1f} {r['mean_completion_h']:>10.2f} "
                   f"{r['makespan_h']:>9.2f} {r['gpu_hours']:>8,.0f}" + ("  (unfinished: %d)" % r["unfinished"]
                                                                        if r["unfinished"] else ""))
    best = min((rep["rows"][p] for p in POLICIES), key=lambda r: (r["unfinished"], r["late_h"]))
    pl = rep["rows"]["planner"]
    if best["late_h"] > 0:
        out.append(f"\n  planner: {1 - pl['late_h'] / best['late_h']:.0%} less weighted lateness than the best policy")
    out.append(f"  planner search {rep['seconds']:.1f} s; plan verified: {rep['verified']}")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gpusched.traces", description=__doc__.split("\n")[0])
    ap.add_argument("trace")
    ap.add_argument("--format", choices=sorted(READERS), default="generic")
    ap.add_argument("--nodes", type=int, required=True)
    ap.add_argument("--gpus-per-node", type=int, default=8)
    ap.add_argument("--gpu", default="H100-80GB")
    ap.add_argument("--start-h", type=float, default=0.0, help="skip this many hours of the trace")
    ap.add_argument("--window-h", type=float, help="take jobs submitted within this many hours")
    ap.add_argument("--jobs", type=int, default=50, help="at most this many jobs")
    ap.add_argument("--slack", type=float, default=2.0, help="deadline = submit + slack x run time (0: none)")
    ap.add_argument("--elastic", action="store_true", help="let the planner resize multi-GPU jobs")
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--time-limit", type=float)
    ap.add_argument("--describe-only", action="store_true", help="only write the description")
    ap.add_argument("-o", "--out", help="write the workload description here")
    args = ap.parse_args(argv)
    try:
        desc, info = to_description(READERS[args.format](args.trace), args.nodes, args.gpus_per_node, args.gpu,
                                    args.start_h, args.jobs, args.window_h, args.slack, args.elastic)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(desc, f, indent=2)
    if args.describe_only:
        if not args.out:
            print(json.dumps(desc, indent=2))
        return 0
    print(render(replay(desc, args.budget, args.time_limit), info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
