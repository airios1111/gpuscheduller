"""Rolling-horizon re-planning: move a workload description forward in time.

A plan is made at time 0. Some hours later the cluster has moved on: some jobs finished, some are
running on known nodes, some have not started, nodes may have failed, new work may have arrived.
`advance` turns the old description and its plan into the description of *now*, ready to plan again:

* finished jobs are dropped, and dependencies on them are satisfied;
* started, unfinished jobs become `running` entries pinned to their nodes, with the time they have left;
* jobs not yet started stay as they were; their `submit_h` and `deadline_h` move by the elapsed time;
* nodes reported down go to `cluster.unavailable_nodes`; jobs running on them are put back in the
  queue as fixed-shape jobs for the time they had left (this assumes they resume from a checkpoint
  taken when the node failed; plan with a `duration_margin` to cover lost work).

In production the running jobs and their remaining times come from the real scheduler (Slurm,
Kueue) rather than from the plan; `advance` is the same transformation, fed by the plan, so that a
rolling horizon can be simulated and tested.

    python -m gpusched.replan description.json plan.json --elapsed 4 [--down n5 n6] [-o next.json]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from typing import Optional

EPS = 1e-9
PAST_DEADLINE_H = 0.01  # a deadline already missed becomes "as soon as possible"


def _shift(d: dict, t: float) -> None:
    if d.get("submit_h") is not None:
        d["submit_h"] = round(max(0.0, d["submit_h"] - t), 4)
        if d["submit_h"] == 0:
            del d["submit_h"]
    if d.get("deadline_h") is not None:
        d["deadline_h"] = round(max(PAST_DEADLINE_H, d["deadline_h"] - t), 4)


def advance(description: dict, plan: dict, elapsed_h: float, down: Optional[list] = None) -> dict:
    """The description `elapsed_h` hours after `plan` (a Plan.to_dict()) started executing."""
    if elapsed_h < 0:
        raise ValueError("elapsed_h must be >= 0")
    t = float(elapsed_h)
    down = set(down or [])
    margin = float(description.get("planning", {}).get("duration_margin", 1.0))
    rows = {r["name"]: r for r in plan["workloads"]}
    new = copy.deepcopy(description)
    cluster = new.setdefault("cluster", {})
    cluster["unavailable_nodes"] = sorted(set(cluster.get("unavailable_nodes", [])) | down,
                                          key=lambda n: int(n[1:]) if n[1:].isdigit() else n)
    if not cluster["unavailable_nodes"]:
        del cluster["unavailable_nodes"]

    workloads, running, requeued = [], [], []
    done: set = set()  # workload names that have fully finished
    replace_dep: dict = {}  # workload name -> names that now stand for its unfinished parts

    def running_entry(d: dict, job: dict, gpus: int, gpus_per_pod: int, name: str) -> dict:
        left = (job["end_h"] - t) / margin  # the margin is applied again when the new plan is made
        e = {"name": name, "gpus": gpus, "gpus_per_pod": gpus_per_pod, "remaining_h": round(max(left, 0.01), 4),
             "nodes": job["nodes"]}
        for k in ("priority", "team", "pool", "deadline_h"):
            if d.get(k) not in (None, ""):
                e[k] = d[k]
        _shift(e, t)
        return e

    def split(d: dict, kind: str) -> None:
        row = rows.get(d["name"])
        if row is None:  # not in the plan (e.g. added since): keep it, shifted
            nd = dict(d)
            _shift(nd, t)
            (running if kind == "running" else workloads).append(nd)
            return
        if row["kind"] == "inference":  # services keep serving
            workloads.append(dict(d))
            return
        jobs = row.get("jobs") or []
        finished = [j for j in jobs if j["end_h"] is not None and j["end_h"] <= t + EPS]
        started = [j for j in jobs if j["start_h"] is not None and j["start_h"] <= t + EPS and j not in finished]
        pending = len(jobs) - len(finished) - len(started)
        names = []
        gpp, pods = row["gpus_per_pod"], row["pods"]
        for j in started:
            name = j["id"] if len(jobs) > 1 else d["name"]
            if set(j["nodes"]) & down:  # its node failed: back to the queue for the time it had left
                left = (j["end_h"] - t) / margin
                q = {"name": name.replace("#", "-r"), "kind": "batch", "gpus": gpp * pods,
                     "hours": round(max(left, 0.01), 4)}
                for k in ("priority", "team", "deadline_h"):
                    if d.get(k) is not None:
                        q[k] = d[k]
                _shift(q, t)
                requeued.append(q)
                names.append(q["name"])
            else:
                running.append(running_entry(d, j, gpp * pods, gpp, name))
                names.append(name)
        if pending:
            nd = dict(d)
            if kind == "batch":
                nd["count"] = pending
            _shift(nd, t)
            workloads.append(nd)
            names.append(d["name"])
        if not names:
            done.add(d["name"])
        replace_dep[d["name"]] = names

    for d in description.get("running", []):
        split(d, "running")
    for d in description.get("workloads", []):
        split(d, d.get("kind", ""))

    for d in workloads + requeued:
        after = d.get("after")
        if after is None:
            continue
        after = [after] if isinstance(after, str) else list(after)
        out = []
        for a in after:
            out += [x for x in replace_dep.get(a, [a]) if x != d["name"]]
        out = list(dict.fromkeys(x for x in out if x not in done))
        if out:
            d["after"] = out
        else:
            del d["after"]
    # A running entry cannot wait for anything: it has already started.
    new["running"] = running
    new["workloads"] = workloads + requeued
    if not new["running"]:
        del new["running"]
    new["_replanned"] = {"elapsed_h": t, "finished": sorted(done), "down": sorted(down)}
    return new


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gpusched.replan", description=__doc__.split("\n")[0])
    ap.add_argument("description", help="the workload description the plan was made from")
    ap.add_argument("plan", help="the plan JSON (python main.py --plan ... --plan-json plan.json)")
    ap.add_argument("--elapsed", type=float, required=True, help="hours since the plan started")
    ap.add_argument("--down", nargs="*", default=[], help="nodes that have failed since (e.g. n5 n6)")
    ap.add_argument("-o", "--out", help="write the new description here (default: stdout)")
    args = ap.parse_args(argv)
    with open(args.description, encoding="utf-8") as f:
        description = json.load(f)
    with open(args.plan, encoding="utf-8") as f:
        plan = json.load(f)
    new = advance(description, plan, args.elapsed, args.down)
    text = json.dumps(new, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"wrote {args.out}: {len(new.get('running', []))} running, {len(new['workloads'])} to plan, "
              f"{len(new['_replanned']['finished'])} finished")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
