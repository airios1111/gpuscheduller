"""Read the live state of a cluster from Slurm or Kubernetes + Kueue, and re-plan from it.

The planner needs three facts about *now*: which jobs are running (on which nodes, for how much
longer), which nodes are unavailable, and what work is still waiting. The scheduler knows the first
two; the waiting work comes from your base description. This module joins them:

    Slurm       squeue -h -t RUNNING -o "%i|%j|%M|%l|%D|%b|%N|%k"
                sinfo  -h -N -o "%N|%T"
    Kubernetes  kubectl get pods -A -o json        (running pods that request nvidia.com/gpu)
                kubectl get nodes -o json          (NotReady or cordoned nodes are unavailable)

Real hostnames are mapped to the planner's node names (n0, n1, ...) through `node_names` in the
cluster (or in each pool) of the base description. Remaining times come from, in order: a
`remaining_h=` field in the Slurm comment or the `gpusched.io/remaining-h` annotation; the planned
hours exported by gpusched (`gpusched.io/planned-hours`, or `planned_h=` in the Slurm comment) minus
the elapsed time; or the job's time limit minus the elapsed time (an upper bound).

    python -m gpusched.connectors slurm base.json -o now.json                # run squeue/sinfo now
    python -m gpusched.connectors slurm base.json --squeue sq.txt --sinfo si.txt -o now.json   # from files
    python -m gpusched.connectors kueue base.json --plan --export kueue --export-dir out/
    python -m gpusched.connectors slurm base.json --plan --every 900 --export slurm --export-dir out/

Jobs that run under a workload name from the base description are taken out of its `workloads`
(they are no longer waiting), so a base description can simply list the week's work.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Optional

SQUEUE = ["squeue", "-h", "-t", "RUNNING", "-o", "%i|%j|%M|%l|%D|%b|%N|%k"]
SINFO = ["sinfo", "-h", "-N", "-o", "%N|%T"]
KUBECTL_PODS = ["kubectl", "get", "pods", "-A", "-o", "json"]
KUBECTL_NODES = ["kubectl", "get", "nodes", "-o", "json"]
DOWN_STATES = ("down", "drain", "fail", "maint", "reboot", "unknown", "not_responding", "power_down", "inval")


# ----------------------------------------------------------------------------- helpers
def expand_hostlist(expr: str) -> list:
    """Slurm hostlist expansion: "gpu-a[01-03,07],gpu-b1" -> gpu-a01, gpu-a02, gpu-a03, gpu-a07, gpu-b1."""
    out, cur, depth = [], "", 0
    parts = []
    for ch in expr.strip():
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur:
        parts.append(cur)
    for p in parts:
        m = re.fullmatch(r"(.*?)\[([^\]]+)\](.*)", p)
        if not m:
            out.append(p)
            continue
        head, ranges, tail = m.groups()
        for r in ranges.split(","):
            if "-" in r:
                a, b = r.split("-", 1)
                width = len(a)
                out += [f"{head}{str(n).zfill(width)}{tail}" for n in range(int(a), int(b) + 1)]
            else:
                out.append(f"{head}{r}{tail}")
    return out


def slurm_hours(t: str) -> Optional[float]:
    """Slurm time ([D-]HH:MM:SS, MM:SS or minutes) in hours; None for UNLIMITED / invalid."""
    t = t.strip()
    if not t or t.upper() in ("UNLIMITED", "INVALID", "NOT_SET", "N/A"):
        return None
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        days = int(d)
    parts = [int(x) for x in t.split(":")]
    if len(parts) == 3:
        h, m, s = parts
    elif len(parts) == 2:
        h, m, s = 0, parts[0], parts[1]
    else:
        h, m, s = 0, parts[0], 0
    return days * 24 + h + m / 60 + s / 3600


def _kv(text: str) -> dict:
    out = {}
    for part in re.split(r"[,;\s]+", text or ""):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def node_map(description: dict) -> dict:
    """Real hostname -> planner node name, from node_names in the cluster or its pools (in order)."""
    c = description.get("cluster", {})
    pools = c.get("pools") or [c]
    out, n = {}, 0
    for p in pools:
        names = p.get("node_names") or []
        for i in range(int(p.get("nodes", 2))):
            if i < len(names):
                out[names[i]] = f"n{n}"
            n += 1
    return out


# ----------------------------------------------------------------------------- Slurm
def parse_squeue(text: str, hosts: dict) -> tuple:
    """(running entries, warnings) from `squeue -h -t RUNNING -o "%i|%j|%M|%l|%D|%b|%N|%k"`."""
    running, warnings = [], []
    for line in text.splitlines():
        f = line.split("|")
        if len(f) < 8:
            continue
        jid, name, elapsed, limit, nnodes, gres, nodelist, comment = f[:8]
        m = re.search(r"gpu(?::[\w.-]+)?[:=](\d+)", gres)
        if not m:
            continue  # not a GPU job
        per_node = int(m.group(1))
        nodes = expand_hostlist(nodelist)
        meta = _kv(comment)
        el = slurm_hours(elapsed) or 0.0
        if "remaining_h" in meta:
            left = float(meta["remaining_h"])
        elif "planned_h" in meta:
            left = float(meta["planned_h"]) - el
        else:
            lim = slurm_hours(limit)
            left = (lim - el) if lim is not None else None
        if left is None:
            warnings.append(f"{name} ({jid}): no time limit or estimate; assumed 24 h left")
            left = 24.0
        mapped = [hosts[h] for h in nodes if h in hosts]
        if len(mapped) != len(nodes):
            warnings.append(f"{name} ({jid}): nodes {[h for h in nodes if h not in hosts]} are not in node_names; "
                            "not pinned")
            mapped = []
        e = {"name": meta.get("workload", name), "gpus": per_node * max(1, int(nnodes or 1)), "gpus_per_pod": per_node,
             "remaining_h": round(max(left, 0.05), 4)}
        if mapped:
            e["nodes"] = mapped
        for k in ("priority", "deadline_h"):
            if k in meta:
                e[k] = float(meta[k])
        for k in ("team", "pool"):
            if k in meta:
                e[k] = meta[k]
        running.append(e)
    return running, warnings


def parse_sinfo(text: str, hosts: dict) -> list:
    """Planner names of unavailable nodes from `sinfo -h -N -o "%N|%T"`."""
    down = []
    for line in text.splitlines():
        f = line.split("|")
        if len(f) < 2:
            continue
        host, state = f[0].strip(), f[1].strip().lower().rstrip("*~#!%$@^-")
        if any(state.startswith(s) for s in DOWN_STATES) and host in hosts:
            down.append(hosts[host])
    return sorted(set(down), key=lambda n: int(n[1:]))


# ----------------------------------------------------------------------------- Kubernetes
def _ts(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def parse_k8s(pods: dict, nodes: dict, hosts: dict, now: Optional[datetime] = None) -> tuple:
    """(running entries, unavailable nodes, warnings) from `kubectl get pods/nodes -o json`."""
    now = now or datetime.now(timezone.utc)
    jobs: dict = {}
    warnings = []
    for p in pods.get("items", []):
        if p.get("status", {}).get("phase") != "Running":
            continue
        gpus = 0
        for c in p.get("spec", {}).get("containers", []):
            lim = c.get("resources", {}).get("limits", {}) or {}
            gpus += int(lim.get("nvidia.com/gpu", 0) or 0)
        if not gpus:
            continue
        md = p.get("metadata", {})
        labels, ann = md.get("labels", {}) or {}, md.get("annotations", {}) or {}
        owner = (labels.get("batch.kubernetes.io/job-name") or labels.get("job-name") or labels.get("app")
                 or md.get("name"))
        j = jobs.setdefault(owner, {"pods": 0, "gpp": gpus, "nodes": [], "start": None, "ann": ann,
                                    "ns": md.get("namespace", "default")})
        j["pods"] += 1
        j["nodes"].append(p.get("spec", {}).get("nodeName"))
        st = p.get("status", {}).get("startTime")
        if st and (j["start"] is None or _ts(st) < j["start"]):
            j["start"] = _ts(st)
    running = []
    for name, j in sorted(jobs.items()):
        el = (now - j["start"]).total_seconds() / 3600 if j["start"] else 0.0
        ann = j["ann"]
        if ann.get("gpusched.io/remaining-h"):
            left = float(ann["gpusched.io/remaining-h"])
        elif ann.get("gpusched.io/planned-hours"):
            left = float(ann["gpusched.io/planned-hours"]) - el
        else:
            warnings.append(f"{name}: no gpusched.io/remaining-h or planned-hours annotation; assumed 24 h left")
            left = 24.0
        mapped = [hosts[h] for h in j["nodes"] if h in hosts]
        e = {"name": ann.get("gpusched.io/workload", name), "gpus": j["pods"] * j["gpp"], "gpus_per_pod": j["gpp"],
             "remaining_h": round(max(left, 0.05), 4)}
        if len(mapped) == len(j["nodes"]):
            e["nodes"] = sorted(set(mapped), key=lambda n: int(n[1:]))
        else:
            warnings.append(f"{name}: some nodes are not in node_names; not pinned")
        running.append(e)
    down = []
    for n in nodes.get("items", []):
        host = n.get("metadata", {}).get("name")
        ready = any(c.get("type") == "Ready" and c.get("status") == "True"
                    for c in n.get("status", {}).get("conditions", []))
        if host in hosts and (not ready or n.get("spec", {}).get("unschedulable")):
            down.append(hosts[host])
    return running, sorted(set(down), key=lambda x: int(x[1:])), warnings


# ----------------------------------------------------------------------------- joining
def live_description(base: dict, running: list, down: list) -> dict:
    """The base description with the running jobs and unavailable nodes of now."""
    d = copy.deepcopy(base)
    running = copy.deepcopy(running)
    names = {r["name"] for r in running}
    by_name = {w.get("name"): w for w in d.get("workloads", [])}
    for r in running:  # training that can checkpoint may be stopped and restarted at another size
        w = by_name.get(r["name"])
        if w and w.get("kind") == "training" and w.get("checkpoint_h") is not None and "resize" not in r:
            rz = {"checkpoint_h": w["checkpoint_h"]}
            for k in ("min_gpus", "max_gpus", "parallel_fraction"):
                if w.get(k) is not None:
                    rz[k] = w[k]
            r["resize"] = rz
    d["workloads"] = [w for w in d.get("workloads", []) if w.get("name") not in names]
    d["running"] = running
    c = d.setdefault("cluster", {})
    if down:
        c["unavailable_nodes"] = sorted(set(c.get("unavailable_nodes", [])) | set(down), key=lambda n: int(n[1:]))
    if not d["running"]:
        del d["running"]
    return d


def _run(cmd: list) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True).stdout


def read_state(kind: str, base: dict, files: dict) -> tuple:
    hosts = node_map(base)
    if kind == "slurm":
        sq = open(files["squeue"], encoding="utf-8").read() if files.get("squeue") else _run(SQUEUE)
        si = open(files["sinfo"], encoding="utf-8").read() if files.get("sinfo") else _run(SINFO)
        running, warnings = parse_squeue(sq, hosts)
        return running, parse_sinfo(si, hosts), warnings
    pods = json.load(open(files["pods"], encoding="utf-8")) if files.get("pods") else json.loads(_run(KUBECTL_PODS))
    nodes = json.load(open(files["nodes"], encoding="utf-8")) if files.get("nodes") else json.loads(_run(KUBECTL_NODES))
    return parse_k8s(pods, nodes, hosts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gpusched.connectors", description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=("slurm", "kueue"))
    ap.add_argument("base", help="description of the cluster (with node_names) and the waiting work")
    ap.add_argument("--squeue", help="read squeue output from this file instead of running squeue")
    ap.add_argument("--sinfo", help="read sinfo output from this file instead of running sinfo")
    ap.add_argument("--pods", help="read kubectl get pods -A -o json from this file")
    ap.add_argument("--nodes", help="read kubectl get nodes -o json from this file")
    ap.add_argument("-o", "--out", help="write the description of now here")
    ap.add_argument("--plan", action="store_true", help="also plan it (and print the plan)")
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--export", choices=("slurm", "kueue"), help="export the plan")
    ap.add_argument("--export-dir", default="plan-live")
    ap.add_argument("--every", type=float, help="repeat every this many seconds (rolling re-planning)")
    args = ap.parse_args(argv)
    with open(args.base, encoding="utf-8") as f:
        base = json.load(f)
    files = {"squeue": args.squeue, "sinfo": args.sinfo, "pods": args.pods, "nodes": args.nodes}
    while True:
        running, down, warnings = read_state(args.kind, base, files)
        now = live_description(base, running, down)
        for w in warnings:
            print(f"warning: {w}", file=sys.stderr)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(now, f, indent=2)
        print(f"{time.strftime('%H:%M:%S')} {len(running)} running, {len(down)} unavailable nodes, "
              f"{len(now['workloads'])} waiting", file=sys.stderr)
        if args.plan or args.export:
            from . import planner as P

            plan = P.optimize(P.parse_spec(now), time_limit=args.time_limit)
            print(P.render(plan))
            if args.export:
                from . import exporters

                fn = exporters.export_slurm if args.export == "slurm" else exporters.export_kueue
                files_out = fn(plan, args.export_dir)
                print(f"{args.export} export: {len(files_out)} files in {args.export_dir}", file=sys.stderr)
        elif not args.out:
            print(json.dumps(now, indent=2))
        if not args.every:
            return 0
        time.sleep(args.every)


if __name__ == "__main__":
    sys.exit(main())
