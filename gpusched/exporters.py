"""Hand a plan to a production scheduler: Slurm batch scripts or Kubernetes + Kueue manifests.

The planner decides sizes, GPU pools, order and dependencies; the production scheduler runs the
jobs, enforces quotas, preempts and recovers from failures. These exporters carry the plan across:

Slurm (`export_slurm`)
  * one `<workload>.sbatch` per workload: --gres=gpu:N, --nodes, --partition (the pool),
    --time (planned hours x time_slack), a job array for independent replicas (sweeps);
  * `submit.sh` submits them in the planned order, chaining dependencies with
    --dependency=afterok and keeping the planned priority order with --nice.

Kubernetes + Kueue (`export_kueue`)
  * `00-kueue-setup.yaml`: a ResourceFlavor per pool (selected by a node label), one ClusterQueue
    with the GPU quota of every pool, a LocalQueue, and a WorkloadPriorityClass per planned rank;
  * `<workload>.yaml`: a suspended batch/v1 Job (Kueue admits all its pods together: gang) or, for
    a service, a Deployment, labelled with the queue and priority class and pinned to its pool;
  * `apply.sh` applies the setup, then the workloads in dependency waves (kubectl wait between).

Workloads may carry optional `command`, `image` and `env` keys for the exporters; the planner ignores
them. Already-running workloads and unavailable nodes are listed in comments, not submitted.

    python main.py --plan desc.json --export slurm --export-dir out/slurm
    python main.py --plan desc.json --export kueue --export-dir out/k8s
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Optional

from .planner import Plan

POOL_LABEL = "gpusched.io/pool"  # node label that tells Kueue / Kubernetes which pool a node is in
DEFAULT_IMAGE = "nvcr.io/nvidia/pytorch:24.08-py3"


def _safe(name: str) -> str:
    """A name valid for Slurm job names, file names and Kubernetes objects (DNS-1123)."""
    s = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")
    return (s or "job")[:63]


def _hms(hours: float) -> str:
    """Slurm --time as D-HH:MM:SS, rounded up to the minute."""
    minutes = max(1, math.ceil(hours * 60))
    d, m = divmod(minutes, 24 * 60)
    return f"{d}-{m // 60:02d}:{m % 60:02d}:00"


def _rows(plan: Plan) -> list:
    """Workloads with their planned shape, rank and the raw description entry (for command/image/env)."""
    raw = {d.get("name"): d for d in (plan.spec.raw or {}).get("workloads", [])}
    rank = {i: k for k, i in enumerate(plan.candidate.order, 1)}
    out = []
    for i, w in enumerate(plan.spec.workloads):
        s = w.shapes[plan.candidate.shapes[i]]
        p = plan.best.per_workload[w.name]
        out.append({"w": w, "shape": s, "rank": rank.get(i), "start": p["start"], "end": p["end"],
                    "raw": raw.get(w.name, {}), "safe": _safe(w.name)})
    return out


def _kept(r: dict) -> bool:
    """An already-running job the plan leaves as it is (not submitted again)."""
    return r["w"].running and r["shape"].label != "resize"


def _resized(rows: list) -> list:
    return [r for r in rows if r["w"].running and r["shape"].label == "resize"]


def _waves(rows: list) -> list:
    """Workloads grouped so that every dependency is in an earlier wave (services and running first)."""
    by_name = {r["w"].name: r for r in rows}
    depth: dict = {}

    def d(name: str) -> int:
        if name not in depth:
            depth[name] = 0
            r = by_name[name]
            depth[name] = max((d(a) + 1 for a in r["w"].after if a in by_name), default=0)
        return depth[name]

    waves: dict = {}
    for r in rows:
        waves.setdefault(d(r["w"].name), []).append(r)
    order = lambda r: (r["rank"] is not None, r["start"] if r["start"] is not None else math.inf, r["rank"] or 0)  # noqa: E731
    return [sorted(waves[k], key=order) for k in sorted(waves)]


def _command(r: dict) -> str:
    cmd = r["raw"].get("command")
    if isinstance(cmd, list):
        cmd = " ".join(json.dumps(c) if " " in c else c for c in cmd)
    return cmd or f'echo "TODO: set the command for {r["w"].name} (\\"command\\" in the description)"'


# ----------------------------------------------------------------------------- Slurm
def export_slurm(plan: Plan, outdir: str, time_slack: float = 1.25, account: Optional[str] = None) -> list:
    """Write sbatch scripts and submit.sh for `plan` into `outdir`. Returns the paths written."""
    os.makedirs(outdir, exist_ok=True)
    rows, written = _rows(plan), []
    gpn = {p.name: p.cfg.gpus_per_node for p in plan.spec.pools}
    for r in rows:
        w, s = r["w"], r["shape"]
        if _kept(r):
            continue
        node_gpus = gpn.get(s.pool, plan.spec.cluster.gpus_per_node)
        lines = ["#!/bin/bash", f"#SBATCH --job-name={r['safe']}",
                 f"#SBATCH --nodes={s.pods}", "#SBATCH --ntasks-per-node=1", f"#SBATCH --gres=gpu:{s.gpus_per_pod}"]
        if s.gpus_per_pod == node_gpus:
            lines.append("#SBATCH --exclusive")
        if s.pool:
            lines.append(f"#SBATCH --partition={s.pool}")
        if account:
            lines.append(f"#SBATCH --account={account}")
        lines.append(f"#SBATCH --time={'UNLIMITED' if s.hours is None else _hms(s.hours * time_slack)}")
        if s.replicas > 1:
            lines.append(f"#SBATCH --array=0-{s.replicas - 1}")
        meta = [f"workload={w.name}"] + ([f"planned_h={s.hours:.3f}"] if s.hours else []) +             ([f"team={w.team}"] if w.team != "default" else []) + [f"priority={w.priority:g}"]
        lines.append(f"#SBATCH --comment={','.join(meta)}")  # read back by gpusched.connectors
        lines += ["#SBATCH --output=%x-%A_%a.out" if s.replicas > 1 else "#SBATCH --output=%x-%j.out", ""]
        note = (f"# planned: {s.describe()}, " + (f"rank {r['rank']}, " if r["rank"] else "service, ")
                + (f"start +{r['start']:.1f} h" if r["start"] is not None else "not scheduled")
                + (f", end +{r['end']:.1f} h" if r["end"] else "")
                + (f", deadline +{w.deadline_h:g} h" if w.deadline_h is not None else ""))
        lines += [note]
        for k, v in (r["raw"].get("env") or {}).items():
            lines.append(f"export {k}={json.dumps(str(v))}")
        lines += [f"srun {_command(r)}", ""]
        path = os.path.join(outdir, f"{r['safe']}.sbatch")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines))
        written.append(path)

    ranked = [r for r in rows if r["rank"]]
    sub = ["#!/bin/bash", "# Submit the plan in its planned order. Generated by gpusched.exporters.",
           "set -euo pipefail", 'cd "$(dirname "$0")"', ""]
    if plan.spec.down_nodes:
        sub.append(f"# Unavailable nodes (drain them in Slurm): {', '.join(plan.spec.down_nodes)}")
    for r in rows:
        if _kept(r):
            sub.append(f"# Already running, not submitted: {r['w'].name}. Jobs that depend on it wait for its "
                       f"Slurm job id: export JID_{r['safe'].replace('-', '_')}=<job id> before running this script.")
    for r in _resized(rows):
        sub.append(f"# Resize {r['w'].name}: checkpoint and stop the running job first (for example "
                   f"scancel --signal=USR1 --full <job id>, then wait for it to exit); it is resubmitted below on "
                   f"{r['shape'].describe()} and must resume from its checkpoint.")
    sub.append("")
    jid = lambda r: f"JID_{r['safe'].replace('-', '_')}"  # noqa: E731
    by_name = {r["w"].name: r for r in rows}
    for wave in _waves(rows):
        for r in wave:
            if _kept(r):
                continue
            deps = [by_name[a] for a in r["w"].after if a in by_name]
            opt = []
            if deps:
                opt.append("--dependency=afterok:" + ":".join(f"${{{jid(d)}}}" for d in deps))
            if r["rank"]:
                opt.append(f"--nice={10 * (r['rank'] - 1)}")  # keeps the planned order among these jobs
            sub.append(f"{jid(r)}=$(sbatch --parsable {' '.join(opt)} {r['safe']}.sbatch)".replace("  ", " "))
            sub.append(f'echo "{r["w"].name}: ${{{jid(r)}}}"')
    path = os.path.join(outdir, "submit.sh")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(sub) + "\n")
    written.append(path)
    if ranked:
        _readme(outdir, "slurm", plan)
    return written


# ----------------------------------------------------------------------------- Kubernetes + Kueue
def _yaml(obj, indent: int = 0) -> str:
    """A small YAML emitter for dicts, lists and scalars (enough for Kubernetes manifests)."""
    pad = "  " * indent
    if isinstance(obj, dict):
        if not obj:
            return pad + "{}"
        out = []
        for k, v in obj.items():
            if isinstance(v, (dict, list)) and v:
                out.append(f"{pad}{k}:")
                out.append(_yaml(v, indent + 1))
            else:
                out.append(f"{pad}{k}: {_scalar(v)}")
        return "\n".join(out)
    if isinstance(obj, list):
        out = []
        for v in obj:
            if isinstance(v, (dict, list)) and v:
                inner = _yaml(v, indent + 1).lstrip()
                out.append(f"{pad}- {inner}")
            else:
                out.append(f"{pad}- {_scalar(v)}")
        return "\n".join(out)
    return pad + _scalar(obj)


def _scalar(v) -> str:
    if v is True:
        return "true"
    if v is False:
        return "false"
    if v is None:
        return "null"
    if isinstance(v, (int, float)):
        return str(v)
    if v == {}:
        return "{}"
    if v == []:
        return "[]"
    return json.dumps(str(v))  # a JSON string is a valid YAML scalar


def export_kueue(plan: Plan, outdir: str, namespace: str = "default", queue: str = "gpusched",
                 cluster_queue: str = "gpusched-cq", time_slack: float = 1.25) -> list:
    """Write Kueue setup and workload manifests for `plan` into `outdir`. Returns the paths written."""
    os.makedirs(outdir, exist_ok=True)
    rows, written = _rows(plan), []
    spec = plan.spec
    pools = spec.pools or []
    flavors = [p.name for p in pools] or ["default-gpu"]
    quota = {p.name: p.cfg.nodes * p.cfg.gpus_per_node for p in pools} or {"default-gpu": spec.cluster.total_gpus}
    down_gpus = sum(spec.node_gpus.get(n, 0) for n in spec.down_nodes)
    if not pools and down_gpus:
        quota["default-gpu"] -= down_gpus
    docs = []
    for fl in flavors:
        docs.append({"apiVersion": "kueue.x-k8s.io/v1beta1", "kind": "ResourceFlavor", "metadata": {"name": _safe(fl)},
                     "spec": {"nodeLabels": {POOL_LABEL: fl}} if pools else {}})
    docs.append({"apiVersion": "kueue.x-k8s.io/v1beta1", "kind": "ClusterQueue", "metadata": {"name": cluster_queue},
                 "spec": {"namespaceSelector": {}, "queueingStrategy": "StrictFIFO",
                          "resourceGroups": [{"coveredResources": ["nvidia.com/gpu"],
                                              "flavors": [{"name": _safe(fl), "resources": [
                                                  {"name": "nvidia.com/gpu", "nominalQuota": quota[fl]}]}
                                                  for fl in flavors]}]}})
    docs.append({"apiVersion": "kueue.x-k8s.io/v1beta1", "kind": "LocalQueue",
                 "metadata": {"name": queue, "namespace": namespace}, "spec": {"clusterQueue": cluster_queue}})
    n_ranks = len(plan.candidate.order)
    for k in range(1, n_ranks + 1):
        docs.append({"apiVersion": "kueue.x-k8s.io/v1beta1", "kind": "WorkloadPriorityClass",
                     "metadata": {"name": f"gpusched-rank-{k}"}, "value": 100000 - k,
                     "description": f"planned priority rank {k} of {n_ranks}"})
    docs.append({"apiVersion": "kueue.x-k8s.io/v1beta1", "kind": "WorkloadPriorityClass",
                 "metadata": {"name": "gpusched-service"}, "value": 1000000, "description": "services: placed first"})
    path = os.path.join(outdir, "00-kueue-setup.yaml")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Generated by gpusched.exporters. Label nodes with "
                f"{POOL_LABEL}=<pool> before applying." + "\n---\n".join([""] + [_yaml(d) for d in docs]) + "\n")
    written.append(path)

    for r in rows:
        w, s = r["w"], r["shape"]
        if _kept(r):
            continue
        labels = {"kueue.x-k8s.io/queue-name": queue,
                  "kueue.x-k8s.io/priority-class": "gpusched-service" if w.service else f"gpusched-rank-{r['rank']}",
                  "app.kubernetes.io/managed-by": "gpusched"}
        ann = {"gpusched.io/workload": w.name, "gpusched.io/planned-shape": s.describe(),
               "gpusched.io/planned-start-h": "" if r["start"] is None else f"{r['start']:.2f}",
               "gpusched.io/planned-hours": "" if s.hours is None else f"{s.hours:.3f}"}
        if w.after:
            ann["gpusched.io/after"] = ",".join(w.after)
        if w.deadline_h is not None:
            ann["gpusched.io/deadline-h"] = f"{w.deadline_h:g}"
        env = [{"name": k, "value": str(v)} for k, v in (r["raw"].get("env") or {}).items()]
        container = {"name": "main", "image": r["raw"].get("image", DEFAULT_IMAGE),
                     "command": ["/bin/sh", "-c", _command(r)],
                     "resources": {"limits": {"nvidia.com/gpu": s.gpus_per_pod}}}
        if env:
            container["env"] = env
        pod = {"restartPolicy": "Never" if not w.service else "Always", "containers": [container]}
        if s.pool:
            pod["nodeSelector"] = {POOL_LABEL: s.pool}
        if w.service and s.bursts:
            ann["gpusched.io/peak-schedule"] = json.dumps(
                [{"start_h": a, "hours": h, "replicas": s.replicas + e} for a, h, e in s.bursts])
        if w.service:
            obj = {"apiVersion": "apps/v1", "kind": "Deployment",
                   "metadata": {"name": r["safe"], "namespace": namespace, "labels": labels, "annotations": ann},
                   "spec": {"replicas": s.replicas, "selector": {"matchLabels": {"app": r["safe"]}},
                            "template": {"metadata": {"labels": {**labels, "app": r["safe"]}}, "spec": pod}}}
        else:
            n = s.pods * s.replicas  # replicas are independent; a multi-pod job is admitted as one gang
            obj = {"apiVersion": "batch/v1", "kind": "Job",
                   "metadata": {"name": r["safe"], "namespace": namespace, "labels": labels, "annotations": ann},
                   "spec": {"suspend": True, "parallelism": n, "completions": n, "completionMode": "Indexed",
                            "backoffLimit": 3,
                            "activeDeadlineSeconds": int(s.hours * time_slack * 3600) + 60,
                            "template": {"metadata": {"labels": {"app": r["safe"]}}, "spec": pod}}}
        path = os.path.join(outdir, f"{r['safe']}.yaml")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(_yaml(obj) + "\n")
        written.append(path)

    lines = ["#!/bin/bash", "# Apply the plan: Kueue setup, then workloads in dependency waves.", "set -euo pipefail",
             'cd "$(dirname "$0")"', f"NS={namespace}", "", "kubectl apply -f 00-kueue-setup.yaml"]
    if spec.down_nodes:
        lines.append(f"# Unavailable nodes (cordon them): {', '.join(spec.down_nodes)}")
    for r in rows:
        for a, h, e in r["shape"].bursts:
            lines.append(f"# Peak: scale {r['safe']} to {r['shape'].replicas + e} replicas from {a:g} h to {a + h:g} h "
                         f"after the plan starts (kubectl scale, a cron scaler or an autoscaler)")
    for r in rows:
        if _kept(r):
            lines.append(f"# Already running, not applied: {r['w'].name}")
    for r in _resized(rows):
        lines.append(f"# Resize {r['w'].name}: checkpoint it and delete the running Job first; it is re-applied below on "
                     f"{r['shape'].describe()} and must resume from its checkpoint.")
    prev: list = []
    for i, wave in enumerate(_waves([r for r in rows if not _kept(r)])):
        if prev:
            waits = [r for r in prev if not r["w"].service and any(r["w"].name in x["w"].after for x in wave)]
            for r in waits:
                lines.append(f'kubectl -n "$NS" wait --for=condition=complete --timeout=-1s job/{r["safe"]}')
        lines.append(f"# wave {i}")
        lines += [f"kubectl apply -f {r['safe']}.yaml" for r in wave]
        prev += wave
    path = os.path.join(outdir, "apply.sh")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    written.append(path)
    _readme(outdir, "kueue", plan)
    return written


def _readme(outdir: str, kind: str, plan: Plan) -> None:
    text = {
        "slurm": ("Slurm export of a gpusched plan.\n\nReview each .sbatch (set the command, account and partition "
                  "names to match your site), then run ./submit.sh. Partitions are named after the plan's pools.\n"),
        "kueue": ("Kueue export of a gpusched plan.\n\nLabel GPU nodes with "
                  f"{POOL_LABEL}=<pool>, review the images and commands, then run ./apply.sh.\n"
                  "Multi-node training is exported as an Indexed Job that Kueue admits as one gang; for torchrun or "
                  "MPI wiring use your JobSet / PyTorchJob template with the same labels.\n"),
    }[kind]
    with open(os.path.join(outdir, "README.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text + f"\nPlanned: {len(plan.spec.workloads)} workloads, objective {plan.spec.objective}.\n")
