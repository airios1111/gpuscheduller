"""GPU Scheduler Lab.

    python main.py                      launch the GUI
    python main.py --cli [options]      run one simulation and print metrics
    python main.py --list-presets       list built-in scenarios
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from gpusched.model import TOPOLOGIES, ClusterConfig
from gpusched.placement import PLACEMENTS
from gpusched.simulator import BLOCKING_MODES, QUEUE_ORDERS, simulate
from gpusched.workloads import PRESETS, load_jobs


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="GPU cluster scheduling simulator (GUI by default).")
    p.add_argument("--cli", action="store_true", help="run headless and print metrics")
    p.add_argument("--list-presets", action="store_true", help="list built-in scenarios and exit")
    p.add_argument("--preset", default=next(iter(PRESETS)), help="scenario name (see --list-presets)")
    p.add_argument("--jobs", help="workload JSON file (overrides the preset's jobs)")
    p.add_argument("--nodes", type=int)
    p.add_argument("--gpus-per-node", type=int)
    p.add_argument("--nodes-per-rack", type=int)
    p.add_argument("--topology", choices=sorted(TOPOLOGIES.values()))
    p.add_argument("--placement", choices=sorted(PLACEMENTS.values()))
    p.add_argument("--order", choices=sorted(QUEUE_ORDERS.values()))
    p.add_argument("--blocking", choices=sorted(BLOCKING_MODES.values()))
    p.add_argument("--gang", choices=["on", "off"])
    p.add_argument("--quotas", help="e.g. team-a=8,team-b=16 ('none' disables)")
    p.add_argument("--borrowing", choices=["on", "off"])
    p.add_argument("--preemption", choices=["on", "off"])
    p.add_argument("--events", action="store_true", help="also print the event log")
    return p.parse_args(argv)


def run_cli(args) -> int:
    if args.preset not in PRESETS:
        print(f"unknown preset {args.preset!r}; use --list-presets", file=sys.stderr)
        return 2
    sc = PRESETS[args.preset]()
    cluster = sc.cluster
    overrides = {k: v for k, v in (("nodes", args.nodes), ("gpus_per_node", args.gpus_per_node),
                                   ("nodes_per_rack", args.nodes_per_rack), ("topology", args.topology))
                 if v is not None}
    cluster = replace(cluster, **overrides) if overrides else cluster
    sched = sc.sched
    for key in ("placement", "order", "blocking"):
        if getattr(args, key):
            sched = replace(sched, **{key: getattr(args, key)})
    for key in ("gang", "borrowing", "preemption"):
        if getattr(args, key):
            sched = replace(sched, **{key: getattr(args, key) == "on"})
    if args.quotas:
        from gpusched.gui.common import parse_quotas

        sched = replace(sched, quotas=None if args.quotas == "none" else parse_quotas(args.quotas))
    jobs = load_jobs(args.jobs) if args.jobs else sc.jobs

    r = simulate(cluster, jobs, sched)
    print(f"Scenario : {sc.name}")
    print(f"Cluster  : {cluster.nodes} nodes x {cluster.gpus_per_node} GPUs, topology {cluster.topology}, "
          f"{cluster.nodes_per_rack} nodes/rack")
    print(f"Scheduler: {sched.describe()}")
    print(f"Jobs     : {len(jobs)}\n")
    for k, v in r.metrics.items():
        print(f"  {k:<32} {v:,.2f}" if isinstance(v, float) else f"  {k:<32} {v}")
    if args.events:
        print("\nEvents:")
        for f in r.frames:
            for e in f.events:
                print(f"  t={f.time:>9,.1f}  {e}")
    return 1 if r.deadlocked else 0


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    args = parse_args(argv)
    if args.list_presets:
        for name, fn in PRESETS.items():
            print(f"- {name}\n    {fn().description}\n")
        return 0
    if args.cli:
        return run_cli(args)
    from gpusched.gui.app import main as gui_main

    gui_main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
