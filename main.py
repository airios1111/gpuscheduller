"""GPU Scheduler Lab.

    python main.py                      launch the GUI
    python main.py --cli [options]      run one simulation and print metrics
    python main.py --list-presets       list built-in scenarios
    python main.py --live               live agent dashboard (simulated GPUs)
    python main.py --bench [--scenario NAME] [--hours H] [--seeds N]
                                        headless benchmark of allocation configs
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
    live = p.add_argument_group("live agent system")
    live.add_argument("--live", action="store_true", help="open the live agent dashboard")
    live.add_argument("--bench", action="store_true", help="benchmark allocation configs headless")
    live.add_argument("--scenario", default="Steady mix", help="live scenario (see --list-scenarios)")
    live.add_argument("--list-scenarios", action="store_true", help="list live scenarios and exit")
    live.add_argument("--hours", type=float, default=6.0, help="simulated hours per benchmark run")
    live.add_argument("--seeds", type=int, default=2, help="random seeds per benchmark config")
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


def run_bench(args) -> int:
    from gpusched.live import CONFIGS, SCENARIOS, benchmark

    if args.scenario not in SCENARIOS:
        print(f"unknown scenario {args.scenario!r}; use --list-scenarios", file=sys.stderr)
        return 2
    cols = ["GPU util %", "Interactive p95 wait s", "Batch avg wait s", "Long max wait min",
            "Preemptions", "Lost GPU-h", "Useful GPU-h"]
    print(f"Scenario: {args.scenario} · {args.hours:g} simulated hours · {args.seeds} seed(s)\n")
    rows = benchmark([args.scenario], list(CONFIGS), hours=args.hours, seeds=list(range(1, args.seeds + 1)))
    print(f"{'Configuration':<40}" + "".join(f"{c:>14}" for c in ["util %", "int p95 s", "batch wait s",
                                                                  "long wait m", "preempts", "lost GPU-h", "useful GPU-h"]))
    for r in rows:
        print(f"{r['Config']:<40}" + "".join(f"{r[c]:>14,.1f}" for c in cols))
    return 0


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    args = parse_args(argv)
    if args.list_presets:
        for name, fn in PRESETS.items():
            print(f"- {name}\n    {fn().description}\n")
        return 0
    if args.list_scenarios:
        from gpusched.live import SCENARIOS

        for name, sc in SCENARIOS.items():
            print(f"- {name}\n    {sc.description}\n")
        return 0
    if args.cli:
        return run_cli(args)
    if args.bench:
        return run_bench(args)
    if args.live:
        from gpusched.gui.live_dashboard import main as live_main

        live_main(args.scenario)
        return 0
    from gpusched.gui.app import main as gui_main

    gui_main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
