# GPU Scheduler Lab

A GPU cluster scheduling simulator with a desktop GUI. It covers Track A of the
*GPU Allocation Lab* (fragmentation, bin-packing, gang scheduling and quotas), plus backfill,
topology-aware placement, multi-tenant borrowing and preemption, and MIG slice packing.
No GPU, Docker or Kubernetes is needed.

![Simulation tab](docs/images/sim_topo.png)

## Quick start

Requires Python 3.10+ with tkinter, which ships with the python.org Windows and macOS installers.
There are no third-party dependencies.

```bash
python main.py                    # launch the GUI
python -m unittest discover tests # run the test suite
```

On first launch, open the **Tutorial** tab. Each lesson has buttons that load a scenario and
run it for you.

## What you can do

| Tab | Purpose |
|---|---|
| **Tutorial** | 10 guided lessons that follow the lab recipes, with one-click runs |
| **Workload** | Edit the job list, generate random workloads, load or save JSON |
| **Simulation** | Replay a run: animated GPU map per node, utilisation and queue timeline, job states with the reason each job waits, event log, metrics |
| **Compare** | Run the workload under every combination of policies and rank them on any metric |
| **MIG planner** | Pack MIG instances (1g…7g) onto A100/H100 GPUs, respecting valid slice offsets |

The scheduler model covers:

- **Placement:** best-fit bin-pack, first-fit, spread (least-allocated) and topology-aware bin-pack
  (NVLink domain, then node, then rack).
- **Queueing:** FIFO, shortest job first and fair share, each with strict head-of-line blocking,
  EASY backfill, or greedy skipping.
- **Gang scheduling** on or off. With it off, pods are placed one at a time, so the partial-allocation
  deadlock can happen.
- **Kueue-style team quotas**, with cohort borrowing and preemption that reclaims quota.

## Command line

```bash
python main.py --list-presets
python main.py --cli --preset "EASY backfill" --blocking skip --events
python main.py --cli --preset "Random training mix (8 nodes)" --placement spread --nodes 16
python main.py --cli --jobs my_workload.json --quotas team-a=8,team-b=8 --preemption on
python main.py --help
```

The exit code is `1` if any job ended stuck (deadlock or starvation), so the CLI can be used in scripts.

## Documentation

- [docs/tutorial.md](docs/tutorial.md): the hands-on tutorial as a document, with expected results.
- [docs/user-guide.md](docs/user-guide.md): every control in the GUI and CLI, and the workload JSON format.
- [docs/algorithms.md](docs/algorithms.md): how each policy works, how the metrics are defined,
  how it maps to Kubernetes, Kueue and Slurm, and what is not modelled.

## Project layout

```
main.py                    entry point (GUI by default, --cli for headless)
gpusched/
  model.py                 Job, ClusterConfig, Cluster (GPU ownership), NVLink topologies
  placement.py             placement policies (all-or-nothing pod placement)
  simulator.py             discrete-event simulator, queueing, quotas, backfill, metrics
  workloads.py             scenario presets, random generator, JSON I/O
  mig.py                   MIG profiles and first-fit-decreasing slice packer
  gui/                     tkinter app (sidebar + one module per tab)
tests/test_simulator.py    behavioural tests reproducing each recipe's outcome
docs/                      tutorial, user guide, algorithms reference
```
