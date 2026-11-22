# GPU Scheduler Lab

A GPU cluster scheduling lab with a desktop GUI, in two parts:

1. **Replay simulator.** It covers Track A of the *GPU Allocation Lab* (fragmentation,
   bin-packing, gang scheduling and quotas), plus backfill, topology-aware placement, multi-tenant
   borrowing and preemption, and MIG slice packing.
2. **⚡ Live control.** A continuously running, **agent-driven GPU allocator**:
   - **Agents:** a supervisor runs a feedback loop over interactive, batch and long-running workload
     agents and per-node agents.
   - **Dashboard:** a real-time view of queues, GPUs and parameters, with operator controls to
     interrupt, kill, checkpoint, protect, allocate, re-prioritise, timestamp, dump and restore.
   - **Local simulation environment:** fake GPUs with telemetry and fault injection, so everything
     can be tested on your machine.

No GPU, Docker or Kubernetes is needed, and there are no third-party dependencies.

![Live control dashboard](docs/images/live_annotated.png)

## Quick start

Requires Python 3.10+ with tkinter, which ships with the python.org Windows and macOS installers.

```bash
python main.py                    # full app (Tutorial, Workload, Simulation, Compare, MIG, Live control)
python main.py --live             # live agent dashboard in its own window
python -m unittest discover tests # run the test suite
```

On first launch, open the **Tutorial** tab:
- Lessons 0–10 cover the replay simulator.
- Lessons 11–17 cover the live agent system.

Every lesson has buttons that set up exactly the state it describes, with screenshots inline.

## What you can do

| Tab | Purpose |
|---|---|
| **Tutorial** | 18 guided lessons with one-click setups and inline screenshots |
| **Workload** | Edit the job list, generate random workloads, load or save JSON |
| **Simulation** | Replay a run: animated GPU map, utilisation and queue timeline, job states with reasons, event log, metrics |
| **Compare** | Run a workload under every combination of policies and rank them |
| **MIG planner** | Pack MIG instances (1g…7g) onto A100/H100 GPUs, respecting valid slice offsets |
| **⚡ Live control** | Agent hierarchy with a feedback loop, real-time dashboard, operator controls, fault injection, benchmark |

### Live control at a glance

- **Agent hierarchy:**
  - A *supervisor* measures the KPIs every minute and tunes the interactive headroom, the
    preemption wait, the class shares, priority aging, the checkpoint interval (Young's formula) and
    the optimizer weight toward your targets.
  - *Class agents* each run their own queue order and placement.
  - *Node agents* watch health and cordon failing nodes.
- **Allocation algorithms:**
  - Queue orders: priority + aging, FIFO, SRPT, **Tiresias 2D-LAS** and **Themis finish-time fairness**.
  - Placement: best-fit, first-fit, spread and topology-aware.
  - A **branch-and-bound lookahead optimizer** that packs several queued jobs at once.
- **Operator controls:** interrupt and resume, kill, checkpoint, protect from preemption, allocate
  now (with or without preemption), priority, timestamp markers, full-state dump and restore, and
  cordon and drain.
- **Simulation environment:**
  - Simulated GPUs with utilisation, memory, temperature and power.
  - Slowdowns that depend on placement (NVLink domain, node, rack).
  - Random faults and stragglers.
  - Five scripted scenarios and a headless benchmark.

| | |
|---|---|
| ![Trends](docs/images/tut_trends.png) | ![Faults](docs/images/tut_faults.png) |

## Command line

```bash
# Replay simulator
python main.py --list-presets
python main.py --cli --preset "EASY backfill" --blocking skip --events
python main.py --cli --jobs my_workload.json --quotas team-a=8,team-b=8 --preemption on

# Live agent system
python main.py --live --scenario "Interactive storm"
python main.py --list-scenarios
python main.py --bench --scenario "Batch flood" --hours 6 --seeds 3
python main.py --help
```

The `--cli` exit code is `1` if any job ended stuck (deadlock or starvation).

## Documentation

- [docs/live-control.md](docs/live-control.md): the live agent system, with its architecture,
  feedback loop, algorithms, seven step-by-step examples, a reference for every control, benchmark
  results and how to connect real GPUs.
- [docs/tutorial.md](docs/tutorial.md): the hands-on tutorial for the replay simulator, with expected results.
- [docs/user-guide.md](docs/user-guide.md): every control in the GUI and CLI, and the workload JSON format.
- [docs/algorithms.md](docs/algorithms.md): the replay simulator's policies, metrics and limits.

## Project layout

```
main.py                    entry point (GUI by default; --cli, --live, --bench)
gpusched/
  model.py                 Job, ClusterConfig, Cluster (GPU ownership), NVLink topologies
  placement.py             placement policies (all-or-nothing pod placement)
  simulator.py             discrete-event replay simulator, queueing, quotas, backfill, metrics
  workloads.py             scenario presets, random generator, JSON I/O
  mig.py                   MIG profiles and first-fit-decreasing slice packer
  live/
    jobs.py                live jobs, workload classes, arrival generator
    backend.py             Backend interface + SimBackend (simulated GPUs, telemetry, faults)
    algorithms.py          queue orders (Tiresias, Themis, …) and the branch-and-bound optimizer
    agents.py              supervisor (feedback loop), class agents, node agents
    controller.py          clock, operator commands, KPIs, dump/restore
    env.py                 scenarios, headless runner, benchmark
  gui/                     tkinter app (one module per tab; live_dashboard.py, live_panels.py)
tests/                     replay-simulator and live-system tests
docs/                      tutorials, user guide, algorithm references, screenshots
```
