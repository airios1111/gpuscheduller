# GPU Scheduler Lab

A GPU cluster scheduling lab with three front ends over one engine. There are no third-party
dependencies, and you need no GPU, Docker or Kubernetes unless you want to drive real GPUs.

1. **Web dashboard** (`python main.py --web`): the *GPU Cluster & Parallel OS Control Dashboard*.
   It has 15 modules ("builds") in 5 phases, laid out like the Evolution Storyboard. Each module
   combines live controls on an agent-driven GPU cluster with interactive models (parallel OS
   models, Amdahl, NCCL, 3D parallelism, roofline, MIG, TCO, RLHF, and more). The theory draws on
   the [LLNL Introduction to Parallel Computing tutorial](https://hpc.llnl.gov/documentation/tutorials/introduction-parallel-computing-tutorial).
2. **Desktop app** (`python main.py`): the original tkinter GUI, unchanged. It includes the replay
   simulator (fragmentation, bin-packing, gang scheduling, quotas, backfill, topology, MIG) and the
   ⚡ Live control tab.
3. **CLI and Python API**: headless simulations, benchmarks and scripts.

![Web dashboard: storyboard](docs/images/web_home.png)

## Quick start

Requires Python 3.10+ (tkinter only for the desktop app; rebuilding the docs in `tools/` needs Python 3.12+).

```bash
python main.py --web                       # web dashboard on a simulated cluster → http://127.0.0.1:8050
python main.py --web --backend dry-run     # real job processes, simulated GPU telemetry
python main.py --web --backend local       # this machine's NVIDIA GPUs
python main.py                             # desktop app (tutorial, replay simulator, live control)
python main.py --plan examples/workload.json   # describe workloads; get a sized, optimised, verified allocation
python -m unittest discover tests          # 146 tests
```

### Planning for a production cluster

```bash
pip install .                                       # adds the gpuplan, gpuplan-serve and gpuplan-replan commands
gpuplan examples/mixed-pools.json --time-limit 60   # mixed GPU pools, bounded search time
gpuplan examples/pipeline.json --export slurm --export-dir plan-slurm   # sbatch scripts + submit.sh
gpuplan examples/pipeline.json --export kueue --export-dir plan-k8s     # Kueue flavours, queues and Jobs
gpuplan-replan desc.json plan.json --elapsed 4 --down n5 -o now.json    # re-plan from what happened
GPUSCHED_TOKEN=... gpuplan-serve --host 0.0.0.0 --port 8070             # the planner as an HTTP API
```

See [docs/production.md](docs/production.md) for the API, the exporters, re-planning, scale and security.

## The agent hierarchy

![Agent hierarchy](docs/images/diagram_hierarchy.svg)

- **Supervisor:** runs a feedback loop every simulated minute. It measures KPIs against targets and
  tunes the interactive headroom, preemption wait, class shares, priority aging, checkpoint
  interval (Young's formula) and optimizer weight.
- **Class agents** (interactive, batch, long-running): each has its own queue order and placement.
  - Queue orders: priority + aging, FIFO, SRPT, **Tiresias**, **Themis**.
  - Placement: best-fit, first-fit, spread, topology-aware, FGD.
  - Optional **branch-and-bound lookahead optimizer**.
- **Facility agents:** autoscaler, cloud bursting, chaos schedule, canary driver rollouts,
  predictive HBM maintenance, cost and energy metering, SLA alerts.
- **Node agents:** watch health and cordon failing nodes.
- **Backend:** either `SimBackend` or `RealBackend`.
  - `SimBackend` simulates GPUs with telemetry, power caps, fan curves and thermal throttling,
    storage I/O, ECC errors, link drops, stragglers and TEE overhead.
  - `RealBackend` runs jobs as processes on NVIDIA GPUs, locally or through token-protected node
    daemons.

All diagrams are collected in [docs/diagrams.md](docs/diagrams.md).

| Live cluster | Build 09: 3D parallelism |
|---|---|
| ![Live](docs/images/web_live.png) | ![Build 09](docs/images/web_b09.png) |

## Command line

```bash
# Web dashboard
python main.py --web [--scenario NAME] [--port 8050] [--host 127.0.0.1]
python main.py --web --backend remote --node-urls http://gpu1:7070,http://gpu2:7070 --token SECRET
python -m gpusched.real.daemon --token SECRET [--host 0.0.0.0] [--dry-run 8]   # on each GPU server

# Live agent system (desktop)
python main.py --live --scenario "Interactive storm"
python main.py --list-scenarios
python main.py --bench --scenario "Batch flood" --hours 6 --seeds 3

# Replay simulator
python main.py --list-presets
python main.py --cli --preset "EASY backfill" --blocking skip --events
python main.py --help
```

## Documentation

| Document | Contents |
|---|---|
| [docs/gpu-scheduler-guide.pdf](docs/gpu-scheduler-guide.pdf) | **The complete guide** (≈190 pages): the study book (Parts I–VI), the dashboard tutorial (Part VII, lessons D0–D15) and the workload-planner tutorial with its worked examples (Part VIII, lessons P0–P8) merged into one book, with one contents page and the appendices at the end ([HTML](docs/gpu-scheduler-guide.html); rebuild with `python tools/build_handbook.py`) |
| [docs/study-book.pdf](docs/study-book.pdf) | **Study book** (≈120 pages): every concept and formula behind the lab — parallel computing, scheduling, the agent feedback loop, interconnects, power, reliability, economics, LLM training and serving — with worked examples, charts, exercises and a formula sheet ([HTML](docs/study-book.html)) |
| [docs/storyboard.pdf](docs/storyboard.pdf) | **Evolution Storyboard**: the project's 4 milestones and all 15 dashboard builds as illustrated cards, with the agent hierarchy and feedback loop ([HTML](docs/storyboard.html)) |
| [docs/dashboard-tutorial.md](docs/dashboard-tutorial.md) | **Hands-on tutorial**: 16 lessons (≈3 h) with steps, the exact results to expect, screenshots and self-checks ([PDF](docs/dashboard-tutorial.pdf)) |
| [docs/web-dashboard.md](docs/web-dashboard.md) | the web dashboard: layout, colour code, all 15 builds, 8 step-by-step examples, HTTP API, what is modelled |
| [docs/diagrams.md](docs/diagrams.md) | every diagram: agent hierarchy, feedback loop, job lifecycle, preemption, system architecture, real-backend sequence, request flow, canary, checkpoint timeline, storyboard map |
| [docs/research-algorithms.md](docs/research-algorithms.md) | **Research algorithms**: LAHC, DLAS, iterated greedy, ATC, a portfolio, FGD placement and lower bounds, with sources, what was changed, and measured results on unseen instances |
| [docs/cuda.md](docs/cuda.md) | **CUDA code**: the kernel suite, a checkpointing CUDA job the scheduler can run, and compiled planner engines (C++ and CUDA) that return the Python planner's exact results |
| [examples/cuda_colab.ipynb](examples/cuda_colab.ipynb) | **Try CUDA and the scheduler on a free cloud GPU** (Google Colab): compile and run the Appendix F program, CUDA experiments, the GPU commands, and the node daemon + demo job on a real NVIDIA GPU |
| [docs/expert-exam.pdf](docs/expert-exam.pdf) | **Expert problem set**: 12 hard problems (queueing, backfilling, DRF, checkpointing at scale, all-reduce, LLM serving and training memory, pipelines, speculative decoding, power, MIG, LAS) for testing an expert, followed by worked solutions, each with a step-by-step explanation, the trap and a quick check |
| [docs/workload-planner.md](docs/workload-planner.md) | **Workload planner**: describe training, inference and batch workloads (model size, tokens, QPS, deadlines, priorities); the planner sizes them (memory floor, scaling), searches shapes, order and placement against an objective, verifies the result, and right-sizes the cluster. Supports mixed GPU pools, dependencies between workloads, and an exact mode that proves small plans optimal. Includes a 20-level easy→very-hard suite (`python -m gpusched.planner_suite`) |
| [docs/production.md](docs/production.md) | **Running the planner in production**: the planning service API (static token or OIDC single sign-on with viewer/planner/admin roles, limits, metrics, audit log, plan store and timeline pages), exporting plans to Slurm and Kubernetes + Kueue, live re-planning from Slurm or Kubernetes state (`gpuplan-sync`), calibration from job history, deadline risk, scale and timing guidance, security, the Docker image and a highly available [Kubernetes manifest](deploy/kubernetes/planner-service.yaml) |
| [docs/products-comparison.md](docs/products-comparison.md) | **GPU scheduling products compared** ([PDF](docs/products-comparison.pdf)): gpusched against Slurm, LSF, PBS Pro, Kueue, HyperPod, Volcano, YuniKorn, Run:ai/KAI, Ray and SkyPilot: licences, capabilities, a positioning map, benchmark evidence and which to choose, with vendor sources |
| [docs/planner-comparison.md](docs/planner-comparison.md) | **How the planner compares** with Slurm, Kubernetes/Kueue, Volcano, Run:ai, Ray and research schedulers: a capability matrix, a seeded benchmark against production-style policies (63% less weighted lateness than the best) and against the exhaustive optimum, and where the other tools are better (`python -m gpusched.planner_bench`) |
| [docs/verification.md](docs/verification.md) | **Allocation verification**: 24 correctness rules checked independently on every simulator run and every live decision, a workload × policy test matrix, and mutation tests proving the checker catches errors (`python -m gpusched.verify`) |
| [docs/gpu-cli-refresher.md](docs/gpu-cli-refresher.md) | **GPU command-line refresher**: `nvidia-smi` (inspect, watch, query, power, MIG, errors), `CUDA_VISIBLE_DEVICES`, topology, Docker/Slurm/Kubernetes, profilers, and this project's own commands (also Appendix E of the study book) |
| [docs/gpu-setup-guide.md](docs/gpu-setup-guide.md) | **Connecting to real GPUs, step by step**: dry-run rehearsal, one machine, several servers, your own training script ([template](examples/job_template.py)), running as a service, troubleshooting |
| [docs/real-backend.md](docs/real-backend.md) | running on real NVIDIA GPUs: dry-run, local, multi-node daemons, job protocol, security |
| [docs/live-control.md](docs/live-control.md) | the live agent system in depth: feedback rules, algorithms, benchmark results |
| [docs/tutorial.md](docs/tutorial.md) | hands-on tutorial for the replay simulator |
| [docs/user-guide.md](docs/user-guide.md) | desktop GUI and CLI reference, workload JSON |
| [docs/algorithms.md](docs/algorithms.md) | the replay simulator's policies and metrics |

The desktop app's **Tutorial** tab has 18 lessons, and the web dashboard has a 10-step **Guided tour**.

## Project layout

```
main.py                    entry point (desktop GUI; --web, --live, --bench, --cli)
gpusched/
  model.py placement.py simulator.py workloads.py mig.py   replay simulator
  planner.py               workload descriptions -> sizing -> optimised, verified allocation
  planner_suite.py         20 graded workload levels and their scorecard
  planner_bench.py         benchmark vs production-style policies and vs the exhaustive optimum
  replan.py                rolling-horizon re-planning: move a description and its plan forward in time
  exporters.py             export a plan as Slurm sbatch scripts or Kubernetes + Kueue manifests
  plan_service.py          the planner as an HTTP API (auth, limits, metrics, audit log)
  schema/                  JSON schema of the workload description
  live/
    jobs.py                live jobs, workload classes, arrival generator
    backend.py             Backend interface + SimBackend (simulated GPUs, power, thermal, I/O, ECC)
    algorithms.py          queue orders (Tiresias, Themis, …) and the branch-and-bound optimizer
    agents.py              supervisor (feedback loop), class agents, node agents
    facility.py            facility agents: cost, autoscaler, cloud burst, chaos, canary, maintenance, alerts
    controller.py          clock, operator commands, KPIs, dump/restore
    env.py                 scenarios, headless runner, benchmark
  real/
    nvsmi.py               nvidia-smi telemetry & NVLink topology (+ dry-run telemetry)
    node.py                process management per node (LocalNode, RemoteNode)
    daemon.py              token-protected HTTP node daemon
    backend.py             RealBackend
    demo_job.py            reference checkpointable job
  web/
    models.py              analytical models (OS models, Amdahl, NCCL, MTTR, 3D parallelism, roofline, …)
    modules.py             the 15 builds: inputs, live panels, concepts (LLNL tutorial)
    server.py              HTTP server, live session, API, /metrics
    static/                index.html, app.css, charts.js, app.js
  gui/                     tkinter desktop app
examples/job_template.py   template for your own scheduler-aware training script
tools/build_docs.py        regenerates the storyboard and tutorial (HTML, PDF, Markdown)
tools/build_studybook.py   regenerates the study book (HTML, PDF)
tools/build_handbook.py    merges the study book, dashboard tutorial and planner tutorial into one guide
tools/gpu_cli.py           GPU command refresher (source of docs/gpu-cli-refresher.md and Appendix E)
tests/                     replay simulator, live system, real backend, web dashboard, tutorial numbers
docs/                      documentation, diagrams (SVG + Mermaid), screenshots
```
