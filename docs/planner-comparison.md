# How the workload planner compares with existing tools

**Short answer.** For one question, *given a known set of training, inference and batch
workloads with deadlines, what size should each job be, in what order, on which GPUs and nodes?*,
the planner beats every production-style scheduling policy we modelled. In a seeded benchmark of
40 random workload sets its plan was at least as good as all five policies on all 40, with 63% less
weighted lateness than the best of them. It is also the only tool here that:

- sizes jobs from a model description;
- trades price against speed across GPU types;
- proves its plan optimal on small problems;
- independently verifies every allocation it outputs.

It is **not** a replacement for Slurm, Kubernetes with Kueue or Volcano, Run:ai or Ray. Those run
real clusters: they react to failures and new arrivals, preempt, and enforce policy for thousands
of users. The planner decides ahead of time and hands its result to them
(`--export slurm` or `--export kueue`, or `POST /v1/export` on the planning service).

Everything below can be reproduced with:

```bash
python -m gpusched.planner_bench          # policies vs planner, planner vs optimum
python -m gpusched.planner_suite          # the 20-level difficulty suite
python -m unittest tests.test_planner     # includes "planner beats production policies"
```

## 1. Comparison with existing tools

✓ = built in, ◐ = partial or through an add-on, ✗ = not provided. Entries for the other tools come
from their public documentation as of late 2026, to the best of our knowledge; check the version
you run. "Research" means published schedulers with prototypes (Tiresias, Gavel, Pollux, Sia,
ElasticFlow), not products.

| | gpusched planner | Slurm | Kubernetes + Kueue | Volcano | Run:ai (NVIDIA) | Ray | Research |
|---|---|---|---|---|---|---|---|
| **What it is** | offline planner + simulator + verifier, with an API | HPC batch scheduler | job admission and quota layer for Kubernetes | batch scheduler for Kubernetes | commercial GPU orchestration | distributed compute framework | algorithms from papers |
| **Decides** | job size, GPU type, order, placement policy | when and where jobs run | when jobs are admitted, and on which flavour | when and where pods run | quotas, fair share, placement | task and actor placement | GPU share or size per job |
| **Leaves to the user** | running the jobs | job sizes, partition | job sizes | job sizes | training job sizes | sizes, deadlines | production integration |
| Sizes jobs from params, tokens, QPS, memory | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ◐ Pollux, ElasticFlow |
| Resizes jobs to meet deadlines | ✓ | ✗ ¹ | ✗ | ✗ | ✗ | ✗ | ✓ ElasticFlow |
| Picks GPU type by price × speed | ✓ | ✗ | ◐ ² | ✗ | ✗ | ✗ | ✓ Gavel, Sia |
| Searches size, order and placement together | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ◐ |
| Proves small plans optimal | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ◐ ³ |
| Verifies every decision independently (24 rules) | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| What-if and right-sizing of the cluster | ✓ | ◐ ⁴ | ✗ | ✗ | ✗ | ✗ | ◐ |
| Gang (all-or-nothing) scheduling | ✓ | ✓ | ✓ | ✓ | ✓ | ◐ ⁵ | ✓ |
| Backfill | ✓ | ✓ | ✗ | ✓ | ◐ | ✗ | ✗ |
| Team quotas with borrowing | ✓ | ◐ ⁶ | ✓ | ✓ | ✓ | ✗ | ◐ |
| Topology-aware placement | ✓ | ✓ | ✓ | ✓ | ◐ | ◐ | ◐ |
| Mixed GPU fleets | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ Gavel, Sia |
| Job dependencies | ✓ | ✓ | ◐ ⁷ | ✓ ⁸ | ◐ | ✓ | ✗ |
| Inference replicas sized from a QPS target | ✓ | ✗ | ✗ | ✗ | ◐ ⁹ | ◐ ⁹ | ✗ |
| Re-plans from live state (running jobs, failed nodes) | ✓ ¹⁰ | ◐ | ◐ | ◐ | ◐ | ◐ | ◐ Pollux |
| Preemption and migration while running | ◐ ¹³ | ✓ | ✓ | ✓ | ✓ | ◐ | ◐ Pollux |
| Runs real jobs and recovers from failures | ✗ ¹¹ | ✓ | ✓ | ✓ | ✓ | ✓ | ◐ |
| Scale | ~600 workloads on 1,024 GPUs per minute of planning | production HPC centres | production Kubernetes fleets | production Kubernetes fleets | production fleets | production fleets | prototypes |
| Integration | HTTP API; exports Slurm scripts and Kueue manifests | CLI, REST | Kubernetes API | Kubernetes API | UI, API, CLI | Python API | none |
| Deadline result in our benchmark ¹² | **861 h** weighted lateness | 3,263 h (FIFO + backfill) | ≈ 2,322 h (priority + backfill) | ≈ 3,263 h (FIFO + backfill) | not modelled | not modelled | not modelled |

1. Slurm's `--deadline` rejects or cancels a job that cannot finish in time. It does not resize the
   job or reorder the queue to make the deadline.
2. Kueue falls back to the next ResourceFlavor when one is full, in the order listed. It does not
   compare price per unit of work.
3. Gavel solves an LP for allocation shares; it gives no optimality proof for the complete schedule.
4. Slurm can be simulated with external projects; it is not built in.
5. Ray placement groups reserve bundles together, but there is no cluster-wide gang queue.
6. Slurm uses QOS, fair share and partitions rather than borrowable quotas.
7. Kueue has no dependencies of its own; they come from workflow tools (Argo, Kubeflow Pipelines).
8. Volcano JobFlow.
9. Reactive autoscaling on load, not sizing from a throughput target before deployment.
10. `gpuplan-sync` reads running GPU jobs and unavailable nodes from Slurm (`squeue`, `sinfo`) or
    Kubernetes (`kubectl get pods/nodes`), builds the description of now and re-plans, optionally
    every N seconds; `gpusched.replan` advances a previous plan instead. The planner re-plans; the
    scheduler it exports to executes.
11. This project has a separate live controller and real-GPU backend (`docs/real-backend.md`); the
    planner itself plans and hands its plan over.
12. 40 random workload sets, section 2. The Slurm, Kueue and Volcano cells are the matching
    *policy* (FIFO + EASY backfill; priority order with backfill) run in our simulator at sensible
    user-requested sizes, not the products themselves.
13. A running job given `resize` (checkpoint time, GPU range) may be checkpointed at the start of a
    plan and restarted at another size; the exported scripts say to checkpoint and stop it first.
    Nothing is preempted part-way through a plan.

## 2. Benchmark: planner vs production-style policies

**Setup.** `planner_bench.random_description` draws 40 random workload sets: 2–6 nodes of
8 H100s with NVSwitch, NVLink quads or PCIe, and 8–16 workloads each. The mix is elastic training,
LLM fine-tunes, batch sweeps and occasionally a service, with random arrivals, deadlines and
priorities. Every policy runs in the same simulator, with gang scheduling and first-fit placement.
Each job gets the size a sensible user would request: its *scaling knee*, the widest shape that
costs at most 25% more GPU-hours than the narrowest, capped to what fits beside the services.

| Policy (what it stands for) | Deadline misses | Weighted lateness (h) | Mean completion (h) | Makespan (h) | GPU-hours |
|---|---|---|---|---|---|
| FIFO, strict (no backfill) | 167 | 4,847 | 19.4 | 43.5 | 29,849 |
| FIFO + EASY backfill (Slurm's default) | 140 | 3,263 | 14.9 | 39.0 | 29,849 |
| Priority + backfill (Slurm multifactor, Kueue priority) | 132 | 2,322 | 13.2 | 38.8 | 29,849 |
| Earliest deadline first + backfill | 123 | 2,302 | 15.4 | 37.9 | 29,849 |
| Shortest job first + backfill | 106 | 2,626 | 11.3 | 40.1 | 29,849 |
| **Planner** (budget 300, ~5 s each) | **77** | **861** | 11.9 | **32.6** | 31,972 |

The planner's plan was at least as good as all five policies on **all 40** instances (the
policies' own allocations are among its starting points, so it can never do worse). Against the
best policy for each metric it had:

- 63% less weighted lateness;
- 27% fewer misses;
- 14% shorter makespan;
- 6% *higher* mean completion than shortest-job-first, which is best on that metric, but lower than
  the other four: under the deadlines objective lateness comes first;
- 7% more GPU-hours: wider shapes scale below 100%, and it pays that only where a deadline or
  the objective gains.

**Queue semantics.** All plans and policies above are simulated with pending jobs ranked by
priority whenever they were submitted, as Slurm and Kueue rank them; FIFO policies rank by
submission time. Earlier versions of this benchmark sorted the queue by submission time first, so a
planned priority order only broke ties between jobs submitted together: those numbers (planner
1,290 h, best policy 2,821 h) are not comparable with these.

**Why it wins.** The policies differ only in *order*. The planner also changes the *sizes*. It
widens a job that would otherwise miss its deadline, narrows one with slack to make room, and
packs jobs so that fewer GPUs sit stranded. In scheduling terms it searches the joint space of
(shape, order, placement, blocking), while a production queue works on a fixed shape and a fixed
policy.

## 3. Benchmark: planner vs the optimum

On 33 random *small* descriptions (3–5 workloads, 1–2 nodes, tight deadlines) every allocation
can be enumerated: every shape × every priority order × 4 placement policies × 3 blocking modes.

| | Optimal on | Mean score gap | Worst gap |
|---|---|---|---|
| Planner, two versions ago (arrival-sorted queue) | 30 / 33 | 41% | 1,350% |
| Planner, previous version (arrival-sorted queue) | 32 / 33 | 2.9% | 94% |
| **Planner now** (priority-ranked queue; 27 instances small enough to enumerate) | **26 / 27** | **0.3%** | 8% |

When the decision space has at most 10,000 allocations, the planner now runs **exact mode**: it
tries them all, and the plan it prints is optimal within its model. The header says so. In the
20-level suite that covers levels 1–11 and 15. The one miss above has 46,000 allocations, more
than the exact limit, so it was searched heuristically. Raise `--exact-limit` to cover it.

Lower bounds extend this to large problems: `--bounds` (see [research-algorithms.md](research-algorithms.md)) proves the
lateness of 24 of 60 unseen medium instances optimal for the planner's own search at 3,000 simulations, 26 for the portfolio.

## 4. What changed in this version, and why

| Change | Why | Effect |
|---|---|---|
| **Scoring bug fixed.** A job that could only start after a service ended was counted as finished | it let the search "park" a job outside the plan to make room for others | such plans now count as unfinished; the old planner lost to a policy on 1 of 40 instances, the new one on 0 |
| **Exact mode** | small problems deserve a guarantee, not a heuristic | optimal on 32/33 small instances (was 30); mean gap 41% → 2.9% |
| **Directed moves**: widen or reorder a late job, widen the last finisher, narrow under the cost objective | random moves waste most evaluations on parts of the plan that are fine | weighted lateness −7% in total at the same budget, but per instance no clear win over the old search (17 better, 22 worse, mostly by fractions of an hour of mean completion); `--budget 900` cuts lateness another 7% |
| **Swap moves, restarts from elite seeds, a final polish phase; 150 seeds instead of 90** | escape plateaus, then refine the best | suite level 19 makespan 31.1 → 18.7 h; level 14 makespan 3.9 → 3.3 h and mean completion 2.9 → 2.3 h; levels 16 and 20 0.1–0.3 h worse on mean completion |
| **Tie-break: services that hold fewer GPUs** | a service's GPUs are held all plan, but did not count in the score | no more wider-than-needed service replicas |
| **Mixed GPU pools** (`cluster.pools`, workload `pool`) | real fleets mix GPU generations at different prices | each job sized per GPU type; the cost objective weighs price against speed; pods never span pools; the verifier checks pool pins |
| **Dependencies** (`after`) | pipelines (train → eval → fine-tune) are the norm | dependent jobs are held until every dependency finishes; cycles are rejected; a new verifier rule, `dependency` |
| **`planner_bench`** | "better" needs evidence on instances we did not write | the tables above; a unit test keeps the planner ahead of the policies |
| **Priority-ranked queue** (simulator order `rank`) | real schedulers rank pending jobs by priority, not by submission time | a planned order now applies to jobs submitted at different times; the verifier checks it |
| **Policies as seeds** | a plan should never lose to the policy it replaces | at least as good as every policy on 40/40 |
| **Calibration** (`gpusched.calibrate`, `--calibration`) | sizing was first-order only | measured MFU per method from finished runs (JSON, CSV or `sacct`) |
| **Live sync** (`gpuplan-sync`) | re-planning needed a hand-written description of now | reads Slurm or Kubernetes, re-plans and exports, optionally on a timer |
| **Deadline risk** (`--risk N`) | a plan assumed exact run times | P(meet) and p50/p90 finish per workload under run-time scatter |
| **Checkpoint and resize** (running `resize`) | a running job could only be kept as it was | the planner may restart it wider to meet a deadline |
| **MIG pools** (`mig_profile`) | small jobs wasted whole GPUs | a pool of MIG instances with proportional compute and bandwidth |
| **Serving targets** (`latency_slo_ms`, `qps_profile`) | services were sized for one average load | batch capped by per-token latency; extra replicas at daily peaks, and plans keep room for them |
| **Trace replay** (`gpusched.traces`) | random instances only | replay windows of Helios-format, Alibaba PAI or Philly traces against the policies |
| **Faster backfill; parallel search; split by pool** | large clusters | evaluations about 2× faster on 300 workloads (identical results); `--workers` and `--split pool` (see below) |
| **Compiled engines** (`--engine`, [cuda.md](cuda.md)) | simulation is the bottleneck | identical plans about 14× sooner on 10 benchmark instances; the CUDA engine is compiled but not yet run on a GPU |
| **Published searches and lower bounds** (`--algorithm`, `--bounds`, [research-algorithms.md](research-algorithms.md)) | compare with the literature; certify plans | portfolio: 6.5% less lateness at 3,000 simulations on unseen instances (31 better, 15 worse, p = 0.026); no gain at 300, so the default is unchanged |

## 5. Where the others are better, and how to combine them

- **Running the cluster.** Slurm, Kueue, Volcano and Run:ai handle failures, preemption, new
  arrivals and thousands of users. Use the planner to decide sizes, GPU types and order. Then
  submit the plan with `--export slurm` (sbatch scripts and a dependency-chained `submit.sh`) or
  `--export kueue` (flavours, queues, priority classes and suspended Jobs).
  Use priorities in the real scheduler to keep the planned order.
- **Measured scaling.** Pollux and Sia learn each job's real scaling while it runs. The planner
  uses Amdahl plus link penalties. Feed it measured numbers (`gpus` + `hours`, or
  `parallel_fraction`) whenever you have them.
- **Very large problems.** For hundreds of workloads the search is a heuristic with no proof of
  optimality. The gap column of the suite bounds how far off the makespan can be.
- **Uncertainty.** The plan assumes the given durations. Re-plan when reality diverges.

## 6. Rationale for the design

- **Plan the sizes, not just the queue.** On fixed shapes even the best ordering policy left 2.2×
  the lateness of a planner that may resize jobs. Size is the bigger lever.
- **Deadlines are near-hard.** One hour of weighted lateness outweighs any realistic gain in
  completion time or cost (a 10⁴ weight in the score). Teams plan around deadlines, not averages.
- **Simulate, don't approximate.** Each candidate is run through the same discrete-event simulator
  used everywhere in the project, with gang scheduling, quotas, backfill and topology. The score
  is therefore exact for the model, and the search can't exploit a loose formula.
- **Verify independently.** The winning plan is re-run through `gpusched.verify`, which checks
  24 rules without reusing the scheduler's own decision code. A plan that breaks a rule is reported,
  not hidden.
- **Prove it where you can.** Exhaustive search for small problems turns "probably good" into
  "optimal within the model". The benchmark measures the heuristic against that optimum.

## 5. Real traces and large clusters

**Trace replay.** `python -m gpusched.traces TRACE --format generic|pai|philly --nodes N --jobs K`
takes K jobs from a real trace (submit time, GPUs, run time), gives each a deadline of submit +
slack × run time (traces have none), and compares the planner with the five policies, each at the
GPU count the job asked for. `--elastic` also lets the planner resize multi-GPU jobs. No trace is
shipped with the repository. On a *synthetic* trace in the Helios format (60 jobs, 32 GPUs, made for
the unit test, so not evidence about any real cluster) the planner had 16.1 h of weighted lateness
against 21.2 h for the best policy.

**Large clusters.** On 300 workloads over two pools of 192 GPUs (0.19 s per evaluation), with a
60-second limit:

| Search | Weighted lateness (h) | Misses | Evaluations |
|---|---|---|---|
| Best policy (EDF + backfill) | 14,845 | 195 | 1 |
| One search | 7,721–7,764 (two runs) | 123–126 | ~400 |
| `--workers 4` | 7,756 | 131 | 1,200 |
| `--workers 8` | 7,779 | 123 | 1,630 |
| `--split pool` | 7,977 | 133 | 1,400 |

Parallel search shares the seed allocations among processes and runs a local search from a
different top seed in each. It evaluates three to four times as many plans, but on this instance
no variant beat a single search by more than the run-to-run noise. At this size the local search,
not the number of evaluations, limits the result. All variants roughly halve the best policy's
lateness.

