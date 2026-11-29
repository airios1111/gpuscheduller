# How the workload planner compares with existing tools

**Short answer.** For one question, *given a known set of training, inference and batch
workloads with deadlines, what size should each job be, in what order, on which GPUs and nodes?*,
the planner beats every production-style scheduling policy we modelled. In a seeded benchmark of
40 random workload sets it produced a better plan than all five policies on all 40, with 54% less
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
| Preemption and migration while running | ✗ | ✓ | ✓ | ✓ | ✓ | ◐ | ◐ Pollux |
| Runs real jobs and recovers from failures | ✗ ¹¹ | ✓ | ✓ | ✓ | ✓ | ✓ | ◐ |
| Scale | ~600 workloads on 1,024 GPUs per minute of planning | production HPC centres | production Kubernetes fleets | production Kubernetes fleets | production fleets | production fleets | prototypes |
| Integration | HTTP API; exports Slurm scripts and Kueue manifests | CLI, REST | Kubernetes API | Kubernetes API | UI, API, CLI | Python API | none |
| Deadline result in our benchmark ¹² | **1,290 h** weighted lateness | 3,263 h (FIFO + backfill) | ≈ 2,835 h (priority + backfill) | ≈ 3,263 h (FIFO + backfill) | not modelled | not modelled | not modelled |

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
10. From a description of the current state (`running`, `cluster.unavailable_nodes`) and on a rolling
    horizon (`gpusched.replan`). The planner re-plans; the scheduler it exports to executes.
11. This project has a separate live controller and real-GPU backend (`docs/real-backend.md`); the
    planner itself plans and hands its plan over.
12. 40 random workload sets, section 2. The Slurm, Kueue and Volcano cells are the matching
    *policy* (FIFO + EASY backfill; priority order with backfill) run in our simulator at sensible
    user-requested sizes, not the products themselves.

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
| Priority + backfill (Slurm multifactor, Kueue priority) | 137 | 2,835 | 13.9 | 38.5 | 29,849 |
| Earliest deadline first + backfill | 132 | 2,821 | 14.8 | 38.9 | 29,849 |
| Shortest job first + backfill | 128 | 2,991 | 13.4 | 39.3 | 29,849 |
| **Planner** (budget 300, ~3 s each) | **95** | **1,290** | **12.1** | **34.8** | 30,784 |
| Planner, budget 900 (~6 s each) | 91 | 1,206 | 12.1 | n/a | n/a |

The planner's plan was better than all five policies on **all 40** instances. Against the best
policy for each metric it had:

- 54% less weighted lateness;
- 26% fewer misses;
- 10% lower mean completion;
- 10% shorter makespan;
- 3% more GPU-hours: wider shapes scale below 100%, and it pays that only where a deadline or
  the objective gains.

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
| Planner before this version | 30 / 33 | 41% | 1,350% |
| **Planner now** | **32 / 33** | **2.9%** | 94% |

When the decision space has at most 10,000 allocations, the planner now runs **exact mode**: it
tries them all, and the plan it prints is optimal within its model. The header says so. In the
20-level suite that covers levels 1–11 and 15. The one miss above has 46,000 allocations, more
than the exact limit, so it was searched heuristically. Raise `--exact-limit` to cover it.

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
