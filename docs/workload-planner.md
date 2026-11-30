# Workload planner

Describe **what** you need to run. The planner works out **how**: how many GPUs each workload
gets, in what shape, in what order and under which placement policy. It then checks the
resulting allocation for correctness.

```bash
python main.py --plan examples/workload.json                     # plan and print
python main.py --plan examples/workload.json --objective cost    # cheapest plan that meets deadlines
python main.py --plan examples/workload.json --right-size        # smallest cluster that meets every deadline
python main.py --plan examples/workload.json --plan-json plan.json --emit-jobs jobs.json
python -m gpusched.planner_suite                                 # the 20-level difficulty suite
python -m gpusched.planner_bench                                 # vs production-style policies and vs the optimum
```

`--emit-jobs` writes ordinary simulator jobs. You can replay them with
`python main.py --cli --jobs jobs.json`, or load them in the desktop app.

## How it works

1. **Sizing** turns each description into resources:
   - **Memory floor.** Full training keeps 16 bytes per parameter (bf16 weights and gradients,
     plus fp32 master weights and Adam moments). LoRA keeps ≈2.2 bytes per parameter and QLoRA
     ≈0.7. The state is sharded with FSDP across `ceil(state / (usable memory − activations))`
     GPUs.
   - **Work.** Training work is `6 · params · tokens` FLOPs at the given MFU (default 40%), or
     you can give it directly as `gpu_hours`, or as `gpus` + `hours`.
   - **Shapes.** The candidate GPU counts are powers of two inside a node, then whole nodes.
     Pods never cross nodes.
   - **Scaling.** Runtime on *n* GPUs is the single-GPU work divided by
     `speedup(n) = Amdahl(n, parallel_fraction)`. The speedup also pays a penalty for slower
     links: 3% (NVLink quads or pairs) or 10% (PCIe) per doubling inside a node, plus 5% per
     doubling of the node count. Wider shapes finish sooner but cost more GPU-hours.
   - **Inference.** Weights plus KV cache set the minimum tensor-parallel degree. Decode is
     memory-bandwidth bound: per replica,
     `tokens/s ≈ batch · tp · HBM bandwidth · 0.5 / weight bytes`. That rate sets the number
     of replicas for the requested `qps × output_tokens`.
2. **Allocation.** The discrete-event simulator places each candidate plan with gang scheduling.
   Services start first and hold their GPUs for the whole plan.
3. **Optimisation.**
   - **Exact mode.** When the whole decision space (every shape × every priority order ×
     4 placement policies × 3 blocking modes) has at most `--exact-limit` allocations
     (default 10,000), the planner tries all of them. The plan it prints is then optimal within
     its model, and the header says so.
   - **Search.** Otherwise it starts from the naive baseline and 150 seeds: 5 shape rules
     (minimum, maximum, scaling knee, deadline fit, fair share) × 6 orderings (submission order,
     EDF, priority, shortest first, largest first, least slack) × 5 scheduler settings. An iterated
     local search then spends `--budget` steps. About a third of the moves are *directed*: a late
     workload (picked in proportion to priority × lateness) is widened or moved earlier, or the
     workload that finishes last is widened. The rest are random: widen or narrow a shape, move
     or swap workloads in the order, switch the placement policy or blocking mode. When the
     search stalls it restarts from a perturbed elite seed or the best plan, and the last 30% of
     the budget only refines the best plan. The search is deterministic for a given `--seed`.
   - **Published searches.** `--algorithm lahc|dlas|ig|atc|portfolio` replaces the local search by one from the
     literature. With `--budget 3000` the portfolio gave 6.5% less lateness than the planner's own search on 60
     unseen instances; at the default 300 none is better. See [research-algorithms.md](research-algorithms.md).
   - **Lower bounds.** `--bounds` prints how much better *any* plan could be.
   - **Compiled engines.** `--engine native` returns the same plan sooner: see [cuda.md](cuda.md).
4. **Verification.** The winning allocation is re-run through `gpusched.verify.audited_simulate`.
   Every placement decision is checked against its policy, and the run is replayed against all
   the rules in [verification.md](verification.md).

### Objectives

Every objective treats deadlines as near-hard constraints: one hour of weighted lateness
(lateness × priority) outweighs any realistic gain on the objective itself.

| objective | minimises, after lateness |
|---|---|
| `deadlines` (default) | weighted mean completion time |
| `makespan` | time until the last workload finishes |
| `jct` | weighted mean completion time |
| `cost` | GPU-hours, which favours narrow and efficient shapes; in a cluster with priced pools, money |

## Description format

```json
{
  "cluster": {"nodes": 4, "gpus_per_node": 8, "gpu": "H100-80GB", "topology": "nvswitch",
              "nodes_per_rack": 2, "price_per_gpu_hour": 2.5},
  "objective": "deadlines",
  "quotas": {"nlp": 16, "vision": 8},
  "workloads": [ ... ]
}
```

- **`gpu`** is one of `H100-80GB`, `H200-141GB`, `B200-192GB`, `A100-80GB`, `A100-40GB`,
  `L40S-48GB` or `RTX4090-24GB`, or a custom object
  `{"name", "memory_gb", "tflops", "hbm_tbs"}`.
- **`topology`** is one of `nvswitch`, `quads`, `pairs` or `pcie`.
- **`quotas`** enables Kueue-style team quotas, with borrowing.
- **`pools`** describes a mixed cluster instead (see below).
- Top-level keys that start with `_` are ignored, so they work as comments.

Every workload takes `name`, `kind`, `priority` (default 1), `deadline_h`, `submit_h`
(default 0), `team`, `after` and `pool`. Times are in hours from the start of the plan. Unknown
keys are rejected, so typos surface as errors.

- **`after`** names one workload or a list of them that must finish first ("eval after
  training"). The workload is held back until every job of every workload it names has
  finished, then queued. Cycles and dependencies on services are rejected.
- **`pool`** pins the workload to one pool or a list of pools of a mixed cluster.

| kind | keys | meaning |
|---|---|---|
| `training` | `params_b`, `tokens_b`, `method` (`full`/`lora`/`qlora`), `mfu` | LLM-style training sized from first principles |
| | `gpu_hours`, `parallel_fraction` | generic elastic job: total work and how well it scales |
| | `gpus`, `hours` | a measured run; the planner keeps that shape |
| | `min_gpus`, `max_gpus`, `sharding` (`fsdp`/`none`), `activation_gb`, `memory_gb` | constraints and memory overrides |
| `inference` | `params_b`, `precision` (`bf16`/`fp8`/`int8`/`int4`/…), `qps`, `output_tokens`, `max_batch`, `kv_cache_gb` | a service sized for its throughput |
| | `replicas`, `tp`, `hours` | fixed sizing; with `hours`, the service ends |
| `batch` | `gpus`, `hours`, `count`, `memory_gb` | `count` independent fixed-shape jobs (sweeps, evaluations) |

### Mixed clusters

```json
"cluster": {"pools": [
  {"name": "h100", "nodes": 4, "gpus_per_node": 8, "gpu": "H100-80GB", "price_per_gpu_hour": 4.0},
  {"name": "a100", "nodes": 6, "gpus_per_node": 8, "gpu": "A100-80GB", "price_per_gpu_hour": 1.6}
]}
```

Each pool takes the same keys as a uniform cluster. Every workload is sized once per pool it
may use (memory floor, TFLOP/s and HBM bandwidth of that GPU), and the search chooses among all
the resulting shapes; a shape never spans pools. Times you measured yourself (`gpu_hours`,
`gpus` + `hours`, batch `hours`) are taken to be on the first pool's GPU, and other pools scale
them by peak TFLOP/s. With prices, the `cost` objective minimises money, so a slower, cheaper
pool wins only when it is cheaper per unit of work. See `examples/mixed-pools.json`.

## More description keys

| Key | Where | What it does |
|---|---|---|
| `planning.mfu` | planning | measured MFU: one number, or `{"full": .., "lora": .., "qlora": .., "default": ..}`; written by `python -m gpusched.calibrate` and applied with `--calibration FILE` |
| `planning.duration_cv` | planning | spread of real run times around the estimates (default 0.2), for `--risk N` |
| `planning.horizon_h` | planning | hours over which daily `qps_profile` windows repeat (default 24) |
| `node_names` | cluster or pool | real hostnames, one per node in order, so `gpuplan-sync` can map Slurm or Kubernetes nodes to `n0`, `n1`, ... |
| `mig_profile` | cluster or pool | split every GPU into MIG instances of this profile (`1g.10gb`, `2g.20gb`, `3g.40gb`, `4g.40gb`, `7g.80gb` on 80 GB A100/H100; the 40 GB set on A100 40 GB). Each instance is planned as a GPU with its share of compute and bandwidth |
| `resize` | running entry | `{checkpoint_h, min_gpus, max_gpus, parallel_fraction}`: the job may be checkpointed now and restarted at another size; its remaining work is kept and `checkpoint_h` added |
| `checkpoint_h` | training | when `gpuplan-sync` finds this workload running, it becomes resizable with this checkpoint time |
| `latency_slo_ms` | inference | per-token latency target. A decode step reads the weights and each sequence's KV cache, so the target caps the batch per replica; wider tensor parallelism is offered |
| `qps_profile` | inference | `[{"from_h": 9, "to_h": 18, "qps": 40}]`, hours of the day, repeated daily: extra replicas start at each peak, ranked with the service, and every hour they start late counts as lateness, so plans keep room for them |

Example: [`examples/serving-peaks.json`](../examples/serving-peaks.json).

**More command-line options.** `--risk N` re-runs the plan N times with uncertain run times and
prints each workload's probability of meeting its deadline. `--workers N` searches with N processes
(0: one per CPU). `--split pool` plans each pool separately, then merges and polishes, when no
workload or dependency crosses pools. `python -m gpusched.timeline plan.json` draws a plan
(`--plan-json` output) as an HTML timeline.

**Queue order.** Plans are simulated with pending jobs ranked by the planned priority order,
whenever they were submitted (simulator order `rank`), as Slurm and Kueue rank by priority.

## Reading the output

```
 #  WORKLOAD           KIND      SHAPE                   START     END DEADLINE  STATUS
 S  chat-api           inference 2 x (1 GPU) tp1           0.0       -        -  serving
 2  llama-70b-sft      training  3 x 8 GPUs                2.1     7.5     30.0  met (22.5 h slack)
 ...
Compared with a naive allocation (minimum GPUs, submission order, first-fit, strict FIFO):
  makespan (h)                    46.8      23.5     -50%
  mean completion (h)             18.3       6.9     -62%
  deadline misses                    1         0    -100%
```

- **#** is the priority rank the planner chose; **S** marks a service.
- The **timeline** marks each deadline with `|`.
- **How each workload was sized** shows the memory and FLOP arithmetic behind each workload,
  and every shape that was considered.

## The 20-level difficulty suite

`gpusched/planner_suite.py` contains 20 workload descriptions, graded from easy to very hard.
They are also exported to [examples/workloads/](../examples/workloads). The runner plans each
level and verifies the result. A level passes only if:

- the allocation verifies;
- the plan is no worse than the naive allocation;
- every achievable deadline is met;
- every shape respects its memory floor.

A deadline counts as achievable unless it is impossible even with the cluster to itself at the
widest shape. Two levels are oversubscribed on purpose, so some of their deadlines must slip.
The scorecard also shows the gap to a makespan lower bound
(max(total work / GPUs, longest job)), which shows how close to optimal each plan is.

| Level | Difficulty | What it tests |
|---|---|---|
| 1–4 | easy | one job, side-by-side jobs, a 16-job queue, fragmentation |
| 5–10 | medium | EDF ordering, widening for a deadline, serving plus training, gang jobs and backfill, staggered arrivals, the 70B memory floor |
| 11–15 | hard | priority under scarcity, team quotas, a PCIe-only cluster, 40 GB GPUs with LoRA/QLoRA, services holding most of the cluster |
| 16–20 | very hard | a busy 16-workload cluster, an oversubscribed week, 405B/70B on H200, 30 workloads on 128 GPUs with quotas, and 45 workloads on 256 GPUs |

Result (`python -m gpusched.planner_suite`, budget 300, about 35 s):

| Level | naive → planned misses | weighted lateness h | mean completion h | makespan h |
|---|---|---|---|---|
| 5 Deadline ordering | 2 → 0 | 10 → 0 | 6.8 → 5.5 | 10.0 → 10.0 |
| 6 Widen to make it | 1 → 0 | 122 → 0 | 128 → 5.1 | 128 → 5.1 |
| 12 Team quotas | 2 → 0 | 222 → 0 | 51.8 → 4.2 | 96.0 → 7.7 |
| 17 Oversubscribed week | 7 → 6 | 964 → 114 | 71.9 → 14.9 | 120 → 41.8 |
| 19 Large shared cluster | 5 → 0 | 771 → 0 | 43.4 → 4.5 | 205 → 18.7 |
| 20 Everything at once | 6 → 1 (impossible) | 372 → 6 | 18.1 → 4.0 | 200 → 28.2 |

All 20 levels pass, and every allocation verifies. Levels 1–11 and 15 are small enough for exact
mode, so their plans are optimal within the model.

## Benchmark against production-style policies and the optimum

`python -m gpusched.planner_bench` generates random workload descriptions (seeded, so the run is
reproducible) and answers two questions. The full write-up, with the comparison to Slurm,
Kubernetes/Kueue, Volcano, Run:ai, Ray and research schedulers, is in
[planner-comparison.md](planner-comparison.md).

1. **Against production-style policies** that run each job at a sensible user-requested size
   (its scaling knee, capped to what fits) in a fixed order: FIFO, FIFO with EASY backfill
   (Slurm's default behaviour), priority, earliest deadline first and shortest job first, the last
   three with backfill. On 40 random medium descriptions the planner had **63% less weighted
   lateness** than the best of them (861 h vs 2,302 h), 27% fewer deadline misses (77 vs 106) and
   14% shorter makespan, for 7% more GPU-hours; its mean completion was 6% higher than
   shortest-job-first's. It was at least as good as every policy on all 40 instances.
2. **Against the optimum.** On 27 small descriptions where every allocation can be enumerated,
   the planner found the optimum on 26 (mean score gap 0.3%).

## Limits of the model

- **A shape never spans pools,** and right-sizing (`--right-size`) needs a single-pool cluster.
- **No preemption part-way through a plan.** A workload keeps its shape for its whole run. A job
  that is already running may be checkpointed and resized at the start of a plan (`resize`).
- **A plan, not a running scheduler.** The planner decides ahead of time for a known set of
  workloads; it does not react to failures or new arrivals while the plan runs. Re-plan, or hand
  the result to a running scheduler (`--emit-jobs`).
- **Rough sizing.** The figures are first-order estimates (MFU, Amdahl, bandwidth-bound
  decode). Calibrate MFU from your job history (`gpusched.calibrate`), or pin a shape to measured
  numbers with `gpus` + `hours`, or `gpu_hours` + `parallel_fraction`.
