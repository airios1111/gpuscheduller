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
3. **Optimisation.** The search starts from the naive baseline and from 90 seeds. The seeds are
   5 shape rules (minimum, maximum, scaling knee, deadline fit, fair share), 6 orderings
   (submission order, EDF, priority, shortest first, largest first, least slack) and
   3 scheduler settings. Local search then makes `--budget` moves: widen or narrow a shape,
   move a workload in the priority order, or switch the placement policy or blocking mode.
   The search is deterministic for a given `--seed`.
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
| `cost` | GPU-hours, which favours narrow and efficient shapes |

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
- Top-level keys that start with `_` are ignored, so they work as comments.

Every workload takes `name`, `kind`, `priority` (default 1), `deadline_h`, `submit_h`
(default 0) and `team`. Times are in hours from the start of the plan. Unknown keys are
rejected, so typos surface as errors.

| kind | keys | meaning |
|---|---|---|
| `training` | `params_b`, `tokens_b`, `method` (`full`/`lora`/`qlora`), `mfu` | LLM-style training sized from first principles |
| | `gpu_hours`, `parallel_fraction` | generic elastic job: total work and how well it scales |
| | `gpus`, `hours` | a measured run; the planner keeps that shape |
| | `min_gpus`, `max_gpus`, `sharding` (`fsdp`/`none`), `activation_gb`, `memory_gb` | constraints and memory overrides |
| `inference` | `params_b`, `precision` (`bf16`/`fp8`/`int8`/`int4`/…), `qps`, `output_tokens`, `max_batch`, `kv_cache_gb` | a service sized for its throughput |
| | `replicas`, `tp`, `hours` | fixed sizing; with `hours`, the service ends |
| `batch` | `gpus`, `hours`, `count`, `memory_gb` | `count` independent fixed-shape jobs (sweeps, evaluations) |

## Reading the output

```
 #  WORKLOAD           KIND      SHAPE                   START     END DEADLINE  STATUS
 S  chat-api           inference 2 x (1 GPU) tp1           0.0       -        -  serving
 3  llama-70b-sft      training  3 x 8 GPUs                3.0     8.4     30.0  met (21.6 h slack)
 ...
Compared with a naive allocation (minimum GPUs, submission order, first-fit, strict FIFO):
  makespan (h)                    46.8      24.5     -48%
  mean completion (h)             18.3       7.2     -61%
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

Result (`python -m gpusched.planner_suite`, budget 300, about 20 s):

| Level | naive → planned misses | weighted lateness h | mean completion h | makespan h |
|---|---|---|---|---|
| 5 Deadline ordering | 2 → 0 | 10 → 0 | 6.8 → 5.5 | 10.0 → 10.0 |
| 6 Widen to make it | 1 → 0 | 122 → 0 | 128 → 5.1 | 128 → 5.1 |
| 12 Team quotas | 2 → 0 | 222 → 0 | 51.8 → 4.2 | 96.0 → 7.7 |
| 17 Oversubscribed week | 7 → 6 | 964 → 114 | 71.9 → 14.9 | 120 → 41.8 |
| 19 Large shared cluster | 5 → 0 | 771 → 0 | 43.4 → 4.6 | 205 → 31.1 |
| 20 Everything at once | 6 → 1 (impossible) | 372 → 6 | 18.1 → 3.7 | 200 → 28.2 |

All 20 levels pass, and every allocation verifies.

## Limits of the model

- **One GPU type per cluster.** For a mixed fleet, plan each pool separately.
- **No preemption or migration inside a plan.** A workload keeps its shape for its whole run.
- **No dependencies between workloads.** To express "eval after training", use `submit_h`.
- **Rough sizing.** The figures are first-order estimates (MFU, Amdahl, bandwidth-bound
  decode). To pin a shape to measured numbers, give `gpus` + `hours`, or `gpu_hours` +
  `parallel_fraction`.
