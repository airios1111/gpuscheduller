# GPU Scheduler Lab: Tutorial

This tutorial follows the *GPU Allocation Lab* recipes, using the simulator instead of a real
cluster. Every lesson is also in the GUI's **Tutorial** tab, where a button sets up and runs it.
All numbers below are exact: the presets are deterministic, and the test suite checks them.

Start the app with `python main.py`.

| Lesson | Topic | Lab recipe |
|---|---|---|
| 1 | Fragmentation with spread placement | Recipe 2 |
| 2 | Bin-packing fixes it | Recipe 3 |
| 3 | Gang scheduling vs deadlock | Algorithms §1 (gang) |
| 4 | Quotas and whole-job admission | Recipe 4 |
| 5 | Backfill: strict vs greedy vs EASY | Algorithms §1 (backfill) |
| 6 | Topology-aware placement | Recipe 5, Algorithms §1 (topology) |
| 7 | Multi-tenant borrowing and preemption | Algorithms §1 (fairness) |
| 8 | Comparing policies at scale | — |
| 9 | MIG partitioning | Recipe 7 |
| 11–17 | **Live control: agent-driven allocation** | see [live-control.md](live-control.md) |

> **Part 2, the live agent system (lessons 11–17).** These lessons cover the hierarchy, reading the
> dashboard, operator controls, the feedback loop, the allocation algorithms, the simulation
> environment and benchmarks. Their written form, with screenshots, is the
> [step-by-step examples in live-control.md](live-control.md#step-by-step-examples).

---

## Reading the Simulation tab

![Simulation tab](images/sim_spread.png)

- **Toolbar:** ⏮ ◀ ▶ ⏭ step through the scheduler events. **Play** animates them, and the
  space bar toggles play. The header shows the time, GPUs used, and the running and queued counts.
- **Timeline:** blue is GPUs allocated and orange is jobs waiting. Click or drag to seek.
- **GPU map:**
  - Each box is a node (name, rack, GPUs used) and each square is a GPU, coloured by job.
  - Dashed boxes are NVLink domains.
  - Hatched squares are pods holding GPUs while their job cannot run yet (only possible without gang scheduling).
  - Hover a square for details.
- **Jobs at this moment:** each job's state (running, pending, partial, stuck, done, not arrived
  or rejected), with the reason a job is waiting at that point in time.
- **Event log / Metrics:** what happened at each step, and the whole-run metrics.

---

## Lesson 1: Fragmentation (Recipe 2)

**Setup:** 2 nodes x 8 GPUs. Four 2-GPU pods (`train-1`..`train-4`, runtime 100) arrive at t=0, and a
6-GPU pod `big` (runtime 50) arrives at t=1. Placement is **spread**, the Kubernetes default
`LeastAllocated` scoring.

**Run:** Tutorial → lesson 1 → *Run with spread placement*, or
`python main.py --cli --preset "Recipe 2/3: fragmentation (spread vs bin-pack)" --placement spread`.

**What you see:**
- The small pods alternate between nodes, leaving 4 + 4 GPUs free.
- `big` is pending with the note *fragmented: 8 GPUs free but no placement fits*.
- `big` starts at **t=100**. Makespan is **150**, average wait **19.8**, and *Jobs blocked by fragmentation* is **1**.

**Lesson:** total free capacity is not usable capacity.

## Lesson 2: Bin-packing (Recipe 3)

Same workload with **best-fit (bin-pack)**, which matches `MostAllocated` with a heavy GPU weight.

**What you see:**
- All four small pods fill `n0` (8/8).
- `big` starts at **t=1** on `n1`.
- Makespan drops to **100** and average wait to **0**.

**Lesson:** pack for training, and spread only when you want failure isolation, such as inference
replicas. *Compare all placement policies* ranks bin-pack, first-fit, spread, FGD and topology-aware
side by side.

## Lesson 3: Gang scheduling and deadlock

**Setup:** one node with 8 GPUs, and two jobs (`ddp-A`, `ddp-B`) that each need 4 pods x 2 GPUs.

**Without gang scheduling:**
- Pods are placed one at a time, round-robin, like the default kube-scheduler.
- Each job ends up holding 4 of the 8 GPUs (hatched) and waits forever for the rest.
- The event log ends with **DEADLOCK/STARVATION**, Jobs completed is **0/2**, and the CLI exits with code 1.

**With gang scheduling:**
- `ddp-A` takes all 8 GPUs at t=0 and `ddp-B` runs at t=50.
- Both are done by **t=100**.

**Lesson:** distributed jobs need all-or-nothing admission. Volcano, Kueue (plus `waitForPodsReady`),
the coscheduling plugin and Slurm all provide it.

## Lesson 4: Quotas and whole-job admission (Recipe 4)

**Setup:** `team-a` has an 8-GPU quota on a 16-GPU cluster. There are three jobs of 2 pods x 4 GPUs (runtime 60).

**What you see:**
- Jobs start at **t=0, 60 and 120**, one at a time, and makespan is **180**.
- Waiting jobs show *waiting for quota*. They never hold half their pods.

**Try:** untick *Enforce quotas* and run again. Two jobs run at once and makespan is **120**.

**Lesson:** quotas buy isolation between teams at the cost of utilisation. Borrowing (lesson 7)
wins some of that back.

## Lesson 5: Backfill

**Setup:** one node with 8 GPUs.

| Job | GPUs | Runtime | Arrives |
|---|---|---|---|
| long-6 | 6 | 100 | 0 |
| full-8 | 8 | 50 | 1 |
| short-2 | 2 | 40 | 2 |
| long-2 | 2 | 200 | 3 |

`full-8` is at the head of the queue and cannot start until `long-6` ends at t=100.

| Mode | short-2 starts | long-2 starts | full-8 starts | Makespan |
|---|---|---|---|---|
| Strict FIFO | 150 | 150 | 100 | 350 |
| Greedy (skip blocked) | 2 | 42 | **242** | 292 |
| EASY backfill | **2** | 150 | **100** | 350 |

- **Strict** leaves 2 GPUs idle for 100 time units.
- **Greedy** looks efficient but starves the big job until t=242.
- **EASY backfill** reserves t=100 for `full-8`. It backfills `short-2`, which ends at t=42 before the
  reservation, and holds back `long-2`, which would push the reservation later.

**Lesson:** backfill needs runtime estimates. In the Workload tab, generate a workload with
*Estimate error* 0.5 and compare backfill with strict.

## Lesson 6: Topology-aware placement

**Setup:**
- 4 nodes x 8 GPUs, each wired as two **NVLink quads** (GPUs 0–3 and 4–7, shown as dashed boxes), 2 nodes per rack.
- 24 jobs of 1–16 GPUs.

**Topology-aware bin-pack**:
1. tries to keep a multi-pod job inside one rack
2. co-locates the pods of a job on the same node
3. puts each pod in the *tightest* NVLink domain that fits, so whole quads and nodes stay free

**Look at:** *Pods split across NVLink domains*, which counts only pods small enough to fit in one
domain, and *Multi-node / multi-rack runs*. Compare against plain best-fit.

**Lesson:** locality and packing interact. Topology-aware placement reduces split pods. It does
not always reduce wait time, because topology is one more constraint to pack around.

## Lesson 7: Multi-tenant borrowing and preemption

**Setup:**
- Three teams with quotas of 8 / 8 / 16 on 32 GPUs, and 40 random jobs.
- Queue order is fair share (the team using the smallest share of its quota goes first), with EASY backfill.

Run the three buttons and compare:
- **Borrowing + preemption:**
  - Teams use idle quota (note *borrowed quota*).
  - When the owner needs it back, the newest borrowing jobs are preempted and requeued. Their
    progress is kept, as if checkpointed.
  - Average wait is lowest. Preemptions are counted in Metrics.
- **Borrowing only:** no evictions, but teams under quota can wait behind borrowers.
- **No borrowing:**
  - Idle quota stays idle, so utilisation and wait time get much worse.
  - One job is rejected because it is bigger than its team's quota.

## Lesson 8: Compare policies at scale

The *Random training mix* scenario has 60 jobs of 1–32 GPUs on 8 nodes.
*Compare placement x blocking* runs 12 configurations and ranks them.

![Compare tab](images/compare.png)

- Click a column header to rank by that metric, and double-click a row to replay that configuration.
- Configurations with stuck jobs always rank last.
- Watch **Avg wait** against **P95 wait**. Strict FIFO is much worse on both for this mix, because
  one blocked big job holds up everything behind it.

## Lesson 9: MIG partitioning (Recipe 7)

![MIG planner](images/mig.png)

An A100/H100 80GB has 8 memory slices and 7 compute slices. Each profile may only start at fixed offsets:

| Profile | Compute | Memory slices | Valid starts |
|---|---|---|---|
| 7g.80gb | 7 | 8 | 0 |
| 4g.40gb | 4 | 4 | 0 |
| 3g.40gb | 3 | 4 | 0, 4 |
| 2g.20gb | 2 | 2 | 0, 2, 4 |
| 1g.10gb | 1 | 1 | 0–6 |

- **Hard case:** 4 x 4g + 4 x 3g fit on exactly 4 GPUs, each holding 4g@0 and 3g@4.
- **Inference farm:** 14 x 1g need 2 GPUs. 1g instances can never use slice 7, so each GPU tops out at 7.
- **Two 4g can never share a GPU.** Try 2 x 4g on 1 GPU to see it fail.

**Lesson:** MIG placement is a packing problem of its own. Choose each node's profile mix to match
the workload mix.

## Next steps

- Build your own workloads in the Workload tab, or as JSON (see the user guide).
- Read [algorithms.md](algorithms.md) for exact definitions and limits of the model.
- For the real-hardware recipes (GPU Operator, time-slicing, vLLM KV cache, DCGM monitoring), follow
  Track B of the lab PDF on a GPU node.
