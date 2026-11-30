# Algorithms Reference

This document says exactly what the simulator does, how that maps to real systems, and where it
simplifies. The background comes from the *GPU Allocation Algorithms* notes.

## Simulation model

- **Discrete events.** The only events are job arrivals and job completions. After each event the
  scheduler runs one pass: it repeatedly tries to start, backfill or preempt until nothing changes.
  The full allocation state is recorded as a *frame* after every pass, and the GUI replays those frames.
- **Cluster.** `N` identical nodes with `G` GPUs each. GPUs inside a node are grouped into NVLink
  domains (see topology), and nodes are grouped into racks of `nodes_per_rack`.
- **Jobs.** A job has `pods` pods of `gpus_per_pod` GPUs, a true `duration`, an optional runtime
  estimate, an `arrival` time and a `team`. Each pod must fit on a single node, as in Kubernetes.
  A job makes progress only while *all* its pods are placed.
- **Runtime does not depend on placement.** A pod split across NVLink domains or racks runs as fast
  as a well-placed one. Topology quality is reported as metrics, not as slowdown.

## Placement policies (`placement.py`)

All policies place every pod of a request on a scratch copy of the free-GPU sets, and return either a
complete placement or nothing. That is what makes gang admission all-or-nothing.

| Policy | Node choice for each pod | GPU choice inside the node | Real-world equivalent |
|---|---|---|---|
| **best-fit (bin-pack)** | node with the fewest GPUs left over after placing | lowest-numbered free GPUs | kube-scheduler `NodeResourcesFit` with `MostAllocated` (Recipe 3), Volcano binpack |
| **first-fit** | first node in index order that fits | lowest-numbered free GPUs | simple bin-packing |
| **spread** | node with the most free GPUs | lowest-numbered free GPUs | default `LeastAllocated` (Recipe 2), inference HA |
| **topology-aware bin-pack** | see below | tightest NVLink domain that fits, otherwise the fewest domains | Kueue TAS, KAI and Volcano topology plugins, Slurm `--switches` |
| **FGD** | node where the GPUs that typical pods could not use grow least (Weng et al., ATC '23) | lowest-numbered free GPUs | research; see [research-algorithms.md](research-algorithms.md) |

Topology-aware scoring, in priority order:
1. For multi-pod jobs, first try to place the whole job inside a **single rack**, starting with the
   rack that has the least free capacity, so emptier racks stay intact. Fall back to the whole cluster.
2. Prefer a node that already holds a pod of the same job.
3. Prefer a node in a rack the job already uses.
4. Prefer the node whose **tightest NVLink domain** has the smallest leftover after the pod is placed.
   This is best-fit at the domain level.
5. Then best-fit at the node level, then node index.

Ties are broken by node index, so every run is deterministic.

## Queueing (`simulator.py`)

The queue is sorted by the **queue order**, then scanned from the front:

| Order | Sort key |
|---|---|
| FIFO | arrival time (preempted jobs keep their original position) |
| Shortest job first | estimated remaining runtime |
| Fair share | the team's current GPU usage divided by its quota (or usage alone if quotas are off). This is max-min fairness on GPUs, which is DRF with a single resource |

For each job in that order:
1. **Quota check.** If the job's team is over quota and cannot borrow, the job is *skipped*. It does
   not block others, as in Kueue, where one ClusterQueue's quota does not block another.
2. **Placement.** If it fits, the job starts and the scan restarts.
3. If it does not fit because of capacity, the job becomes the **blocked head**, and the *blocking mode* decides what happens next:
   - **Strict:** stop. Nothing behind the head may start (head-of-line blocking).
   - **Skip blocked (greedy):** continue scanning, and any later job that fits starts. This gives the
     best short-term utilisation, but large jobs can starve.
   - **EASY backfill:** stop the normal scan, then do one backfill pass (see below).

### EASY backfill

1. **Shadow time.** Release the running jobs one by one on a scratch cluster, ordered by
   *estimated* end time, until the head job fits. The estimated end of that last released job is
   the head's reservation time.
2. **Candidates.** For each later job that fits now, simulate:
   - allocate the candidate
   - release every running job estimated to end by the shadow time
   - also release the candidate if *its* estimated end is before the shadow time
   - check whether the head still fits

   If the head still fits, the candidate is backfilled.

This uses actual placement checks rather than GPU counts, so it respects fragmentation. Estimates
come from `est_duration`. If a job overruns its estimate, its estimated end is treated as *now*.
Wrong estimates can therefore delay the head, which is the trade-off the notes describe.

### Gang scheduling off

When gang scheduling is disabled, the scheduler loops over the ordered queue placing **one pod per
job per round**, round-robin, like a pod-at-a-time scheduler with no coscheduling. Pods hold their
GPUs while they wait for siblings. A job runs only once all its pods are placed. If no future event can
free GPUs, the remaining jobs are marked **stuck**. Quotas still apply per pod, and
preemption and backfill are not used in this mode.

## Quotas, borrowing and preemption

This models one Kueue cohort that contains every team.

- **Nominal quota:** `usage(team) + request ≤ quota(team)` means the job is admitted normally.
- **Borrowing** (if enabled): otherwise admitted when `Σ usage + request ≤ Σ quotas`. The job is
  flagged *borrowed*.
- **Rejected at arrival:** a job larger than its team's quota (without borrowing), or larger than
  the sum of all quotas (with borrowing).
- **Preemption** (if enabled):
  - Applies when a job whose team is within its nominal quota cannot be placed.
  - Candidate victims are running jobs of *other* teams that are currently over their quota,
    newest first. They are released on a scratch cluster until the job fits, and a team stops
    being a candidate once it is back within quota.
  - If a fit is found, the victims are evicted for real and requeued with their remaining work,
    which models checkpoint and restart with no lost progress.
  - If no fit is found, nothing is evicted.

## Metrics

All time integrals run from t=0 to the last event (the makespan).

| Metric | Definition |
|---|---|
| Jobs completed | done / total |
| Unschedulable jobs | rejected at arrival |
| Stuck (deadlock/starved) | still queued when no events remain |
| Makespan | time of the last event |
| Avg / P95 / Max wait | first start − arrival, over jobs that started |
| Avg JCT | completion − arrival, over completed jobs |
| Avg slowdown | JCT / true runtime |
| GPU allocation % | ∫ allocated GPUs dt / (total GPUs × makespan) |
| Useful GPU % | the same, counting only GPUs of *running* jobs. Partial pods (gang off) are allocated but not useful |
| Stranded free GPUs % | ∫ free GPUs on *partially used* nodes / ∫ all free GPUs. High means free capacity is scattered |
| Jobs blocked by fragmentation | jobs that at some point could not be placed even though the cluster had enough free GPUs in total |
| Preemptions | total evictions |
| Pods split across NVLink domains | pods that span more than one domain, out of pods small enough to fit in one domain |
| Multi-node / multi-rack runs | job runs (each preemption restart counts) whose pods span more than one node / more than one rack |

## MIG packing

`mig.py` models A100/H100 MIG geometry: 8 memory slices, 7 compute slices, and fixed valid start
offsets per profile (7g@0, 4g@0, 3g@0/4, 2g@0/2/4, 1g@0–6). An instance fits on a GPU if its
memory slices are free at a valid offset and the GPU's total compute stays at or below 7.

The packer is **first-fit decreasing**:
1. Sort instances by memory size, then compute, largest first.
2. Place each one at the first GPU and the first valid offset where it fits.

This is a heuristic. It is optimal for the common mixes, but it does not search exhaustively, so a
rare request could need one GPU more than strictly necessary.

The A100 40GB variant uses the same geometry with halved memory names (1g.5gb … 7g.40gb).
Other profiles such as `1g.20gb`, `1g.10gb+me` and H100 94/141GB variants are not modelled.

## What is not modelled

- Runtime effects of placement: interconnect bandwidth and stragglers.
- Heterogeneous GPU types and throughput matrices (Gavel, Sia).
- Elastic jobs that change GPU count or batch size (Pollux).
- CPU and memory as scheduling resources (Synergy, full DRF).
- Sharing a GPU through time-slicing or MPS, and contention between co-located jobs.
- Inference memory: KV-cache paging, continuous batching.
- Node failures, migration, reconfiguring MIG at runtime.
- Multiple cohorts or hierarchical queues deeper than one level.

The results show how the policies behave relative to each other. They are not production capacity
numbers.
