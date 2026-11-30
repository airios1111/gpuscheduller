# Verifying that allocations are correct

`gpusched/verify.py` checks the schedulers' decisions against rules that every correct
allocation must satisfy. It does not reuse the schedulers' own decision code: it replays
what they recorded and checks each decision independently.

```bash
python -m gpusched.verify                  # all workloads x policies + live scenarios, summary table
python -m gpusched.verify --full --hours 3 # every policy combination, longer live runs
python -m unittest tests.test_allocation   # the same as unit tests (GPUSCHED_FULL_MATRIX=1 for all combinations)
```

## Using it in your own code

```python
from gpusched import verify as V

result, report = V.audited_simulate(cluster_cfg, jobs, sched)   # simulator: decisions + replay
report.raise_if_failed()                                        # AssertionError listing the violations

audit = V.LiveAuditor(ctrl)            # live controller: audits every start/preemption/cloud burst
ctrl.advance(600)
audit.verify().raise_if_failed()       # decisions so far + current state

V.verify_mig(plan, requests).raise_if_failed()
```

A `Report` has `ok`, `checks` (how many checks ran), `violations` (strings like
`[budget] Batch agent started B-0042 (8 GPUs) with a class budget of 4 ...`) and `rules_broken()`.

## The rules

| Rule | What must hold | Checked for |
|---|---|---|
| `shape` | a job gets exactly `pods` pods; each pod has `gpus_per_pod` distinct GPUs on one existing node, in the job's node pool if it names one | all |
| `exclusive` | a GPU belongs to at most one job at a time | all |
| `ownership` | the GPU map and each running job's placement agree exactly | all |
| `state` | only running jobs hold GPUs; queued, pending, finished or killed jobs hold none | all |
| `gang` | with gang scheduling, no job ever holds only part of its pods | simulator |
| `arrival` | no job is queued, placed or run before it arrives | simulator |
| `dependency` | a job that depends on others (`after`) starts only after every one of them has finished | simulator |
| `runtime` | a finished job ran exactly its duration, in non-overlapping segments | simulator |
| `admission` | a job is rejected if and only if it can never fit (cluster, node or quota limit) | simulator |
| `quota` | without borrowing, a team never holds more GPUs than its quota | simulator |
| `work-conserving` | after a scheduling pass, the job the policy must consider next does not fit in the free GPUs (the head job for FIFO, every waiting job for greedy) | simulator |
| `order` | strict FIFO: no job starts while an earlier-arriving job is still waiting | simulator |
| `policy` | each placement is the one its policy prescribes for the GPUs free at that moment: lowest node (first-fit), tightest node (best-fit), emptiest node (spread), least growth of fragmentation (FGD), single NVLink domain and single rack when possible (topology-aware) | simulator |
| `health` | no job runs on a failed GPU | live |
| `schedulable` | no job is started on a cordoned, powered-off, booting, upgrading or link-down node | live |
| `node-state` | powered-off and upgrading nodes hold no jobs; a link-down node holds no multi-node job | live |
| `budget` | a batch or long job started by its class agent fits the class budget, so the interactive headroom is kept (starving jobs, operators and the supervisor are exempt) | live |
| `preemption` | victims are running, unprotected, on the cluster, and allowed by the rule that preempted them (urgent: lower priority, interactive waited past the preemption wait; reclaim: the victim's class stays at or above its share); the job they were preempted for starts at once | live |
| `cloud` | cloud bursts respect the class list, the wait threshold and the GPU cap, and hold no cluster GPUs | live |
| `progress` | 0 ≤ checkpointed progress ≤ progress ≤ work; finished jobs have progress = work | live |
| `backend-sync` | the backend runs exactly the jobs the controller thinks are running | live |
| `mig-start`, `mig-overlap`, `mig-unplaced` | MIG instances start at allowed offsets, do not overlap, use ≤ 7 compute slices; an instance reported unplaced really fits nowhere | MIG |

## The workloads

**Simulator** (`SIM_WORKLOADS`). Each workload runs under every placement policy × queue order ×
blocking mode, with gang scheduling on and off, and with three quota modes where quotas apply:

| Workload | Cluster | Stresses |
|---|---|---|
| Small jobs (1–2 GPUs), heavy load | 2×8 NVSwitch | queueing, packing |
| Odd sizes (3, 5, 6, 7 GPUs) | 3×8 quads, 2 racks | fragmentation, NVLink domains |
| Whole nodes and multi-node gangs | 4×8 quads, 2 racks | gang placement, rack locality |
| Mixed powers of two | 8×8 quads, 2 racks | the general case |
| Everything arrives at t=0 | 2×8 pairs | a single huge scheduling pass |
| Oversized requests on 4-GPU PCIe nodes | 2×4 PCIe | admission (pod > node, job > cluster, exact fit) |
| Bad runtime estimates (±60 %) | 2×8 quads | backfill and SJF with wrong estimates |
| Multi-pod jobs of small pods | 2×8 quads | pod-by-pod mode, partial allocations, deadlock |
| Multi-tenant quotas | 4×8 quads | quotas, borrowing, preemption |

**Live system.** Every scenario (steady mix, interactive storm, batch flood, long-haul
training, flaky hardware) runs under every agent configuration. A randomized operator also
issues interrupts, resumes, kills, priority changes, forced allocations with preemption,
faults, cordons, drains and link drops while the autoscaler, cloud bursting, the chaos
scheduler and a driver rollout are running. Every decision is audited as it is made.

## Does the verifier catch errors?

A verifier that never fails proves nothing, so `TestVerifierCatchesErrors` breaks each rule
on purpose and requires the verifier to report it under the right rule:
- a scheduler that skips passes
- one that ignores its placement policy
- one that ignores quotas or FIFO order
- corrupted GPU maps, missing pods, wrong runtimes, wrong rejections, starts before arrival
- unhandled GPU faults, a backend out of sync, an agent that eats the interactive headroom
- starts on cordoned nodes or busy GPUs, preemption of protected jobs
- invalid MIG layouts
