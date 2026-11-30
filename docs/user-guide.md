# User Guide

## Launching

```bash
python main.py            # GUI
python main.py --cli ...  # headless, see "Command line" below
```

Keyboard: **F5** runs the simulation. **Space** plays or pauses the replay when the Simulation tab is active.

## Left panel

### Scenario
Pick a preset and press **Load**. This replaces the cluster settings, the scheduler settings and
the job list. The description below the list explains what the preset demonstrates.

| Preset | Shows |
|---|---|
| Recipe 2/3: fragmentation | spread vs bin-pack |
| Recipe 4: Kueue quota + all-or-nothing admission | team quota, whole-job admission |
| Gang scheduling vs partial-allocation deadlock | deadlock without gang scheduling |
| EASY backfill | strict vs greedy vs backfill |
| Topology: NVLink quads, 2 racks | topology-aware placement |
| Multi-tenant quotas with borrowing and preemption | cohort borrowing, quota reclaim |
| Random training mix (8 nodes) | policy comparison at scale |

### Cluster
| Setting | Meaning |
|---|---|
| Nodes | number of identical nodes |
| GPUs per node | 1–16 |
| Nodes per rack | consecutive nodes are grouped into racks (n0..n3 = rack 0, etc.) |
| Intra-node topology | how GPUs in a node form NVLink domains: NVSwitch (one domain), quads (2x4), pairs (4x2), PCIe only (no shared domain) |

### Scheduler
| Setting | Options |
|---|---|
| Placement | best-fit (bin-pack), first-fit, spread (least-allocated), topology-aware bin-pack, fragmentation gradient descent (FGD) |
| Queue order | FIFO, shortest job first (by runtime estimate), fair share (team with the lowest share of its quota first) |
| When head is blocked | Strict (nothing passes the blocked head), EASY backfill (later jobs may start if they don't delay the head's reservation), Skip blocked (any job that fits starts) |
| Gang scheduling | on: a job's pods are placed all at once or not at all. off: pods are placed one at a time, round-robin, and hold GPUs while they wait for their siblings |

### Team quotas
- **Enforce quotas**: turns on Kueue-style admission. Enter quotas as `team-a=8, team-b=16`.
  Teams not listed have a quota of 0, so they can only borrow.
- **Borrow idle quota**: a team may exceed its quota while the sum of all usage stays within the
  sum of all quotas (one shared cohort).
- **Preempt borrowers**: when a team that is within its quota cannot fit, the scheduler evicts
  the most recently started jobs of teams that are *over* their quota until it fits. Evicted jobs
  go back to the queue and keep the work they have already done.

Press **Run simulation** (or F5). A one-line summary of the run appears under the button.

## Workload tab

- **Table:** every job, with id, team, pods, GPUs per pod, total GPUs, runtime, estimate and arrival time.
  Select a row to load it into the editor.
- **Add / edit a job:** fill in the fields and press *Add / update*. An existing id is
  replaced; a new id is appended. *Estimate* is optional. It is the runtime the scheduler
  *believes* the job has, and only backfill and SJF use it.
- **Generate a random workload:** sizes are powers of two up to the cluster size, and jobs larger than one node
  become gang jobs of whole nodes. Runtimes are log-normal around the mean runtime, and arrivals are
  Poisson with the given mean gap. *Estimate error* 0.3 makes each estimate a random value within ±30% of the true runtime.
- **Load JSON / Save JSON:** see the format below.

### Workload JSON format

```json
{
  "jobs": [
    {"id": "train-1", "gpus_per_pod": 2, "pods": 1, "duration": 100, "arrival": 0, "team": "team-a"},
    {"id": "ddp-1", "gpus_per_pod": 8, "pods": 4, "duration": 300, "arrival": 10, "team": "team-b",
     "est_duration": 360}
  ]
}
```

`id` and `gpus_per_pod` are required. The defaults are `pods` 1, `duration` 60, `arrival` 0 and
`team` "default", and `est_duration` defaults to `duration`. Time has no unit: use minutes, hours or
anything else consistently. A bare list of job objects is also accepted.

## Simulation tab

See *Reading the Simulation tab* in [tutorial.md](tutorial.md). The job states are:

| State | Meaning |
|---|---|
| running | all pods placed, making progress |
| pending | in the queue. The note says why: waiting for GPUs, fragmented, waiting for quota, behind the head job, or preempted |
| partial | some pods hold GPUs, but the job cannot run until all are placed (gang off) |
| stuck | still queued when no future event could free resources (deadlock or starvation) |
| rejected | can never run: bigger than the cluster, a pod bigger than a node, or bigger than the quota allows |
| done / not arrived | finished, or arrives later |

## Compare tab

1. Tick which settings to vary. All other settings come from the left panel.
2. Press **Run comparison**. Every combination is simulated on the current workload.
3. Choose the **chart metric**, or click a column header, to rank the runs. The best run is green, and
   runs with stuck jobs rank last and are flagged.
4. Double-click a row to load that configuration into the left panel and replay it.

*Preemption on/off* only applies when *Enforce quotas* is ticked.

## MIG planner tab

Choose a GPU model and the number of GPUs available, enter instance counts per profile, and press
**Pack**. Each row is a GPU, drawn as its 8 memory slices. The summary reports GPUs used, compute and
memory slices used, and any instances that could not be placed. The quick examples cover typical
cases. See [algorithms.md](algorithms.md#mig-packing) for the rules.

## Command line

```
python main.py --list-presets
python main.py --cli [--preset NAME] [--jobs FILE.json]
                     [--nodes N] [--gpus-per-node N] [--nodes-per-rack N]
                     [--topology nvswitch|quads|pairs|pcie]
                     [--placement binpack|firstfit|spread|topology|fgd]
                     [--order fifo|sjf|fair] [--blocking strict|backfill|skip]
                     [--gang on|off] [--quotas team=N,...|none]
                     [--borrowing on|off] [--preemption on|off] [--events]
```

Options you leave out keep the preset's values. `--events` prints the full event log. The exit code
is 1 if any job ended stuck.

Live agent system:

```
python main.py --live [--scenario NAME]           # dashboard in its own window
python main.py --list-scenarios
python main.py --bench [--scenario NAME] [--hours H] [--seeds N]
```

`--bench` runs every allocation configuration headless on the same simulated workload and prints a
table. See [live-control.md](live-control.md) for the dashboard, the agents and the Python API.

## Live control tab

The last tab is a continuously running, agent-driven allocator with a real-time dashboard. The scenario
sidebar on the left is hidden on this tab, because the dashboard has its own controls. Everything is
documented in [live-control.md](live-control.md), and Tutorial lessons 11–17 walk through it.

## Running the tests

```bash
python -m unittest discover tests
```

The tests reproduce each tutorial result. For example, spread placement delays `big` until t=100 and
bin-pack starts it at t=1. Running without gang scheduling deadlocks, and the backfill start times
match the table in the tutorial. The tests also check that no GPU is ever double-booked across many
random workloads.
