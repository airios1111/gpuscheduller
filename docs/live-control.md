# Live Control: an agent-driven GPU allocator

> See also: the [web dashboard](web-dashboard.md), which adds facility agents, 15 storyboard
> modules and real GPUs, and [all diagrams](diagrams.md).

The **⚡ Live control** tab, also opened with `python main.py --live`, runs a GPU cluster
continuously. A hierarchy of software agents allocates GPUs to three workload types: interactive,
batch and long-running. A feedback loop tunes the key parameters while it runs, and a real-time
dashboard shows the queues, the GPUs and the parameters in colour, with buttons to interrupt, kill,
checkpoint, protect, allocate, re-prioritise, timestamp, dump and restore.

The GPUs are simulated on your machine (`SimBackend`), so you can test policies without a cluster.
The controller talks to them through a small `Backend` interface, so a real backend can later
replace the simulator without touching the agents.

![The live dashboard, with its areas numbered](images/live_annotated.png)

| # | Area | What it is for |
|---|---|---|
| 1 | Clock and run controls | ▶ Run / ⏸ Pause, *Step 1 min*, speed (1x real time up to 900x). The banner shows **ALL TARGETS MET**, **1 TARGET MISSED** or **TARGETS MISSED** |
| 2 | System commands | ⏱ Timestamp, 💾 Dump state, 📂 Restore, ⟲ Reset, scenario picker (hover ⓘ for its description) |
| 3 | Agent hierarchy | Supervisor (with its latest decision), the three class agents (queue length, GPUs in use against their share) and the node agents (health) |
| 4 | KPI tiles | Each KPI with its target. The border turns amber or red when the target is missed |
| 5 | GPU map | One box per node, one square per GPU, dashed NVLink domains. Hover for telemetry, click to select a job, right-click for faults, cordon and drain |
| 6 | Control panels | **Parameters** (autopilot, sliders, targets), **Algorithms**, **Workload**, **Environment** |
| 7 | Job commands | Act on the selected job: interrupt, resume, kill, checkpoint, protect, allocate, priority |
| 8 | Tables and charts | **Queues**, **Jobs**, **Agent decisions & events**, **Trends**, **Benchmark** |

Contents:
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Step-by-step examples](#step-by-step-examples)
- [Reference](#reference)
- [Benchmark results](#benchmark-results)
- [Connecting real GPUs](#connecting-real-gpus)
- [Limitations](#limitations)

---

## Quick start

```bash
python main.py --live                                        # dashboard in its own window
python main.py --live --scenario "Interactive storm"         # start on a scenario
python main.py                                               # full app: Live control is the last tab
python main.py --bench --scenario "Batch flood" --hours 6    # headless comparison, prints a table
python main.py --list-scenarios
```

In the dashboard, press **▶ Run** (or the space bar in the stand-alone window). The default speed,
60x, runs one simulated minute per second. The in-app **Tutorial** tab has the same material as
lessons 11–17, with a button for each step that sets up the exact state being described.

---

## How it works

### The hierarchy

```mermaid
flowchart TD
    OP([Operator: dashboard buttons]) --> SUP
    SUP["Supervisor<br/>feedback loop · class shares · preemption"]
    SUP --> IA["Interactive agent<br/>priority + aging · best-fit"]
    SUP --> BA["Batch agent<br/>SRPT · best-fit · lookahead optimizer"]
    SUP --> LA["Long-running agent<br/>priority + aging · topology-aware · strict order"]
    SUP --> NA["Node agents n0…n7<br/>health, telemetry, auto-cordon"]
    IA & BA & LA --> BE[("Backend<br/>SimBackend: simulated GPUs")]
    NA --> BE
    BE -- "finished · faults · telemetry" --> SUP
```

- **Supervisor (cluster level).**
  - Every simulated minute it reads the KPIs and adjusts the parameters toward the targets (the feedback loop below).
  - It splits the usable GPUs between the classes by their *shares*.
  - It decides preemptions.
- **Class agents (one per workload type).**
  - Each owns a queue and chooses its own queue order, placement policy and, optionally, the lookahead optimizer.
  - On every scheduling pass the supervisor gives each agent a GPU *budget*: its unused share, plus idle GPUs beyond the interactive headroom.
- **Node agents (one per node).**
  - Observe faults, stragglers and temperature, and show it as the node's status colour.
  - Cordon a node with two or more failed GPUs, and uncordon it after repair.

A scheduling pass runs whenever something changes (an arrival, a completion, a fault or an operator
command), and at least every 15 simulated seconds. The control loop runs every 60 simulated seconds.
Every decision is written to the **Agent decisions & events** log with its reason.

### The three workload types

| Class | Colour | Size | Typical runtime | Default rate | Priority | What it needs |
|---|---|---|---|---|---|---|
| Interactive | orange | 1 GPU (75%) or 2 | ~1.5 min | 60 / h | 80 | low latency: notebooks, debugging, short inference |
| Batch | blue | 1, 2, 4 or 8 GPUs | ~15 min | 12 / h | 50 | throughput: sweeps, evaluation, bulk uploads |
| Long-running | green | 1–4 pods x 8 GPUs (gang) | ~4 h | 0.5 / h | 30 | steady progress, no starvation, checkpoints |

Runtimes are log-normal around these medians. The runtime estimate users declare is off by up to
±30%. You can change the rates in the **Workload** panel and submit bursts or custom jobs at any time.

### The feedback loop

```mermaid
flowchart LR
    K["Measure KPIs<br/>interactive p95 wait · utilisation<br/>long max wait · preemptions/h<br/>fragmentation · demand per class"] --> C{"Compare<br/>with targets"}
    C --> A["Adjust parameters<br/>headroom · preempt wait · shares<br/>aging · reclaim wait<br/>checkpoint interval · optimizer weight"]
    A --> S["Agents schedule<br/>with the new parameters"]
    S --> K
```

| Parameter | Range | Raised when | Lowered when |
|---|---|---|---|
| **Interactive headroom** (GPUs batch and long jobs may not borrow) | 0 – ⅓ of the cluster | interactive p95 wait is above target. Integral action of 1–3 GPUs per minute | interactive is well within target *and* the idle headroom is holding back queued work |
| **Interactive preempt after** (s an interactive job waits before it may preempt) | 5 – 900 s | preemptions per hour exceed their target | interactive is above target (×0.8 per minute). Otherwise it drifts back to 60 s |
| **Class shares** (guaranteed fraction per class) | 5–60 / 15–80 / 20–80 % | demand for the class rises (smoothed). Long-running gets a boost while its jobs starve | demand for the class falls |
| **Priority aging** (points per minute of waiting) | 0 – 5 | a long-running job waits beyond its target | it relaxes back toward 0.5 |
| **Quota reclaim after** (s before a class under its share evicts borrowers) | 120 – 3600 s | too many preemptions | long-running jobs starve |
| **Checkpoint interval** (long-running jobs) | 300 – 7200 s | set by Young's formula √(2 × checkpoint cost × mean time between interruptions), using the interruptions actually observed. It drifts back to 30 min when there are none | — |
| **Optimizer order weight** (0 = pure packing) | 0 – 3 | it relaxes back toward 1 | GPUs sit idle on fragmented nodes while batch work waits |

The loop is deliberately asymmetric. It reacts quickly when the interactive SLO is violated and
relaxes slowly, which avoids oscillation. Each parameter has an **Auto** box: untick it, or drag
its slider, and that parameter becomes manual while the loop keeps tuning the others. Untick
**Autopilot** to freeze them all.

The default targets are interactive p95 wait ≤ 30 s, utilisation ≥ 85%, long-running max wait
≤ 2 h and preemptions ≤ 12 per hour. All four can be edited in the **Parameters** panel.

### Allocation algorithms

Each class agent combines three choices, set in the **Algorithms** panel:

**Queue order (who goes next)**

| Policy | Rule | Strength | Weakness |
|---|---|---|---|
| Priority + aging | priority + aging × minutes waited | simple, starvation-free | needs sensible priorities |
| FIFO | arrival order | predictable | head-of-line blocking |
| SRPT | smallest *remaining estimate × GPUs* first | lowest mean wait | big jobs can starve; needs estimates |
| Tiresias 2D-LAS | least GPU-time already received first; FIFO inside 3 buckets (<1, <10, ≥10 GPU-h); a job waiting > 1 h is promoted | no runtime estimates needed | can delay long jobs that are already running |
| Themis finish-time fairness | highest ρ = (time in system + remaining) / ideal runtime first | fair across job sizes | needs estimates |

Tiresias follows Gu et al., *NSDI 2019*. Themis follows Mahajan et al., *NSDI 2020*. Both are
implemented here as queue orders only; neither paper's time-slicing or auction mechanism is included.

**Placement (where it runs):** best-fit, first-fit, spread or topology-aware. These are the same
policies as the replay simulator (see [algorithms.md](algorithms.md#placement-policies-placementpy)).
Here placement also affects *speed*. A pod that spans NVLink domains, a job spread over several nodes
or a job spread over several racks runs slower, so a bad placement costs throughput.

**Lookahead optimizer (batch by default):** a branch-and-bound search over the first 10 queued jobs.
It finds the subset to start that maximises Σ GPUs × (1 + order_weight × (10 − rank)), within the
class budget and the node capacities. It is pruned with a fractional-knapsack bound and stops after
20 000 search nodes, returning the best subset found so far. Pods are put on nodes by best-fit
inside the search.

Example: with 8 GPUs free and a queue of [6, 4, 4] GPUs, greedy order starts the 6 and leaves 2 idle.
The optimizer, at order weight 0, starts both 4s. At order weight 3 it keeps the queue order.
The test suite checks both cases.

**Strict order (long-running by default):** the agent stops at its first blocked job, so a 32-GPU
gang job cannot be overtaken forever by smaller long jobs.

### Preemption rules

1. **Urgent (interactive).** An interactive job that has waited at least *Interactive preempt after*
   may evict running batch or long jobs with a lower effective priority that are not protected.
   Victims are chosen in this order:
   1. jobs of classes that are borrowing (over their share)
   2. lowest priority
   3. least work lost (progress since their last checkpoint)

   Only as many victims as needed are evicted.
2. **Quota reclaim.** A batch or long head job whose class is under its share, and that has waited
   at least *Quota reclaim after*, may evict jobs of other borrowing classes. Victims are taken
   cheapest first, and only while their class stays at or above its share.
3. **Starvation guard.** A job that has waited longer than *Quota reclaim after* may also use the
   interactive headroom. Without this, a job larger than the cluster minus the headroom could never start.

A preempted or failed job is rolled back to its last checkpoint and requeued. The work thrown away
is counted as *Lost work* (in GPU-hours). An operator **Interrupt** or **Drain** is graceful: progress
is saved first.

---

## Step-by-step examples

Every example starts from the Tutorial tab (lessons 11–17), or from the dashboard's scenario picker.
The numbers quoted are what you will see with the default seed.

### Example 1: Read a busy cluster in 30 seconds

1. Tutorial → lesson 12 → **Busy cluster (batch flood, t=50 min)**. The clock is paused 20 minutes after a 120-job batch upload.
2. **Banner:** the red **TARGETS MISSED** shows that the supervisor is not meeting at least two targets.
3. **Hierarchy:**
   - The Supervisor box says what it just did, for example *Interactive headroom: 12 → 14 (interactive p95 45s > 30s)*.
   - The batch agent shows `queue 61 · 48 GPUs` and is *borrowing* beyond its share.
4. **Map:** blue (batch) fills six nodes. Two nodes are green (a 16-GPU long-running job) with the selected job outlined in black.
5. **Queues:** 61 batch jobs, all *waiting for GPUs (0 free, needs 4)*, in SRPT order. The rows turn amber after 15 minutes of waiting.
6. **Colour by → Temperature °C:** the long-running GPUs run hottest, about 76 °C.

![Overview: batch flood at t=50 min](images/live_overview.png)

### Example 2: Operator controls on one job

1. Tutorial → lesson 13 → **Set up**. A long-running job (L-0001) is selected, and the bottom table shows the **Jobs** tab.
2. **💾 Checkpoint:** its GPUs get a white diagonal while the checkpoint is written (30 s). In the Jobs tab, *Ckpt age* resets to 00:00.
3. **🛡 Protect:** gold dots appear on its GPUs. From now on neither the supervisor nor *Allocate + preempt* will evict it.
4. Select a batch job and press **⏸ Interrupt**. It moves to the top of the Jobs table as *suspended* (amber row) with its progress saved, and its GPUs are freed.
5. **▶ Resume:** it returns to the batch queue and later continues from the same percentage.
6. Select a queued job, set **Priority** 95, then press **⚡ Allocate + preempt**. It starts immediately, and the message names the jobs it preempted. Protected jobs are never chosen.
7. **✖ Kill** asks for confirmation, then terminates the job and frees its GPUs.
8. Open **Agent decisions & events** and tick *Decisions only*. Every step above is listed in bold as `operator`.

![Operator controls](images/live_controls.png)

### Example 3: Watch the feedback loop handle a storm

1. Tutorial → lesson 14 → **Run the storm to t=2h, show Trends**. The scenario multiplies interactive arrivals by 10 from t=1h to t=2h. Dashed markers show both moments.
2. **Top chart:** orange (interactive) takes over a large part of the cluster during the storm.
3. **Middle chart:** interactive p95 wait jumps above the dashed target when the storm begins.
4. **Bottom chart:**
   - *Interactive headroom* (purple) climbs from 4 to 21 GPUs between 01:02 and 01:10.
   - *Interactive preempt after* (teal) drops from 60 s to about 6 s.
   - Interactive p95 wait is back under the target at 01:12, 11 minutes after the storm began.
   - It briefly exceeds the target again from 01:43 to 01:53, while the long-running jobs hold most of the cluster.
5. **Agent decisions & events → Decisions only:** read the supervisor's reasons, for example
   *Interactive headroom: 8 → 10 (interactive p95 45s > 30s)* and *Interactive preempt after: 38 → 31 (interactive too slow)*.
   After the storm, it relaxes: *Interactive preempt after: 22 → 23 (drift to default)*.

![Trends during an interactive storm](images/live_trends.png)
![The supervisor's decisions](images/live_decisions.png)

### Example 4: Take manual control of one parameter

1. Load *Interactive storm* and run to about t=50 min.
2. In **Parameters**, drag *Interactive headroom* to 0. Its **Auto** box unticks and the value turns black (manual).
3. Run through the storm. Without headroom, interactive p95 wait stays above the target much longer, and the tile turns red.
4. Tick **Auto** again. The supervisor takes the parameter back and grows the headroom.
5. Press **⏱ Timestamp** at each change, with a note such as "manual headroom 0". The notes appear on the Trends chart, so screenshots explain themselves.

### Example 5: Compare allocation algorithms

1. Tutorial → lesson 15 → **Open the Algorithms panel**.
2. Set *Batch agent → Queue order* to **Tiresias 2D-LAS**. The change is logged and takes effect on the next pass.
3. Open the **Benchmark** tab, choose a scenario and press **Run benchmark (headless)**. It runs five configurations on identical workloads in the background. The live clock is not affected.

![Benchmark tab](images/live_benchmark.png)

### Example 6: Faults, cordon, drain, dump and restore

1. Tutorial → lesson 16 → **Flaky hardware (t=3h)**. GPUs fail at random (about 1 per 20 GPU-hours) and are repaired after 15 minutes.
2. A **red ✕** is a failed GPU, and a **turtle** is a GPU throttled to 50%. The whole job then runs at the speed of that GPU; look at the *Speed* column in the Jobs tab.
3. Right-click a busy GPU → **Inject fault**. The job on it is rolled back to its last checkpoint and requeued, and the log shows `failed … lost Ns of progress`.
4. A node with two or more faults is cordoned by its node agent: grey border, **CORDONED**. It is uncordoned automatically after repair.
5. Right-click → **Drain node**. Its jobs are requeued with their progress saved, and the node takes no new work until you **Uncordon** it.
6. Press **💾 Dump state**. The message shows the file path (`dumps/live_YYYYMMDD_HHMMSS_t<simtime>.json`).
7. Keep running, then **📂 Restore** that file. The clock, every job, the GPU map, the parameters, the history and the markers return to the dumped moment.

![Faults, a straggler and node health](images/live_faults.png)

### Example 7: Scripted experiments (no GUI)

```python
from gpusched.live import SimEnvironment, benchmark, CONFIGS, SCENARIOS
from gpusched.live.env import Scenario

# One run.
env = SimEnvironment("Interactive storm", seed=3)               # autopilot on by default
report = env.run(hours=6)                                       # KPIs as a dict
print(report["Interactive p95 wait s"], report["GPU util %"])

# Drive it step by step, as an operator script would.
env = SimEnvironment("Steady mix", seed=1)
ctrl = env.ctrl
env.step(1800)                                                  # advance 30 simulated minutes
job = ctrl.submit_new("long", pods=4, gpus_per_pod=8, work=6 * 3600, priority=90)
ctrl.timestamp("big pre-training job submitted")
env.step(600)
print(ctrl.jobs[job.id].state, ctrl.kpis()["util_now"])
ctrl.dump("dumps/after_submit.json")

# Your own scenario.
SCENARIOS["Night shift"] = Scenario("Night shift", "Mostly long jobs, few users.",
                                    {"interactive": 5, "batch": 4, "long": 1.2})
rows = benchmark(["Night shift"], list(CONFIGS), hours=8, seeds=[1, 2, 3])
```

---

## Reference

### Operator commands

| Command | Applies to | Effect |
|---|---|---|
| ⏸ Interrupt | running, queued | Graceful suspend: progress saved, GPUs freed, job held (state *suspended*) |
| ▶ Resume | suspended | Back into its class queue |
| ✖ Kill | any unfinished | Terminate (after confirmation). Progress is discarded |
| 💾 Checkpoint | running | Save progress now. The job stalls for the checkpoint cost (30 s) |
| 🛡 Protect | any | Toggle protection from all preemption |
| ⚡ Allocate now | queued, suspended | Start now if it fits, ignoring shares and headroom |
| ⚡ Allocate + preempt | queued, suspended | As above, evicting lower-priority unprotected jobs if needed |
| Priority Set / +10 / −10 | any | Priority 0–100. Queues re-sort immediately |
| ⏱ Timestamp | system | Marker with a note and the wall-clock time, shown on Trends, in the log and in dumps |
| 💾 Dump state | system | Full JSON snapshot in `dumps/` |
| 📂 Restore | system | Continue from a dump |
| ⟲ Reset | system | Restart the selected scenario from t=0 |
| Right-click a GPU | GPU, node | Inject fault / repair · throttle / restore speed · cordon / uncordon node · drain node |

### KPIs and colours

| KPI | Definition | Green when |
|---|---|---|
| GPU utilisation | allocated / usable GPUs (now, and the 30-min average) | average ≥ target, or nothing is waiting |
| Interactive p95 wait | 95th percentile of interactive waits over the last 10 min (including jobs still queued) | ≤ target (amber up to 2×) |
| Batch avg wait | mean batch wait over 30 min | < 30 min |
| Long max wait | the longest wait of any queued long-running job | ≤ target (amber up to 1.5×) |
| Preemptions / h | preemptions and failures in the last 30 min, per hour | ≤ target |
| Lost work | GPU-hours of progress thrown away by preemptions, failures and kills | < 5 |
| Fragmentation | free GPUs on partly used nodes / all free GPUs (0 while less than a node is free) | < 50% |

Queue rows turn amber at half the class's wait limit and red past it (interactive: its target; batch:
30 min; long-running: its target). Node borders: green ok, blue busy, orange hot (> 83 °C),
red degraded (a fault or a straggler), grey cordoned.

### Environment (SimBackend)

| Knob | Default | Meaning |
|---|---|---|
| GPU faults per 1000 GPU-hours | 0 (50 in *Flaky hardware*) | random GPU failures. The job on the GPU restarts from its checkpoint |
| Repair time | 900 s | a failed GPU comes back after this time |
| Slowdown: pod spans NVLink domains | 0.05 | speed × 0.95 |
| Slowdown: job spans nodes | 0.10 | speed × 0.90 |
| Slowdown: job spans racks | 0.15 | speed × 0.85 |
| Straggler | right-click | one GPU at 50%. The job runs at its slowest GPU's speed |

Telemetry is synthetic but consistent: utilisation follows the job class (long-running about 95%,
batch about 88%, interactive about 45%, lower while checkpointing). Temperature follows utilisation
with thermal lag, power is 60 W + 3.4 W per % utilisation, and memory follows the class.

### Scenarios

| Scenario | What happens |
|---|---|
| Steady mix | Poisson arrivals of all three classes at about 85% of capacity |
| Interactive storm | busy mix; interactive arrivals ×10 from t=1h to t=2h |
| Batch flood | normal mix; 120 batch jobs uploaded at t=30 min |
| Long-haul training | mostly long multi-node jobs; interactive users squeeze in |
| Flaky hardware | faults about 1 per 20 GPU-hours, plus a straggler GPU from t=10 min |

Each scenario starts with some work already running (2 long, 8 batch and 3 interactive jobs). The
cluster is 8 nodes × 8 GPUs, wired as NVLink quads, with 4 nodes per rack.

### Dump format

A dump is a single JSON object (`"format": "gpusched-live-dump/1"`) with these keys:

| Key | Contents |
|---|---|
| `cluster`, `seed`, `now` | the cluster configuration, the random seed and the simulated time |
| `jobs` | every job with its full state |
| `owner` | the GPU ownership map |
| `cordoned` | cordoned nodes |
| `supervisor` | parameter values, Auto flags and targets |
| `agents` | each class agent's algorithms |
| `generator` | the workload generator's settings |
| `backend` | faults, stragglers and penalties |
| `markers` | timestamps |
| `history` | KPI history for the charts |
| `events` | the last 1000 log entries |
| `kpis` | the KPIs at dump time |

It is meant to be read by tools as well as restored.

---

## Benchmark results

These come from `python main.py --bench --scenario <name> --hours 6 --seeds 3`: 6 simulated hours,
averaged over 3 seeds, with identical workloads for every configuration. For waits, preemptions and
lost work, lower is better. For utilisation and useful GPU-hours, higher is better.

| Scenario | Configuration | Util % | Interactive p95 s | Batch wait s | Long max wait min | Preemptions | Lost GPU-h | Useful GPU-h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Steady mix | Baseline: FIFO + best-fit, no agents | **82.0** | 130.0 | 184.9 | 123.5 | **0.7** | **0.8** | **264.3** |
| | Agents, fixed parameters | 81.6 | **5.0** | **99.9** | 118.8 | 7.7 | 13.1 | 247.9 |
| | Agents + autopilot | 78.5 | 8.3 | 199.6 | **97.0** | 10.0 | 12.2 | 238.2 |
| | Agents + autopilot + Themis | 79.4 | **5.0** | 167.7 | 100.5 | 7.7 | 3.2 | 256.6 |
| Interactive storm | Baseline | **88.3** | 286.7 | 383.8 | 197.4 | **1.7** | **1.2** | **298.9** |
| | Agents, fixed parameters | 85.0 | 20.0 | **179.1** | 177.0 | 7.7 | 8.7 | 273.4 |
| | Agents + autopilot | 83.1 | **18.3** | 184.6 | **140.3** | 9.7 | 7.1 | 271.6 |
| Batch flood | Baseline | **89.8** | 166.7 | 2,861.9 | 214.3 | **2.3** | **2.8** | **306.2** |
| | Agents, fixed parameters | 88.8 | 60.0 | 2,157.2 | **151.4** | 14.3 | 12.5 | 295.1 |
| | Agents + autopilot | 85.3 | **25.0** | **1,650.3** | 185.1 | 18.3 | 12.3 | 279.4 |
| Long-haul training | Baseline | **87.9** | 550.0 | 111.2 | 264.9 | **3.0** | **2.6** | **275.1** |
| | Agents, fixed parameters | 78.4 | 20.0 | **19.6** | **232.1** | 5.0 | 8.3 | 238.1 |
| | Agents + autopilot | 76.1 | **10.0** | 23.2 | 251.2 | 4.0 | 4.8 | 237.4 |
| Flaky hardware | Baseline | 76.7 | 115.0 | 78.3 | 162.4 | **0.3** | 33.6 | 195.4 |
| | Agents, fixed parameters | 75.8 | 8.3 | **31.9** | 102.0 | 2.7 | 31.5 | 197.9 |
| | Agents + autopilot | 75.9 | 6.7 | 204.0 | **69.1** | 9.3 | 27.9 | 196.1 |
| | Agents + autopilot + Themis | **78.3** | **5.0** | 176.4 | 126.6 | 6.3 | **22.8** | **216.1** |

What the numbers say:
- **The agents protect interactive users.** p95 wait drops from 2–9 minutes with the plain
  scheduler to 5–25 s in every scenario.
- **They do it by holding GPUs back and preempting**, so utilisation and useful GPU-hours are lower
  than the baseline, by about 2–12 points of utilisation and 5–14% of useful GPU-hours (Flaky
  hardware is the exception). This is the price of the latency target, and you can choose it with
  the targets and the headroom.
- **Autopilot versus fixed parameters:**
  - Better interactive latency in 4 of 5 scenarios and shorter long-job waits in 3 of 5.
  - Batch waits are often longer, and utilisation is 0–3 points lower.
  - It is not uniformly better. It optimises the targets it is given.
- **Algorithms matter per scenario.** Themis gave the most useful work and the least lost work under
  faults, and Tiresias did not beat the default here. Run the benchmark on your own workload mix
  before choosing.

The rows for Tiresias and Themis that are not shown above are printed by the command.

---

## Connecting real GPUs

The controller only calls these methods (see `gpusched/live/backend.py`):

```python
class Backend(Protocol):
    name: str
    specs: list[NodeSpec]                       # nodes, GPUs, NVLink domains, racks
    def launch(self, job, now) -> None: ...     # start the job's pods on job.placement
    def stop(self, job) -> None: ...            # stop it (preempt, interrupt, kill)
    def checkpoint(self, job, now, cost) -> None: ...
    def tick(self, now, dt) -> list[tuple]: ... # report ("finished", id), ("gpu_fault", n, g, id), ("repaired", n, g)
    def healthy(self, node, gpu) -> bool: ...
    def telemetry(self, node, gpu) -> dict: ... # util, mem_gb, temp_c, power_w, fault, slow
```

A real backend would map these to, for example:
- Kubernetes pod create and delete with `nodeSelector` and GPU device IDs.
- A checkpoint signal to the training framework.
- DCGM or `nvidia-smi` queries for telemetry and Xid errors.

It would also update `job.progress` from the job's own heartbeats. A real backend is now implemented:
see [real-backend.md](real-backend.md). Test policies in the simulator first.

## Limitations

- Telemetry, faults and runtimes are synthetic. The results show how policies behave relative to
  each other, not production numbers.
- Agents are deterministic controllers, not learning or LLM agents. Every decision is a readable
  rule, logged with its reason.
- One resource (GPUs). CPU, memory, network and storage are not scheduled.
- Elastic jobs (changing GPU count), GPU sharing (MIG, MPS, time-slicing) and heterogeneous GPU types
  are not part of the live system. MIG packing is available in the *MIG planner* tab.
- Tiresias and Themis are implemented as queue orders. Tiresias's time-slice preemption and
  Themis's auctions are not.
- The optimizer is exact over job subsets within its search budget. Pod placement inside it is
  best-fit, not exhaustive.
