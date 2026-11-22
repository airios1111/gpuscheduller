# GPU Cluster & Parallel OS Control Dashboard (web)

A browser dashboard laid out like the *Evolution Storyboard*: a navy header, phase bands and one
card per build. It has three parts:
- **15 modules**, one per build, organised in 5 phases.
- **A live agent-driven GPU cluster**, simulated or real.
- **An interactive analytical model** for every conceptual build.

The theory sections draw on the LLNL *Introduction to Parallel Computing* tutorial (B. Barney,
D. Frederick) and the GPU cluster architecture guide.

```bash
python main.py --web                       # simulated cluster → http://127.0.0.1:8050
python main.py --web --scenario "Interactive storm"
python main.py --web --backend dry-run     # real processes, simulated GPU telemetry
python main.py --web --backend local       # this machine's NVIDIA GPUs (see real-backend.md)
```

The original tkinter app (`python main.py`) is unchanged, and so is its Live control tab.

![Storyboard home](images/web_home.png)

---

## Finding your way

| Area | Where | What it is |
|---|---|---|
| Header | always visible | backend (simulator / real GPUs), health banner, clock, ▶ Run / ⏸ Pause, speed, scenario + ⟲ reset, ⏱ timestamp, 💾 snapshot, 🔔 active alerts |
| Storyboard | 🏠 | the phases and build cards; click any card |
| Live cluster | ⚡ | everything live on one page: KPIs, rack GPU map, lifecycle controls, live agent hierarchy, queues, jobs, decision log, alerts, parameters, algorithms, trends |
| Architecture & diagrams | 🧭 | the agent hierarchy (live), feedback loop, job lifecycle, preemption and system architecture ([diagrams.md](diagrams.md)) |
| Guided tour | 📘 | 10 steps that teach the dashboard in order |
| Build pages | left menu | per build: a header card in the storyboard style, **Concepts & theory**, live panels, and interactive models |

**Colour code** (the same everywhere):

| Colour | Meaning |
|---|---|
| orange | interactive work |
| blue | batch work |
| green | long-running work |
| grey | a free GPU |
| green / amber / red tile border | target met / close / missed |

Node borders show the node agent's status: ok, busy, hot, degraded, cordoned, off, booting, link down
or upgrading. Marks on a GPU:

| Mark | Meaning |
|---|---|
| ▨ | job is checkpointing |
| ● | job is protected from preemption |
| ✕ | GPU failed |
| 🔥 | GPU thermally throttled |
| 🐢 | straggler GPU |
| ⚠ | HBM degrading |

Click any GPU for its telemetry and actions: benchmark, inject faults, repair, cordon, drain.

![Live cluster](images/web_live.png)

---

## The 15 builds

| Build | Live on the cluster | Interactive model |
|---|---|---|
| 01 Parallel OS Control & Memory Models | — | tick simulator of SMP / AMP / separate supervisor × UMA / NUMA / NORMA (core grid, ready-queue chart, latency matrix); Amdahl & Gustafson |
| 02 GPU Adaptation & Lifecycle Controls | Allocate, Terminate, Suspend, Resume, Checkpoint, Protect, Priority, Benchmark GPU, Snapshot; live agent hierarchy; queues; parameters; algorithms | — |
| 03 Interconnect Topologies & MIG | cluster view | hierarchical AllReduce bottleneck meter (NVLink / PCIe / IB / RoCE / Ethernet, GPUDirect); MIG partitioner (1g.5gb … 7g.40gb) |
| 04 Fault Injection & Workload Presets | thermal throttle, ECC error, link drop, straggler, HBM degradation; auto-recovery timer; random fault rate; auto-cordon; workload profiles (Mixed / LLM training / Inference serving) | — |
| 05 Power/Thermal Caps & Priority Queues | TDP cap, fan curve, throttle counter, power chart; preemption parameters; SLA alerts | performance and TFLOPS/W vs power cap |
| 06 Cost/Energy & Storage I/O | $/h, TFLOPS/W, kW, spend and cloud gauges; prices; NVMe hit ratio, network and NVMe bandwidth (jobs slow down when data loaders starve) | data-loader feed rate vs cache hit ratio |
| 07 Autoscaling & Collectives | queue-depth autoscaler (min nodes, threshold, spin-up, idle power-off) | Ring vs Tree AllReduce, alpha-beta model, crossover size |
| 08 Checkpoint MTTR & Rack View | rack & NVSwitch heatmap with driver versions; sync/async checkpoint switch; checkpoint ages | waste % vs interval, MTTR, Young's optimum |
| 09 3D Parallelism & Predictive Maintenance | HBM health forecasts from ECC trends; auto-retire | DP × TP × PP planner: VRAM split, bubble, 1F1B schedule, communication |
| 10 KV-Cache Disaggregation & Roofline | summary report generator, Prometheus `/metrics`, state dump | prefill/decode pools (TTFT, TPOT, colocated vs disaggregated); roofline with kernels |
| 11 Stress, Chaos & Cloud Bursting | one-click storms; chaos schedule (interval, fault kinds); cloud burst thresholds, spot price ticker, cloud spend | — |
| 12 Canary Rollouts & Warp Profiling | driver rollout in waves with soak and auto-rollback (optionally with a faulty driver) | occupancy & coalescing inspector |
| 13 ROI/TCO, TEE & Carbon | TEE toggle (slows jobs), audit log (JSON Lines) | TCO / ROI / depreciation forecast; carbon-aware start window |
| 14 Federated DP, Geo-DR & Registry | — | ε → noise multiplier; region outage drill (RPO/RTO timeline); model promotion gates |
| 15 RLHF, Speculative & Replay | post-mortem timeline scrubber (GPU map, KPIs and events at any moment) | RLHF pool allocator; speculative decoding speedup |

---

## Step-by-step examples

### 1. Your first five minutes (Live cluster)
1. Open **⚡ Live cluster** and press **▶ Run**. At 60×, one simulated minute passes per second.
2. Watch the **GPU map** fill: orange, blue and green squares, grouped by rack and NVLink domain.
3. In **Agent decisions & events**, tick *decisions only*. Every supervisor change appears with its reason.
4. Click a green GPU. The *Lifecycle controls* now show that job: press **💾 Checkpoint**, then **⏸ Suspend**.
   The job appears as *suspended* (amber) in the jobs table, and its GPUs are freed.
5. Press **▶ Resume**. It continues from the saved progress.

### 2. Learn the theory, then test it (Build 01)

![Build 01](images/web_b01.png)

1. Read **Concepts & theory**: Flynn's taxonomy, SMP / AMP / separate supervisor, UMA / NUMA / NORMA, and Amdahl's law.
2. In the simulator, set **Cores 64**, **SMP** and **Offered load 1.0**. The kernel-lock contention metric rises and the backlog grows.
3. Switch to **Separate supervisor**. The throughput keeps scaling. The comparison table shows all three models on the same workload.
4. Set **Memory NORMA** with remote accesses at 0.5. Memory latency jumps from about 150 ns to microseconds.
5. In the Amdahl section, set P = 0.95: the speedup never exceeds 20×. The table is the LLNL one.

### 3. Break things and watch recovery (Build 04)

![Build 04](images/web_b04.png)

1. Pick a node and GPU in the **Fault trigger panel** and press **🔥 Thermal throttle**. The GPU shows 🔥, and its whole job slows to 70%.
2. Press **✕ ECC error**. The GPU turns ✕, and its job restarts from its last checkpoint (*Lost work* increases).
3. Press **⛓ Link drop**. Multi-node jobs that use that node fail and requeue. The node shows *link down* until it recovers.
4. Move **Auto-recovery** to 2 min: failed GPUs come back sooner.
5. Switch the **workload profile** to *Inference serving* and watch the queues change shape.

### 4. Cap power, count the money (Builds 05 and 06)
1. In Build 05, drag the **TDP cap** to 400 W. The speed factor drops to about 81%, facility kW falls, and TFLOPS/W rises.
2. Set the **fan curve** to *quiet*. Busy GPUs run about 10 °C hotter. Add a thermal spike and they cross 87 °C and throttle.
3. In Build 06, watch **$/hour** and **TFLOPS/W** respond. Drop the **NVMe hit ratio** to 0 and the network to 2 GB/s: batch jobs slow down because the data loaders starve.

### 5. Plan a training run (Build 09)

![Build 09](images/web_b09.png)

1. Start with 70B parameters, DP 8 × TP 8 × PP 4. It fits in 80 GB, with a 2.3% bubble at 128 micro-batches.
2. Raise the **micro-batch** to 4 and watch activations overflow 80 GB. Then tick **activation recompute**, or raise **ZeRO** to 3.
3. Lower the **global batch** to 64. There are fewer micro-batches, so the bubble in the 1F1B chart grows.
4. Set **TP 16**. The dashboard warns that TP leaves the NVLink domain.

### 6. Roll out a driver safely (Build 12)

![Build 12](images/web_b12.png)

1. Press **▶ Start rollout with a faulty driver** and run the clock.
2. Wave 1 drains one node, reboots it on 560.28 and soaks it for 15 minutes.
3. The canary benchmarks slower and faults more. Status becomes **rolling back**, an alert fires, and every node returns to 550.54.
4. Press **Reset**, then **▶ Start rollout** with the good driver. It proceeds through 25%, 50% and 100%, to **done**.

### 7. Chaos and the cloud (Build 11)

![Build 11](images/web_b11.png)

1. Tick **Burst waiting jobs to the cloud** and set the threshold to 1 min.
2. Press **🌪 Interactive storm**. Waiting jobs overflow to the spot pool, and cloud GPUs, spend and the ticker move.
3. Tick **Chaos schedule** every 15 min. Faults arrive on their own; watch whether the SLA alerts hold.

### 8. Post-mortem (Build 15)

![Build 15](images/web_b15.png)

1. After a run with incidents, open Build 15 and drag the **timeline scrubber** back.
2. The GPU map, KPIs and events at that moment are shown. Press **▶ play** to replay.
3. Download the **audit log** (Build 13) or the **report** (Build 10) for the write-up.

More pages: [Build 02](images/web_b02.png) · [03](images/web_b03.png) · [05](images/web_b05.png) ·
[06](images/web_b06.png) · [07](images/web_b07.png) · [08](images/web_b08.png) · [10](images/web_b10.png) ·
[13](images/web_b13.png) · [14](images/web_b14.png) · [Architecture](images/web_arch.png) · [Guided tour](images/web_learn.png)

---

## HTTP API

| Method & path | Returns / does |
|---|---|
| `GET /api/modules` | phases, builds, inputs and concept text |
| `GET /api/model/<build>/<section>?k=v…` | an analytical model's metrics, charts, tables and notes |
| `GET /api/state?since=<seq>&hist=0/1` | the live snapshot, plus events newer than `seq` |
| `POST /api/cmd` | operator commands, e.g. `{"cmd":"job","op":"interrupt","id":"L-0003"}`, `{"cmd":"fault","kind":"thermal","node":2,"gpu":5}`, `{"cmd":"env","attr":"tdp_cap","value":450}` |
| `GET /api/replay?t=<s>` | the recorded GPU map, KPIs and events nearest to `t` |
| `GET /api/report` | markdown health report (`?download=1` to save) |
| `GET /api/audit` | JSON Lines audit log of operator and agent decisions |
| `GET /api/dump` · `POST /api/restore` | full state snapshot · restore it (simulator) |
| `GET /metrics` | Prometheus exposition: utilisation, waits, preemptions, burn rate, per-GPU utilisation and temperature, active alerts |

Commands are validated against whitelists, and environment settings are range-checked. The
server binds to 127.0.0.1 by default and has no login, so keep it local or behind a trusted
network.

## What is modelled, and what is not

- **The models are first-order.** These include the alpha-beta communication cost, roofline,
  Young's checkpoint formula, Korthikanti's activation memory, Leviathan's speculative decoding
  speedup, the cube-root clock vs power rule with a voltage floor, and M/M/1-style queueing for
  prefill. Each model's notes state its assumptions. Use them to reason about trade-offs, not to
  size purchases.
- **The live cluster is simulated** unless you start a real backend ([real-backend.md](real-backend.md)).
  Telemetry, faults, spot prices and grid carbon curves are synthetic.
- **Not implemented** from the storyboard:
  - Slack and PagerDuty webhooks (Prometheus `/metrics` is provided instead).
  - Red-teaming and distillation harnesses.
  - Real multi-region federation. Geo-DR is a drill model, and federated DP is a privacy-budget
    calculator, not a training run.
  - The model registry, which shows example candidates.
