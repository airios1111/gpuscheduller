# GPU Cluster Dashboard — Hands-on Tutorial

16 lessons (about 3 hours) from first launch to real GPUs. Every expected value was produced by the deterministic simulator and models, so you should see the same numbers. A printable version with the same content is [dashboard-tutorial.pdf](dashboard-tutorial.pdf); the visual overview is [storyboard.pdf](storyboard.pdf).

| # | Lesson | Time | Where |
|---|---|---|---|
| 0 | [Set up and find your way](#lesson-0--set-up-and-find-your-way) | 5 min | Storyboard home |
| 1 | [Run the cluster and read the KPIs](#lesson-1--run-the-cluster-and-read-the-kpis) | 10 min | ⚡ Live cluster |
| 2 | [Watch the agents decide](#lesson-2--watch-the-agents-decide) | 10 min | 🧭 Architecture, ⚡ Live cluster |
| 3 | [Control a job's lifecycle](#lesson-3--control-a-jobs-lifecycle) | 10 min | Build 02 · GPU Adaptation |
| 4 | [Parallel OS models and Amdahl's law](#lesson-4--parallel-os-models-and-amdahls-law) | 15 min | Build 01 · Parallel OS Control |
| 5 | [Interconnects and MIG](#lesson-5--interconnects-and-mig) | 10 min | Build 03 · Fabric & Slicing |
| 6 | [Inject faults and watch recovery](#lesson-6--inject-faults-and-watch-recovery) | 10 min | Build 04 · Fault Tolerance |
| 7 | [Power, thermal, cost and storage](#lesson-7--power-thermal-cost-and-storage) | 15 min | Builds 05 and 06 |
| 8 | [Collectives and autoscaling](#lesson-8--collectives-and-autoscaling) | 10 min | Build 07 · Scaling & NCCL |
| 9 | [Checkpointing and MTTR](#lesson-9--checkpointing-and-mttr) | 10 min | Build 08 · Rack & MTTR |
| 10 | [Plan 3D parallelism](#lesson-10--plan-3d-parallelism) | 15 min | Build 09 · 3D Parallelism |
| 11 | [Inference serving and the roofline](#lesson-11--inference-serving-and-the-roofline) | 10 min | Build 10 · Inference & Roofline |
| 12 | [Chaos, cloud bursting, canaries and warps](#lesson-12--chaos-cloud-bursting-canaries-and-warps) | 15 min | Builds 11 and 12 |
| 13 | [FinOps, carbon, privacy and DR](#lesson-13--finops-carbon-privacy-and-dr) | 10 min | Builds 13 and 14 |
| 14 | [Post-training and post-mortems](#lesson-14--post-training-and-post-mortems) | 10 min | Build 15 · AI Factory & Replay |
| 15 | [Export, restore and run on real GPUs](#lesson-15--export-restore-and-run-on-real-gpus) | 10 min | Build 10/13 exports, command line |

---

## Lesson 0 — Set up and find your way

**START** · ⏱ 5 min · 📍 Storyboard home

**Goal:** Start the dashboard and learn its layout and colour code.

**Steps**

1. Run `python main.py --web`. A browser opens at http://127.0.0.1:8050 (the server only listens on your machine).
2. Read the header from left to right: backend (SIMULATOR), health banner, clock, ▶ Run, +10 min, speed, scenario, ⟲ reset, ⏱ timestamp, 💾 snapshot, 🔔 alerts.
3. The left menu has the storyboard, ⚡ Live cluster, 🧭 Architecture & diagrams, 📘 Guided tour, and the 15 builds by phase.
4. Learn the colours: orange = interactive, blue = batch, green = long-running, grey = free; tiles turn amber/red when a target is missed.

**What you should see**

- ✔ The storyboard shows 5 phase bands with 3 build cards each, like the Evolution Storyboard.

![Set up and find your way](images/web_home.png)

<details><summary><b>Check yourself:</b> Which colour is a long-running training job?</summary>

Green.

</details>

---

## Lesson 1 — Run the cluster and read the KPIs

**LIVE** · ⏱ 10 min · 📍 ⚡ Live cluster

**Goal:** Advance the simulated cluster to a reproducible moment and read its state.

**Steps**

1. Choose scenario **Steady mix** and press ⟲ to start from t = 0.
2. Press **+10 min** six times (do not press ▶ Run yet — stepping makes the result reproducible).
3. Read the KPI tiles, then the GPU map: racks, nodes, dashed NVLink domains.

**What you should see**

- ✔ The clock shows t = 01:00:01 and the banner ALL TARGETS MET.
- ✔ GPU utilisation 64%, interactive p95 wait 5 s, burn rate $164/h, 1.32 TFLOPS/W.
- ✔ Two long-running jobs are running: L-0001 on 16 GPUs (n4 + n5) and L-0002 on n6; all queues are empty.
- ✔ Their green GPUs are striped ▨: both jobs are writing their scheduled 30-minute checkpoint at exactly t = 1:00.

![Run the cluster and read the KPIs](images/tut_l1_live.png)

<details><summary><b>Check yourself:</b> Why does L-0001 occupy two whole nodes?</summary>

It is a gang job of 2 pods × 8 GPUs; the long-running agent uses topology-aware placement and keeps both pods in one rack (rack 1).

</details>

---

## Lesson 2 — Watch the agents decide

**AGENTS** · ⏱ 10 min · 📍 🧭 Architecture, ⚡ Live cluster

**Goal:** Understand the hierarchy and read the reasons behind decisions.

**Steps**

1. Open **🧭 Architecture & diagrams**: diagram 1 is the live agent hierarchy (colours follow the cluster).
2. Go back to ⚡ Live cluster → **Agent decisions & events**, tick **decisions only**.
3. Press ▶ Run at 60×, then press 🌪 *Interactive storm* in Build 11 (or Lifecycle → *Interactive burst ×20* a few times) and watch the log.

**What you should see**

- ✔ After lesson 1 the first supervisor decision reads: *Optimizer order weight: 1.00 → 0.90 (fragmentation 33% with batch waiting)*.
- ✔ During a burst you see *Interactive headroom: a → b (interactive p95 …s > 30s)* and *Interactive preempt after* shrinking.

![Watch the agents decide](images/diagram_hierarchy.svg)

<details><summary><b>Check yourself:</b> Which agent decides how many GPUs batch work may borrow?</summary>

The supervisor: it computes each class agent's budget from its share and the interactive headroom.

</details>

---

## Lesson 3 — Control a job's lifecycle

**BUILD 02** · ⏱ 10 min · 📍 Build 02 · GPU Adaptation

**Goal:** Use Allocate, Suspend, Resume, Checkpoint, Protect, Priority, Terminate, Benchmark and Snapshot.

**Steps**

1. Pause the clock. Click a green GPU on n4: the job (L-0001) is selected and outlined.
2. **💾 Checkpoint** → its GPUs show ▨ for ~30 s. **🛡 Protect** → a gold dot appears.
3. **⏸ Suspend** → its 16 GPUs become free and the job appears as *suspended* at the top of the jobs table.
4. **▶ Resume** → it re-queues and restarts from its saved progress. Set priority 90 → **Set**.
5. Select a queued job and press **⚡ Allocate + preempt**; click a GPU and press **⚡ Benchmark GPU**; press **📸 Snapshot**.

**What you should see**

- ✔ Suspend keeps progress (no lost work); Terminate asks for confirmation and discards progress.
- ✔ Benchmark of a healthy, uncapped GPU reports ≈ 975–989 TFLOPS BF16 and ≈ 3,300 GB/s.
- ✔ Snapshot writes dumps/live_<date>_t<time>.json and reports its path.

![Control a job's lifecycle](images/sb_b02.png)

<details><summary><b>Check yourself:</b> What is the difference between Suspend and a preemption?</summary>

Suspend saves progress first; a preemption rolls the job back to its last checkpoint.

</details>

---

## Lesson 4 — Parallel OS models and Amdahl's law

**BUILD 01** · ⏱ 15 min · 📍 Build 01 · Parallel OS Control

**Goal:** See why SMP, AMP and a separate supervisor scale differently, and why memory locality matters (LLNL).

**Steps**

1. Read *Concepts & theory*: Flynn's taxonomy, control models, UMA/NUMA/NORMA, Amdahl/Gustafson.
2. Simulator: Control **SMP**, Memory **NUMA**, **Cores 64**, **Offered load 1.0**.
3. Switch Control to **AMP**, then **Separate supervisor** (or read the comparison table).
4. Set Control **Separate supervisor**, Cores 16, Memory **NORMA**, Remote accesses **0.5**.
5. Amdahl section: keep P = 0.95, N = 1024.

**What you should see**

- ✔ SMP: 16.68 M tasks/s, kernel-lock contention 48.2%, backlog 1,181 — the lock is the bottleneck.
- ✔ AMP: 8.34 M tasks/s with the master 100% busy. Separate supervisor: 38.76 M tasks/s, backlog 77.
- ✔ NORMA with 50% remote data: average memory latency 1,546 ns (vs ~120 ns on NUMA).
- ✔ Amdahl: 19.64× speedup on 1,024 processors, bound 20×, efficiency 1.9%; Gustafson's scaled speedup 973×.

![Parallel OS models and Amdahl's law](images/sb_b01.png)

<details><summary><b>Check yourself:</b> Why does the separate-supervisor model avoid the SMP bottleneck?</summary>

Each socket runs its own OS and queue, so there is no single kernel lock; imbalance is fixed by work stealing via messages.

</details>

---

## Lesson 5 — Interconnects and MIG

**BUILD 03** · ⏱ 10 min · 📍 Build 03 · Fabric & Slicing

**Goal:** Find the bottleneck tier of a hierarchical all-reduce and pack MIG slices.

**Steps**

1. Keep the defaults (NVLink 4, IB NDR, 8 × 16 GPUs, 10 GB).
2. Change *Inter-node fabric* to **Ethernet 100 GbE per node**; then back, and untick **GPUDirect RDMA**.
3. MIG: model **A100 40GB**, 4 GPUs, set 4g = 4 and 3g = 4 (others 0). Then 1 GPU with 4g = 2.

**What you should see**

- ✔ Defaults: 85.94 ms, bottleneck inter-node, 116.4 GB/s algorithm bandwidth.
- ✔ Ethernet: 1.54 s (18× slower). Without GPUDirect: 125.00 ms.
- ✔ 4 × 4g + 4 × 3g fill exactly 4 GPUs (28/28 compute slices); two 4g never share one GPU (1 unplaced).

![Interconnects and MIG](images/sb_b03.png)

<details><summary><b>Check yourself:</b> Why can't two 4g instances share a GPU?</summary>

4g may only start at memory slice 0, so the second one has no valid offset.

</details>

---

## Lesson 6 — Inject faults and watch recovery

**BUILD 04** · ⏱ 10 min · 📍 Build 04 · Fault Tolerance

**Goal:** Trigger thermal, ECC, link and straggler faults and observe checkpoint recovery.

**Steps**

1. Run the clock. In the Fault trigger panel pick a node that runs a long job (e.g. n4) and press **🔥 Thermal throttle**.
2. Press **✕ ECC error**, then **⛓ Link drop** on the same node.
3. Set *Auto-recovery* to 2 min; switch the *workload profile* to **Inference serving**.

**What you should see**

- ✔ Throttled GPUs show 🔥 and their whole job runs at ~70% (Speed column).
- ✔ The ECC fault marks the GPU ✕ and restarts its job from the last checkpoint (Lost work rises).
- ✔ The link drop fails only multi-node jobs on that node; the node shows *link down* until it recovers.

![Inject faults and watch recovery](images/sb_b04.png)

<details><summary><b>Check yourself:</b> Why does one hot GPU slow a 16-GPU job?</summary>

Synchronous training waits for the slowest pod at every step (LLNL: the slowest task sets the pace).

</details>

---

## Lesson 7 — Power, thermal, cost and storage

**BUILDS 05–06** · ⏱ 15 min · 📍 Builds 05 and 06

**Goal:** Trade speed for energy, cause throttling, and starve the data loaders.

**Steps**

1. Build 05 model: set the power cap to **400 W**.
2. Live: drag the **TDP cap** to 400 W, then set the **fan curve** to *quiet* and add a thermal spike.
3. Build 06 model: set the cache hit ratio to **0** and network storage to **2 GB/s**; try the same on the live sliders.

**What you should see**

- ✔ 400 W runs at 81% speed with 1.45 TFLOPS/W — the most efficient cap (43% less power).
- ✔ Quiet fans run busy GPUs ~10 °C hotter; with a spike they exceed 87 °C and throttle; the alert *GPU(s) thermally throttled* appears.
- ✔ Starved storage feeds GPUs at 42% of full speed; live batch jobs slow down and $/h per useful GPU-hour rises.

![Power, thermal, cost and storage](images/sb_b05.png)

<details><summary><b>Check yourself:</b> Why is 400 W more efficient than 700 W?</summary>

Clock speed grows only with the cube root of power above the voltage knee, so the last 300 W buy just 19% speed.

</details>

---

## Lesson 8 — Collectives and autoscaling

**BUILD 07** · ⏱ 10 min · 📍 Build 07 · Scaling & NCCL

**Goal:** Choose ring vs tree, and let the autoscaler power nodes on and off.

**Steps**

1. NCCL model defaults (64 nodes, α 6 µs, 50 GB/s, 64 MB); then set the message to **4 MB**.
2. Live: tick **Enable queue-depth autoscaling**, set *Power off after idle* to 2 min, run the clock with a quiet cluster, then press *Batch upload ×50* (Build 02).

**What you should see**

- ✔ 64 MB: ring 3.40 ms vs tree 2.76 ms; crossover 2.0 GB (ring wins above).
- ✔ 4 MB: tree 239.8 µs vs ring 921.2 µs — latency dominates small messages.
- ✔ Idle nodes turn *off* (grey, dashed); the batch upload boots them (*booting*) and they rejoin after the spin-up delay.

![Collectives and autoscaling](images/sb_b07.png)

<details><summary><b>Check yourself:</b> Why does the tree win for small messages?</summary>

It has ~2·log₂(p) latency steps instead of 2(p−1); the bandwidth term is similar.

</details>

---

## Lesson 9 — Checkpointing and MTTR

**BUILD 08** · ⏱ 10 min · 📍 Build 08 · Rack & MTTR

**Goal:** Compare sync and async checkpoints and find the optimal interval.

**Steps**

1. Model defaults (70B, 16 B/param, async). Then untick **Asynchronous**.
2. Live: switch *Checkpoint mode* to async and watch the ▨ stripes get shorter on long jobs.

**What you should see**

- ✔ Async: 1.0 TB state, 5.60 s stall, 4.6% waste, Young's optimum 9.5 min.
- ✔ Sync: 22.40 s stall, 5.5% waste, optimum 18.9 min.

![Checkpointing and MTTR](images/sb_b08.png)

<details><summary><b>Check yourself:</b> What does Young's formula optimise?</summary>

The interval that minimises checkpoint overhead plus expected lost work: √(2 × cost × MTBF).

</details>

---

## Lesson 10 — Plan 3D parallelism

**BUILD 09** · ⏱ 15 min · 📍 Build 09 · 3D Parallelism

**Goal:** Size DP × TP × PP for a 70B model and read the 1F1B schedule.

**Steps**

1. Defaults: 70B, DP 8, TP 8, PP 4, micro-batch 1, global batch 1024.
2. Set micro-batch **4**; then ZeRO **3**; then tick **Activation recompute** instead.
3. Set TP **16**. Watch the HBM table: a GPU you degraded in lesson 6 shows its forecast.

**What you should see**

- ✔ Defaults: 256 GPUs, 77.1 GB per GPU, bubble 2.3% (128 micro-batches), step 15.82 s.
- ✔ Micro-batch 4: bubble 8.6% and activations overflow; ZeRO-3 still needs 264.8 GB (activations dominate); recompute fits in 14.7 GB.
- ✔ TP 16: *TP within NVLink: NO* — tensor parallelism would cross nodes.

![Plan 3D parallelism](images/sb_b09.png)

<details><summary><b>Check yourself:</b> Why doesn't ZeRO-3 fix the overflow?</summary>

ZeRO shards weights, gradients and optimizer state; the overflow is activations, which recompute removes.

</details>

---

## Lesson 11 — Inference serving and the roofline

**BUILD 10** · ⏱ 10 min · 📍 Build 10 · Inference & Roofline

**Goal:** Compare colocated and disaggregated prefill/decode; read the roofline.

**Steps**

1. Defaults (70B, H100, TP 4, 4 replicas, 8 req/s, disaggregated). Untick **Disaggregated**.
2. Tick it again and set the rate to **16 req/s**.
3. Roofline: find which kernels sit left of the ridge point. Press **Generate report**.

**What you should see**

- ✔ Disaggregated: TTFT 236 ms, TPOT 11.2 ms. Colocated: TTFT 154 ms, TPOT 14.3 ms.
- ✔ 16 req/s: the prefill pool saturates — TTFT 2.11 s.
- ✔ Ridge point 295 FLOP/B; decode GEMV and attention are memory-bound.

![Inference serving and the roofline](images/sb_b10.png)

<details><summary><b>Check yourself:</b> Why does disaggregation raise TTFT here?</summary>

Half the replicas do prefill (more queueing) and the KV cache must be transferred; in exchange decoding is never interrupted.

</details>

---

## Lesson 12 — Chaos, cloud bursting, canaries and warps

**BUILDS 11–12** · ⏱ 15 min · 📍 Builds 11 and 12

**Goal:** Stress the cluster, overflow to the cloud, and roll out a driver safely.

**Steps**

1. Build 11: tick **Burst waiting jobs to the cloud**, threshold 1 min; press **🌪 Interactive storm**; tick **Chaos schedule**.
2. Build 12: press **▶ Start rollout with a faulty driver** and run the clock; then **Reset** and **▶ Start rollout**.
3. Occupancy model: defaults, then registers **128**, then stride **8**.

**What you should see**

- ✔ Cloud GPUs, bursts and spend rise; the spot ticker moves.
- ✔ The faulty driver is detected after the first wave's soak (slower benchmark and/or faults): status *rolled back*, critical alert, all nodes back on 550.54. The good driver reaches *done*.
- ✔ Occupancy 50% (limited by registers); 128 registers → 25%; stride 8 → coalescing efficiency 12%.

![Chaos, cloud bursting, canaries and warps](images/sb_b12.png)

<details><summary><b>Check yourself:</b> Why roll out to one node first?</summary>

A canary limits the blast radius: a regression is caught on 1 node instead of the fleet.

</details>

---

## Lesson 13 — FinOps, carbon, privacy and DR

**BUILDS 13–14** · ⏱ 10 min · 📍 Builds 13 and 14

**Goal:** Read TCO/ROI, shift work into clean hours, size DP noise and run a DR drill.

**Steps**

1. Build 13 TCO defaults; then utilisation **0.4**. Carbon defaults. Toggle **TEE** live and watch job speeds.
2. Build 14: ε **3** then **1**; DR async then **synchronous**; promotion gates defaults.

**What you should see**

- ✔ TCO $30.9 M over 5 years, ROI 27%, break-even month 43; at 40% utilisation ROI −26% and never breaks even.
- ✔ Carbon: start +10 h saves 54%.
- ✔ σ = 2.26 at ε = 3 and 6.79 at ε = 1. DR async: RPO 30 s, RTO 4.0 min; sync: RPO 0. 3 of 5 models pass the gates.

![FinOps, carbon, privacy and DR](images/sb_b14.png)

<details><summary><b>Check yourself:</b> What is the biggest lever on ROI?</summary>

Utilisation — the same hardware either pays back or never does.

</details>

---

## Lesson 14 — Post-training and post-mortems

**BUILD 15** · ⏱ 10 min · 📍 Build 15 · AI Factory & Replay

**Goal:** Balance RLHF pools, tune speculative decoding, replay an incident.

**Steps**

1. RLHF defaults; then generation share **0.3**.
2. Speculative decoding defaults; then α **0.9**.
3. Drag the **timeline scrubber** back to an alert (e.g. the canary rollback) and press ▶ play.

**What you should see**

- ✔ RLHF: 38.48 s per step, bottleneck training; at 30% generation GPUs 47.06 s, bottleneck generation.
- ✔ Speculative: 2.31× at α 0.7, k 4 (best k 6); α 0.9 → 3.41× (best k 12).
- ✔ The scrubber shows the GPU map, KPIs and events at that moment.

![Post-training and post-mortems](images/sb_b15.png)

<details><summary><b>Check yourself:</b> Why does the best draft length grow with α?</summary>

Higher acceptance means more drafted tokens survive, so longer drafts pay off.

</details>

---

## Lesson 15 — Export, restore and run on real GPUs

**OPERATE** · ⏱ 10 min · 📍 Build 10/13 exports, command line

**Goal:** Get data out and drive real processes.

**Steps**

1. Download the report (Build 10), the audit log (Build 13), and open http://127.0.0.1:8050/metrics.
2. Stop the server; run `python main.py --web --backend dry-run --dry-run-gpus 8`.
3. Submit a batch job (Lifecycle → Submit) of 1 minute; suspend and resume it.

**What you should see**

- ✔ The header shows *real · dry run*; the clock runs in real time.
- ✔ The job runs as a real process (runs/<job>/pod0/output.log), checkpoints on suspend and resumes from it.
- ✔ On a GPU machine use `--backend local`; for several servers start `python -m gpusched.real.daemon --token …` on each (see real-backend.md).

![Export, restore and run on real GPUs](images/diagram_system_architecture.svg)

<details><summary><b>Check yourself:</b> Why are custom commands disabled by default?</summary>

Anyone who can reach the dashboard could run programs on your GPU servers; enable them only with --allow-commands on trusted networks.

</details>

---

Where next: [web-dashboard.md](web-dashboard.md) · [diagrams.md](diagrams.md) · [real-backend.md](real-backend.md) · [live-control.md](live-control.md)
