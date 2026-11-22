# Diagrams

Every architecture diagram of the project in one place:
- **Five diagrams are SVG images** exported from the web dashboard's *Architecture & diagrams* page. That page draws the agent hierarchy live, coloured by the cluster's current state.
- **Every diagram has Mermaid source.** GitHub renders Mermaid automatically.
- **The agent hierarchy also has a plain-text version** that displays anywhere.

| # | Diagram | Shows |
|---|---|---|
| 1 | [Agent hierarchy](#1-agent-hierarchy) | who decides what: supervisor, class agents, facility agents, node agents, backend |
| 2 | [Supervisor feedback loop](#2-supervisor-feedback-loop) | measure → compare → adjust → schedule, every simulated minute |
| 3 | [Job lifecycle](#3-job-lifecycle) | every state a job can be in and the commands that move it |
| 4 | [Preemption decision](#4-preemption-decision) | how victims are chosen |
| 5 | [System architecture](#5-system-architecture) | front ends, controller, simulated and real backends |
| 6 | [Real backend: one job, end to end](#6-real-backend-one-job-end-to-end) | launch, progress, checkpoint, stop on real GPUs |
| 7 | [Web dashboard request flow](#7-web-dashboard-request-flow) | how the browser talks to the server |
| 8 | [Canary rollout](#8-canary-rollout-state-machine) | waves, soak, auto-rollback |
| 9 | [Checkpoint and recovery timeline](#9-checkpoint-and-recovery-timeline) | sync vs async checkpoints, what a failure costs |
| 10 | [Storyboard map](#10-storyboard-map-phases-and-builds) | the 15 builds in 5 phases |
| 11 | [Replay simulator pipeline](#11-replay-simulator-pipeline-original-gui) | the original tkinter simulator |

---

## 1. Agent hierarchy

![Agent hierarchy](images/diagram_hierarchy.svg)

```mermaid
flowchart TD
    OP([Operator<br/>dashboard · API]) -- commands --> SUP
    KPI[[KPIs vs targets<br/>p95 wait · util · long wait · preemptions · cost]] -- every 60 s --> SUP
    SUP["<b>Supervisor</b> (cluster level)<br/>feedback loop · class shares · preemption"]
    SUP -- budgets & parameters --> IA["<b>Interactive agent</b><br/>priority + aging · best-fit"]
    SUP --> BA["<b>Batch agent</b><br/>SRPT · best-fit · B&B optimizer"]
    SUP --> LA["<b>Long-running agent</b><br/>priority + aging · topology · strict"]
    SUP --> FA["<b>Facility agents</b><br/>autoscaler · cloud burst · chaos<br/>canary · maintenance · cost · alerts"]
    IA & BA & LA -- place jobs --> NA["<b>Node agents</b> n0 … nN<br/>health · telemetry · auto-cordon"]
    FA -- power · drain · upgrade --> NA
    NA <--> BE[("<b>Backend</b><br/>SimBackend or RealBackend")]
    BE -. events & telemetry .-> KPI
```

```
                         ┌──────────────────────────────────────────┐
   OPERATOR ───────────► │  SUPERVISOR (cluster level, every 60 s)  │ ◄── KPIs vs targets
                         │  feedback loop · shares · preemption     │
                         └──────┬──────────────┬─────────────┬──────┘
          ┌─────────────────────┘              │             └───────────────────┐
          ▼                                    ▼                                 ▼
 ┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐   ┌────────────────────────┐
 │ INTERACTIVE      │ │ BATCH            │ │ LONG-RUNNING     │   │ FACILITY AGENTS        │
 │ priority+aging   │ │ SRPT + optimizer │ │ priority, strict │   │ autoscaler · cloud     │
 │ goal: latency    │ │ goal: throughput │ │ goal: progress   │   │ chaos · canary · maint │
 └────────┬─────────┘ └────────┬─────────┘ └────────┬─────────┘   └───────────┬────────────┘
          └──────── place jobs on GPUs ─────────────┘                         │
                                 ▼                                            ▼
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │ NODE AGENTS n0 … nN: health, temperature, faults, auto-cordon                          │
 └──────────────────────────────────────────┬─────────────────────────────────────────────┘
                                            ▼
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │ BACKEND: SimBackend (simulated GPUs) or RealBackend (processes on NVIDIA GPUs)          │
 └────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Supervisor:** turns KPIs into parameter changes and gives each class agent its GPU budget.
- **Class agents:** each decides who runs next and where, for one kind of work.
- **Facility agents:** act on the infrastructure itself: power nodes off and on, overflow work to the cloud, inject chaos, roll out drivers, retire failing GPUs.
- **Node agents:** report health and cordon broken nodes.
- **Logging:** every decision is logged with its reason.

## 2. Supervisor feedback loop

![Feedback loop](images/diagram_feedback_loop.svg)

```mermaid
flowchart LR
    M["Measure<br/>p95 wait · utilisation · long wait<br/>preemptions/h · fragmentation · demand"] --> C{"Compare<br/>with targets"}
    C -- "interactive too slow" --> A1["+ headroom<br/>− preempt wait"]
    C -- "long jobs starving" --> A2["+ aging · + long share<br/>− reclaim wait"]
    C -- "too many preemptions" --> A3["+ preempt wait<br/>+ reclaim wait"]
    C -- "GPUs idle, fragmented" --> A4["− optimizer order weight"]
    C -- "interruptions observed" --> A5["checkpoint interval =<br/>√(2 · cost · MTBI) (Young)"]
    A1 & A2 & A3 & A4 & A5 --> S["Agents schedule with<br/>the new parameters"] --> M
```

## 3. Job lifecycle

![Job lifecycle](images/diagram_job_lifecycle.svg)

```mermaid
stateDiagram-v2
    [*] --> queued: submit (fits the cluster)
    [*] --> rejected: can never fit
    queued --> running: class agent / Allocate now
    queued --> cloud: waited > burst threshold
    running --> done: finished
    cloud --> done: finished
    running --> queued: preempted / GPU fault / link drop<br/>(rolled back to last checkpoint)
    running --> queued: drained (progress saved)
    running --> suspended: Interrupt (progress saved)
    queued --> suspended: Interrupt (hold)
    suspended --> queued: Resume
    running --> killed: Kill / 3 failures
    queued --> killed: Kill
    suspended --> killed: Kill
```

## 4. Preemption decision

![Preemption](images/diagram_preemption.svg)

```mermaid
flowchart TD
    W{Who is waiting?} -->|interactive, waited ≥ preempt wait| U[Urgent preemption]
    W -->|batch/long head, class under its share,<br/>waited ≥ reclaim wait| R[Quota reclaim]
    W -->|any job, waited ≥ reclaim wait| G[Starvation guard:<br/>may use the interactive headroom]
    U --> V1["Candidates: running batch/long jobs<br/>with lower effective priority"]
    R --> V2["Candidates: jobs of other classes<br/>that are over their share"]
    V1 & V2 --> X{Protected?}
    X -->|yes| SKIP[never chosen]
    X -->|no| O["Order: borrowers first → lowest priority →<br/>least work since checkpoint"]
    O --> F["Release victims one by one on a scratch copy<br/>until the waiting job fits; drop unneeded victims"]
    F --> P["Preempt victims (rollback to checkpoint) → start waiting job"]
```

## 5. System architecture

![System architecture](images/diagram_system_architecture.svg)

```mermaid
flowchart LR
    subgraph Front ends
      BR[Browser<br/>web dashboard]
      TK[tkinter app<br/>original GUI]
      CLI[CLI · Python API<br/>--bench · SimEnvironment]
    end
    BR -- HTTP /api/* --> SRV["Web server<br/>LiveSession · analytical models<br/>/metrics · /api/report"]
    SRV --> CTL
    TK --> CTL
    CLI --> CTL
    CTL["LiveController<br/>supervisor · class/node/facility agents<br/>KPIs · alerts · dump/restore"]
    CTL -- Backend API --> SIM["SimBackend<br/>simulated GPUs"]
    CTL -- Backend API --> REAL["RealBackend"]
    REAL --> LN["LocalNode<br/>this machine"]
    REAL -- "HTTP + token" --> RN["RemoteNode → node daemon<br/>on each GPU server"]
    LN & RN --> GPU[("NVIDIA GPUs<br/>nvidia-smi · job processes")]
```

## 6. Real backend: one job, end to end

```mermaid
sequenceDiagram
    participant A as Class agent
    participant C as LiveController
    participant B as RealBackend
    participant N as Node daemon / LocalNode
    participant P as Job process (pod)
    A->>C: start(job, placement)
    C->>B: launch(job)
    B->>N: launch(job, pod, GPUs, seconds, command)
    N->>P: spawn with CUDA_VISIBLE_DEVICES, GPUSCHED_JOB_DIR
    loop every poll interval
        P-->>N: writes progress.json {progress, ckpt}
        B->>N: poll()
        N-->>B: process states + nvidia-smi telemetry
        B-->>C: progress, ("finished") / ("job_failed") / ("gpu_fault")
    end
    C->>B: checkpoint(job)
    B->>N: write control = "checkpoint"
    P-->>N: checkpoint.json
    C->>B: stop(job, graceful=True)  (interrupt / drain)
    B->>N: write control = "stop"
    P-->>N: checkpoint.json, exit 3
    Note over N,P: after the grace period the process is killed
```

## 7. Web dashboard request flow

```mermaid
sequenceDiagram
    participant U as Browser
    participant S as Web server
    participant L as LiveSession (clock thread)
    participant C as LiveController
    loop every 0.2 s (wall clock)
        L->>C: env.step(dt × speed)  /  advance(dt) on real GPUs
    end
    loop every 0.9 s
        U->>S: GET /api/state?since=<last event>
        S->>C: snapshot (nodes, GPUs, queues, KPIs, events, facility)
        S-->>U: JSON
    end
    U->>S: POST /api/cmd {"cmd": "job", "op": "interrupt", "id": "L-0003"}
    S->>C: interrupt("L-0003")
    S-->>U: {"ok": true, "msg": "L-0003 suspended"}
    U->>S: GET /api/model/b09/3d?dp=8&tp=8&pp=4
    S-->>U: metrics · charts · tables · notes
```

## 8. Canary rollout state machine

```mermaid
stateDiagram-v2
    [*] --> idle
    idle --> soaking: Start rollout
    soaking --> upgrading: next wave (1 node → 25% → 50% → 100%)
    upgrading --> soaking: drain · reboot · new driver
    soaking --> rolling_back: upgraded nodes slower (< 95%)<br/>or ≥ 2 faults during soak
    rolling_back --> rolled_back: all nodes back on the old driver
    soaking --> done: last wave passed its soak
    done --> idle: Reset
    rolled_back --> idle: Reset
```

## 9. Checkpoint and recovery timeline

```mermaid
gantt
    dateFormat  mm
    axisFormat  %M
    title Long-running job: sync vs async checkpoints, then a GPU fault
    section Sync
    train                 :a1, 00, 30m
    write checkpoint (pause) :crit, a2, after a1, 3m
    train                 :a3, after a2, 20m
    GPU fault → restart, redo 20 min :crit, a4, after a3, 25m
    section Async
    train                 :b1, 00, 30m
    stage to host RAM     :crit, b2, after b1, 1m
    train (flush in background) :b3, after b2, 22m
    GPU fault → restart, redo 20 min :crit, b4, after b3, 25m
```

The interval itself is chosen by Young's formula, √(2 × checkpoint cost × mean time between
interruptions). Build 08 plots the wasted time against the interval for both modes.

## 10. Storyboard map: phases and builds

```mermaid
flowchart LR
    P1[Phase 1<br/>Foundational OS models &<br/>core GPU lifecycle] --> B01[01 Parallel OS & memory models] & B02[02 GPU lifecycle controls] & B03[03 Fabric & MIG]
    P2[Phase 2<br/>Resilience, power &<br/>multi-tenant scheduling] --> B04[04 Fault injection] & B05[05 Power/thermal & QoS] & B06[06 Cost & storage I/O]
    P3[Phase 3<br/>Collectives, parallelism &<br/>predictive ops] --> B07[07 Autoscaling & NCCL] & B08[08 Checkpoint MTTR & rack] & B09[09 3D parallelism & HBM]
    P4[Phase 4<br/>Inference, chaos &<br/>hardware lifecycle] --> B10[10 Inference & roofline] & B11[11 Chaos & bursting] & B12[12 Canaries & warps]
    P5[Phase 5<br/>Governance & post-training] --> B13[13 TCO, TEE & carbon] & B14[14 DP, geo-DR & registry] & B15[15 RLHF, speculative & replay]
```

## 11. Replay simulator pipeline (original GUI)

```mermaid
flowchart LR
    W["Workload<br/>presets · generator · JSON"] --> S
    CFG["Cluster & scheduler config<br/>placement · order · backfill · gang · quotas"] --> S
    S["Discrete-event simulator<br/>arrivals / completions → scheduler pass"] --> F["Frames<br/>allocation snapshot per pass"]
    S --> MET["Metrics<br/>wait · JCT · fragmentation · preemptions"]
    F --> GUI["Simulation tab<br/>GPU map · timeline · job reasons"]
    MET --> CMP["Compare tab<br/>rank configurations"]
```
