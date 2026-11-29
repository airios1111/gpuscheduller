# GPU Scheduling Products Compared

29 November 2026 · PDF version: [products-comparison.pdf](products-comparison.pdf)

gpusched is not a competitor to Slurm, Kubernetes schedulers or Run:ai. It covers the step they leave to the user: deciding how many GPUs each job should get, on which GPU type, and in what order, so that deadlines are met. Every product below runs jobs at the size the user asks for, and none of them sizes jobs from a model description or resizes them to hit deadlines. In return, gpusched runs nothing itself. It hands its plan to Slurm or Kueue, and it has none of their production record. On deadline planning it beat the queue policies those products use on all 40 benchmark instances, but it has not been compared against the products themselves on a real cluster.

## The products

Ten widely used products, plus gpusched, fall into four groups: HPC batch schedulers, Kubernetes batch schedulers, GPU platforms, and cloud or framework launchers.

| Product | Group | Licence | What it decides | Left to the user |
| --- | --- | --- | --- | --- |
| Slurm | HPC batch scheduler | open source (GPL v2); commercial support from SchedMD | when and where each job runs: priority, backfill, GPU (GRES) allocation, dependencies | job size, partition |
| IBM Spectrum LSF | HPC batch scheduler | commercial | dispatch by fairshare, dependencies and resources; backfill; GPU fairshare | job size |
| Altair PBS Professional | HPC batch scheduler | commercial (OpenPBS is the open-source edition) | topology-aware placement; GPUs and MIG instances as consumable resources | job size |
| Kubernetes + Kueue | Kubernetes batch scheduler | open source (Apache 2.0) | when a job is admitted, against which quota and GPU flavour; fair sharing; preemption | job size, deadlines |
| Volcano | Kubernetes batch scheduler | open source (Apache 2.0, CNCF) | gang scheduling, queues, backfill, network-topology-aware placement, job flows | job size |
| Apache YuniKorn | Kubernetes batch scheduler | open source (Apache 2.0) | gang scheduling, hierarchical queues with min/max capacity, preemption | job size |
| NVIDIA Run:ai | GPU platform | commercial; its scheduler is open source as KAI Scheduler (Apache 2.0) | quota and over-quota sharing, fairness, reclaim, gang scheduling, bin-pack or spread | training job size |
| Amazon SageMaker HyperPod task governance | managed GPU platform | AWS service, built on Kueue | team quotas, borrowing, priority preemption with checkpointing | job size |
| Ray (Anyscale) | compute framework | open source (Apache 2.0); Anyscale is the managed service | task and actor placement; placement groups; autoscaling | job size, deadlines |
| SkyPilot | cloud launcher | open source (Apache 2.0) | the cheapest available cloud, region and instance for a job | job size, order |
| **gpusched planner** | offline planner, simulator and verifier, with an API | open source (Apache 2.0) | job size, GPU type, order, placement policy, ahead of time; then hands the plan to Slurm or Kueue | running the jobs |

## Capability comparison

The products are strong at running jobs and weak at deciding job sizes; gpusched is the reverse. Products that behave alike are grouped into one column; where they differ, the cell names them.

| Capability | Slurm, LSF, PBS Pro | Kueue, HyperPod task governance | Volcano, YuniKorn | Run:ai (KAI Scheduler) | Ray | SkyPilot | **gpusched** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gang (all-or-nothing) scheduling | yes | yes | yes | yes | yes (placement groups) | per job | yes |
| Backfill | yes | no | Volcano: yes | not documented | no | no | yes (EASY) |
| Team quotas with borrowing | via fairshare, QOS | yes, with fair sharing | yes | yes, over-quota | with Kueue or KAI | no | yes |
| Preemption while running | yes | yes (HyperPod checkpoints first) | yes | yes (reclaim) | partly | spot recovery | plans checkpoint-and-resize of running jobs; the scheduler executes it |
| Topology-aware placement | yes | yes (beta) | yes | bin-pack or spread | pack or spread | no | yes |
| Mixed GPU types | yes (partitions, GRES) | yes (flavours) | yes | yes (node pools) | yes | yes, across clouds | yes (pools) |
| Job dependencies | yes | via Argo or Kubeflow | Volcano: yes (JobFlow) | not documented | yes (task graph) | no | yes |
| Sizes jobs from params, tokens, QPS | no | no | no | no | no | no | yes |
| Resizes jobs to meet deadlines | no (Slurm `--deadline` only cancels) | no | no | no | no | no | yes |
| Picks the GPU type | partition order | flavour fallback order | no | no | no | **cheapest price** | price × speed against deadlines |
| Proves small plans optimal; verifies every decision | no | no | no | no | no | no | yes (24 rules) |
| Re-plans from live state | continuous scheduling | continuous admission | continuous | continuous | autoscaling | relaunch on preemption | reads Slurm or Kubernetes state and re-plans on a timer (`gpuplan-sync`) |
| Runs real jobs, recovers from failures | yes | yes | yes | yes | yes | yes | no: exports to Slurm or Kueue |
| Production track record | decades, largest HPC centres | large Kubernetes fleets | large fleets | enterprise customers | large fleets | widely used | none yet |

"Not documented" means the vendor documentation found did not describe the feature; it may exist. SkyPilot's optimizer minimises price and availability, not total job time.

## Positioning

The products and gpusched sit in different quadrants, so they combine rather than compete: gpusched plans ahead, then a product runs the plan.

![Positioning by who sizes jobs and when the decision is made](images/products_positioning.png)

The research schedulers (Pollux, Sia, ElasticFlow) are the closest ideas to gpusched: they also size jobs, but they adapt sizes while the jobs run and are not shipped as products.

## Evidence

Against the queue policies these products use, at the job sizes a user would request, gpusched had 63% less weighted lateness than the best one on 40 random workload sets (16–48 H100s, 8–16 workloads each). Its plan was at least as good on every instance. Each policy ran in the same simulator, with pending jobs ranked by priority as the products rank them; the products themselves were not run.

| Policy (product that uses it) | Deadline misses | Weighted lateness (h) | Mean completion (h) | Makespan (h) |
| --- | --- | --- | --- | --- |
| FIFO, strict (Kueue StrictFIFO without borrowing) | 167 | 4,847 | 19.4 | 43.5 |
| FIFO + EASY backfill (Slurm's default; LSF, PBS, Volcano backfill) | 140 | 3,263 | 14.9 | 39.0 |
| Priority + backfill (Slurm multifactor, Kueue and Run:ai priority) | 132 | 2,322 | 13.2 | 38.8 |
| Earliest deadline first + backfill | 123 | 2,302 | 15.4 | 37.9 |
| Shortest job first + backfill | 106 | 2,626 | **11.3** | 40.1 |
| **gpusched** (sizes chosen by the planner) | **77** | **861** | 11.9 | **32.6** |

On 27 small instances where every allocation could be enumerated, gpusched found the optimum on 26. The price of its plans is about 7% more GPU-hours, because wider jobs scale below 100%, and shortest-job-first finishes jobs 6% sooner on average.

What this does not show:

- How the products behave on a real cluster: preemption, failures, noisy job runtimes and thousands of users.
- Features outside the simulator: Run:ai and KAI GPU sharing, Kueue preemption-based fair sharing, SkyPilot's live cloud prices and capacity.
- Scale: gpusched plans about 600 workloads on 1,024 GPUs per minute of search; the products schedule continuously at far larger scale.
- Sizing accuracy: gpusched's sizes come from first-order models (MFU, Amdahl with link penalties) unless calibrated from your job history (`gpuplan-calibrate`). The calibration has not been tested on a real cluster's history.
- Real traces: `gpusched.traces` replays Helios-format, Alibaba PAI and Philly traces against the same policies, but no real trace result is reported here yet.

## Which to choose

Pick the scheduler for how you run jobs, and add gpusched when deadlines, sizing or GPU-type choice are the hard part.

| Situation | Choose | Add gpusched? |
| --- | --- | --- |
| HPC cluster, batch jobs, existing Slurm, LSF or PBS | keep it | yes, to size and order deadline work: `--export slurm` |
| Kubernetes, several teams sharing GPUs with quotas | Kueue (on AWS: HyperPod task governance) | yes, upstream: `--export kueue` |
| Kubernetes, need backfill or job workflows | Volcano | for sizing and deadlines |
| Enterprise GPU platform with GPU sharing, UI and support | Run:ai (or the open-source KAI Scheduler) | for sizing and deadlines |
| Python-native distributed apps and serving | Ray | rarely |
| Burst to whichever cloud is cheapest | SkyPilot | rarely; SkyPilot already picks by price |
| A week of deadline-bound training, fine-tuning and evals on a fixed fleet | your scheduler | yes: this is the case it was built for |
| Mixed GPU generations at different prices | your scheduler | yes, to trade price against speed per job |
| Capacity planning: how many nodes meet every deadline? | none of the products answers this | yes: `--right-size` |

Do not use gpusched on its own to run a cluster: it does not preempt, recover from failures or enforce quotas while jobs run. Above about 2,000 workloads per plan, split the problem by pool (`--split pool`), team or time window.

## Sources

Vendor documentation, read through search excerpts on the date above; check the version you run.

- Slurm: [Scheduling configuration guide (backfill)](https://slurm.schedmd.com/sched_config.html), [GRES (GPU) scheduling](https://slurm.schedmd.com/gres.html), [sbatch man page](https://manpages.ubuntu.com/manpages/questing/man1/sbatch.1.html)
- IBM Spectrum LSF: [Job scheduling and dispatch](https://www.ibm.com/docs/SSWRJV_10.1.0/lsf_foundations/job_scheduling_dispatch_lsf.html), [GPU enhancements (10.1.0.7)](https://ibm.com/docs/SSWRJV_10.1.0/lsf_release_notes/lsf_relnotes_gpu10.1.0.7.html), [20 years of GPU support](https://community.ibm.com/community/user/blogs/bill-mcmillan1/2026/03/02/lsf-20-years-of-gpu-support)
- Altair PBS Professional: [Product page](https://altair.com/pbs-professional), [Optimizing GPU workloads](https://altair.com/blog/Optimizing-GPU-Workloads-for-AI-and-Machine-Learning)
- Kueue: [Fair sharing](https://kueue.sigs.k8s.io/docs/concepts/fair_sharing/), [Preemption](https://kueue.sigs.k8s.io/docs/concepts/preemption), [Topology-aware scheduling](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/), [Overview](https://kueue.sigs.k8s.io/docs/overview)
- Amazon SageMaker HyperPod: [Task governance](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-operate-console-ui-governance.html), [Launch announcement](https://aws.amazon.com/blogs/aws/maximize-accelerator-utilization-for-model-development-with-new-amazon-sagemaker-hyperpod-task-governance)
- Volcano: [Network-topology-aware scheduling](https://volcano.sh/en/docs/network_topology_aware_scheduling)
- Apache YuniKorn: [Core features](https://yunikorn.apache.org/docs/get_started/core_features)
- NVIDIA Run:ai and KAI Scheduler: [How the scheduler works](https://run-ai-docs.nvidia.com/self-hosted/platform-management/runai-scheduler/scheduling/how-the-scheduler-works), [Concepts and principles](https://run-ai-docs.nvidia.com/guides/platform-management/runai-scheduler/scheduling/concepts-and-principles), [KAI Scheduler open-sourced](https://developer.nvidia.com/blog/nvidia-open-sources-runai-scheduler-to-foster-community-collaboration/)
- Ray: [Placement groups](https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html), [Gang scheduling with RayJob and Kueue](https://docs.ray.io/en/latest/cluster/kubernetes/examples/rayjob-kueue-gang-scheduling.html)
- SkyPilot: [Overview](https://docs.skypilot.co/en/latest/overview.html), [Project page](https://sky.cs.berkeley.edu/project/skypilot/)
- gpusched: [planner-comparison.md](planner-comparison.md) (benchmark), `python -m gpusched.planner_bench` (reproduce it)
