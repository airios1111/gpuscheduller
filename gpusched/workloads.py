"""Workload presets (mirroring the lab recipes), a random generator, and JSON I/O."""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field

from .model import ClusterConfig, Job
from .simulator import SchedulerConfig


@dataclass
class Scenario:
    name: str
    description: str
    cluster: ClusterConfig
    jobs: list
    sched: SchedulerConfig = field(default_factory=SchedulerConfig)


def fragmentation() -> Scenario:
    jobs = [Job(f"train-{i}", 2, 1, duration=100, arrival=0) for i in range(1, 5)]
    jobs.append(Job("big", 6, 1, duration=50, arrival=1))
    return Scenario(
        "Recipe 2/3: fragmentation (spread vs bin-pack)",
        "Four 2-GPU pods on 2x8-GPU nodes, then a 6-GPU pod. With spread placement the small "
        "pods land two per node, leaving 4+4 free and 'big' Pending even though 8 GPUs are free. "
        "Bin-packing fills one node and 'big' starts at once. Try both placements.",
        ClusterConfig(nodes=2, gpus_per_node=8),
        jobs,
        SchedulerConfig(placement="spread"),
    )


def quota_gang() -> Scenario:
    jobs = [Job(f"ddp-{i}", 4, 2, duration=60, arrival=0, team="team-a") for i in range(1, 4)]
    return Scenario(
        "Recipe 4: Kueue quota + all-or-nothing admission",
        "Team quota of 8 GPUs, three jobs of 2 pods x 4 GPUs. One job is admitted at a time; "
        "the others wait whole instead of starting half their pods.",
        ClusterConfig(nodes=2, gpus_per_node=8),
        jobs,
        SchedulerConfig(quotas={"team-a": 8}, borrowing=False),
    )


def gang_deadlock() -> Scenario:
    jobs = [
        Job("ddp-A", 2, 4, duration=50, arrival=0),
        Job("ddp-B", 2, 4, duration=50, arrival=0),
    ]
    return Scenario(
        "Gang scheduling vs partial-allocation deadlock",
        "Two distributed jobs each need 4 pods x 2 GPUs on one 8-GPU node. Without gang "
        "scheduling the pods are placed round-robin, each job holds half the GPUs and both "
        "wait forever. Turn gang scheduling on and they run one after the other.",
        ClusterConfig(nodes=1, gpus_per_node=8),
        jobs,
        SchedulerConfig(gang=False),
    )


def backfill() -> Scenario:
    jobs = [
        Job("long-6", 6, 1, duration=100, arrival=0),
        Job("full-8", 8, 1, duration=50, arrival=1),
        Job("short-2", 2, 1, duration=40, arrival=2),
        Job("long-2", 2, 1, duration=200, arrival=3),
    ]
    return Scenario(
        "EASY backfill",
        "full-8 waits for long-6 to finish at t=100. EASY backfill runs short-2 in the gap because "
        "it ends before t=100, but holds back long-2, which would delay full-8. Greedy runs both "
        "and full-8 waits until t=242; strict FIFO runs neither early.",
        ClusterConfig(nodes=1, gpus_per_node=8),
        jobs,
        SchedulerConfig(blocking="backfill"),
    )


def topology() -> Scenario:
    rng = random.Random(7)
    jobs = []
    t = 0.0
    for i in range(24):
        size = rng.choice([1, 2, 2, 3, 4, 4, 8, 16])
        pods, gpp = (size // 8, 8) if size > 8 else (1, size)
        jobs.append(Job(f"j{i:02d}", gpp, pods, duration=round(rng.uniform(20, 120)), arrival=round(t, 1)))
        t += rng.expovariate(1 / 6)
    return Scenario(
        "Topology: NVLink quads, 2 racks",
        "4 nodes of 8 GPUs wired as two NVLink quads, 2 nodes per rack. Compare 'topology-aware' "
        "with plain bin-pack on 'Pods split across NVLink domains' and multi-rack runs.",
        ClusterConfig(nodes=4, gpus_per_node=8, topology="quads", nodes_per_rack=2),
        jobs,
        SchedulerConfig(placement="topology"),
    )


def multi_tenant() -> Scenario:
    jobs = generate(seed=11, n_jobs=40, mean_interarrival=4, mean_duration=60,
                    teams=("team-a", "team-b", "team-c"), max_gpus=32, gpus_per_node=8)
    return Scenario(
        "Multi-tenant quotas with borrowing and preemption",
        "Three teams with 8/8/16 GPU quotas on 4x8 GPUs. Borrowing lends idle quota; preemption "
        "reclaims it when the owner needs it back. Toggle borrowing/preemption and compare.",
        ClusterConfig(nodes=4, gpus_per_node=8),
        jobs,
        SchedulerConfig(order="fair", blocking="backfill",
                        quotas={"team-a": 8, "team-b": 8, "team-c": 16}, borrowing=True, preemption=True),
    )


def random_mix() -> Scenario:
    return Scenario(
        "Random training mix (8 nodes)",
        "60 jobs from 1 to 32 GPUs with Poisson arrivals on 8 x 8 GPUs. Use the Compare tab to "
        "rank every placement / queue combination.",
        ClusterConfig(nodes=8, gpus_per_node=8, nodes_per_rack=4),
        generate(seed=1, n_jobs=60, mean_interarrival=3, mean_duration=60, max_gpus=32, gpus_per_node=8),
    )


def generate(
    seed: int = 0,
    n_jobs: int = 50,
    mean_interarrival: float = 3.0,
    mean_duration: float = 60.0,
    teams: tuple = ("team-a", "team-b"),
    max_gpus: int = 32,
    gpus_per_node: int = 8,
    estimate_error: float = 0.0,
) -> list[Job]:
    """Random training jobs. Sizes are powers of two; jobs bigger than a node become
    multi-pod gang jobs of whole nodes. `estimate_error` adds +/- noise to runtime estimates."""
    rng = random.Random(seed)
    sizes = [s for s in (1, 2, 4, 8, 16, 32, 64) if s <= max_gpus]
    weights = [0.3, 0.2, 0.2, 0.15, 0.08, 0.05, 0.02][: len(sizes)]
    jobs = []
    t = 0.0
    for i in range(n_jobs):
        size = rng.choices(sizes, weights)[0]
        if size > gpus_per_node:
            pods, gpp = math.ceil(size / gpus_per_node), gpus_per_node
        else:
            pods, gpp = 1, size
        dur = max(1.0, round(rng.lognormvariate(math.log(mean_duration), 0.7), 1))
        est = None
        if estimate_error > 0:
            est = max(1.0, round(dur * rng.uniform(1 - estimate_error, 1 + estimate_error), 1))
        jobs.append(Job(f"job-{i:03d}", gpp, pods, duration=dur, arrival=round(t, 1),
                        team=rng.choice(teams), est_duration=est))
        t += rng.expovariate(1 / mean_interarrival) if mean_interarrival > 0 else 0
    return jobs


def save_jobs(path: str, jobs: list[Job]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"jobs": [j.to_dict() for j in jobs]}, f, indent=2)


def load_jobs(path: str) -> list[Job]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    items = data["jobs"] if isinstance(data, dict) else data
    return [Job.from_dict(d) for d in items]


PRESETS = {s().name: s for s in (fragmentation, quota_gang, gang_deadlock, backfill, topology, multi_tenant, random_mix)}
