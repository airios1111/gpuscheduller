"""Allocation algorithms used by the class agents.

Queue policies decide *who goes next*; placement policies decide *where*; the
lookahead optimizer decides *which subset of the queue* to start together.

Queue policies
--------------
- priority  Priority with aging: priority + aging x minutes waited (classic, starvation-free).
- fifo      First come, first served.
- srpt      Shortest remaining GPU-time first (estimate x GPUs). Minimises mean wait if
            estimates are good; can starve big jobs.
- tiresias  2D-LAS from Tiresias (Gu et al., NSDI'19): jobs are bucketed by *attained
            service* (GPU-seconds already received); least-attained bucket first, FIFO
            inside a bucket, starving jobs promoted. Needs no runtime estimates.
- themis    Finish-time fairness from Themis (Mahajan et al., NSDI'20): rho =
            (time in system + remaining) / ideal runtime; the most unfairly treated job
            (highest rho) goes first.

Placement policies
------------------
best-fit, first-fit, spread, topology-aware (see gpusched/placement.py).

Lookahead optimizer
-------------------
Branch-and-bound over a window of the queue. It searches every subset of the window
(exactly, pruned by a fractional-knapsack bound) for the set of jobs to start that maximises  sum(GPUs_j x (1 + order_weight x (K - rank_j)))
subject to node capacities and the class's GPU budget. Pods are put on nodes by
best-fit inside the search (co-locating a job's pods first). order_weight = 0 means pure
packing (maximum GPUs started); larger values stay closer to queue order. It is an
anytime search: it stops after `max_expansions` nodes and returns the best found.
"""
from __future__ import annotations

from typing import Optional

from ..model import Cluster
from ..placement import _choose_gpus, place_pods
from .jobs import LiveJob

QUEUE_POLICIES = {
    "Priority + aging": "priority",
    "FIFO": "fifo",
    "SRPT (shortest remaining GPU-time)": "srpt",
    "Tiresias 2D-LAS (no estimates needed)": "tiresias",
    "Themis finish-time fairness": "themis",
}

TIRESIAS_THRESHOLDS = (3600.0, 36000.0)  # GPU-seconds: <1 GPU-h, <10 GPU-h, more
TIRESIAS_STARVE = 3600.0  # promote to the top bucket after waiting this long


def eff_priority(job: LiveJob, now: float, aging: float) -> float:
    return job.priority + aging * job.wait(now) / 60.0


def tiresias_level(job: LiveJob, now: float) -> int:
    if job.wait(now) >= TIRESIAS_STARVE:
        return 0
    for i, t in enumerate(TIRESIAS_THRESHOLDS):
        if job.attained < t:
            return i
    return len(TIRESIAS_THRESHOLDS)


def themis_rho(job: LiveJob, now: float) -> float:
    ideal = max(1.0, job.estimate)
    return (now - job.submit + job.est_remaining) / ideal


def order_queue(jobs: list[LiveJob], policy: str, now: float, aging: float) -> list[LiveJob]:
    if policy == "fifo":
        key = lambda j: (j.submit, j.id)
    elif policy == "srpt":
        key = lambda j: (j.est_remaining * j.total_gpus, j.submit)
    elif policy == "tiresias":
        key = lambda j: (tiresias_level(j, now), j.queued_since, j.id)
    elif policy == "themis":
        key = lambda j: (-themis_rho(j, now), j.submit)
    else:  # priority + aging
        key = lambda j: (-eff_priority(j, now, aging), j.submit, j.id)
    return sorted(jobs, key=key)


def place(view: Cluster, job: LiveJob, policy: str) -> Optional[list]:
    return place_pods(view, job.gpus_per_pod, job.pods, policy)


def optimize_batch(view: Cluster, window: list[LiveJob], budget: int, order_weight: float = 1.0,
                   max_expansions: int = 20000, topo: bool = True) -> list[tuple[LiveJob, list]]:
    """Branch-and-bound subset + pod-to-node assignment. Returns [(job, placement)]."""
    k = len(window)
    if k == 0 or budget <= 0:
        return []
    free = [view.free_count(n) for n in range(len(view.specs))]
    values = [j.total_gpus * (1.0 + order_weight * (k - r)) for r, j in enumerate(window)]
    best = {"val": 0.0, "sol": []}
    expansions = [0]

    def bound(i: int, cap: int) -> float:
        # Fractional knapsack in rank order (value density decreases with rank).
        total = 0.0
        for r in range(i, k):
            g = window[r].total_gpus
            if g <= cap:
                total += values[r]
                cap -= g
            else:
                total += values[r] * cap / g
                break
        return total

    def assign(job: LiveJob):
        """Best-fit node for each pod, or None. Pods of one job may share a node."""
        nodes, taken = [], []
        for _ in range(job.pods):
            cands = [n for n in range(len(free)) if free[n] >= job.gpus_per_pod]
            if not cands:
                for n in taken:
                    free[n] += job.gpus_per_pod
                return None
            n = min(cands, key=lambda n: (n not in nodes, free[n] - job.gpus_per_pod, n))
            free[n] -= job.gpus_per_pod
            taken.append(n)
            nodes.append(n)
        for n in taken:
            free[n] += job.gpus_per_pod
        return nodes

    def dfs(i: int, cap: int, val: float, sol: list):
        expansions[0] += 1
        if val > best["val"]:
            best["val"], best["sol"] = val, list(sol)
        if i == k or expansions[0] > max_expansions:
            return
        if val + bound(i, min(cap, sum(free))) <= best["val"] + 1e-9:
            return
        job = window[i]
        nodes = assign(job) if job.total_gpus <= cap else None
        if nodes is not None:  # branch 1: start this job
            for n in nodes:
                free[n] -= job.gpus_per_pod
            sol.append((job, nodes))
            dfs(i + 1, cap - job.total_gpus, val + values[i], sol)
            sol.pop()
            for n in nodes:
                free[n] += job.gpus_per_pod
        dfs(i + 1, cap, val, sol)  # branch 2: skip it

    dfs(0, budget, 0.0, [])

    # Turn node choices into concrete GPUs (topology-aware inside each node).
    free_sets = [set(view.free_gpus(n)) for n in range(len(view.specs))]
    result = []
    for job, nodes in best["sol"]:
        placement = []
        for n in nodes:
            gpus = _choose_gpus(view.specs[n], free_sets[n], job.gpus_per_pod, topo)
            free_sets[n].difference_update(gpus)
            placement.append((n, gpus))
        result.append((job, placement))
    return result
