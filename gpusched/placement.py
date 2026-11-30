"""Placement policies: which node(s) and GPUs a job's pods land on.

All functions are pure with respect to the Cluster: they work on a scratch copy of
the free-GPU sets and return a placement, or None if the request does not fit.
A placement is a list of (node_index, gpu_indices) tuples, one per pod.
"""
from __future__ import annotations

from typing import Iterable, Optional

from .model import Cluster, Job, NodeSpec

PLACEMENTS = {
    "best-fit (bin-pack)": "binpack",
    "first-fit": "firstfit",
    "spread (least-allocated)": "spread",
    "topology-aware bin-pack": "topology",
    "fragmentation gradient descent (FGD)": "fgd",
}

Placement = list[tuple[int, tuple]]


# What FGD assumes will be asked for when the cluster does not say (Cluster.demand).
DEFAULT_DEMAND = ((1, "", 0.25), (2, "", 0.25), (4, "", 0.25), (8, "", 0.25))


def demand_of(jobs: Iterable[Job]) -> tuple:
    """The target workload of FGD: (GPUs per pod, pool, popularity) over the pods of `jobs`."""
    count: dict = {}
    for j in jobs:
        count[(j.gpus_per_pod, j.pool)] = count.get((j.gpus_per_pod, j.pool), 0) + j.pods
    total = sum(count.values())
    return tuple((k, pool, c / total) for (k, pool), c in sorted(count.items()))


def fragmentation(spec: NodeSpec, free: int, demand: tuple) -> float:
    """F_n(M) of Weng et al., USENIX ATC'23, eqs. 1-3, for whole GPUs: the free GPUs of a node that a pod
    drawn from the workload is expected to be unable to use (all of them if it does not fit, else none)."""
    return free * sum(p for k, pool, p in demand if k > free or (pool and pool != spec.pool))


def _choose_gpus(spec: NodeSpec, free: set, k: int, topo_aware: bool) -> tuple:
    """Pick k GPUs from `free` on a node."""
    if not topo_aware:
        return tuple(sorted(free)[:k])
    by_domain = []
    for dom in spec.domains:
        avail = sorted(g for g in dom if g in free)
        if avail:
            by_domain.append(avail)
    # Best fit: the smallest NVLink domain that holds the whole pod.
    fitting = [d for d in by_domain if len(d) >= k]
    if fitting:
        best = min(fitting, key=lambda d: (len(d), d[0]))
        return tuple(best[:k])
    # Otherwise span as few domains as possible.
    chosen: list[int] = []
    for d in sorted(by_domain, key=lambda d: (-len(d), d[0])):
        chosen.extend(d[: k - len(chosen)])
        if len(chosen) == k:
            break
    return tuple(sorted(chosen))


def _domain_leftover(spec: NodeSpec, free: set, k: int) -> int:
    """Free GPUs left in the tightest NVLink domain that holds k GPUs (large if none does)."""
    left = [sum(1 for g in dom if g in free) - k for dom in spec.domains]
    fitting = [x for x in left if x >= 0]
    return min(fitting) if fitting else 1_000


def max_domain(spec: NodeSpec) -> int:
    return max(len(d) for d in spec.domains)


def _pick_node(
    specs: list[NodeSpec],
    free: list[set],
    k: int,
    policy: str,
    candidates: Iterable[int],
    used_nodes: list[int],
    demand: tuple = (),
) -> Optional[int]:
    options = [n for n in candidates if len(free[n]) >= k]
    if not options:
        return None
    if policy == "firstfit":
        return options[0]
    if policy == "binpack":
        return min(options, key=lambda n: (len(free[n]) - k, n))
    if policy == "spread":
        return min(options, key=lambda n: (-len(free[n]), n))
    if policy == "topology":
        racks = {specs[u].rack for u in used_nodes}

        def score(n: int):
            return (
                0 if n in used_nodes else 1,  # co-locate pods of one job
                0 if (not racks or specs[n].rack in racks) else 1,  # stay inside a rack
                _domain_leftover(specs[n], free[n], k),  # best fit at NVLink-domain level
                len(free[n]) - k,  # then bin-pack at node level
                n,
            )

        return min(options, key=score)
    if policy == "fgd":  # Algorithm 1 of Weng et al.: the node whose fragmentation grows least
        demand = demand or DEFAULT_DEMAND

        def growth(n: int):
            f = len(free[n])
            g = fragmentation(specs[n], f - k, demand) - fragmentation(specs[n], f, demand)
            return round(g, 9), f - k, n  # ties: best fit, then the lowest node

        return min(options, key=growth)
    raise ValueError(f"unknown placement policy {policy!r}")


def _place_pods(
    cluster: Cluster, k: int, pods: int, policy: str, free: list[set], candidates: list[int]
) -> Optional[Placement]:
    placement: Placement = []
    used_nodes: list[int] = []
    for _ in range(pods):
        n = _pick_node(cluster.specs, free, k, policy, candidates, used_nodes, cluster.demand)
        if n is None:
            return None
        gpus = _choose_gpus(cluster.specs[n], free[n], k, policy == "topology")
        free[n] = free[n] - set(gpus)  # copy on write: the sets may be the cluster's own
        placement.append((n, gpus))
        used_nodes.append(n)
    return placement


def place_pods(cluster: Cluster, gpus_per_pod: int, pods: int, policy: str, pool: str = "",
               nodes: tuple = ()) -> Optional[Placement]:
    """Place `pods` pods all-or-nothing, on nodes of `pool` if given and only on the named `nodes` if
    given. Returns None if any pod does not fit."""
    if cluster.free_total < gpus_per_pod * pods:
        return None  # fast exit: not enough free GPUs in the whole cluster
    if cluster.pod_capacity(gpus_per_pod, pool) < pods:
        return None  # not enough room for the pods anywhere: no policy can place them
    if pods == 1 and not nodes and policy in ("firstfit", "binpack", "spread") and hasattr(cluster, "best_node"):
        n = cluster.best_node(gpus_per_pod, policy, pool)  # indexed fast path, same choice as _pick_node
        if n is None:
            return None
        return [(n, _choose_gpus(cluster.specs[n], cluster.free_sets()[n], gpus_per_pod, False))]
    free_all = cluster.free_sets()
    all_nodes = [n for n, s in enumerate(cluster.specs)
                 if (not pool or s.pool == pool) and (not nodes or s.name in nodes)]
    if policy == "topology" and pods > 1:
        # Smallest topology domain that fits: try single racks first, tightest first.
        racks: dict[int, list[int]] = {}
        for n in all_nodes:
            racks.setdefault(cluster.specs[n].rack, []).append(n)
        need = gpus_per_pod * pods
        rack_order = sorted(
            (r for r, ns in racks.items() if sum(len(free_all[n]) for n in ns) >= need),
            key=lambda r: (sum(len(free_all[n]) for n in racks[r]), r),
        )
        for r in rack_order:
            p = _place_pods(cluster, gpus_per_pod, pods, policy, list(free_all), racks[r])
            if p is not None:
                return p
    return _place_pods(cluster, gpus_per_pod, pods, policy, list(free_all), all_nodes)


def place_job(cluster: Cluster, job: Job, policy: str, pods: Optional[int] = None) -> Optional[Placement]:
    return place_pods(cluster, job.gpus_per_pod, job.pods if pods is None else pods, policy, job.pool, job.nodes)


def can_ever_fit(cluster: Cluster, job: Job) -> bool:
    """Would the job fit on an empty cluster?"""
    empty = Cluster(cluster.specs)
    return place_pods(empty, job.gpus_per_pod, job.pods, "firstfit", job.pool, job.nodes) is not None


def domains_spanned(spec: NodeSpec, gpus: Iterable[int]) -> int:
    return len({spec.domain_of(g) for g in gpus})
