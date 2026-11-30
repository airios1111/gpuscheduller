"""Core data model: jobs, nodes, cluster topology."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

# Topology presets: how the GPUs inside one node are grouped into NVLink domains.
TOPOLOGIES = {
    "NVSwitch (all-to-all)": "nvswitch",
    "NVLink quads (2x4)": "quads",
    "NVLink pairs (4x2)": "pairs",
    "PCIe only (no NVLink)": "pcie",
}


@dataclass
class Job:
    """A training/inference job made of `pods` pods, each needing `gpus_per_pod` GPUs.

    Every pod must sit on a single node (as in Kubernetes). `est_duration` is the
    user's runtime estimate, used only by backfill; it defaults to the true duration.
    `after` lists job ids that must finish before this job is released into the queue;
    the simulator then moves its arrival to the later of its own arrival and the release.
    """

    id: str
    gpus_per_pod: int
    pods: int = 1
    duration: float = 60.0
    arrival: float = 0.0
    team: str = "default"
    est_duration: Optional[float] = None
    after: tuple = ()
    pool: str = ""  # run only on nodes of this pool ("" = any node)
    nodes: tuple = ()  # run only on these nodes, by name ("n3"); for jobs that are already running there

    def __post_init__(self) -> None:
        if self.gpus_per_pod < 1:
            raise ValueError(f"{self.id}: gpus_per_pod must be >= 1")
        if self.pods < 1:
            raise ValueError(f"{self.id}: pods must be >= 1")
        if self.duration <= 0:
            raise ValueError(f"{self.id}: duration must be > 0")
        if self.arrival < 0:
            raise ValueError(f"{self.id}: arrival must be >= 0")

    @property
    def total_gpus(self) -> int:
        return self.gpus_per_pod * self.pods

    @property
    def estimate(self) -> float:
        return self.est_duration if self.est_duration is not None else self.duration

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["est_duration"] is None:
            del d["est_duration"]
        if not d["after"]:
            del d["after"]
        else:
            d["after"] = list(d["after"])
        if not d["pool"]:
            del d["pool"]
        if not d["nodes"]:
            del d["nodes"]
        else:
            d["nodes"] = list(d["nodes"])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Job":
        return cls(
            id=str(d["id"]),
            gpus_per_pod=int(d["gpus_per_pod"]),
            pods=int(d.get("pods", 1)),
            duration=float(d.get("duration", 60.0)),
            arrival=float(d.get("arrival", 0.0)),
            team=str(d.get("team", "default")),
            est_duration=(float(d["est_duration"]) if d.get("est_duration") is not None else None),
            after=tuple(str(x) for x in d.get("after", ()) or ()),
            pool=str(d.get("pool", "") or ""),
            nodes=tuple(str(x) for x in d.get("nodes", ()) or ()),
        )


@dataclass(frozen=True)
class NodeSpec:
    name: str
    gpus: int
    domains: tuple  # tuple of tuples of GPU indices sharing an NVLink domain
    rack: int
    pool: str = ""  # the node pool (GPU type) this node belongs to

    def domain_of(self, gpu: int) -> int:
        for i, dom in enumerate(self.domains):
            if gpu in dom:
                return i
        raise ValueError(gpu)


def make_domains(gpus: int, topology: str) -> tuple:
    size = {"nvswitch": gpus, "quads": 4, "pairs": 2, "pcie": 1}[topology]
    size = max(1, min(size, gpus))
    return tuple(tuple(range(s, min(s + size, gpus))) for s in range(0, gpus, size))


@dataclass(frozen=True)
class PoolConfig:
    """A group of identical nodes (one GPU type) inside a mixed cluster."""

    name: str
    nodes: int
    gpus_per_node: int = 8
    topology: str = "nvswitch"
    nodes_per_rack: int = 4

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a pool needs a name")
        if self.nodes < 1 or self.gpus_per_node < 1 or self.nodes_per_rack < 1:
            raise ValueError(f"pool {self.name}: nodes, gpus_per_node and nodes_per_rack must be >= 1")
        if self.topology not in TOPOLOGIES.values():
            raise ValueError(f"pool {self.name}: unknown topology {self.topology!r}")


@dataclass(frozen=True)
class ClusterConfig:
    """A uniform cluster (nodes x gpus_per_node), or, when `pools` is given, a mixed cluster made
    of several pools; nodes and gpus_per_node then describe the first pool."""

    nodes: int = 2
    gpus_per_node: int = 8
    topology: str = "nvswitch"
    nodes_per_rack: int = 4
    pools: tuple = ()  # tuple of PoolConfig

    def __post_init__(self) -> None:
        if self.nodes < 1 or self.gpus_per_node < 1 or self.nodes_per_rack < 1:
            raise ValueError("nodes, gpus_per_node and nodes_per_rack must be >= 1")
        if self.topology not in TOPOLOGIES.values():
            raise ValueError(f"unknown topology {self.topology!r}")
        names = [p.name for p in self.pools]
        if len(names) != len(set(names)):
            raise ValueError("pool names must be unique")

    @property
    def total_gpus(self) -> int:
        if self.pools:
            return sum(p.nodes * p.gpus_per_node for p in self.pools)
        return self.nodes * self.gpus_per_node


class Cluster:
    """Mutable allocation state: owner[node][gpu] = job id or None."""

    demand: tuple = ()  # the workload FGD placement plans for: see placement.demand_of

    def __init__(self, specs: list[NodeSpec], owner: Optional[list[list]] = None):
        self.specs = specs
        self.owner = owner if owner is not None else [[None] * s.gpus for s in specs]

    @classmethod
    def build(cls, cfg: ClusterConfig) -> "Cluster":
        if not cfg.pools:
            domains = make_domains(cfg.gpus_per_node, cfg.topology)
            specs = [
                NodeSpec(f"n{i}", cfg.gpus_per_node, domains, i // cfg.nodes_per_rack)
                for i in range(cfg.nodes)
            ]
            return cls(specs)
        specs, rack0 = [], 0
        for p in cfg.pools:  # pools never share a rack
            domains = make_domains(p.gpus_per_node, p.topology)
            for i in range(p.nodes):
                specs.append(NodeSpec(f"n{len(specs)}", p.gpus_per_node, domains, rack0 + i // p.nodes_per_rack, p.name))
            rack0 += -(-p.nodes // p.nodes_per_rack)
        return cls(specs)

    def clone(self) -> "Cluster":
        c = Cluster(self.specs, [row[:] for row in self.owner])
        c.demand = self.demand
        return c

    # --- queries -------------------------------------------------------
    @property
    def total_gpus(self) -> int:
        return sum(s.gpus for s in self.specs)

    def free_gpus(self, node: int) -> list[int]:
        return [g for g, o in enumerate(self.owner[node]) if o is None]

    def free_count(self, node: int) -> int:
        return sum(1 for o in self.owner[node] if o is None)

    def free_sets(self) -> list:
        """Free GPU indices per node. Callers must treat the sets as read-only (copy before changing)."""
        return [set(self.free_gpus(n)) for n in range(len(self.specs))]

    def pod_capacity(self, gpus_per_pod: int, pool: str = "") -> int:
        """How many pods of `gpus_per_pod` GPUs fit right now (each inside one node of `pool`, if given)."""
        return sum(self.free_count(n) // gpus_per_pod for n, s in enumerate(self.specs) if not pool or s.pool == pool)

    @property
    def free_total(self) -> int:
        return sum(self.free_count(n) for n in range(len(self.specs)))

    @property
    def used_total(self) -> int:
        return self.total_gpus - self.free_total

    def stranded_free(self) -> int:
        """Free GPUs sitting on partially used nodes (unusable for whole-node jobs)."""
        total = 0
        for n, spec in enumerate(self.specs):
            f = self.free_count(n)
            if 0 < f < spec.gpus:
                total += f
        return total

    def snapshot(self) -> tuple:
        return tuple(tuple(row) for row in self.owner)

    # --- mutation ------------------------------------------------------
    def allocate(self, job_id: str, placement: list[tuple[int, tuple]]) -> None:
        for node, gpus in placement:
            for g in gpus:
                if self.owner[node][g] is not None:
                    raise RuntimeError(f"GPU n{node}/{g} already held by {self.owner[node][g]}")
        for node, gpus in placement:
            for g in gpus:
                self.owner[node][g] = job_id

    def release(self, job_id: str) -> int:
        freed = 0
        for row in self.owner:
            for g, o in enumerate(row):
                if o == job_id:
                    row[g] = None
                    freed += 1
        return freed


class IndexedCluster(Cluster):
    """A Cluster that keeps its free GPUs and each job's GPUs indexed, so placement and release do not
    rescan every GPU. Used by the simulator; change it only through allocate() and release()."""

    def __init__(self, specs: list[NodeSpec], owner: Optional[list[list]] = None):
        super().__init__(specs, owner)
        self._free = [{g for g, o in enumerate(row) if o is None} for row in self.owner]
        self._held: dict = {}
        for n, row in enumerate(self.owner):
            for g, o in enumerate(row):
                if o is not None:
                    self._held.setdefault(o, []).append((n, g))
        self._free_total = sum(len(f) for f in self._free)
        # For each pool ("" = the whole cluster): free GPU count -> the nodes with that many free GPUs.
        # Capacity and single-pod placement then cost O(GPUs per node), not O(nodes).
        self._buckets: dict = {}
        for n, s in enumerate(self.specs):
            for p in {"", s.pool}:
                self._buckets.setdefault(p, {}).setdefault(len(self._free[n]), set()).add(n)

    def _move(self, node: int, before: int, after: int) -> None:
        for p in {"", self.specs[node].pool}:
            b = self._buckets[p]
            b[before].discard(node)
            b.setdefault(after, set()).add(node)

    def pod_capacity(self, gpus_per_pod: int, pool: str = "") -> int:
        b = self._buckets.get(pool)
        if b is None:
            return 0
        return sum(len(ns) * (f // gpus_per_pod) for f, ns in b.items() if f >= gpus_per_pod)

    def best_node(self, k: int, policy: str, pool: str = "") -> Optional[int]:
        """The node a single k-GPU pod goes to under first-fit, best-fit (binpack) or spread,
        exactly as placement._pick_node chooses it (ties: the lowest node index)."""
        b = self._buckets.get(pool)
        if not b:
            return None
        sizes = [f for f, ns in b.items() if f >= k and ns]
        if not sizes:
            return None
        if policy == "firstfit":
            return min(min(b[f]) for f in sizes)
        if policy == "binpack":
            return min(b[min(sizes)])
        if policy == "spread":
            return min(b[max(sizes)])
        raise ValueError(policy)

    def clone(self) -> "IndexedCluster":
        c = IndexedCluster.__new__(IndexedCluster)
        c.specs, c.demand = self.specs, self.demand
        c.owner = [row[:] for row in self.owner]
        c._free = [set(f) for f in self._free]
        c._held = {k: list(v) for k, v in self._held.items()}
        c._free_total = self._free_total
        c._buckets = {p: {f: set(ns) for f, ns in b.items()} for p, b in self._buckets.items()}
        return c

    def free_gpus(self, node: int) -> list[int]:
        return sorted(self._free[node])

    def free_count(self, node: int) -> int:
        return len(self._free[node])

    def free_sets(self) -> list:
        return list(self._free)  # shared, read-only for callers

    @property
    def free_total(self) -> int:
        return self._free_total

    def allocate(self, job_id: str, placement: list[tuple[int, tuple]]) -> None:
        super().allocate(job_id, placement)
        cells = self._held.setdefault(job_id, [])
        for node, gpus in placement:
            before = len(self._free[node])
            self._free[node].difference_update(gpus)
            self._move(node, before, len(self._free[node]))
            self._free_total -= len(gpus)
            cells.extend((node, g) for g in gpus)

    def release(self, job_id: str) -> int:
        cells = self._held.pop(job_id, [])
        by_node: dict = {}
        for n, g in cells:
            if self.owner[n][g] == job_id:
                self.owner[n][g] = None
                by_node.setdefault(n, []).append(g)
        for n, gs in by_node.items():  # one bucket move per node, not per GPU
            before = len(self._free[n])
            self._free[n].update(gs)
            self._move(n, before, len(self._free[n]))
        self._free_total += len(cells)
        return len(cells)
