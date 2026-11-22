"""MIG slice packing with valid start-position constraints (A100/H100 geometry).

A MIG-capable GPU has 8 memory slices and 7 compute slices. Each profile occupies a
contiguous run of memory slices and may only start at certain offsets, so packing
instances onto GPUs is a constrained bin-packing problem.
"""
from __future__ import annotations

from dataclasses import dataclass, field

MEM_SLOTS = 8
COMPUTE_SLOTS = 7


@dataclass(frozen=True)
class MigProfile:
    name: str
    compute: int
    mem_slots: int
    starts: tuple


def _profiles(mem_per_slot: int) -> dict:
    m = mem_per_slot
    return {
        p.name: p
        for p in (
            MigProfile(f"7g.{8 * m}gb", 7, 8, (0,)),
            MigProfile(f"4g.{4 * m}gb", 4, 4, (0,)),
            MigProfile(f"3g.{4 * m}gb", 3, 4, (0, 4)),
            MigProfile(f"2g.{2 * m}gb", 2, 2, (0, 2, 4)),
            MigProfile(f"1g.{m}gb", 1, 1, tuple(range(7))),
        )
    }


GPU_MODELS = {
    "A100 / H100 80GB": _profiles(10),
    "A100 40GB": _profiles(5),
}


@dataclass
class MigGpu:
    index: int
    instances: list = field(default_factory=list)  # (profile, start, label)

    def mem_used(self) -> set:
        used = set()
        for p, s, _ in self.instances:
            used.update(range(s, s + p.mem_slots))
        return used

    def compute_used(self) -> int:
        return sum(p.compute for p, _, _ in self.instances)

    def can_place(self, p: MigProfile, start: int) -> bool:
        if self.compute_used() + p.compute > COMPUTE_SLOTS:
            return False
        if start + p.mem_slots > MEM_SLOTS:
            return False
        return not (set(range(start, start + p.mem_slots)) & self.mem_used())

    def first_start(self, p: MigProfile):
        return next((s for s in p.starts if self.can_place(p, s)), None)


@dataclass
class MigPlan:
    gpus: list
    unplaced: list  # (profile name, label)

    @property
    def gpus_used(self) -> int:
        return sum(1 for g in self.gpus if g.instances)


def pack(requests: dict, model: str = "A100 / H100 80GB", max_gpus: int = 8) -> MigPlan:
    """First-fit decreasing: largest instances first, each at the first GPU and the first
    valid start offset where it fits. `requests` maps profile name -> count."""
    profiles = GPU_MODELS[model]
    items = []
    for name, count in requests.items():
        if name not in profiles:
            raise ValueError(f"unknown profile {name!r} for {model}")
        for i in range(int(count)):
            items.append((profiles[name], f"{name}#{i + 1}"))
    items.sort(key=lambda it: (-it[0].mem_slots, -it[0].compute))

    gpus = [MigGpu(i) for i in range(max_gpus)]
    unplaced = []
    for p, label in items:
        for g in gpus:
            s = g.first_start(p)
            if s is not None:
                g.instances.append((p, s, label))
                break
        else:
            unplaced.append((p.name, label))
    return MigPlan(gpus, unplaced)
