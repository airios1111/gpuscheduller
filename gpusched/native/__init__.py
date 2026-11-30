"""Compiled planner engines: the cluster simulator in C++ (all CPU cores) and in CUDA (one GPU thread
per candidate plan).

    python -m gpusched.native build            # CPU engine, needs g++ or clang++ (C++17)
    python -m gpusched.native build --cuda     # CUDA engine, needs nvcc
    python -m gpusched.native info             # which engines are usable here
    python -m gpusched.native bench SPEC.json  # candidates per second, and a check against Python

    gpuplan SPEC.json --engine native          # the same plan as --engine python, sooner
    gpuplan SPEC.json --engine cuda            # a batched search: many local searches at once

Both engines compile the same source, plansim.h, which returns exactly the start and end times of
gpusched.simulator. Scores are still computed by planner.evaluate, and the chosen plan is always
replayed in Python under the independent verifier. Libraries go to $GPUSCHED_NATIVE_DIR (default
~/.cache/gpusched); they are keyed by the source, so editing it or upgrading means building again.
Team quotas are not supported: such descriptions raise Unsupported, and `auto` uses Python.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import math
import os
import random
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Optional

from ..model import Cluster

HERE = os.path.dirname(os.path.abspath(__file__))
PLACEMENT = {"binpack": 0, "topology": 1, "spread": 2, "firstfit": 3}
BLOCKING = {"backfill": 0, "skip": 1, "strict": 2}
SOURCES = {"native": "plansim_cpu.cpp", "cuda": "plansim_cuda.cu"}
ENGINES = ("python", "native", "cuda", "auto")
ABI = 2
DEFAULT_CHAINS = {"native": 0, "cuda": 256}


class Unsupported(ValueError):
    """The description uses something the compiled simulator does not model."""


class EngineError(RuntimeError):
    """The engine is not built here, or it failed."""


# --------------------------------------------------------------------------- building
def library_path(kind: str) -> str:
    h = hashlib.sha256()
    for name in ("plansim.h", SOURCES[kind]):
        with open(os.path.join(HERE, name), "rb") as f:
            h.update(f.read().replace(b"\r\n", b"\n"))
    ext = {"win32": "dll", "darwin": "dylib"}.get(sys.platform, "so")
    base = os.environ.get("GPUSCHED_NATIVE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "gpusched")
    return os.path.join(base, f"plansim-{kind}-{h.hexdigest()[:12]}.{ext}")


def build_command(kind: str, out: str) -> list:
    src = os.path.join(HERE, SOURCES[kind])
    if kind == "cuda":
        nvcc = shutil.which("nvcc")
        if not nvcc:
            raise EngineError("nvcc not found: install the CUDA toolkit")
        arch = os.environ.get("GPUSCHED_CUDA_ARCH", "native")
        return [nvcc, "-O3", "-std=c++17", "-shared", "-fmad=false", f"-arch={arch}", src, "-o", out] + (
            [] if sys.platform == "win32" else ["-Xcompiler", "-fPIC"])
    cxx = os.environ.get("CXX") or next((c for c in ("g++", "clang++") if shutil.which(c)), None)
    if not cxx:
        raise EngineError("no C++ compiler found: install g++ or clang++")
    # No FMA contraction: results must equal Python's to the last bit.
    return [cxx, "-O3", "-std=c++17", "-ffp-contract=off", "-shared", src, "-o", out] + (
        ["-static"] if sys.platform == "win32" else ["-fPIC", "-pthread"])


def build(kind: str = "native") -> str:
    out = library_path(kind)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    root, ext = os.path.splitext(out)
    tmp = f"{root}.tmp{os.getpid()}{ext}"  # a name that still ends in .so/.dll, which nvcc insists on
    try:
        r = subprocess.run(build_command(kind, tmp), capture_output=True, text=True)
        if r.returncode != 0:
            raise EngineError(f"building the {kind} engine failed:\n{r.stdout}{r.stderr}")
        if not os.path.exists(out):
            os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return out


def available(kind: str) -> bool:
    return os.path.exists(library_path(kind))


# --------------------------------------------------------------------------- the engine
_I32 = ("node_gpus", "node_dom", "node_rack", "node_pool", "w_shape", "w_slot", "w_dep")
_COUNTS = ("n_nodes", "n_workloads", "n_shapes", "n_bursts", "n_pins", "n_deps", "n_jobs", "n_pods", "n_down",
           "n_order", "n_fixed", "objective")
_PI, _PD = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double)


class _Problem(ctypes.Structure):  # the layout of plansim::Problem
    _fields_ = ([(n, ctypes.c_int32) for n in _COUNTS] + [(n, _PI) for n in _I32] + [("w_submit", _PD)]
                + [(n, _PI) for n in ("s_gpp", "s_pods", "s_replicas", "s_pool", "s_pin", "s_burst")]
                + [("s_hours", _PD), ("pins", _PI), ("b_start", _PD), ("b_hours", _PD)]
                + [(n, _PI) for n in ("b_extra", "deps", "slot_pod", "fixed", "down", "w_service")]
                + [(n, _PD) for n in ("w_priority", "w_deadline", "s_spend")]
                + [("service_hours", ctypes.c_double)])


def _ints(v):
    return (ctypes.c_int32 * max(1, len(v)))(*v)


def _doubles(v):
    return (ctypes.c_double * max(1, len(v)))(*v)


class Engine:
    """Evaluates candidate plans for one PlanSpec with a compiled library."""

    def __init__(self, spec, kind: str = "native", threads: Optional[int] = None):
        from .. import planner as P

        self.P, self.spec, self.kind = P, spec, kind
        self.threads = threads or os.cpu_count() or 1
        self.problem = self._encode()
        path = library_path(kind)
        if not os.path.exists(path):
            flag = " --cuda" if kind == "cuda" else ""
            raise EngineError(f"the {kind} engine is not built: run python -m gpusched.native build{flag}")
        try:
            lib = ctypes.CDLL(path)
        except OSError as e:
            raise EngineError(f"cannot load the {kind} engine: {e}") from None
        if lib.ps_abi() != ABI:
            raise EngineError(f"the {kind} engine was built for another version: build it again")
        self._run = lib.ps_run
        self._run.restype = ctypes.c_int
        self._run.argtypes = [ctypes.POINTER(_Problem), ctypes.c_int, _PI, _PI, _PI, _PI, _PD, _PD, _PD,
                              ctypes.c_int]

    def _encode(self) -> _Problem:
        P, spec = self.P, self.spec
        if spec.quotas:
            raise Unsupported("team quotas need the Python engine")
        nodes = Cluster.build(spec.cluster).specs
        if max(s.gpus for s in nodes) > 64:
            raise Unsupported("more than 64 GPUs per node need the Python engine")
        index = {s.name: n for n, s in enumerate(nodes)}
        pools = {name: k for k, name in enumerate(sorted({s.pool for s in nodes if s.pool}))}
        W = spec.workloads
        windex = {w.name: i for i, w in enumerate(W)}
        a: dict = {k: [] for k in ("s_gpp", "s_pods", "s_replicas", "s_pool", "s_hours", "pins", "b_start", "b_hours",
                                   "b_extra", "deps", "slot_pod", "s_spend")}
        a.update(w_shape=[0], w_slot=[0], w_dep=[0], s_pin=[0], s_burst=[0])
        arena, money = 0, bool(spec.pools and spec.priced)
        for w in W:
            slots = pods = 0
            for s in w.shapes:
                a["s_gpp"].append(s.gpus_per_pod)
                a["s_pods"].append(s.pods)
                a["s_replicas"].append(s.replicas)
                a["s_pool"].append(pools.get(s.pool, len(pools)) if s.pool else -1)
                a["s_hours"].append(s.hours or P.SERVICE_HOURS)
                a["s_spend"].append(s.gpu_hours * (spec.price(s.pool) if money else 1.0))
                if s.label != "resize":  # a resized job is restarted wherever it fits
                    a["pins"] += [index.get(n, -1) for n in w.nodes]
                a["s_pin"].append(len(a["pins"]))
                for start, hrs, extra in s.bursts:
                    a["b_start"].append(start)
                    a["b_hours"].append(hrs)
                    a["b_extra"].append(extra)
                a["s_burst"].append(len(a["b_start"]))
                slots = max(slots, s.replicas + sum(b[2] for b in s.bursts))
                pods = max(pods, s.pods)
            for _ in range(slots):
                a["slot_pod"].append(arena)
                arena += pods
            a["w_shape"].append(len(a["s_gpp"]))
            a["w_slot"].append(len(a["slot_pod"]))
            a["deps"] += [windex[d] for d in dict.fromkeys(w.after)]
            a["w_dep"].append(len(a["deps"]))
        for _ in spec.down_nodes:
            a["slot_pod"].append(arena)
            arena += 1
        a["w_service"] = [int(w.service) for w in W]
        a["w_priority"] = [w.priority for w in W]
        a["w_deadline"] = [math.nan if w.deadline_h is None else w.deadline_h for w in W]
        a["w_submit"] = [w.submit_h for w in W]
        a["fixed"] = [i for i, w in enumerate(W) if w.service] + [i for i, w in enumerate(W) if w.running]
        a["down"] = [index[n] for n in spec.down_nodes]
        a["node_gpus"] = [s.gpus for s in nodes]
        a["node_dom"] = [len(s.domains[0]) for s in nodes]
        a["node_rack"] = [s.rack for s in nodes]
        a["node_pool"] = [pools.get(s.pool, -1) for s in nodes]
        self.n_w, self.n_jobs, self.n_order = len(W), len(a["slot_pod"]), sum(1 for w in W if w.movable)
        self.w_slot = a["w_slot"]
        p = _Problem(n_nodes=len(nodes), n_workloads=len(W), n_shapes=len(a["s_gpp"]), n_bursts=len(a["b_start"]),
                     n_pins=len(a["pins"]), n_deps=len(a["deps"]), n_jobs=self.n_jobs, n_pods=arena,
                     n_down=len(a["down"]), n_order=self.n_order, n_fixed=len(a["fixed"]),
                     objective={"makespan": 1, "cost": 2}.get(spec.objective, 0), service_hours=P.SERVICE_HOURS)
        self._keep = []  # the structure only holds pointers
        for name, ctype in _Problem._fields_:
            if ctype in (_PI, _PD):
                arr = _ints(a[name]) if ctype is _PI else _doubles(a[name])
                self._keep.append(arr)
                setattr(p, name, ctypes.cast(arr, ctype))
        return p

    def times(self, cands: list) -> tuple:
        """(start, end, score): start and end of every job slot of every candidate, as flat arrays
        (NaN = never), and each candidate's score (equal to planner.evaluate's up to rounding)."""
        n = len(cands)
        shapes = _ints([x for c in cands for x in c.shapes])
        order = _ints([x for c in cands for x in c.order])
        start, end = (ctypes.c_double * (n * self.n_jobs))(), (ctypes.c_double * (n * self.n_jobs))()
        score = (ctypes.c_double * n)()
        rc = self._run(ctypes.byref(self.problem), n, shapes, order, _ints([PLACEMENT[c.placement] for c in cands]),
                       _ints([BLOCKING[c.blocking] for c in cands]), start, end, score,
                       self.threads)
        if rc:
            raise EngineError("the simulation exceeded its event limit" if rc == 1
                              else "the CUDA engine failed: see the message on stderr")
        return start, end, score

    def quick(self, cands: list) -> list:
        """A cheap stand-in for planner.Outcome per candidate: the score, and end times on demand."""
        _, end, score = self.times(cands)
        return [_Quick(self, c, score[k], end, k * self.n_jobs) for k, c in enumerate(cands)]

    def evaluate(self, cands: list) -> list:
        """planner.Outcome for every candidate. Outcomes carry no node list and no SimResult."""
        if not cands:
            return []
        P, spec = self.P, self.spec
        start, end, _ = self.times(cands)
        out = []
        for k, c in enumerate(cands):
            base, jobs = k * self.n_jobs, {}
            for i, w in enumerate(spec.workloads):
                s = w.shapes[c.shapes[i]]
                names = [P._job_id(w, r, s) for r in range(s.replicas)]
                names += [P._peak_id(w, b, r) for b, (_, _, extra) in enumerate(s.bursts) for r in range(extra)]
                for j, name in enumerate(names, base + self.w_slot[i]):
                    t0, t1 = start[j], end[j]
                    jobs[name] = SimpleNamespace(first_start=None if t0 != t0 else t0, end_time=None if t1 != t1 else t1,
                                                 status="pending" if t1 != t1 else "done", history=())
            o = P.evaluate(spec, c, SimpleNamespace(jobs=jobs))
            o.result = None
            out.append(o)
        return out


class _Quick:
    def __init__(self, engine: Engine, cand, score: float, end, base: int):
        self.engine, self.cand, self.score = engine, cand, score
        self._end = end[base:base + engine.n_jobs]

    @property
    def per_workload(self) -> dict:  # what planner._directed_move reads
        e, out = self.engine, {}
        for i, w in enumerate(e.spec.workloads):
            at = e.w_slot[i]
            ends = self._end[at:at + w.shapes[self.cand.shapes[i]].replicas]
            done = all(t < e.P.SERVICE_HOURS / 2 for t in ends)  # NaN compares false
            out[w.name] = {"end": None if w.service else (max(ends) if done else math.inf)}
        return out


def open_engine(spec, kind: str, threads: Optional[int] = None) -> Optional[Engine]:
    """The engine for `kind`, or None for Python. `auto` takes the CPU engine when it is built and fits."""
    if kind == "python":
        return None
    if kind == "auto":
        try:
            return Engine(spec, "native", threads)
        except (Unsupported, EngineError):
            return None
    if kind not in SOURCES:
        raise EngineError(f"unknown engine {kind!r}: choose from {', '.join(ENGINES)}")
    return Engine(spec, kind, threads)


# --------------------------------------------------------------------------- batched local search
def search_chains(spec, engine: Engine, seeds: list, best: tuple, chains: int, rounds: int, seed: int,
                  out_of_time=lambda: False) -> tuple:
    """`chains` local searches in lock-step: every round each chain proposes one move and the whole
    batch is simulated together. Chains start from the best seeds; one that stalls restarts from the
    best plan, perturbed. Returns (candidate, outcome, evaluations); deterministic for a seed."""
    from .. import planner as P

    rngs = [random.Random(f"{seed}/{k}") for k in range(chains)]
    elastic = [i for i, w in enumerate(spec.workloads) if w.elastic]
    ranked = sorted(seeds, key=lambda x: x[0])[:max(1, min(chains, 16))]
    best_c, best_o = best
    starts = [best_c] + [c for _, c in ranked]
    cur = [starts[k % len(starts)] for k in range(chains)]
    out = engine.quick(cur)
    stall, n, patience = [0] * chains, chains, max(20, rounds // 8)
    for _ in range(rounds):
        if out_of_time():
            break
        props = []
        for k, rng in enumerate(rngs):
            if stall[k] >= patience:
                c = best_c
                for _ in range(1 + k % 3):
                    c = P._random_move(spec, c, rng, elastic)
                stall[k] = -1  # take the perturbed plan whatever its score
            else:
                c = P._directed_move(spec, cur[k], out[k], rng) if rng.random() < 0.35 else None
                c = c or P._random_move(spec, cur[k], rng, elastic)
            props.append(c)
        outs = engine.quick(props)
        n += chains
        for k, (c, o) in enumerate(zip(props, outs)):
            better = o.score < out[k].score - 1e-9
            if stall[k] < 0 or o.score <= out[k].score + 1e-9:
                stall[k] = 0 if stall[k] < 0 or better else stall[k] + 1
                cur[k], out[k] = c, o
            else:
                stall[k] += 1
            if o.score < best_o.score - 1e-9:
                best_c, best_o = c, o
    return best_c, engine.evaluate([best_c])[0], n


# --------------------------------------------------------------------------- command line
def random_candidates(spec, n: int, seed: int = 0) -> list:
    from .. import planner as P

    rng = random.Random(seed)
    movable = [i for i, w in enumerate(spec.workloads) if w.movable]
    return [P.Candidate(tuple(rng.randrange(len(w.shapes)) for w in spec.workloads),
                        tuple(rng.sample(movable, len(movable))), rng.choice(list(PLACEMENT)),
                        rng.choice(list(BLOCKING))) for _ in range(n)]


def bench(spec_path: str, n: int) -> int:
    from .. import planner as P

    spec = P.load_spec(spec_path)
    few = random_candidates(spec, 20)
    t = time.perf_counter()
    expect = [P.evaluate(spec, c) for c in few]
    py = len(few) / (time.perf_counter() - t)
    print(f"{spec_path}: {len(spec.workloads)} workloads, {spec.cluster.total_gpus} GPUs")
    print(f"  python  {py:12,.0f} plans/s  (simulate and score)")
    cands, bad, ran = random_candidates(spec, n), 0, 0
    for kind in SOURCES:
        try:
            e = Engine(spec, kind)
            got = e.evaluate(few)
        except (Unsupported, EngineError) as err:
            print(f"  {kind:7} unavailable: {err}")
            continue
        ran += 1
        same = all(math.isclose(a.score, b.score, rel_tol=0, abs_tol=0) for a, b in zip(expect, got))
        bad += not same
        t = time.perf_counter()
        e.quick(cands)
        full = n / (time.perf_counter() - t)
        print(f"  {kind:7} {full:12,.0f} plans/s  ({full / py:,.0f}x; "
              f"{'identical to Python' if same else 'DIFFERS FROM PYTHON'})")
    return 1 if bad or not ran else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m gpusched.native", description="Compiled planner engines")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="compile an engine")
    b.add_argument("--cuda", action="store_true", help="the CUDA engine (nvcc) instead of the CPU engine")
    sub.add_parser("info", help="show which engines are built")
    n = sub.add_parser("bench", help="measure candidate plans per second")
    n.add_argument("spec")
    n.add_argument("-n", type=int, default=2048, help="candidates in the batch (default 2048)")
    a = p.parse_args(argv)
    try:
        if a.cmd == "build":
            print(build("cuda" if a.cuda else "native"))
        elif a.cmd == "info":
            for kind in SOURCES:
                print(f"{kind:7} {library_path(kind) if available(kind) else 'not built'}")
        else:
            return bench(a.spec, a.n)
    except (EngineError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0
