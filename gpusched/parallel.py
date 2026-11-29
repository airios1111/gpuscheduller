"""Parallel search and problem splitting, for large clusters.

Two ways to use more than one CPU core on a plan:

* **Parallel search** (`optimize_parallel`, `--workers N`): the seed allocations (shape rules x
  priority orders x scheduler settings, and the production policies) are shared out among N
  processes and evaluated in parallel; then each process runs the local search from a different
  one of the best seeds, and the best plan is verified. On large clusters, where one evaluation
  takes a large fraction of a second, a single search spends most of its time on seeds.

* **Split by pool** (`optimize_split`, `--split pool`): when every workload runs on one GPU pool and
  no dependency crosses pools, each pool is planned on its own, in parallel. The pool plans are
  merged into one plan for the whole cluster (shapes kept; priority orders interleaved by planned
  start), the merged plan is polished by a short search of the whole problem, and verified. Each
  pool's search evaluates only that pool's jobs, so it is much cheaper than searching everything.

Workers re-parse the description (`spec.raw`), so a worker sees exactly the parent's problem.
With a time limit, results depend on machine speed.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

from . import planner as P


def _cpus() -> int:
    return max(1, os.cpu_count() or 1)


_SPEC: dict = {}  # per worker process: the parsed description, parsed once


def _spec(raw: dict, objective: str) -> P.PlanSpec:
    key = id(raw)
    if _SPEC.get("key") != key:
        _SPEC.update(key=key, spec=P.parse_spec(raw, objective))
    return _SPEC["spec"]


def _evaluate_share(args: tuple) -> list:
    """Evaluate a share of the seed allocations until the time is up: [(score, candidate)]."""
    raw, objective, cands, stop_at = args
    spec = P.parse_spec(raw, objective)
    out = []
    for c in cands:
        if stop_at is not None and time.time() >= stop_at and out:
            break
        out.append((P.evaluate(spec, c).score, c))
    return out


def _search(args: tuple) -> tuple:
    raw, objective, budget, seed, time_limit, starts = args
    spec = P.parse_spec(raw, objective)
    plan = P.optimize(spec, budget, seed=seed, verify=False, time_limit=time_limit, exact_limit=0,
                      extra_seeds=starts, default_seeds=False)
    return plan.candidate, plan.best.score, plan.evaluations


def optimize_parallel(spec: P.PlanSpec, workers: int = 0, budget: int = 300, seed: int = 0, verify: bool = True,
                      exact_limit: int = P.EXACT_LIMIT, time_limit: Optional[float] = None,
                      extra_seeds: Optional[list] = None) -> P.Plan:
    """Search with `workers` processes: the seed allocations are shared out and evaluated in
    parallel, then each worker runs the local search from a different one of the best seeds (with
    its own random seed), and the best plan is verified."""
    t0 = time.perf_counter()
    workers = min(workers or _cpus(), _cpus())
    if workers <= 1 or (time_limit is None and P.decision_space(spec) <= exact_limit):
        return P.optimize(spec, budget, seed=seed, verify=verify, exact_limit=exact_limit, time_limit=time_limit,
                          extra_seeds=extra_seeds)  # exhaustive already, or nothing to parallelise
    baseline = _baseline(spec)
    n0 = tuple(0 for _ in spec.workloads)
    naive = P.Candidate(n0, P._orders(spec, n0)["as written"], "firstfit", "strict")
    seeds = list(extra_seeds or []) + [c for _, c in P._seed_candidates(spec, prioritised=time_limit is not None)]
    stop_at = None if time_limit is None else time.time() + 0.4 * time_limit
    shares = [seeds[k::workers] for k in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        scored = [x for part in ex.map(_evaluate_share, [(spec.raw, spec.objective, sh, stop_at) for sh in shares])
                  for x in part]
        scored.append((baseline.score, naive))
        scored.sort(key=lambda x: x[0])
        elites, seen = [], set()
        for _, c in scored:
            if c.key() not in seen:
                seen.add(c.key())
                elites.append(c)
            if len(elites) == workers:
                break
        rest = None if time_limit is None else max(1.0, time_limit - (time.perf_counter() - t0) - 1.0)
        # every worker starts from the best seed and one other elite, so none does worse than the best seed
        jobs = [(spec.raw, spec.objective, budget, seed + k, rest, [elites[k % len(elites)], elites[0]])
                for k in range(workers)]
        results = list(ex.map(_search, jobs))
    cand = min(results, key=lambda r: r[1])[0]
    evaluations = len(scored) + sum(r[2] for r in results)
    return P.finish(spec, cand, P.evaluate(spec, cand), baseline,
                    f"parallel search ({workers} processes: {len(scored)} seeds, then {workers} local searches)",
                    evaluations, t0, [], False, verify)


def _baseline(spec: P.PlanSpec) -> P.Outcome:
    n = tuple(0 for _ in spec.workloads)
    return P.evaluate(spec, P.Candidate(n, P._orders(spec, n)["as written"], "firstfit", "strict"))


def pool_groups(spec: P.PlanSpec) -> Optional[dict]:
    """pool -> workload names, if the problem splits cleanly by pool; else None."""
    if not spec.pools or spec.quotas:
        return None
    pool_of = {}
    for w in spec.workloads:
        pools = {s.pool for s in w.shapes}
        if len(pools) != 1:
            return None  # this workload may run on more than one pool
        pool_of[w.name] = pools.pop()
    for w in spec.workloads:
        if any(pool_of[a] != pool_of[w.name] for a in w.after):
            return None
    groups: dict = {}
    for w in spec.workloads:
        groups.setdefault(pool_of[w.name], []).append(w.name)
    return groups if len(groups) > 1 else None


def _sub_description(raw: dict, names: set) -> dict:
    """The description with only these workloads; the cluster is unchanged, so node names still match."""
    d = dict(raw)
    d["workloads"] = [w for w in raw.get("workloads", []) if w.get("name") in names]
    run = [r for r in raw.get("running", []) if r.get("name") in names]
    if run:
        d["running"] = run
    else:
        d.pop("running", None)
    return d


def _plan_part(args: tuple) -> tuple:
    raw, objective, budget, seed, time_limit = args
    spec = P.parse_spec(raw, objective)
    plan = P.optimize(spec, budget, seed=seed, verify=False, time_limit=time_limit)
    shapes = {w.name: plan.candidate.shapes[i] for i, w in enumerate(spec.workloads)}
    starts = {w.name: plan.best.per_workload[w.name]["start"] for w in spec.workloads}
    rank = {spec.workloads[i].name: k for k, i in enumerate(plan.candidate.order)}
    return shapes, starts, rank, (plan.candidate.placement, plan.candidate.blocking), plan.evaluations


def optimize_split(spec: P.PlanSpec, budget: int = 300, seed: int = 0, verify: bool = True,
                   time_limit: Optional[float] = None, workers: int = 0, polish: Optional[int] = None) -> P.Plan:
    """Plan each pool separately (in parallel), merge, polish and verify. Falls back to `optimize`
    when the problem does not split by pool."""
    t0 = time.perf_counter()
    groups = pool_groups(spec)
    if groups is None:
        return P.optimize(spec, budget, seed=seed, verify=verify, time_limit=time_limit)
    part_time = None if time_limit is None else 0.7 * time_limit
    jobs = [(_sub_description(spec.raw, set(names)), spec.objective, budget, seed, part_time)
            for names in groups.values() if any(n in {w["name"] for w in spec.raw.get("workloads", [])}
                                                for n in names)]
    workers = workers or _cpus()
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs), _cpus())) as ex:
            parts = list(ex.map(_plan_part, jobs))
    else:
        parts = [_plan_part(j) for j in jobs]
    shape_of, start_of, rank_of, settings, evaluations = {}, {}, {}, [], 0
    for shapes, starts, rank, setting, ev in parts:
        shape_of.update(shapes)
        start_of.update(starts)
        rank_of.update(rank)
        settings.append(setting)
        evaluations += ev
    W = spec.workloads
    shapes = tuple(shape_of.get(w.name, 0) for w in W)
    movable = [i for i, w in enumerate(W) if w.movable]
    inf = float("inf")
    order = tuple(sorted(movable, key=lambda i: (start_of.get(W[i].name) if start_of.get(W[i].name) is not None
                                                 else inf, rank_of.get(W[i].name, 0), i)))
    merged = [P.Candidate(shapes, order, pl, bl) for pl, bl in dict.fromkeys(settings)]
    rest = None if time_limit is None else max(1.0, time_limit - (time.perf_counter() - t0))
    polish = max(30, budget // 4) if polish is None else polish
    plan = P.optimize(spec, polish, seed=seed, verify=verify, time_limit=rest, extra_seeds=merged,
                      default_seeds=False)
    plan.seed_name = f"split by pool ({len(parts)} pools planned in parallel), merged and polished"
    plan.evaluations += evaluations
    plan.seconds = time.perf_counter() - t0
    return plan
