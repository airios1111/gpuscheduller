"""Published search algorithms for the planner, and a lower bound that certifies how good a plan is.

    gpuplan SPEC.json --algorithm dlas           # or lahc, ig, atc
    python -m gpusched.research bench            # compare them at equal numbers of simulations

Search algorithms replace the planner's own local search; the seeds before it, and the verification
after it, are the same. `budget` counts *distinct* plans simulated, for every algorithm alike.

  lahc  Late Acceptance Hill Climbing. Burke, Bykov, EJOR 258(1), 2017. Rule as given in Fig. 1 of
        Namazi et al., arXiv:1806.09328: accept F' <= F or F' < history[k mod L].
  dlas  Diversified Late Acceptance Search. Namazi, Sanderson, Newton, Polash, Sattar,
        arXiv:1806.09328, Fig. 2: compare with the maximum of the history, and keep large values longer.
  ig    Iterated greedy. Ruiz, Stuetzle, EJOR 177(3), 2007: remove d random jobs, reinsert each at its
        best position, accept like simulated annealing at a constant temperature. Our adaptations: jobs
        are moldable, so a reinserted job may also change shape by one step; and at most `WIDTH`
        positions per job are tried, because one evaluation here is a whole simulation.
  atc   The planner's local search, with extra seeds ordered by the Apparent Tardiness Cost rule,
        (w/p) exp(-max(slack, 0) / (k p_mean)). Vepsalainen, Morton, Management Science 33(8), 1987.
        Our adaptation to parallel jobs: p is a job's GPU-hours over the cluster's GPUs.

  portfolio  A quarter of the budget each for lahc, ig and dlas from the same start, then lahc from the
        best of them. Algorithm portfolios: Huberman, Lukose, Hogg, Science 275, 1997.

Lower bounds (`lower_bounds`). Makespan: max(area, critical path), as in Lemma 1 of Perotin et al.,
arXiv:2106.07059, for one resource, with release times added. Weighted lateness: a transportation
relaxation in the style of time-indexed scheduling bounds: jobs become divisible work that may be
preempted and spread, so no real plan can do better.
"""
from __future__ import annotations

import argparse
import heapq
import math
import random
import statistics
import sys
import time
from dataclasses import dataclass, replace
from typing import Callable, Optional

from . import planner as P

ALGORITHMS = ("default", "lahc", "dlas", "ig", "atc", "portfolio")
WIDTH = 8  # iterated greedy: positions tried per reinserted job


class Evaluator:
    """Memoised evaluation that counts distinct simulations and stops at the budget."""

    def __init__(self, ev: Callable, budget: int, out_of_time: Callable = lambda: False):
        self.ev, self.left, self.out_of_time = ev, budget, out_of_time
        self.seen: dict = {}
        self.idle = 0  # proposals in a row that were already known

    def know(self, c, o) -> None:
        self.seen[c.key()] = o

    @property
    def done(self) -> bool:
        # A small problem can run out of new plans: stop when nearly every proposal is a repeat.
        return self.left <= 0 or self.idle > 2000 or self.out_of_time()

    def __call__(self, c):
        k = c.key()
        if k in self.seen:
            self.idle += 1
        else:
            self.idle = 0
            self.left -= 1
            self.seen[k] = self.ev(c)
        return self.seen[k]


def _propose(spec, c, o, rng, elastic):
    """The same mix of moves as the planner's own search, so only the algorithms differ."""
    m = P._directed_move(spec, c, o, rng) if rng.random() < 0.35 else None
    return m or P._random_move(spec, c, rng, elastic)


def lahc(spec, ev: Evaluator, c, o, rng, length: int = 0):
    length = length or max(5, ev.left // 30)
    elastic = [i for i, w in enumerate(spec.workloads) if w.elastic]
    best, hist, k = (c, o), [o.score] * length, 0
    while not ev.done:
        c2 = _propose(spec, c, o, rng, elastic)
        o2 = ev(c2)
        at = k % length
        if o2.score <= o.score or o2.score < hist[at]:
            c, o = c2, o2
            if o.score < best[1].score:
                best = (c, o)
        if o.score < hist[at]:
            hist[at] = o.score
        k += 1
    return best


def dlas(spec, ev: Evaluator, c, o, rng, length: int = 0):
    length = length or (2 if ev.left < 1000 else 5)  # 5 is the paper's choice
    elastic = [i for i, w in enumerate(spec.workloads) if w.elastic]
    best, hist, k = (c, o), [o.score] * length, 0
    top, count = o.score, length
    while not ev.done:
        before = o.score
        c2 = _propose(spec, c, o, rng, elastic)
        o2 = ev(c2)
        at = k % length
        if o2.score == o.score or o2.score < top:
            c, o = c2, o2
            if o.score < best[1].score:
                best = (c, o)
        if o.score > hist[at]:
            hist[at] = o.score
            # o.score < top was required to get here above a smaller entry, so `top` still holds
        elif o.score < hist[at] and o.score < before:
            if hist[at] == top:
                count -= 1
            hist[at] = o.score
            if count == 0:
                top = max(hist)
                count = hist.count(top)
        k += 1
    return best


def iterated_greedy(spec, ev: Evaluator, c, o, rng, d: int = 1, temperature: float = 0.1):
    W = spec.workloads
    elastic = [i for i, w in enumerate(W) if w.elastic]
    best = (c, o)
    while not ev.done:
        c2 = c
        if rng.random() < 0.3 or not c.order:  # the scheduler settings and services are decisions too
            c2 = P._random_move(spec, c, rng, elastic)
        o2 = ev(c2)
        for i in rng.sample(c2.order, min(d, len(c2.order))):
            rest = [x for x in c2.order if x != i]
            spots = range(len(rest) + 1)
            spots = rng.sample(spots, WIDTH) if len(spots) > WIDTH else spots
            shapes = [s for s in (c2.shapes[i] - 1, c2.shapes[i], c2.shapes[i] + 1) if 0 <= s < len(W[i].shapes)]
            found = None
            for at in spots:
                if ev.done:
                    break
                sh = list(c2.shapes)
                sh[i] = rng.choice(shapes)
                x = replace(c2, shapes=tuple(sh), order=tuple(rest[:at] + [i] + rest[at:]))
                y = ev(x)
                if found is None or y.score < found[1].score:
                    found = (x, y)
            if found:
                c2, o2 = found
        # Ruiz and Stuetzle: constant temperature, T x (mean processing time / 10). Scores here span many
        # orders of magnitude, so the difference is taken relative to the current score.
        gap = (o2.score - o.score) / max(1e-9, abs(o.score))
        if gap <= 0 or rng.random() < math.exp(-gap / (temperature / 10)):
            c, o = c2, o2
        if o2.score < best[1].score:
            best = (c2, o2)
    return best


def search(algorithm: str, spec, ev: Callable, start, budget: int, seed: int, out_of_time=lambda: False) -> tuple:
    """(candidate, outcome, simulations). Never worse than `start`; deterministic for a seed."""
    e = Evaluator(ev, budget, out_of_time)
    e.know(*start)
    run = {"lahc": lahc, "dlas": dlas, "ig": iterated_greedy}
    if algorithm != "portfolio":
        c, o = run[algorithm](spec, e, *start, random.Random(seed))
        return c, o, budget - e.left
    # Equal shares of the budget, each from the same start (no shared fate), then the rest from the best.
    best, share = start, max(1, budget // 4)
    for k, name in enumerate(("lahc", "ig", "dlas", "lahc")):
        part = Evaluator(ev, share if k < 3 else e.left, out_of_time)
        part.seen = e.seen
        had = part.left
        got = run[name](spec, part, *(start if k < 3 else best), random.Random(seed + k))
        e.left -= had - part.left
        if got[1].score < best[1].score:
            best = got
    return *best, budget - e.left


# --------------------------------------------------------------------------- ATC
def atc_order(spec, shapes: tuple, k: float = 2.0) -> tuple:
    """Movable workloads by the Apparent Tardiness Cost index, the cluster seen as one fast machine."""
    W, G = spec.workloads, spec.cluster.total_gpus
    left = [i for i, w in enumerate(W) if w.movable]
    hours = {i: W[i].shapes[shapes[i]].hours for i in left}
    area = {i: max(1e-9, W[i].shapes[shapes[i]].gpu_hours / G) for i in left}
    out, t = [], 0.0
    while left:
        ready = [i for i in left if W[i].submit_h <= t + 1e-9]
        if not ready:
            t = min(W[i].submit_h for i in left)
            continue
        mean = statistics.fmean(area[i] for i in ready)

        def index(i):  # log of the ATC index: the exponential itself underflows for distant deadlines
            w = W[i]
            wspt = math.log(w.priority / area[i])
            if w.deadline_h is None:
                return (0, wspt, -i)  # no tardiness cost: after every job that has one, by WSPT
            return (1, wspt - max(0.0, w.deadline_h - hours[i] - t) / (k * mean), -i)

        i = max(ready, key=index)
        out.append(i)
        left.remove(i)
        t += area[i]
    return tuple(out)


def atc_seeds(spec) -> list:
    return list(dict.fromkeys(P.Candidate(shapes, atc_order(spec, shapes, k), "binpack", "backfill")
                              for shapes in P._shape_seeds(spec).values() for k in (0.5, 2.0, 8.0)))


# --------------------------------------------------------------------------- lower bounds
@dataclass(frozen=True)
class Bounds:
    makespan: float  # hours
    tardiness: float  # weighted hours late


def _chains(spec) -> dict:
    """Earliest possible finish of every finite workload: its release, its dependencies, its fastest shape."""
    W = {w.name: w for w in spec.workloads}
    memo: dict = {}

    def end(name):
        if name not in memo:
            w = W[name]
            start = max([w.submit_h] + [end(a) for a in w.after if not W[a].service])
            memo[name] = start + min(s.hours for s in w.shapes)
        return memo[name]

    return {w.name: end(w.name) for w in spec.workloads if not w.service}


def lower_bounds(spec, slots: int = 48) -> Bounds:
    """No plan that runs every workload can have a smaller makespan or less weighted lateness."""
    G = spec.cluster.total_gpus
    finite = [w for w in spec.workloads if not w.service]
    if not finite or G <= 0:
        return Bounds(0.0, 0.0)
    ends = _chains(spec)
    work = {w.name: min(s.gpu_hours for s in w.shapes) for w in finite}
    rate = {w.name: max(s.total_gpus for s in w.shapes) for w in finite}
    # Services hold GPUs from time 0 only if nothing can delay them; otherwise their GPUs count as free.
    cap = G
    if not spec.quotas and not any(w.running for w in spec.workloads):
        cap -= sum(min(s.total_gpus for s in w.shapes) for w in spec.workloads
                   if w.service and w.submit_h == 0 and not w.after)
    cap -= sum(spec.node_gpus.get(n, 0) for n in spec.down_nodes)
    cap = max(1, cap)
    # Makespan: the critical path, or the area released at or after some moment.
    releases = {w.name: ends[w.name] - min(s.hours for s in w.shapes) for w in finite}
    mk = max(ends.values())
    for r in set(releases.values()):
        mk = max(mk, r + sum(work[n] for n, x in releases.items() if x >= r) / cap)
    # Lateness: every job alone on the cluster ...
    due = [w for w in finite if w.deadline_h is not None]
    alone = sum(w.priority * max(0.0, ends[w.name] - w.deadline_h) for w in due)
    return Bounds(mk, max(alone, _transport(due, work, rate, releases, cap, slots)))


def _transport(due: list, work: dict, rate: dict, releases: dict, cap: float, slots: int) -> float:
    """... or the cheapest way to pour all the work into time slots. Work of a job done in a slot costs its
    share of the lateness at the slot's *start*; a job is at least as late as the mean of those, since it
    ends after all of its work. Minimum-cost flow (successive shortest paths), from job to slot."""
    if not due:
        return 0.0
    edges = {w.deadline_h for w in due} | {releases[w.name] for w in due} | {0.0}
    edges = sorted(x for x in edges if x >= 0)
    end = edges[-1] + max(work[w.name] / rate[w.name] for w in due) + sum(work[w.name] for w in due) / cap + 1.0
    late = end - edges[0]
    edges = sorted(set(edges) | {edges[0] + late * k / slots for k in range(slots + 1)})
    J, S = len(due), len(edges) - 1
    src, sink, n = J + S, J + S + 1, J + S + 2
    graph: list = [[] for _ in range(n)]  # arcs: [to, capacity, cost, index of the reverse arc]

    def arc(a, b, c, cost):
        graph[a].append([b, c, cost, len(graph[b])])
        graph[b].append([a, 0.0, -cost, len(graph[a]) - 1])

    for j, w in enumerate(due):
        arc(src, j, work[w.name], 0.0)
        for s in range(S):
            if edges[s] >= releases[w.name] - 1e-12:
                arc(j, J + s, rate[w.name] * (edges[s + 1] - edges[s]),
                    w.priority * max(0.0, edges[s] - w.deadline_h) / max(1e-12, work[w.name]))
    for s in range(S):
        arc(J + s, sink, cap * (edges[s + 1] - edges[s]), 0.0)
    tol = 1e-9 * max(1.0, sum(work[w.name] for w in due))
    total, pot = 0.0, [0.0] * n
    while True:
        dist, via = [math.inf] * n, [None] * n
        dist[src] = 0.0
        heap = [(0.0, src)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u]:
                continue
            for k, (v, c, cost, _) in enumerate(graph[u]):
                if c > tol:
                    nd = d + max(0.0, cost + pot[u] - pot[v])
                    if nd < dist[v] - 1e-12:
                        dist[v], via[v] = nd, (u, k)
                        heapq.heappush(heap, (nd, v))
        if via[sink] is None:
            return max(0.0, total * (1 - 1e-9))
        for v in range(n):
            pot[v] += min(dist[v], dist[sink])
        push, v = math.inf, sink
        while v != src:
            u, k = via[v]
            push, v = min(push, graph[u][k][1]), u
        v = sink
        while v != src:
            u, k = via[v]
            a = graph[u][k]
            a[1] -= push
            graph[v][a[3]][1] += push
            total += push * a[2]
            v = u


def render_bounds(plan) -> str:
    b, o = lower_bounds(plan.spec), plan.best
    if o.unfinished:
        return "Lower bounds: not given, because the plan leaves workloads unscheduled."

    def line(name, have, low):
        proof = "optimal: no plan can do better" if have <= low + 1e-6 else "optimum is between the two"
        return f"  {name:17} plan {have:9.2f} h   no plan below {low:9.2f} h   {proof}"
    return "\n".join(["Lower bounds (for any plan that runs every workload)",
                      line("makespan", o.makespan, b.makespan), line("weighted lateness", o.tardiness, b.tardiness)])


# --------------------------------------------------------------------------- benchmark
def bench(instances: int, budget: int, first: int, algorithms: list, engine: str) -> dict:
    """Every algorithm on the same instances, with the same seeds and the same number of simulations."""
    from .planner_bench import random_spec

    rows, t0 = {a: [] for a in algorithms}, {a: 0.0 for a in algorithms}
    bounds, sims = [], dict.fromkeys(algorithms, 0)
    for k in range(instances):
        spec = random_spec(first + k)
        bounds.append(lower_bounds(spec).tardiness)
        base = P.optimize(spec, 0, seed=k, verify=False, exact_limit=0, engine=engine).evaluations
        for a in algorithms:
            def run(steps, a=a, spec=spec, k=k):
                return P.optimize(spec, steps, seed=k, verify=False, exact_limit=0, engine=engine, algorithm=a)
            t = time.perf_counter()
            plan = run(budget)
            if a in ("default", "atc"):
                # The planner's own search counts proposals, repeats included, and its extra seeds cost
                # simulations: find the number of steps that uses the same simulations as the others.
                steps = budget
                for _ in range(6):
                    used = plan.evaluations - base
                    if abs(used - budget) <= 0.02 * budget or used <= 0:
                        break
                    steps = max(1, min(8 * budget, round(steps * budget / used)))
                    t = time.perf_counter()  # the time of the run that counts
                    plan = run(steps)
            t0[a] += time.perf_counter() - t
            sims[a] += plan.evaluations - base
            rows[a].append(plan.best)
    return {"rows": rows, "seconds": t0, "bounds": bounds, "sims": sims}


def bench_report(r: dict) -> str:
    rows = r["rows"]
    ref = rows["default"]
    n = len(ref)
    out = [f"{'algorithm':<10}{'misses':>8}{'w.late h':>10}{'mean JCT h':>12}{'better':>8}{'worse':>7}{'p (sign)':>10}"
           f"{'proved':>8}{'sims':>7}{'seconds':>9}"]
    for a, v in rows.items():
        win = sum(x.score < y.score - 1e-6 for x, y in zip(v, ref))
        lose = sum(x.score > y.score + 1e-6 for x, y in zip(v, ref))
        m = win + lose  # two-sided sign test: could this many wins be luck?
        p = min(1.0, 2 * sum(math.comb(m, i) for i in range(max(win, lose), m + 1)) / 2 ** m) if m else 1.0
        proved = sum(x.tardiness <= b + 1e-6 for x, b in zip(v, r["bounds"]))
        out.append(f"{a:<10}{sum(x.misses for x in v):>8}{sum(x.tardiness for x in v):>10.1f}"
                   f"{statistics.fmean(x.mean_jct for x in v):>12.2f}{win:>8}{lose:>7}{p:>10.3f}{proved:>5}/{n}"
                   f"{r['sims'][a] / n:>7.0f}"
                   f"{r['seconds'][a]:>9.1f}")
    out.append(f"lower bound on weighted lateness: {sum(r['bounds']):.1f} h in total; "
               "'proved' = plans whose lateness equals it")
    return "\n".join(out)


def fragmentation(seed: int = 0, nodes: int = 64, pods: tuple = ((1, 0.5), (2, 0.2), (4, 0.2), (8, 0.1))) -> dict:
    """FGD's experiment (Weng et al., ATC'23) for whole GPUs: pods arrive until the demand equals the
    cluster, none leaves, those that do not fit are lost. Result: the share of GPUs allocated."""
    from .model import Cluster, ClusterConfig, Job
    from .placement import demand_of, place_job

    rng = random.Random(seed)
    sizes, weights = zip(*pods)
    arrivals, total = [], 0
    while total < nodes * 8:
        arrivals.append(Job(f"j{len(arrivals)}", rng.choices(sizes, weights)[0]))
        total += arrivals[-1].gpus_per_pod
    out = {}
    for policy in ("firstfit", "binpack", "spread", "topology", "fgd"):
        c = Cluster.build(ClusterConfig(nodes, 8, "quads"))
        c.demand = demand_of(arrivals)
        for j in arrivals:
            p = place_job(c, j, policy)
            if p is not None:
                c.allocate(j.id, p)
        out[policy] = c.used_total / c.total_gpus
    return out


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gpusched.research", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench", help="compare the search algorithms")
    b.add_argument("--instances", type=int, default=40)
    b.add_argument("--budget", type=int, default=300, help="distinct plans simulated after the seeds (default 300)")
    b.add_argument("--first", type=int, default=20_000, help="first instance seed")
    b.add_argument("--algorithms", nargs="+", choices=ALGORITHMS[1:], default=list(ALGORITHMS[1:]))
    b.add_argument("--engine", default="auto", choices=("python", "native", "cuda", "auto"))
    f = sub.add_parser("frag", help="compare placement policies on GPU allocation")
    f.add_argument("--runs", type=int, default=20)
    a = ap.parse_args(argv)
    if a.cmd == "bench":
        print(f"{a.instances} instances from seed {a.first}, {a.budget} simulations each after the seeds\n")
        print(bench_report(bench(a.instances, a.budget, a.first, ["default"] + a.algorithms, a.engine)))
        return 0
    rs = [fragmentation(s) for s in range(a.runs)]
    for policy in rs[0]:
        v = [r[policy] for r in rs]
        print(f"{policy:<10} {statistics.fmean(v):7.2%} of GPUs allocated  (min {min(v):.2%}, max {max(v):.2%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
