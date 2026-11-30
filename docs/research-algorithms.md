# Research algorithms

Published algorithms implemented in this project, where they come from, what was changed, and what they
measured here. Code: `gpusched/research.py` (search, bounds), `gpusched/placement.py` (FGD). The live
controller's Tiresias and Themis are described in [live-control.md](live-control.md).

```bash
gpuplan examples/workload.json --algorithm portfolio --budget 3000 --engine auto
gpuplan examples/workload.json --bounds             # how much better could any plan be?
python -m gpusched.research bench --first 40000 --instances 60 --budget 3000   # the table below
python -m gpusched.research frag                    # the placement experiment
```

## Search algorithms (`--algorithm`)

Each replaces the planner's own local search. The seeds before it and the verification after it stay the same.

| Name | Algorithm | Source | What we changed |
|---|---|---|---|
| `lahc` | Late Acceptance Hill Climbing: accept a plan that beats the current one, or the one of *L* steps ago | Burke, Bykov, *EJOR* 258(1), 2017; rule as in Fig. 1 of [arXiv:1806.09328](https://arxiv.org/abs/1806.09328) | moves are the planner's; *L* grows with the budget |
| `dlas` | Diversified Late Acceptance: compare with the *worst* remembered score, and forget bad scores slowly | Namazi, Sanderson, Newton, Polash, Sattar, [arXiv:1806.09328](https://arxiv.org/abs/1806.09328), Fig. 2 | *L* = 2 below 1,000 simulations, else the paper's 5 |
| `ig` | Iterated greedy: take a job out, put it back where it fits best, accept like simulated annealing | Ruiz, Stützle, *EJOR* 177(3), 2007; phases as described in [Fernandez-Viagas et al.](https://idus.us.es/bitstream/11441/95291/1/prePrintVersion.pdf) | a reinserted job may change shape; at most 8 positions are tried; relative temperature; no separate local search |
| `atc` | the planner's search plus 15 seeds ordered by Apparent Tardiness Cost, (*w*/*p*)·exp(−slack⁺/(*k·p̄*)) | Vepsalainen, Morton, *Management Science* 33(8), 1987; formula as listed in [Chiang, Fu](https://web.ntnu.edu.tw/~tcchiang/publications/Chiang%20and%20Fu%20IJPR2007-unedited.pdf) | parallel jobs: *p* = GPU-hours ÷ cluster GPUs |
| `portfolio` | a quarter of the budget each for `lahc`, `ig` and `dlas` from the same start, then `lahc` from the best | idea: Huberman, Lukose, Hogg, *Science* 275, 1997 | |

The 1987, 1997, 2007 and 2017 papers were not read in full: their rules come from the linked open papers,
and the portfolio and the ATC weight *w* from general knowledge of them.

### Measured

60 random instances (seeds 40000–40059) that were **not** used for choosing any setting. Every algorithm
simulates the same number of distinct plans. *Better/worse*: instances against the planner's own search;
*p*: two-sided sign test.

| | 300 simulations: lateness | better / worse | p | 3,000 simulations: lateness | better / worse | p |
|---|---|---|---|---|---|---|
| planner's own | 1,028.9 h | | | 942.3 h | | |
| `lahc` | 998.1 h | 19 / 24 | 0.54 | 894.1 h | 25 / 22 | 0.77 |
| `dlas` | 1,020.1 h | 27 / 20 | 0.38 | 906.6 h | 28 / 21 | 0.39 |
| `ig` | 1,119.7 h | 24 / 27 | 0.78 | 922.4 h | 27 / 19 | 0.30 |
| `atc` | 1,009.4 h | 17 / 13 | 0.59 | 913.7 h | 19 / 17 | 0.87 |
| **`portfolio`** | 1,000.8 h | 20 / 21 | 1.00 | **880.7 h** | **31 / 15** | **0.026** |

- **No single algorithm is distinguishable from the planner's own search**, at either budget.
- **The portfolio is better at 3,000 simulations** (6.5% less lateness; mean completion 11.83 h against
  12.04 h). With five algorithms tested at two budgets, one p = 0.026 is evidence, not proof; the separate
  tuning set agreed (13 better, 4 worse).
- **At 300 simulations it has no advantage** (it lost on the tuning set: 4 better, 14 worse). Use it with
  `--budget 3000` or more, and a compiled engine ([cuda.md](cuda.md)).
- **The default is unchanged**, and so are all published figures. `--chains` does not combine with a
  published search, and `--workers` applies only to `default` and `atc`.

## Lower bounds (`--bounds`)

No plan that runs every workload can do better than these, whatever algorithm finds it.

- **Makespan:** max(area, critical path), Lemma 1 of Perotin, Sun, Raghavan,
  [arXiv:2106.07059](https://arxiv.org/abs/2106.07059), with one resource. We add release times: the work
  released after any moment must fit after it.
- **Weighted lateness:** a transportation relaxation. Jobs become divisible work poured into time slots
  (minimum-cost flow), each limited to its widest shape and the cluster to its free GPUs. A job is at least as
  late as the average of its work, because it ends after all of it.

Checks: never above the true optimum on 52 small instances solved exhaustively (equal to it on 19). On the
60 instances above the bound totals 139.8 h against 880.7 h for the best search, and proves 26 plans
optimal in lateness. It is weak on crowded instances: a large gap does not mean the plan is bad.

## FGD placement

Fragmentation Gradient Descent: Weng et al., [*Beware of Fragmentation*, USENIX ATC
2023](https://www.usenix.org/conference/atc23/presentation/weng). A node's fragmentation is the free GPUs that
a pod drawn from the workload is expected to be unable to use (eqs. 1–3); a pod goes to the node where
that grows least (Algorithm 1). Choose *fragmentation gradient descent (FGD)* in the apps, or
`placement="fgd"`. The simulator takes the workload's mix from its job list; elsewhere sizes 1, 2, 4 and 8
are assumed equally likely. The verifier recomputes every choice independently.

Measured with the paper's experiment (pods arrive until demand equals capacity; 64 nodes, 20 runs): FGD,
best-fit, first-fit and topology-aware all allocate 99.76% of GPUs; spread 75.03%. The paper's gains come
from partial GPUs and CPU limits, which this project does not model, so **use FGD here for study, not for an
expected gain**. It is not among the planner's own placement options.

## Considered, not implemented

- **SISR** (ruin and recreate with string removals) and **ElasticFlow** (minimum satisfactory share): no
  primary source with the exact rules was accessible, and reconstructing them from summaries would not be
  those algorithms. The planner's *deadline fit* seed already plays the role of a minimum share.
- **Pollux, Sia, Gavel**: they adapt running jobs to measured throughput, which an offline planner does not have.
