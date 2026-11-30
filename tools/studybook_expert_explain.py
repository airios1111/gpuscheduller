"""Explanations that go with the solutions of the expert problems (Appendix H and the exam).

For every problem: the idea in plain words, how to work it out step by step, the trap, and a check that
takes a few seconds. Numbers come from the same computations as the solutions.
"""
from __future__ import annotations


def explanations(x) -> list[dict]:
    """`x` is the studybook_expert module (passed in, so the two can import each other's data safely)."""
    a, b, c, d, e, f = x.p1(), x.p2(), x.p3(), x.p4(), x.p5(), x.p6()
    g, h, i, j, k, l = x.p7(), x.p8(), x.p9(), x.p10(), x.p11(), x.p12()
    GB, ch, r3 = 1e9, a["choice"], a["rows"][1]
    disk, mem = d["disk"], d["mem"]
    g4 = i["rows"][3]
    return [
        dict(idea="""A pool can have enough GPUs on average and still make people wait, because arrivals and run times are
uneven. Offered load tells you the minimum; the <i>tail</i> of the waiting time tells you how many more you need.""",
             steps=[f"""Offered load = arrival rate × service time. One job a minute, each 1.5 minutes long, keeps
{a['a']:.1f} GPUs busy on average. With c GPUs the queue only drains if c is larger than that.""",
                    """Erlang C gives the chance that all c GPUs are busy when a job arrives. That is the chance of waiting at all.""",
                    """A job that must wait does so for an exponential time: with all GPUs busy, jobs leave at rate cμ and arrive at
rate λ, so the backlog shrinks at cμ − λ. Multiply the two facts: P(W &gt; t) = C·e<sup>−(cμ−λ)t</sup>.""",
                    f"""For the p95, set that equal to 0.05 and solve for t: t = ln(C/0.05)/(cμ − λ). For c = {ch['c']}:
{ch['p95']:.1f} s, under the 30 s target; for c = 3: {r3['p95']:.1f} s, over it.""",
                    f"""Real service times vary by C<sub>s</sub>² = {a['cs2']:.3f} instead of the exponential's 1. Waiting grows with the average
of arrival and service variability, (1 + C<sub>s</sub>²)/2, so the mean wait shrinks to {(1 + a['cs2']) / 2:.0%} of the Erlang value."""],
             trap=f"""Stopping at the mean. With c = 3 the mean wait is {r3['wq']:.0f} s and looks fine, but most jobs wait 0 s and a few wait
very long: {r3['p30']:.0%} wait more than 30 s.""",
             check="""Every added GPU should cut the waiting probability by a growing factor. If your numbers fall by a constant step, the Erlang sum is wrong."""),
        dict(idea="""EASY makes one promise to one job: the head of the queue. Everything else may be pushed back by a job that slips
in early. The problem is built so that exactly this happens.""",
             steps=["""Draw time left to right and write the free GPUs: R holds 6 until t = 10, so 4 are free.""",
                    """A (8 GPUs) is the head and cannot start. Find its reservation: the first moment 8 GPUs are free is t = 10, when R ends.""",
                    """Test each later job: can it start now, and will A still start at 10? B needs 10 GPUs: no. C needs 2, and 10 − 8 = 2
are spare during A: yes, so C starts at 3 and runs until 103.""",
                    f"""Now A ends at 20 but C still holds 2 GPUs, so B (all 10) waits for t = {b['backfill']['starts']['B']:g}, not
{b['strict']['starts']['B']:g}.""",
                    f"""Average the waits: {b['strict']['mean_wait']:.2f} s strict, {b['backfill']['mean_wait']:.2f} s EASY. C gained
{b['strict']['starts']['C'] - b['backfill']['starts']['C']:g} s, B lost {b['backfill']['starts']['B'] - b['strict']['starts']['B']:g} s."""],
             trap="""Saying “EASY never delays earlier jobs”. It never delays the <i>head</i>. B was second in line when C was let through.""",
             check="""Makespan: C ends at 103 and B runs 15 s after it, so EASY must end at 118."""),
        dict(idea="""Users want different mixes of resources, so “equal GPUs” is not equal treatment. DRF compares users by the resource
each one uses most of, and raises everybody's share of it together.""",
             steps=["""For each user, what fraction of the cluster does one task take, per resource? The larger fraction is the dominant share.
A: 2/32 of the GPUs against 4/256 of the CPUs, so GPUs. B: 1/32 against 24/256, so CPUs.""",
                    """Equal dominant shares: x<sub>A</sub>·(1/16) = x<sub>B</sub>·(3/32). So A gets 1.5 tasks for each task of B.""",
                    f"""Raise both until something runs out. GPUs: 2·1.5x<sub>B</sub> + x<sub>B</sub> = 32 gives x<sub>B</sub> = {c['xB']:g}. CPUs would last until
8.53, so the GPUs run out first.""",
                    f"""Both now hold {c['share']:.0%} of their dominant resource. Note that they hold more than half each: their needs complement each other.""",
                    """For the lie, repeat with B's claim of 32 CPUs. Its dominant share per task rises, so equalising gives it fewer tasks."""],
             trap="""Comparing the users' GPU counts (24 against 8) and calling it unfair. B holds 75% of the CPUs at the same time.""",
             check=f"""GPUs used: 2·{c['xA']:g} + {c['xB']:g} = 32. CPUs used: 4·{c['xA']:g} + 24·{c['xB']:g} = {c['cpu_used']:g}, within 256."""),
        dict(idea="""Saving too often wastes time writing; saving too rarely wastes the work lost at each failure. The best interval
balances the two, and one broken GPU in 16,384 stops everything.""",
             steps=[f"""Failures of independent parts add up: 16,384 parts fail 16,384 times as often, so M = 50,000 h / 16,384 = {d['M'] / 3600:.2f} h.""",
                    """Waste per unit time = C/τ (writing) + τ/(2M) (on average half an interval is lost per failure). Derivative zero:
−C/τ² + 1/(2M) = 0, so τ = √(2CM). At this point the two wastes are equal.""",
                    f"""With C = 120 s: τ = {disk['young']:.0f} s. Writing and lost work each cost {disk['C'] / disk['young']:.1%}; the restart adds
R/M = {disk['R'] / d['M']:.1%}. Efficiency {disk['eff']:.1%}.""",
                    f"""The hourly habit spends only {120 / 3600:.1%} writing, but loses 30 minutes per failure, every {d['M'] / 3600:.1f} h: efficiency {d['hourly']:.1%}.""",
                    f"""With C = 10 s the optimum falls by √12 ≈ 3.5 to {mem['young']:.0f} s, and so do both wastes."""],
             trap="""Forgetting that one GPU failing stops all of them, and planning with the 50,000 h of a single GPU.""",
             check="""Because of the square root, quartering the checkpoint time halves the interval and halves the waste. If yours does not, recheck."""),
        dict(idea="""Move most of the bytes over the fast network and as few as possible over the slow one. The order of the steps makes
the slow network carry one eighth of the data.""",
             steps=["""The α–β model: a message costs α (start-up) plus bytes/B (transfer). A ring all-reduce on p GPUs does 2(p − 1) messages
of n/p bytes each.""",
                    f"""Flat: all 126 steps pay for the slow network. {e['flat'] * 1e3:.1f} ms, nearly all of it transfer.""",
                    f"""Hierarchical, step 1: inside each node, add up and split the result (reduce-scatter). Each GPU ends with 1/8 of the sum,
250 MB, after {e['rs'] * 1e3:.2f} ms.""",
                    f"""Step 2: GPU k of every node talks only to GPU k of the other nodes, on its own rail, about its 250 MB: {e['inter'] * 1e3:.2f} ms.""",
                    f"""Step 3: share the pieces inside the node (all-gather), as long as step 1. Sum: {e['hier'] * 1e3:.1f} ms, {e['speedup']:.1f}× faster.""",
                    """For ring against tree, the tree sends 2n/B and the ring 2n/B·(p − 1)/p: the ring saves 2n/(pB) of transfer and pays
2(p − 1 − log₂p)·α more start-up. Equate the two for n*."""],
             trap="""Using the 2 GB in step 2. After the reduce-scatter each GPU is responsible for an eighth only; that is the whole point.""",
             check="""Step 2 moves 1/8 of the data over the same links, so it should take about 1/8 of the flat time. It does."""),
        dict(idea="""Generating a token reads a lot of memory and computes little. Adding requests to the batch adds both, but memory time
grows faster, so more compute power never helps.""",
             steps=[f"""One token leaves a key and a value in every layer: 2 × 80 × 8 × 128 numbers of 2 bytes = {f['kv_tok']:,} bytes.
A 4,096-token request holds {f['kv_req'] / GB:.2f} GB.""",
                    f"""Memory: 0.9 × 320 GB less 140 GB of weights leaves {f['free'] / GB:.0f} GB, so {f['bf16']['b']} requests.""",
                    """Step time is the larger of two times. Memory: every step reads all weights once and every request's cache once.
Compute: about 2 FLOPs per parameter and request.""",
                    f"""Compare them at b = 0 and per extra request. At b = 0 memory already costs {140e9 / 13.4e12 * 1e3:.1f} ms and compute nothing. Per
request memory grows {f['kv_vs_compute']:.2f} times as fast. A line that starts higher and rises faster is never caught.""",
                    f"""Throughput = batch ÷ step time = {f['bf16']['tps']:,.0f} tokens/s. Half-size KV entries allow twice the batch and the
cache read per step stays the same: {f['fp8']['tps']:,.0f} tokens/s."""],
             trap="""Assuming a larger batch must become compute-bound. That holds when only the weights are read; here every request brings its own cache.""",
             check=f"""At the largest batch compute takes {f['bf16']['comp'] * 1e3:.1f} ms and memory {f['bf16']['mem'] * 1e3:.1f} ms. The GPU's tensor cores idle most of the step."""),
        dict(idea="""Two things fill the memory: the model's state (weights, gradients, optimizer) and the activations kept for the backward
pass. ZeRO shrinks the first, recomputation the second, and you pay for each in a different currency.""",
             steps=[f"""State: 16 bytes per parameter. 13 billion × 16 = {g['base'] / GB:.0f} GB, over twice what a GPU has.""",
                    """Of the 16 bytes, 12 are optimizer, 2 gradients, 2 weights. ZeRO-1 spreads the 12 over 8 GPUs, ZeRO-2 also the gradients,
ZeRO-3 everything: 16/8 = 2 bytes per parameter.""",
                    f"""Activations: in s·h·(34 + 5·a·s/h), the second term is the attention matrix. Here it is 160 against 34, so it is over 80%
of the {g['full'] / GB:.0f} GB. FlashAttention computes it in pieces without storing it: {g['flash'] / GB:.1f} GB.""",
                    f"""Recomputation keeps only each layer's input ({g['recompute'] / GB:.2f} GB) and runs the layer again when needed.""",
                    """Add the two columns and compare with 72 GB (80 less 10%), then order what fits by what it costs: communication for
ZeRO-3, compute for recomputation."""],
             trap=f"""Using all 80 GB. ZeRO-2 with FlashAttention needs {(g['z']['ZeRO-2'] + g['flash']) / GB:.1f} GB: it fits on paper and fails in practice, because
buffers and fragmentation take their share.""",
             check="""ZeRO-3 on 8 GPUs must be exactly 1/8 of the state without ZeRO."""),
        dict(idea="""A pipeline is empty at the start and drains at the end. The more micro-batches pass through, the less those two ends matter.""",
             steps=[f"""With {h['p']} stages the last one waits {h['p'] - 1} stage-times for its first micro-batch, and the first one waits as long at the
end. Each stage works for m of m + {h['p'] - 1} time units, so the idle fraction is (p − 1)/(m + p − 1).""",
                    f"""Set it to 5% and solve: p − 1 = 0.05(m + p − 1), so m = 19(p − 1) = {h['m1']}.""",
                    f"""Interleaving cuts each stage into {h['v']} chunks. A chunk takes a quarter of the time, so filling the pipeline does too:
replace m by {h['v']}m. m = {h['m4']} is enough.""",
                    f"""At m = 64: {h['b64']:.1%} against {h['b64v']:.1%}.""",
                    """For the memory question, count live activations: they exist from a micro-batch's forward pass until its backward pass.
GPipe finishes all m forwards first; 1F1B has at most p in flight."""],
             trap="""Thinking 1F1B has a smaller bubble than GPipe. The bubble is the same; what it saves is memory.""",
             check="""p = 1 must give no bubble, and a huge m must bring it to zero. The formula does both."""),
        dict(idea="""Guess several tokens with a cheap model and check them all at once. When checking costs no more than making one token,
every right guess is free. When it costs as much as making them all, guessing only adds work.""",
             steps=["""The j-th guess counts only if it and all before it are right: probability α<sup>j</sup>.""",
                    """Expected tokens = Σ P(at least j accepted) + 1 for the target's own token = 1 + α + … + α<sup>γ</sup>: a geometric series.""",
                    f"""γ = 4, α = 0.8: {g4['E']:.3f} tokens for 1 + 4·0.05 = 1.2 steps: {g4['s']:.2f}×.""",
                    f"""Larger γ adds α<sup>γ+1</sup> tokens and 0.05 steps. Gains shrink, cost does not: the best is γ = {i['best']['g']}, but the curve is flat around it.""",
                    """If verification costs γ + 1 steps, compare E with γ + 1 + 0.05γ. E can never exceed γ + 1, so the ratio is below 1 always."""],
             trap="""Quoting the speed-up without saying at which load. The same setting that helps one user slows down a full server.""",
             check="""α = 1 must give γ + 1 tokens, and α = 0 exactly one. Both follow from the series."""),
        dict(idea="""What matters is the shape of the speed curve. Where it bends down (above the knee) spreading power is best; where each GPU has to
pay 70 W before doing anything, fewer GPUs are best.""",
             steps=[f"""Above the knee speed is a cube root: the first extra watt buys more than the last. Moving a watt from a fast GPU to a slow one
gains, so equal caps win: {j['A']:.1f} against {j['B']:.1f}.""",
                    f"""At 15 kW, 64 GPUs get 234 W each. 64 × 70 = 4,480 W, 30% of the budget, only keeps them on. Total speed {j['all15']:.1f}.""",
                    f"""Look for the best speed per watt of one GPU: below the knee it rises with P (the 70 W is spread over more work), above it
falls. So run every GPU near the knee, {j['knee']:.0f} W: 15,000/{j['knee']:.0f} ≈ {j['n15']} GPUs, total {j['s15']:.1f}.""",
                    f"""If idle GPUs keep drawing 70 W, the 4,480 W are gone anyway. The remaining 10,520 W buy the same speed per watt on any
number of GPUs below the knee, so the choice no longer matters (n from {j['n_knee_idle']} to 64)."""],
             trap="""Carrying “spread the power” from part (a) to part (b). It is right above the knee and wrong below it.""",
             check=f"""Part (c) must equal the equal-cap result of part (b) with 64 GPUs, {j['all15']:.1f}: same power, same GPUs on."""),
        dict(idea="""A GPU's slices are like a shelf with fixed compartments, and there are two kinds of space. Filling one kind perfectly can
strand the other, so a greedy packer loses a whole GPU.""",
             steps=[f"""Add up the demand: {k['mem']} memory slices and {k['comp']} compute slices. Divide by 8 and by 7 and round up: both say at least 5 GPUs.""",
                    f"""Count the slack at 5 GPUs: 35 compute slices less {k['comp']} needed leaves 1. Any layout that wastes 2 needs a sixth GPU.""",
                    """Look at what the packer does: two 3g fill a GPU's memory (4 + 4 = 8) but only 3 + 3 = 6 of its compute. Four 3g make two such
GPUs: 2 wasted, one too many.""",
                    """Search for combinations that use all 7 compute slices: 3 + 2 + 2 = 7 with memory 4 + 2 + 2 = 8. Perfect, if the starts allow it.""",
                    """Starts: 2g may begin at 0, 2 or 4, so two of them cover 0–3. The 3g must then begin at 4, which is allowed. Use this three
times; the fourth 3g takes four 1g; the last six 1g go on the fifth GPU."""],
             trap="""Trusting the packer's 6 because “first-fit decreasing is near-optimal”. Its guarantee is for one resource without position rules.""",
             check=f"""Count the instances in the 5-GPU layout: 3 + 1 = 4 of 3g, 3 × 2 = 6 of 2g, 4 + 6 = 10 of 1g. The packer's answer has {k['ffd']} GPUs."""),
        dict(idea="""First-come-first-served makes a one-minute job wait behind a 100-minute one. LAS lets whoever has received the least go
first, so short jobs finish before long ones get in the way, and the long ones pay.""",
             steps=[f"""Averages: E[S] = 0.9·1 + 0.1·100 = {l['ES']:.1f} min, and E[S²] = {l['ES2']:.1f}. The square is dominated by the rare long jobs; that is the heavy tail.""",
                    f"""Arrival rate from the load: λ = 0.8/{l['ES']:.1f} = {l['lam']:.4f} per minute.""",
                    f"""FCFS: the wait depends on E[S²], not on your own size: {l['Wq']:.0f} min for everyone. A one-minute job waits {l['Wq']:.0f} times its length.""",
                    f"""LAS for x = 1: only work up to 1 minute per job can be ahead of you, so ρ₁ = {l['lam']:.4f}: an almost empty system. T(1) = {l['las']['short']:.2f} min.""",
                    f"""LAS for x = 100: everybody can overtake you, so you see the full load 0.8, squared in the formula: {l['las']['long']:.0f} min.""",
                    f"""Weight by 90% and 10%: {l['ml']:.0f} min against {l['mf']:.0f} min under FCFS."""],
             trap="""Reporting only the mean. It improves, while every tenth job gets several times slower; whether that is acceptable is a policy question.""",
             check="""If all jobs had the same size LAS would have no short jobs to favour, and the mean would get worse. The gain comes from the spread of sizes."""),
    ]


def to_html(ex: dict) -> str:
    steps = "".join(f"<li>{s}</li>" for s in ex["steps"])
    return (f'<div class="sx">'
            f'<div class="t">Explanation</div><h5>The idea</h5><p>{ex["idea"]}</p>'
            f'<h5>Step by step</h5><ol style="margin:2px 0 6px;padding-left:18px">{steps}</ol>'
            f'<h5>The trap</h5><p>{ex["trap"]}</p><h5>Quick check</h5><p>{ex["check"]}</p></div>')
