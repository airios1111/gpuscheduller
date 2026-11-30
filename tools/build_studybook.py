"""Build the study book: every concept and formula behind the GPU Scheduler Lab, explained.

    python tools/build_studybook.py        # writes docs/study-book.html and docs/study-book.pdf

Worked examples and charts are computed from the project's own models and engine constants
at build time, so the book always agrees with the software. tests/test_studybook.py checks it.
"""
from __future__ import annotations

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from build_docs import e, to_pdf  # noqa: E402
from studybook_explain import EXPLAIN  # noqa: E402
import studybook_diagrams as D  # noqa: E402
import gpu_cli  # noqa: E402
import studybook_cuda  # noqa: E402
import studybook_expert  # noqa: E402
from gpusched.live import backend as BE  # noqa: E402
from gpusched.live.algorithms import TIRESIAS_STARVE, TIRESIAS_THRESHOLDS  # noqa: E402
from gpusched.live.agents import DEFAULT_TARGETS, default_params  # noqa: E402
from gpusched.live.facility import Autoscaler, CanaryRollout, CloudBurst, CostMeter  # noqa: E402
from gpusched.web import models as M  # noqa: E402

DOCS = os.path.join(ROOT, "docs")

CSS = """
@page { size: A4; margin: 15mm 14mm 15mm; }
* { box-sizing: border-box; }
body { font: 12.6px/1.55 "Segoe UI", "Helvetica Neue", Helvetica, Arial, sans-serif; color: #0f172a; margin: 0; }
.wrap { max-width: 900px; margin: 0 auto; padding: 24px; }
h1, h2, h3 { line-height: 1.25; }
h2.ch { font-size: 22px; margin: 0 0 4px; } h3 { font-size: 15px; margin: 18px 0 6px; color: #1e3a8a; break-after: avoid; }
p { margin: 6px 0 8px; }
.brk { break-before: page; }
.cover { height: 260mm; background: #0f172a; color: #fff; border-radius: 12px; padding: 60px 50px; display: flex; flex-direction: column; }
.cover h1 { font-size: 40px; margin: 0 0 8px; } .cover .sub { font-size: 18px; color: #cbd5e1; margin: 0 0 30px; }
.cover .bands span { display: inline-block; height: 8px; width: 18%; margin-right: 2%; border-radius: 4px; }
.cover .blurb { margin-top: auto; color: #cbd5e1; font-size: 13.5px; max-width: 560px; }
.part { background: #e2e8f0; border-left: 6px solid #2563eb; padding: 8px 14px; font-weight: 700; font-size: 13px; letter-spacing: .5px;
  text-transform: uppercase; margin: 0 0 12px; border-radius: 0 4px 4px 0; }
.chnum { color: #64748b; font-size: 12px; font-weight: 700; letter-spacing: .6px; text-transform: uppercase; }
.goals { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px 14px; margin: 8px 0 12px; font-size: 12.3px; }
.goals b { color: #334155; } .goals ul { margin: 4px 0 0; padding-left: 18px; }
.fx { border: 1px solid #c7d2fe; background: #eef2ff; border-radius: 8px; padding: 9px 14px 8px; margin: 10px 0 12px; break-inside: avoid; }
.fx .t { font-size: 11px; font-weight: 700; color: #3730a3; text-transform: uppercase; letter-spacing: .5px; }
.fx .t .id { color: #6366f1; margin-right: 6px; }
.fx .x { font: 16px/1.9 "Cambria Math", Cambria, "Times New Roman", serif; text-align: center; margin: 4px 0; }
.fx .w { font-size: 11.8px; color: #334155; border-top: 1px dashed #c7d2fe; padding-top: 5px; }
.fx .w i, .x i { font-family: "Cambria Math", Cambria, "Times New Roman", serif; }
.fr { display: inline-flex; flex-direction: column; vertical-align: middle; text-align: center; margin: 0 3px; line-height: 1.35; }
.fr > span:first-child { border-bottom: 1px solid #0f172a; padding: 0 4px 1px; } .fr > span:last-child { padding: 1px 4px 0; }
.sq { white-space: nowrap; } .sq > span { border-top: 1px solid #0f172a; padding: 0 2px; }
.ux { border: 1px solid #e0e7ff; border-top: none; border-radius: 0 0 8px 8px; margin: -12px 0 14px; padding: 8px 14px 6px; background: #fcfcff; font-size: 12.1px; }
.ux .t { font-size: 11px; font-weight: 700; color: #4f46e5; text-transform: uppercase; letter-spacing: .5px; }
.sx { border: 1px solid #bbf7d0; border-radius: 8px; margin: 8px 0 18px; padding: 8px 14px 6px; background: #f7fef9; font-size: 12.1px; }
.sx .t { font-size: 11px; font-weight: 700; color: #15803d; text-transform: uppercase; letter-spacing: .5px; } .sx h5 { margin: 8px 0 3px; font-size: 11.5px; color: #166534; break-after: avoid; } .sx p { margin: 2px 0 6px; }
.ux h5 { margin: 8px 0 3px; font-size: 11.5px; color: #3730a3; break-after: avoid; } .ux p { margin: 2px 0 6px; } .ux ul { margin: 2px 0 6px; padding-left: 18px; }
.ux table { font-size: 11.5px; margin: 3px 0 6px; } .ux td.sym { white-space: nowrap; font-family: "Cambria Math", Cambria, serif; font-size: 13px; }
.ux td.unit { color: #475569; } .ux th { background: #eef2ff; }
.ex { border-left: 4px solid #0d9488; background: #f0fdfa; padding: 8px 14px; border-radius: 0 8px 8px 0; margin: 10px 0 12px; break-inside: avoid; }
.ex .t { font-weight: 700; color: #0f766e; font-size: 12px; text-transform: uppercase; letter-spacing: .4px; }
.try { border-left: 4px solid #d97706; background: #fffbeb; padding: 8px 14px; border-radius: 0 8px 8px 0; margin: 10px 0 12px; break-inside: avoid; }
.try .t { font-weight: 700; color: #b45309; font-size: 12px; text-transform: uppercase; letter-spacing: .4px; }
.key { border-left: 4px solid #7c3aed; background: #f5f3ff; padding: 8px 14px; border-radius: 0 8px 8px 0; margin: 10px 0 12px; break-inside: avoid; }
.q { border: 1px solid #e2e8f0; border-radius: 8px; padding: 6px 14px; margin: 14px 0 6px; break-inside: avoid; }
.q .t { font-weight: 700; color: #475569; font-size: 12px; text-transform: uppercase; letter-spacing: .4px; } .q ol { margin: 4px 0; padding-left: 20px; }
.chart { margin: 8px 0 12px; break-inside: avoid; text-align: center; }
.chart .cap, .fig .cap { font-size: 11.5px; color: #64748b; text-align: left; margin-top: 2px; }
.fig { margin: 8px 0 12px; break-inside: avoid; } .fig img { width: 100%; border: 1px solid #e2e8f0; border-radius: 6px; }
.fig.diag img { border: none; }
table { border-collapse: collapse; width: 100%; font-size: 12px; margin: 6px 0 12px; break-inside: avoid; }
th { text-align: left; background: #f8fafc; border-bottom: 1px solid #cbd5e1; padding: 5px 7px; } td { border-bottom: 1px solid #e2e8f0; padding: 4px 7px; vertical-align: top; }
table.cli { break-inside: auto; } table.cli tr { break-inside: avoid; } code.cli { background: #f1f5f9; color: #0f172a; font-size: 10.5px; word-break: break-word; }
code { background: #e2e8f0; padding: 0 4px; border-radius: 4px; font-size: 11.5px; }
pre { background: #0f172a; color: #e2e8f0; padding: 9px 13px; border-radius: 8px; font-size: 11.5px; white-space: pre-wrap; break-inside: avoid; }
.toc { columns: 2; column-gap: 28px; font-size: 12.5px; } .toc div { break-inside: avoid; margin-bottom: 8px; }
.toc b { display: block; color: #1e3a8a; font-size: 11.5px; text-transform: uppercase; letter-spacing: .4px; margin-bottom: 2px; }
.toc a { color: #0f172a; text-decoration: none; display: block; }
.sheet td:first-child { white-space: nowrap; color: #6366f1; font-weight: 700; } .sheet td:nth-child(3) { font: 13.5px "Cambria Math", Cambria, serif; }
.gl dt { font-weight: 700; margin-top: 6px; } .gl dd { margin: 0 0 0 16px; color: #334155; }
.ans li { margin-bottom: 5px; }
@media print { .wrap { padding: 0; max-width: none; } a { color: inherit; } }
"""

# ============================================================== math & layout helpers
FORMULAS: list[tuple] = []  # (id, chapter, title, expression)
EXERCISES: list[tuple] = []  # (chapter, question, answer)
CH = {"n": 0, "fig": 0}


def fr(a, b) -> str:
    return f'<span class="fr"><span>{a}</span><span>{b}</span></span>'


def sq(x) -> str:
    return f'<span class="sq">√<span>{x}</span></span>'


def formula(title: str, expr: str, where: str = "") -> str:
    fid = f"F{CH['n']}.{sum(1 for f in FORMULAS if f[1] == CH['n']) + 1}"
    FORMULAS.append((fid, CH["n"], title, expr))
    w = f'<div class="w">{where}</div>' if where else ""
    return f'<div class="fx"><div class="t"><span class="id">{fid}</span>{title}</div><div class="x">{expr}</div>{w}</div>' + explain(fid, title)


def explain(fid: str, title: str) -> str:
    d = EXPLAIN.get(title)
    if not d:
        return ""
    terms = "".join(f"<tr><td class='sym'>{a}</td><td>{b}</td><td class='unit'>{c}</td></tr>" for a, b, c in d["terms"])
    return (f'<div class="ux"><div class="t">Understanding {fid}</div>'
            f'<h5>Every symbol</h5><table class="terms"><tr><th>Term</th><th>Meaning</th><th>Unit / typical value</th></tr>{terms}</table>'
            f'<h5>Where it comes from</h5><p>{d["why"]}</p>'
            f'<h5>What moves it</h5>{d["moves"]}'
            f'<h5>Assumptions and limits</h5><p>{d["limits"]}</p></div>')


def example(title: str, body: str) -> str:
    return f'<div class="ex"><div class="t">Worked example · {title}</div>{body}</div>'


def tryit(body: str) -> str:
    return f'<div class="try"><div class="t">Try it in the lab</div>{body}</div>'


def key(body: str) -> str:
    return f'<div class="key"><b>Key idea.</b> {body}</div>'


def questions(items: list[tuple[str, str]]) -> str:
    for q, a in items:
        EXERCISES.append((CH["n"], q, a))
    return '<div class="q"><div class="t">Check yourself</div><ol>' + "".join(f"<li>{q}</li>" for q, _ in items) + \
        "</ol><div style='font-size:11px;color:#64748b'>Answers in Appendix C.</div></div>"


def table(cols, rows) -> str:
    return "<table><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>" + \
        "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def _fignum(cap: str) -> str:
    CH["fig"] += 1
    return f"<b>Figure {CH['n']}.{CH['fig']}.</b> {cap}"


def fig(src: str, cap: str, diag: bool = False, width: str = "100%") -> str:
    return (f'<div class="fig{" diag" if diag else ""}" style="text-align:center"><img src="{src}" style="width:{width}">'
            f'<div class="cap">{_fignum(cap)}</div></div>')


def diagram(content, cap: str) -> str:
    """An explanatory diagram: an SVG string or a line-chart dict from studybook_diagrams."""
    if isinstance(content, dict):
        return svg_line(content, cap=cap)
    return f'<div class="chart">{content}<div class="cap">{_fignum(cap)}</div></div>'


def metric(result: dict, label: str) -> str:
    for m in result["metrics"]:
        if m["label"] == label:
            return m["value"]
    raise KeyError(label)


def chapter(part: str | None, title: str, goals: list[str], body: str) -> str:
    head = f'<div class="part">{part}</div>' if part else ""
    g = "<div class='goals'><b>After this chapter you can</b><ul>" + "".join(f"<li>{x}</li>" for x in goals) + "</ul></div>"
    return (f'<section class="brk" id="ch{CH["n"]}">{head}<div class="chnum">Chapter {CH["n"]}</div>'
            f'<h2 class="ch">{title}</h2>{g}{body}</section>')


# ============================================================== SVG charts
def _fmt(v: float) -> str:
    a = abs(v)
    for div, suf in ((1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")):
        if a >= div:
            return f"{v / div:g}{suf}"
    if a == 0:
        return "0"
    return f"{v:.3g}"


def _ticks(lo: float, hi: float, log: bool) -> list[float]:
    if log:
        e0, e1 = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
        step = max(1, (e1 - e0) // 6)
        return [10.0 ** k for k in range(e0, e1 + 1, step)]
    raw = (hi - lo) / 5 or 1
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    t = math.ceil(lo / step) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 10))
        t += step
    return out


def svg_line(ch: dict, w: int = 660, h: int = 250, cap: str = "") -> str:
    lx, ly = ch.get("logx"), ch.get("logy")
    pts = [(x, y) for s in ch["series"] for x, y in s["points"] if (not lx or x > 0) and (not ly or y > 0)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if ly:  # whole decades, so the top and bottom ticks are labelled
        y0, y1 = 10.0 ** math.floor(math.log10(y0)), 10.0 ** math.ceil(math.log10(y1 * 1.02))
    else:
        y0 = ch.get("ymin", min(0.0, y0))
        y1 = ch.get("ymax", y1 * 1.06 if y1 > 0 else 1)
    if x1 == x0:
        x1 = x0 + 1
    L, R, T, B = 58, 16, 30, 40

    def fx(x):
        return L + (w - L - R) * ((math.log10(x) - math.log10(x0)) / (math.log10(x1) - math.log10(x0)) if lx else (x - x0) / (x1 - x0))

    def fy(y):
        return h - B - (h - T - B) * ((math.log10(y) - math.log10(y0)) / (math.log10(y1) - math.log10(y0)) if ly else (y - y0) / (y1 - y0))

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
         f'font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="10.5">',
         f'<rect width="{w}" height="{h}" fill="#fff"/>',
         f'<text x="{L}" y="15" font-size="12" font-weight="700" fill="#0f172a">{e(ch.get("title", ""))}</text>']
    for b in ch.get("bands", []):
        a_, b_ = fx(max(x0, b["x0"])), fx(min(x1, b["x1"]))
        o.append(f'<rect x="{a_:.1f}" y="{T}" width="{max(0, b_ - a_):.1f}" height="{h - T - B}" fill="{b["color"]}" opacity=".55"/>'
                 f'<text x="{a_ + 3:.1f}" y="{T + 11}" fill="#334155" font-size="9.5">{e(b["label"])}</text>')
    for t in _ticks(x0, x1, lx):
        if x0 <= t <= x1 * 1.0001:
            X = fx(t)
            o.append(f'<line x1="{X:.1f}" x2="{X:.1f}" y1="{T}" y2="{h - B}" stroke="#eef2f7"/>'
                     f'<text x="{X:.1f}" y="{h - B + 13}" text-anchor="middle" fill="#64748b">{_fmt(t)}</text>')
    for t in _ticks(y0, y1, ly):
        if y0 <= t <= y1 * 1.0001:
            Y = fy(t)
            o.append(f'<line x1="{L}" x2="{w - R}" y1="{Y:.1f}" y2="{Y:.1f}" stroke="#eef2f7"/>'
                     f'<text x="{L - 5}" y="{Y + 3:.1f}" text-anchor="end" fill="#64748b">{_fmt(t)}</text>')
    o.append(f'<line x1="{L}" x2="{w - R}" y1="{h - B}" y2="{h - B}" stroke="#94a3b8"/>'
             f'<line x1="{L}" x2="{L}" y1="{T}" y2="{h - B}" stroke="#94a3b8"/>')
    o.append(f'<text x="{(L + w - R) / 2}" y="{h - 8}" text-anchor="middle" fill="#334155">{e(ch.get("xlabel", ""))}</text>')
    o.append(f'<text x="12" y="{(T + h - B) / 2}" text-anchor="middle" fill="#334155" '
             f'transform="rotate(-90 12 {(T + h - B) / 2})">{e(ch.get("ylabel", ""))}</text>')
    for v in ch.get("vlines", []):
        if x0 <= v["x"] <= x1:
            X = fx(v["x"])
            o.append(f'<line x1="{X:.1f}" x2="{X:.1f}" y1="{T}" y2="{h - B}" stroke="#475569" stroke-dasharray="4 3"/>'
                     f'<text x="{X + 3:.1f}" y="{T + 10}" fill="#475569" font-size="9.5">{e(v["label"])}</text>')
    legend = []
    for s in ch["series"]:
        P = [(fx(x), fy(y)) for x, y in s["points"] if (not lx or x > 0) and (not ly or y > 0) and x0 <= x <= x1]
        if not P:
            continue
        if s.get("marker") or len(P) == 1:
            o += [f'<circle cx="{X:.1f}" cy="{Y:.1f}" r="4" fill="{s["color"]}"/>' for X, Y in P]
        else:
            d = " ".join(f"{X:.1f},{Y:.1f}" for X, Y in P)
            dash = ' stroke-dasharray="5 4"' if s.get("dash") else ""
            o.append(f'<polyline points="{d}" fill="none" stroke="{s["color"]}" stroke-width="2"{dash}/>')
        legend.append(f'<span style="white-space:nowrap;margin:0 9px"><span style="display:inline-block;width:12px;height:3px;'
                      f'background:{s["color"]};vertical-align:middle;margin-right:4px"></span>{e(s["name"])}</span>')
    o.append("</svg>")
    cap = _fignum(cap) if cap else cap
    leg = f'<div style="font-size:10.5px;color:#334155;margin:-4px 0 2px">{"".join(legend)}</div>' if len(legend) > 1 else ""
    c = f'<div class="cap">{cap}</div>' if cap else ""
    return f'<div class="chart">{"".join(o)}{leg}{c}</div>'


def svg_gantt(ch: dict, w: int = 660, cap: str = "") -> str:
    lanes = ch["lanes"]
    bars = ch["bars"]
    L, R, T, row = 110, 14, 26, 22
    h = T + row * len(lanes) + 30
    x0 = min(b["start"] for b in bars)
    x1 = max(b["end"] for b in bars)

    def fx(x):
        return L + (w - L - R) * (x - x0) / ((x1 - x0) or 1)

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
         f'font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="10">',
         f'<rect width="{w}" height="{h}" fill="#fff"/>',
         f'<text x="{L}" y="15" font-size="12" font-weight="700" fill="#0f172a">{e(ch.get("title", ""))}</text>']
    for i, lane in enumerate(lanes):
        y = T + i * row
        o.append(f'<text x="{L - 6}" y="{y + 14}" text-anchor="end" fill="#334155">{e(lane)}</text>'
                 f'<line x1="{L}" x2="{w - R}" y1="{y + row}" y2="{y + row}" stroke="#eef2f7"/>')
    for b in bars:
        a_, b_ = fx(b["start"]), fx(b["end"])
        y = T + b["lane"] * row
        o.append(f'<rect x="{a_:.1f}" y="{y + 3}" width="{max(1, b_ - a_ - 1):.1f}" height="{row - 6}" rx="2" fill="{b["color"]}"/>')
        if b_ - a_ > 7 * len(b["label"]) * 0.75:
            o.append(f'<text x="{(a_ + b_) / 2:.1f}" y="{y + 14}" text-anchor="middle" fill="#fff" font-size="9">{e(b["label"])}</text>')
    for t in _ticks(x0, x1, False):
        o.append(f'<text x="{fx(t):.1f}" y="{h - 14}" text-anchor="middle" fill="#64748b">{_fmt(t)}</text>')
    o.append(f'<text x="{(L + w - R) / 2}" y="{h - 2}" text-anchor="middle" fill="#334155">{e(ch.get("xlabel", ""))}</text></svg>')
    c = f'<div class="cap">{_fignum(cap)}</div>' if cap else ""
    return f'<div class="chart">{"".join(o)}{c}</div>'


def chart(result: dict, i: int, cap: str = "", **kw) -> str:
    ch = result["charts"][i]
    return svg_gantt(ch, cap=cap) if ch["type"] == "gantt" else svg_line(ch, cap=cap, **kw)


# ============================================================== front matter
def cover() -> str:
    bands = "".join(f'<span style="background:{c}"></span>' for c in ("#2563eb", "#0d9488", "#7c3aed", "#d97706", "#dc2626"))
    return f"""<div class="cover"><div class="bands">{bands}</div>
<h1 style="margin-top:70px">GPU Scheduler Lab</h1><div class="sub">Study Book · concepts, formulas and worked examples</div>
<div style="font-size:15px;color:#e2e8f0;max-width:600px">From parallel-computing fundamentals to an agentic, feedback-controlled
GPU cluster scheduler, and the physics, economics and LLM workloads around it.</div>
<div class="blurb">Every formula in this book is the one the software uses, and every worked example and chart was computed
by the project's own models when the book was built. Read it next to the running dashboard
(<code style="background:#1e293b;color:#e2e8f0">python main.py --web</code>) and try each example yourself.</div></div>"""


def howto() -> str:
    return f"""<section class="brk"><h2 class="ch">How to use this book</h2>
<p>The book has six parts. They build on each other, but each chapter stands on its own:</p>
{table(["Part", "Chapters", "What you learn"], [
        ["I. Foundations", "1–3", "parallel computers, OS control models, queueing, scaling laws (the LLNL tutorial's core ideas)"],
        ["II. Scheduling a GPU cluster", "4–6", "jobs, gangs, placement, fragmentation, queue orders, backfill, quotas, MIG"],
        ["III. The agentic allocator", "7–10", "the agent hierarchy, modern queue algorithms, the optimizer, preemption, the feedback loop"],
        ["IV. Infrastructure", "11–15", "interconnects and collectives, power and thermal, storage, reliability, economics"],
        ["V. LLM workloads", "16–20", "3D parallelism, inference serving, GPU kernels, RLHF, governance"],
        ["VI. Real GPUs", "21", "the real backend, the job protocol and the job lifecycle"]])}
<p>Each chapter has the same building blocks:</p>
{table(["Box", "Meaning"], [
        ['<span style="color:#3730a3;font-weight:700">F4.2 Formula</span>', "a formula exactly as the software computes it. All formulas are collected in Appendix A."],
        ['<span style="color:#4f46e5;font-weight:700">Understanding F4.2</span>', "directly under every formula: each symbol with its unit and typical value, where the formula comes from "
         "(derivation or intuition), what moves the result (often with a small table computed from the code), and its assumptions and limits"],
        ['<span style="color:#0f766e;font-weight:700">Worked example</span>', "the formula applied to the lab's default numbers (computed from the code)"],
        ['<span style="color:#b45309;font-weight:700">Try it in the lab</span>', "where to see it in the web dashboard (Build NN) or the desktop app"],
        ['<span style="color:#6d28d9;font-weight:700">Key idea</span>', "the one thing to remember"],
        ["Check yourself", "short questions; answers in Appendix C"]])}
<h3>Starting the lab</h3>
<pre>python main.py --web                     # web dashboard on a simulated 64-GPU cluster  → http://127.0.0.1:8050
python main.py                           # desktop app: replay simulator, tutorial, live control
python main.py --web --backend dry-run   # real job processes, simulated GPU readings
python -m unittest discover tests        # the test suite (also checks this book's numbers)</pre>
<p>The web dashboard has 15 <b>builds</b> in 5 phases. Each build combines live controls on the agent-driven cluster with
interactive models. The colour code is the same everywhere: <b style="color:#2563eb">interactive</b>,
<b style="color:#0d9488">batch</b>, <b style="color:#7c3aed">long-running</b> jobs; green = healthy or within target,
amber = warning, red = fault or target missed.</p>
<h3>Notation</h3>
{table(["Symbol", "Meaning", "Symbol", "Meaning"], [
        ["<i>N</i>, <i>p</i>", "processors, GPUs or nodes", "<i>λ</i>", "arrival rate (per second)"],
        ["<i>P</i>", "parallel fraction (ch. 3) or parameter count (ch. 16–19)", "<i>ρ</i>", "utilisation of a server or pool"],
        ["<i>α</i>", "per-message latency (ch. 11) or acceptance rate (ch. 19)", "<i>B</i>", "bandwidth (bytes/s)"],
        ["<i>τ</i>", "checkpoint interval", "<i>M</i>", "mean time between failures/interruptions"],
        ["<i>C</i>", "checkpoint cost (stall)", "<i>w</i>", "a weight; <i>w</i><sub>age</sub> = aging rate"]])}
</section>"""


# ============================================================== Part I
def ch1() -> str:
    lat = M.latency_matrix("numa", 4)
    return chapter("Part I · Foundations of parallel computing", "Parallel computers and memory", [
        "classify parallel machines with Flynn's taxonomy",
        "explain UMA, NUMA and NORMA memory and compute an average memory latency",
        "say why data locality decides performance on large machines"], f"""
<p>A <b>parallel computer</b> runs many instructions at the same time. The LLNL tutorial starts from the von Neumann
machine (one processor that fetches, decodes and executes instructions from one memory) and asks what changes when
there are many processors. Two questions organise everything that follows: <i>how are instruction streams
organised</i> and <i>how is memory shared</i>.</p>
<h3>Flynn's taxonomy</h3>
{table(["Class", "Instruction streams", "Data streams", "Example"], [
        ["SISD", "1", "1", "a classic single-core CPU"],
        ["SIMD", "1", "many", "a GPU warp: 32 threads execute the same instruction on different data"],
        ["MISD", "many", "1", "rare (fault-tolerant flight computers)"],
        ["MIMD", "many", "many", "a cluster of GPU servers; each GPU runs its own kernels"]])}
<p>A GPU cluster is MIMD at the node and GPU level and SIMD inside every GPU (warps, Chapter 18).</p>
<h3>Memory architectures</h3>
<p><b>UMA</b> (uniform memory access): all processors share one memory over one bus, so every access costs the same, but
the bus saturates as more cores use it. <b>NUMA</b> (non-uniform): each socket has local memory; remote memory is reachable
by load/store over an interconnect but costs more per hop. <b>NORMA</b> (no remote memory access): each node only sees its
own memory; remote data must be <i>sent as a message</i> (MPI, NCCL). A GPU cluster is NORMA between nodes and NUMA-like
inside a node (NVLink lets GPUs read each other's memory).</p>
{diagram(D.numa_ring(), "Four NUMA sockets on a ring. Every hop adds 70 ns; the red path from socket 0 to socket 2 crosses two links.")}
{formula("Memory latency between sockets (Build 01 model)",
             "<i>L</i><sub>NUMA</sub>(<i>i</i>,<i>j</i>) = 90 + 70·<i>h</i>(<i>i</i>,<i>j</i>) ns &nbsp;&nbsp; "
             "<i>L</i><sub>UMA</sub> = 100·(1 + 0.012·<i>n</i><sub>busy</sub>) ns &nbsp;&nbsp; "
             "<i>L</i><sub>NORMA</sub> = 2500 + 300·<i>h</i> ns (remote)",
             "<i>h</i>(<i>i</i>,<i>j</i>) = min(|<i>i</i>−<i>j</i>|, <i>S</i>−|<i>i</i>−<i>j</i>|) is the number of hops on a ring of <i>S</i> sockets; "
             "<i>n</i><sub>busy</sub> = busy cores sharing the UMA bus. Local access is 90 ns in NUMA and NORMA.")}
{formula("Average memory latency of a task",
             "<i>L̄</i> = (1 − <i>r</i>)·<i>L</i>(<i>c</i>, home) + <i>r</i>·mean<sub><i>j</i>≠home</sub> <i>L</i>(<i>c</i>, <i>j</i>)",
             "<i>r</i> = fraction of a task's accesses that go to data homed on other sockets, <i>c</i> = the socket of the core running it.")}
{example("NUMA, 4 sockets, 30% remote", f"""<p>Latency matrix row for socket 0: {', '.join(f'{x:.0f}' for x in lat[0])} ns
(0, 1, 2 and 1 hops). A task on its home socket 0 with <i>r</i> = 0.3:
<i>L̄</i> = 0.7·90 + 0.3·({lat[0][1]:.0f}+{lat[0][2]:.0f}+{lat[0][3]:.0f})/3 = <b>{0.7 * 90 + 0.3 * (lat[0][1] + lat[0][2] + lat[0][3]) / 3:.0f} ns</b>.
The same task run on socket 2 (no affinity) pays {0.7 * lat[2][0] + 0.3 * (lat[2][1] + lat[2][2] + lat[2][3]) / 3:.0f} ns: scheduling a task
<i>near its data</i> matters.</p>""")}
{key("the farther the data, the slower the access, by orders of magnitude in NORMA. Good schedulers keep work close to its data "
         "(CPU affinity, NVLink-aware GPU placement, rack-aware job placement).")}
{tryit("<b>Build 01</b>: switch the memory model between UMA, NUMA and NORMA and watch the latency heat map and the average memory latency.")}
{questions([("In which Flynn class is a single GPU warp, and in which a multi-node training job?",
                  "A warp is SIMD (one instruction, 32 data lanes). A multi-node job is MIMD."),
                 ("With 4 NUMA sockets, what is the latency from socket 0 to socket 2?",
                  f"Two hops: 90 + 70·2 = {lat[0][2]:.0f} ns."),
                 ("Why must remote data be sent as a message in NORMA?",
                  "There is no hardware path for loads/stores to another node's memory, so software sends the data (MPI, NCCL) at µs cost.")])}""")


def ch2() -> str:
    smp = M.b01_os("smp", "numa", 64, 4, 0.8)
    sep = M.b01_os("sep", "numa", 64, 4, 0.8)
    amp = M.b01_os("amp", "numa", 64, 4, 0.8)
    return chapter(None, "Operating a parallel machine: control models and queueing", [
        "compare SMP, master–slave (AMP) and separate-supervisor operating systems",
        "use utilisation, Little's law and the M/M/1 waiting factor",
        "read percentiles such as the p95 wait"], f"""
<p>Who decides which processor runs which task? Classic parallel operating systems answer in three ways. The same three
patterns reappear in GPU schedulers, and the lab's agent hierarchy (Part III) is a modern separate-supervisor design.</p>
{table(["Control model", "How it works", "Bottleneck"], [
        ["<b>SMP</b> (symmetric)", "one shared kernel and one ready queue; any core dispatches work while holding the kernel lock", "the lock: cores spin while another core dispatches"],
        ["<b>AMP</b> (master–slave)", "core 0 runs the scheduler and all I/O; the other cores only run user work", "the master core"],
        ["<b>Separate supervisor</b>", "one OS instance and queue per socket; idle sockets steal work by message", "load imbalance, paid for with work stealing"]])}
{diagram(D.os_models(), "The three control models: one locked queue (SMP), a master core (AMP), or one OS per socket that steals work by message.")}
<h3>The tick model behind Build 01</h3>
<p>Time advances in ticks of 10 ns. A task needs 100 ticks of compute plus 50 memory accesses, so its service time is</p>
{formula("Task service time", "<i>s</i> = 100 + 50·<i>L̄</i> / 100 ticks",
             "<i>L̄</i> from F1.2 in ns. Dispatch costs: SMP holds the global lock 6 ticks; the AMP master spends 12 ticks per task; "
             "a separate supervisor dispatches in 2 ticks, plus 60 ticks when it steals a task from another socket.")}
<h3>Queueing in one page</h3>
<p>Every scheduler is a queue in front of servers. Three relations explain most of what you will see on the dashboard.</p>
{diagram(D.queue_system(), "A queue in front of a server, with the three relations used throughout the book.")}
{formula("Utilisation", "<i>ρ</i> = " + fr("<i>λ</i>", "<i>c</i>·<i>μ</i>") + " &nbsp;&nbsp; (stable only if <i>ρ</i> &lt; 1)",
             "<i>λ</i> = arrival rate, <i>μ</i> = 1/<i>s</i> = service rate of one server, <i>c</i> = number of servers.")}
{formula("Little's law", "<i>L</i> = <i>λ</i> · <i>W</i>",
             "average number in the system = arrival rate × average time in the system. It holds for any stable queue; "
             "Chapter 17 uses it to find the decode batch size.")}
{formula("Response time of a single queue (M/M/1)", "<i>T</i> = " + fr("<i>s</i>", "1 − <i>ρ</i>") + " = <i>s</i>·(1 + " + fr("<i>ρ</i>", "1 − <i>ρ</i>") + ")",
             "random arrivals and service times. At <i>ρ</i> = 0.5 a request takes 2× its service time, at 0.9 it takes 10×. "
             "This is why clusters keep <b>headroom</b> for latency-sensitive work.")}
<p><b>Percentiles.</b> The p95 wait is the wait that 95% of jobs beat. Averages hide the unlucky few; interactive users
feel the tail, so the lab's interactive target is a p95 (30 s by default).</p>
{example("64 cores, 4 sockets, 80% load (Build 01)", table(["Model", "Throughput", "Mean response", "Backlog at end", "Bottleneck"], [
        ["SMP", metric(smp, "Throughput"), metric(smp, "Mean response"), metric(smp, "Backlog at end"), "lock contention " + metric(smp, "Kernel lock contention")],
        ["AMP", metric(amp, "Throughput"), metric(amp, "Mean response"), metric(amp, "Backlog at end"), "master busy " + metric(amp, "Master busy")],
        ["Separate supervisor", metric(sep, "Throughput"), metric(sep, "Mean response"), metric(sep, "Backlog at end"), "none at this load"]]) +
        f"<p>The separate supervisor delivers {float(metric(sep, 'Throughput').split()[0]) / float(metric(smp, 'Throughput').split()[0]):.1f}× the SMP throughput: "
        "one global lock does not scale to 64 cores.</p>")}
{key("a single shared decision point (a lock, a master, a central scheduler) eventually limits throughput. "
         "Distributing decisions (per-socket supervisors, per-class agents) scales, at the cost of coordination.")}
{tryit("<b>Build 01</b>: set 64 cores and compare the three control models in the table under the core grid.")}
{questions([("A GPU pool serves requests that take 0.2 s each and receives 4 per second. What is ρ and the M/M/1 response time?",
                  "ρ = 4 × 0.2 = 0.8, T = 0.2 / (1 − 0.8) = 1.0 s, five times the service time."),
                 ("A queue holds on average 12 jobs and each spends 3 minutes in it. What is the arrival rate?",
                  "Little's law: λ = L / W = 12 / 3 min = 4 jobs per minute."),
                 ("Why does the SMP model stop scaling when cores are added?",
                  "Every dispatch holds the single kernel lock, so dispatches are serialised; more cores spend more time spinning on the lock.")])}""")


def ch3() -> str:
    a = M.b01_amdahl(0.95, 1024)
    return chapter(None, "Scaling laws: Amdahl, Gustafson and efficiency", [
        "compute speedup and efficiency with Amdahl's law",
        "explain the difference between strong and weak scaling",
        "reason about granularity, load balance and communication overhead"], f"""
<p>Adding processors only helps the part of a program that can run in parallel. Amdahl's law (1967) makes this precise
for a problem of <i>fixed size</i> (strong scaling).</p>
{formula("Amdahl's law (strong scaling)", "<i>S</i>(<i>N</i>) = " + fr("1", fr("<i>P</i>", "<i>N</i>") + " + (1 − <i>P</i>)") +
             " &nbsp; ≤ &nbsp; " + fr("1", "1 − <i>P</i>"),
             "<i>P</i> = parallel fraction of the runtime, 1 − <i>P</i> = serial fraction, <i>N</i> = processors.")}
{diagram(D.amdahl_bars(), "Amdahl's law as bars: more processors shrink only the blue parallel part; the red serial part stays and sets the ceiling.")}
{formula("Parallel efficiency", "<i>E</i>(<i>N</i>) = " + fr("<i>S</i>(<i>N</i>)", "<i>N</i>"))}
{formula("Gustafson's law (weak scaling)", "<i>S</i><sub>scaled</sub>(<i>N</i>) = <i>N</i> − (1 − <i>P</i>)·(<i>N</i> − 1)",
             "the problem grows with <i>N</i> so that each processor keeps the same amount of work; the serial part stays fixed.")}
{chart(a, 0, "Amdahl speedup for several parallel fractions (log–log). Every curve flattens at 1/(1−P).")}
{example("P = 0.95 on 1,024 GPUs", f"""<p><i>S</i> = 1 / (0.95/1024 + 0.05) = <b>{metric(a, "Speedup (Amdahl)")}</b>, efficiency
{metric(a, "Efficiency")}. The ceiling is 1/0.05 = {metric(a, "Upper bound 1/(1−P)")}. With weak scaling the same machine reaches
{metric(a, "Scaled speedup (Gustafson)")}: training runs grow the batch and the model with the cluster, which is why they scale.</p>""")}
<h3>Granularity, load balance and overhead</h3>
<p><b>Granularity</b> is the ratio of computation to communication. Fine-grained programs synchronise often and pay
latency each time; coarse-grained programs communicate rarely and scale better. <b>Load imbalance</b> means the slowest
worker decides the step time: a synchronous training step waits for its slowest GPU, so one straggler slows every
GPU in the job (the lab's straggler fault shows this). <b>Communication overhead</b> grows with the number of
participants (Chapter 11), so effective <i>P</i> falls as <i>N</i> grows.</p>
{chart(a, 1, "Strong (Amdahl) vs weak (Gustafson) scaling for the same P.")}
{key("the serial fraction sets a hard ceiling for fixed-size problems; large-scale AI training escapes it by growing the "
         "problem (weak scaling) and by overlapping communication with computation.")}
{tryit("<b>Build 01 → Amdahl</b> section: move the parallel fraction and processor count; compare with the table from the LLNL tutorial.")}
{questions([("A job is 99% parallel. What is its maximum possible speedup, and its speedup on 100 GPUs?",
                  f"Maximum 1/0.01 = 100×. On 100 GPUs: 1/(0.99/100 + 0.01) = {M.amdahl(0.99, 100):.1f}×."),
                 ("Why does a straggler GPU hurt a synchronous data-parallel job so much?",
                  "Each step waits for every GPU's gradients, so the step time is set by the slowest GPU; all others idle."),
                 ("What does Gustafson's law assume that Amdahl's does not?",
                  "That the problem size grows with the number of processors, keeping the work per processor constant.")])}""")


# ============================================================== Part II
def ch4() -> str:
    return chapter("Part II · Scheduling a GPU cluster", "Jobs, gangs, topology and placement", [
        "describe a job as pods × GPUs and explain gang scheduling",
        "compare best-fit, first-fit, spread and topology-aware placement",
        "measure fragmentation and the cost of a badly placed job"], f"""
<h3>The cluster and the job model</h3>
<p>The cluster has <i>N</i> identical nodes with <i>G</i> GPUs each (8 in the lab). Inside a node, GPUs are grouped into
<b>NVLink domains</b>: GPUs in one domain talk at hundreds of GB/s. Nodes are grouped into <b>racks</b>; traffic between
racks crosses the network spine. A <b>job</b> asks for <i>pods</i> × <i>GPUs per pod</i>; each pod must fit on one node
(as in Kubernetes). A distributed training job needs <i>all</i> its pods running at once, so it is admitted
<b>all-or-nothing</b>: this is <b>gang scheduling</b>. Without it, half-started jobs hold GPUs while they wait for their
siblings, and two such jobs can deadlock each other.</p>
{diagram(D.topology(), "The topology hierarchy: NVLink domains inside nodes, nodes inside racks, racks joined by the spine, and the speed of four example jobs.")}
<h3>Placement policies</h3>
{table(["Policy", "Chooses the node…", "Good for"], [
        ["Best-fit (bin-pack)", "with the fewest GPUs left after placing", "keeping whole nodes free for big jobs"],
        ["First-fit", "first in index order that fits", "simplicity, speed"],
        ["Spread", "with the most free GPUs", "fault isolation, inference replicas"],
        ["Topology-aware", "one rack first; then the node whose tightest NVLink domain fits best", "multi-GPU and multi-node training"]])}
<h3>Fragmentation</h3>
<p>Free GPUs are only useful if a waiting job can use them. When free GPUs are scattered over partly used nodes, a job
needing a whole node waits although enough GPUs are free in total. The lab measures this directly:</p>
{diagram(D.fragmentation(), "Same 24 busy GPUs, two placements. Spreading strands every free GPU; best-fit keeps a whole node free for a big job.")}
{formula("Fragmentation (stranded free GPUs)", "<i>F</i> = " + fr("Σ<sub><i>n</i>: 0 &lt; free<sub><i>n</i></sub> &lt; <i>G</i></sub> free<sub><i>n</i></sub>", "Σ<sub><i>n</i></sub> free<sub><i>n</i></sub>") + " × 100%",
             "free GPUs on partially used nodes divided by all free GPUs. The live KPI only counts it when at least one node's worth of GPUs is free in total "
             "(otherwise nothing big could start anyway). The replay simulator reports the time-integral of the same ratio.")}
<h3>What a bad placement costs</h3>
<p>The live simulator slows a job down when its GPUs are badly connected, using multiplicative penalties:</p>
{formula("Placement speed", "<i>v</i> = (1 − 0.05)<sup>[spans domains]</sup> · (1 − 0.10)<sup>[spans nodes]</sup> · (1 − 0.15)<sup>[spans racks]</sup> · min<sub>GPUs</sub> slow<sub><i>g</i></sub>",
             "[·] is 1 if true, else 0. slow<sub><i>g</i></sub> &lt; 1 for a straggler GPU. A job's progress grows by <i>v</i>·Δ<i>t</i> seconds of work per second.")}
{example("A 16-GPU job split across two racks", f"""<p>Two pods of 8 GPUs on nodes in different racks: <i>v</i> = 0.90 × 0.85 = <b>{0.9 * 0.85:.3f}</b>.
The job needs {1 / (0.9 * 0.85):.2f}× as long as on two nodes of the same rack (<i>v</i> = 0.90). If one GPU is also a
straggler at 0.6 speed, <i>v</i> = {0.9 * 0.85 * 0.6:.2f}: one slow GPU drags the whole gang.</p>""")}
{fig("images/sim_topo.png", "Desktop replay simulator: topology-aware placement keeps pods inside NVLink domains and racks.", width="88%")}
{key("bin-packing keeps big holes open for big jobs; topology awareness keeps each job's GPUs close together. "
         "Both fight fragmentation, the main reason GPUs sit idle while jobs wait.")}
{tryit("Desktop app → <b>Simulator</b>: run the presets <i>Fragmentation</i> and <i>Topology</i> and compare best-fit with spread. "
           "Web <b>Build 08</b> shows the rack heat map of the live cluster.")}
{questions([("Two nodes have 3 free GPUs each and the rest are full. What is the fragmentation, and can a 1×4 GPU job start?",
                  "F = 6/6 = 100%. No: no single node has 4 free GPUs, although 6 are free in total."),
                 ("Why is gang scheduling necessary for distributed training?",
                  "All workers must run together to exchange gradients; partially started jobs waste GPUs and can deadlock each other."),
                 ("What is the speed of a job whose pods span two nodes in one rack, and also two NVLink domains?",
                  "v = 0.95 × 0.90 = 0.855.")])}""")


def ch5() -> str:
    return chapter(None, "Queues, backfilling, quotas and preemption", [
        "explain FIFO, shortest-job-first and fair-share ordering",
        "describe head-of-line blocking and EASY backfilling with a shadow time",
        "use quotas, borrowing and preemption, and read the scheduling metrics"], f"""
<p>Placement decides <i>where</i>; the queue order decides <i>who goes next</i>. The replay simulator (desktop app) lets you
combine every option and replays the result frame by frame.</p>
{table(["Queue order", "Sort key", "Strength", "Weakness"], [
        ["FIFO", "arrival time", "predictable, fair in time", "small jobs wait behind big ones"],
        ["Shortest job first", "estimated remaining runtime", "minimises mean wait", "needs estimates; can starve big jobs"],
        ["Fair share (DRF)", "team usage ÷ team quota", "teams get their share", "ignores job size"]])}
<h3>When the head of the queue does not fit</h3>
<p><b>Strict</b>: nothing behind the blocked head may start, so GPUs idle. <b>Greedy (skip)</b>: any later job that fits
starts; utilisation is high but a big job may never find enough free GPUs at once and starves. <b>EASY backfilling</b>
gets both: the head gets a reservation, and later jobs may jump ahead only if they do not delay it.</p>
{formula("EASY backfilling", "<i>t</i><sub>shadow</sub> = the earliest estimated time at which the head fits; &nbsp; "
             "backfill job <i>j</i> &nbsp;⇔&nbsp; it fits now and the head still fits at <i>t</i><sub>shadow</sub>",
             "Release running jobs on a scratch copy in order of estimated end until the head fits: that end time is the shadow time. "
             "A candidate that ends before the shadow time always qualifies; a longer one only if it leaves enough GPUs for the head. "
             "The lab checks real placements, not just GPU counts, so fragmentation is respected.")}
{diagram(D.easy_backfill(), "EASY backfilling on 16 GPUs: the head gets a reservation at the shadow time; B1 may jump ahead, B2 may not.")}
<h3>Quotas, borrowing and preemption</h3>
{formula("Admission with quotas (one cohort)", "usage(team) + request ≤ quota(team) &nbsp;&nbsp; or, when borrowing: &nbsp; Σ usage + request ≤ Σ quotas",
             "A borrowed job may be <b>preempted</b> when a team within its own quota needs the GPUs back. Victims are jobs of teams over quota, newest first.")}
<h3>Metrics</h3>
{table(["Metric", "Definition"], [
        ["Wait", "first start − arrival"],
        ["JCT (job completion time)", "completion − arrival"],
        ["Slowdown", "JCT ÷ true runtime (1 = never waited)"],
        ["GPU allocation %", "∫ allocated GPUs d<i>t</i> ÷ (total GPUs × makespan)"],
        ["Makespan", "time of the last event"],
        ["p95 wait", "the wait 95% of jobs beat"]])}
{example("Why backfilling helps", "<p>A 32-GPU head job waits for a 16-GPU job that ends in 2 h; 12 GPUs are free. A 1-hour 8-GPU job "
                                       "can run now: it ends before the shadow time, so the head is not delayed and 8 GPUs that would have idled for 2 h do 1 h of useful work. "
                                       "A 3-hour 8-GPU job would only be allowed if 8 + 32 ≤ the GPUs free at the shadow time.</p>")}
{fig("images/compare.png", "Desktop app: comparing queue orders and blocking modes on the same workload.", width="88%")}
{key("ordering trades mean wait against fairness and starvation. Backfilling with reservations is the classic way to "
         "keep utilisation high without starving big jobs; its quality depends on runtime estimates.")}
{tryit("Desktop app → <b>Simulator</b>: preset <i>EASY backfill</i>, then switch blocking to strict and greedy and compare utilisation and max wait. "
           "Or headless: <code>python main.py --cli --preset \"EASY backfill\" --blocking skip --events</code>.")}
{questions([("What problem does greedy (skip-blocked) scheduling cause that EASY backfilling avoids?",
                  "Starvation of large jobs: small jobs keep taking freed GPUs, so a big job may never find enough free at once."),
                 ("What happens to EASY backfilling when users overestimate runtimes a lot?",
                  "Fewer jobs qualify as backfill candidates (they appear to end after the shadow time), so utilisation drops; underestimates can delay the head."),
                 ("A job waited 10 min and ran 30 min. What is its slowdown?", "JCT = 40 min, slowdown = 40/30 = 1.33.")])}""")


def ch6() -> str:
    r = M.b03_mig()
    return chapter(None, "Partitioning GPUs with MIG", [
        "describe MIG slices and profiles on A100/H100",
        "pack MIG instances with first-fit decreasing and spot invalid layouts"], f"""
<p>Many jobs (notebooks, small inference models) need only part of a GPU. <b>Multi-Instance GPU (MIG)</b> splits one A100 or
H100 into up to seven isolated instances, each with its own SMs, L2 cache slices and memory controllers. Unlike
time-slicing, MIG gives hard isolation: one tenant cannot slow another down.</p>
{table(["Profile", "Compute slices (of 7)", "Memory slices (of 8)", "Valid start offsets"], [
        ["7g", "7", "8", "0"], ["4g", "4", "4", "0"], ["3g", "3", "4", "0, 4"], ["2g", "2", "2", "0, 2, 4"], ["1g", "1", "1", "0 … 6"]])}
{diagram(D.mig_layout(), "MIG geometry: the allowed start offsets of each profile, and a valid full layout (4g + 3g).")}
{formula("An instance fits on a GPU if", "its memory slices [<i>o</i>, <i>o</i> + <i>m</i>) are free at a valid offset <i>o</i> &nbsp; and &nbsp; Σ compute ≤ 7",
             "The packer sorts requests by memory, then compute, largest first, and places each at the first GPU and offset where it fits "
             "(first-fit decreasing). It is a heuristic: optimal for common mixes, not guaranteed optimal for every request.")}
{example("4g + 2×3g + 2g + 3×1g on four A100 40GB", f"<p>Result: GPUs used <b>{metric(r, 'GPUs used')}</b>, compute slices {metric(r, 'Compute slices')}, "
                                                  f"memory slices {metric(r, 'Memory slices')}, unplaced {metric(r, 'Unplaced')}. "
                                                  "Note that a 3g instance uses 4 memory slices but only 3 compute slices: memory, not compute, is often what runs out.</p>")}
{fig("images/mig.png", "MIG layout view in the desktop app.", width="80%")}
{tryit("<b>Build 03 → MIG</b>: request a mix of profiles and see which GPU and offset each instance gets; try a mix that leaves an instance unplaced.")}
{questions([("Why can a 4g and a 3g instance share one GPU, but not two 4g instances?",
                  "4g + 3g = 7 compute slices and 4 + 4 = 8 memory slices (3g starts at offset 4). Two 4g need 8 compute slices > 7, and 4g can only start at 0."),
                 ("What does MIG give that time-slicing does not?", "Hardware isolation of compute, cache and memory bandwidth: predictable performance per tenant.")])}""")


# ============================================================== Part III
def ch7() -> str:
    p = default_params(64)
    return chapter("Part III · The agentic hierarchical allocator", "The agent hierarchy and GPU budgets", [
        "name the agents and what each one decides",
        "compute a class's entitlement and its GPU budget",
        "explain why interactive headroom exists and what it costs"], f"""
<p>The live system is a hierarchy of agents. Each agent owns one kind of decision and works on a shared view of the
cluster. This is the separate-supervisor idea from Chapter 2 applied to GPUs: decisions are spread out, and a
supervisor coordinates them with a feedback loop.</p>
{fig("images/diagram_hierarchy.svg", "The agent hierarchy. The supervisor tunes parameters; class agents start jobs; facility agents act on the infrastructure; node agents watch health.", diag=True, width="92%")}
{table(["Agent", "Decides", "Runs"], [
        ["Supervisor", "class budgets, preemption and reclaim, and every tunable parameter (feedback loop)", "every scheduling pass; control loop every 60 s"],
        ["Interactive agent", "which interactive job starts where (priority + aging, best-fit)", "every pass"],
        ["Batch agent", "which batch jobs start together (SRPT + branch-and-bound optimizer)", "every pass"],
        ["Long-running agent", "big training jobs in strict order, topology-aware placement", "every pass"],
        ["Facility agents", "cost meter, autoscaler, cloud burst, chaos, canary rollouts, predictive maintenance, alerts", "every tick"],
        ["Node agents", "health status per node; cordon a node with ≥ 2 faulty GPUs, uncordon when repaired", "every tick"]])}
<h3>Shares and budgets</h3>
<p>Each class has a guaranteed <b>share</b> of the usable GPUs. Interactive jobs may always use every free GPU. Batch and
long-running jobs may use their unused guarantee, or borrow idle GPUs, but must leave the <b>interactive headroom</b> free.</p>
{formula("Entitlement of class c", "<i>E</i><sub><i>c</i></sub> = <i>G</i><sub>usable</sub> · " + fr("<i>s</i><sub><i>c</i></sub>", "Σ<sub><i>k</i></sub> <i>s</i><sub><i>k</i></sub>"),
             "<i>s</i><sub><i>c</i></sub> = share parameter (defaults: interactive 0.15, batch 0.35, long 0.50). Usable GPUs exclude faulty, cordoned and powered-off ones.")}
{formula("Budget of a batch or long-running class", "<i>b</i><sub><i>c</i></sub> = min( free, &nbsp;max( <i>E</i><sub><i>c</i></sub> − used<sub><i>c</i></sub>, &nbsp; free − <i>H</i> ) )",
             "<i>H</i> = interactive headroom (reserve). For interactive jobs, and for any job that has waited longer than the reclaim wait, <i>b</i> = free: "
             "this <b>starvation guard</b> guarantees that even a job larger than (cluster − headroom) eventually starts.")}
{formula("Default headroom", "<i>H</i><sub>0</sub> = min( max(2, ⌊<i>G</i>/16⌋), ⌊<i>G</i>/4⌋ )",
             "<i>G</i> = GPUs in the cluster: 4 on 64 GPUs, 2 on 8, 0 on a 1–3 GPU machine. The supervisor then tunes it (Chapter 10).")}
{diagram(D.budget_bar(), "Budgets at one moment: used GPUs per class, borrowable free GPUs and the interactive headroom.")}
{example("64-GPU cluster, 10 GPUs free", f"""<p>Defaults: <i>H</i> = {p['reserve'].value:.0f}, shares 0.15/0.35/0.50 → <i>E</i><sub>batch</sub> = 64·0.35 = 22.4.
Batch uses 20 GPUs: guaranteed remainder ⌊22.4 − 20⌋ = 2, borrowable 10 − {p['reserve'].value:.0f} = {10 - p['reserve'].value:.0f}.
Budget = min(10, max(2, {10 - p['reserve'].value:.0f})) = <b>{min(10, max(2, 10 - p['reserve'].value)):.0f} GPUs</b>. The other {p['reserve'].value:.0f} stay free
so an interactive job can start within seconds.</p>""")}
{key("guarantees protect each class; borrowing keeps GPUs busy; headroom buys interactive latency at the price of a few idle GPUs, "
         "and the supervisor tunes that price continuously.")}
{tryit("<b>Live</b> page: the agent panel shows each agent's last action; the parameter panel shows shares and headroom moving under autopilot.")}
{questions([("Batch uses 25 of its 22.4 entitlement, 6 GPUs are free and H = 4. What is the batch budget?",
                  "Guaranteed max(0, ⌊22.4 − 25⌋) = 0; borrowable 6 − 4 = 2; budget = min(6, max(0, 2)) = 2."),
                 ("Why does a job that has waited past the reclaim wait get the full free capacity?",
                  "Otherwise a job larger than (cluster − headroom) could never start: the starvation guard waives the headroom for it.")])}""")


def ch8() -> str:
    def bb(w):
        sizes = [6, 4, 4]
        k = len(sizes)
        vals = [g * (1 + w * (k - r)) for r, g in enumerate(sizes)]
        a, b = vals[0], vals[1] + vals[2]
        return vals, a, b
    v1, a1, b1 = bb(1.0)
    v0, a0, b0 = bb(0.0)
    v2, a2, b2 = bb(0.2)
    return chapter(None, "Queue-ordering algorithms and the lookahead optimizer", [
        "compute effective priority with aging",
        "explain SRPT, Tiresias 2D-LAS and Themis finish-time fairness",
        "describe the branch-and-bound optimizer's objective and bound"], f"""
<p>Each class agent orders its queue with one of five policies, then places jobs. The defaults are: interactive = priority +
aging, batch = SRPT with the optimizer, long-running = priority + aging in strict order.</p>
{formula("Priority with aging", "<i>π</i><sub>eff</sub> = <i>π</i> + <i>w</i><sub>age</sub> · " + fr("<i>t</i><sub>wait</sub>", "60 s"),
             "<i>π</i> = base priority (interactive 80, batch 50, long 30), <i>w</i><sub>age</sub> = priority points per minute of waiting (default 0.5). "
             "Aging makes starvation impossible: every job eventually outranks newcomers.")}
{example("aging", "<p>A batch job (π = 50) that has waited 60 min has π<sub>eff</sub> = 50 + 0.5·60 = <b>80</b>, equal to a newly arrived interactive job. "
                    "It also becomes eligible to preempt lower effective-priority work.</p>")}
{formula("SRPT: shortest remaining processing time", "key = <i>t̂</i><sub>remaining</sub> × GPUs",
             "Orders by remaining GPU-time. Optimal for mean wait on one server when estimates are exact; can starve big jobs, which is why the batch agent adds the starvation guard.")}
{formula("Tiresias 2D-LAS (Gu et al., NSDI 2019)", f"level(<i>j</i>) = 0 if attained &lt; {TIRESIAS_THRESHOLDS[0] / 3600:g} GPU-h; 1 if &lt; {TIRESIAS_THRESHOLDS[1] / 3600:g} GPU-h; else 2 &nbsp;&nbsp; (0 if <i>t</i><sub>wait</sub> ≥ {TIRESIAS_STARVE / 60:g} min)",
             "Attained service = GPU-seconds already received (GPUs × time). Least-attained level first, FIFO inside a level. "
             "Needs <b>no runtime estimates</b>: short jobs finish while still in level 0, long jobs sink to lower levels; starving jobs are promoted.")}
{diagram(D.tiresias_levels(), "Tiresias: jobs sink through priority levels as they receive service; jobs that waited an hour are promoted.")}
{formula("Themis finish-time fairness (Mahajan et al., NSDI 2020)", "<i>ρ</i><sub><i>j</i></sub> = " + fr("(<i>t</i><sub>now</sub> − <i>t</i><sub>submit</sub>) + <i>t̂</i><sub>remaining</sub>", "<i>t̂</i><sub>ideal</sub>"),
             "Expected finish time in this shared cluster divided by the runtime alone on a dedicated cluster. The job with the highest <i>ρ</i> (most unfairly treated) goes first.")}
{example("Themis", "<p>A job estimated at 2 h, submitted 3 h ago, with 1.5 h left: ρ = (3 + 1.5)/2 = <b>2.25</b>. "
                    "It ranks above a job with ρ = 1.4 even if that job is older or smaller.</p>")}
<h3>The branch-and-bound lookahead optimizer</h3>
<p>Starting jobs one at a time in queue order can leave GPUs idle. The batch agent instead looks at a window of the first
<i>K</i> = 10 queued jobs and chooses the <i>set</i> to start together.</p>
{formula("Optimizer objective", "maximise &nbsp; Σ<sub><i>j</i> ∈ chosen</sub> <i>g</i><sub><i>j</i></sub> · (1 + <i>w</i> · (<i>K</i> − <i>r</i><sub><i>j</i></sub>)) &nbsp; subject to node capacities and the class budget",
             "<i>g</i><sub><i>j</i></sub> = GPUs of job <i>j</i>, <i>r</i><sub><i>j</i></sub> = its rank in the queue (0 = head), <i>w</i> = order weight. "
             "<i>w</i> = 0: pure packing (most GPUs started). Large <i>w</i>: close to queue order.")}
{formula("Pruning bound (fractional knapsack)", "UB(<i>i</i>, cap) = Σ values of jobs <i>i</i>… in rank order while they fit, plus a fraction of the first that does not",
             "A branch is cut when value-so-far + UB ≤ best found. Inside the search, each pod is assigned best-fit to a node. The search is exact "
             "for the window, but stops after 20,000 expansions (anytime).")}
{diagram(D.bb_tree(), "The branch-and-bound search for the example below: the bound prunes the whole 'skip J1' branch.")}
{example("8 free GPUs, queue = jobs of 6, 4 and 4 GPUs (K = 3)", table(["Order weight w", "Value of {6}", "Value of {4, 4}", "Chosen", "GPUs used"], [
        ["1.0 (default)", f"{a1:g}", f"{v1[1]:g} + {v1[2]:g} = {b1:g}", "{6}" if a1 > b1 else "{4, 4}", "6" if a1 > b1 else "8"],
        ["0.2", f"{a2:g}", f"{v2[1]:g} + {v2[2]:g} = {b2:g}", "{6}" if a2 > b2 else "{4, 4}", "6" if a2 > b2 else "8"],
        ["0 (pure packing)", f"{a0:g}", f"{v0[1]:g} + {v0[2]:g} = {b0:g}", "{6}" if a0 > b0 else "{4, 4}", "6" if a0 > b0 else "8"]]) +
        "<p>Lowering <i>w</i> trades queue order for packing. The supervisor lowers <i>w</i> automatically when the cluster is fragmented and batch work waits (Chapter 10).</p>")}
{fig("images/live_algorithms.png", "Desktop live tab: per-class algorithm choices.", width="80%")}
{tryit("<b>Live</b> page → agent settings: switch the batch queue between SRPT, Tiresias and Themis; <code>python main.py --bench --scenario \"Batch flood\"</code> compares them headless.")}
{questions([("An interactive job (π = 80) has waited 2 min and a batch job (π = 50) 70 min, aging 0.5. Which ranks higher?",
                  "Interactive: 80 + 1 = 81. Batch: 50 + 35 = 85. The batch job ranks higher."),
                 ("Why does Tiresias work without runtime estimates?",
                  "It orders by service already received, which is known exactly; short jobs finish before they leave the top level."),
                 ("With w = 1, why does the optimizer start the 6-GPU job and leave 2 GPUs idle?",
                  f"Its rank bonus makes it worth {a1:g}, more than {b1:g} for the two 4-GPU jobs; w = 1 favours queue order over packing.")])}""")


def ch9() -> str:
    return chapter(None, "Preemption, reclaim and checkpoint-aware victims", [
        "explain the two preemption paths: urgent interactive and quota reclaim",
        "choose victims that lose the least work"], f"""
<p>Preemption stops a running job so another can start. It is how the supervisor keeps its promises: interactive latency
and class guarantees. Preempted jobs return to the queue and restart from their <b>last checkpoint</b>.</p>
{fig("images/diagram_preemption.svg", "Preemption decision flow.", diag=True, width="86%")}
{table(["Path", "Trigger", "Victims", "Order of victims"], [
        ["Urgent interactive", "an interactive job waited ≥ preempt wait (default 60 s)", "batch/long jobs with lower effective priority, not protected", "borrowers first, then lower priority, then least lost work"],
        ["Quota reclaim", "a batch/long head job waited ≥ reclaim wait (300 s) and its class is under its entitlement", "jobs of classes above their entitlement", "least lost work"]])}
{formula("Work lost by preempting job j", "lost<sub><i>j</i></sub> = (progress<sub><i>j</i></sub> − ckpt<sub><i>j</i></sub>) × GPUs<sub><i>j</i></sub> &nbsp; GPU-seconds",
             "progress since the last checkpoint is thrown away. Victims are added on a scratch copy until the waiting job fits; "
             "then any victim that turns out not to be needed is put back.")}
{diagram(D.checkpoint_timeline("preempt"), "What a preemption costs: everything computed since the last checkpoint is redone.")}
{example("choosing between two victims", "<p>Job A: 8 GPUs, checkpointed 2 min ago → lost = 8 × 120 = 960 GPU-s. "
                                         "Job B: 4 GPUs, checkpointed 25 min ago → 4 × 1500 = 6,000 GPU-s. If either frees enough GPUs, A is preempted: "
                                         "the bigger job is the cheaper victim.</p>")}
{p_lifecycle()}
<p><b>Protected</b> jobs (operator flag) are never preempted. <b>Suspend</b> (interrupt) is the operator's graceful version:
the job checkpoints first, so it loses nothing. The supervisor also limits preemption with a budget (target ≤ 12 per hour):
too many preemptions waste work, so the feedback loop raises the waits (Chapter 10).</p>
{tryit("<b>Build 02</b> or the <b>Live</b> page: press <i>Interactive burst ×20</i> and watch the decision log: "
           "\"preempted … waited 61 s\" lines name each victim and the reason.")}
{questions([("Why prefer a victim that checkpointed recently?", "It loses less work: only progress since its last checkpoint must be redone."),
                 ("What is the difference between Suspend and Preempt?",
                  "Suspend asks the job to checkpoint first and waits for the operator to resume it; preemption kills it immediately, it loses work since its checkpoint, and it is requeued automatically.")])}""")


def p_lifecycle() -> str:
    return fig("images/diagram_job_lifecycle.svg", "Job lifecycle: queued → running → done, with suspend/resume, preemption and failure paths.", diag=True, width="86%")


def ch10() -> str:
    t = DEFAULT_TARGETS
    young = math.sqrt(2 * 30 * 7200)
    return chapter(None, "The feedback loop: control theory for a scheduler", [
        "describe the supervisor's measure → compare → adjust cycle",
        "state each control rule and why it is asymmetric",
        "derive the checkpoint interval from Young's formula"], f"""
<p>Workloads change: interactive storms, batch floods, failures. Fixed parameters are right only for the workload they were
tuned for. The supervisor therefore runs a <b>closed feedback loop</b> every 60 simulated seconds: it measures KPIs over a
sliding window (30 min; 10 min for interactive latency), compares them with targets, and nudges parameters.</p>
{fig("images/diagram_feedback_loop.svg", "The feedback loop: measure KPIs, compare with targets, adjust parameters, observe again.", diag=True, width="92%")}
{table(["KPI", "Target", "Violation counted when"], [
        ["Interactive p95 wait", f"≤ {t['interactive_p95']:.0f} s", "p95 above target"],
        ["GPU utilisation", f"≥ {t['util']:.0f} %", "below target <i>and</i> more GPUs queued than free"],
        ["Long-running max wait", f"≤ {t['long_wait'] / 3600:.0f} h", "above target"],
        ["Preemptions per hour", f"≤ {t['preempt_per_h']:.0f}", "above target"]])}
<p>Health = OK with 0 violations, WARN with 1, BAD with 2 or more.</p>
<h3>Control concepts used</h3>
<p><b>Error</b>: how far a KPI is from its target, normalised. <b>Integral (incremental) action</b>: each cycle changes
a parameter by a step that depends on the error, so persistent error keeps pushing. <b>Asymmetry</b>: react fast when a
target is missed, relax slowly when it is met, which avoids oscillation. <b>Dead band</b>: small errors cause no change.
<b>Smoothing</b>: noisy signals pass through an exponential moving average. <b>Clamping</b>: every parameter has bounds
(anti-windup). <b>Drift to default</b>: when nothing is wrong, parameters relax back.</p>
{formula("Rule 1 · Interactive latency", "<i>e</i> = " + fr("p95 − target", "target") +
             "; &nbsp; <i>e</i> &gt; 0: <i>H</i> ← <i>H</i> + min(3, 1 + 2<i>e</i>)·<i>k</i>, &nbsp; <i>t</i><sub>preempt</sub> ← 0.8·<i>t</i><sub>preempt</sub>",
             "<i>k</i> = max(1, GPUs/64) scales steps to the cluster size. If <i>e</i> &lt; −0.3 (well within target): <i>H</i> ← <i>H</i> − 0.5<i>k</i> only if GPUs idle while other work waits; "
             "<i>t</i><sub>preempt</sub> ← 1.1·<i>t</i><sub>preempt</sub> if preemptions exceed half their budget, else drifts toward 60 s. −0.3 ≤ <i>e</i> ≤ 0 is the dead band.")}
{diagram(D.control_regions(), "Rule 1 as a picture: the headroom step ΔH as a function of the latency error, with the dead band and the cap.")}
{formula("Rule 2 · Shares follow demand", "<i>D</i><sub><i>c</i></sub> ← 0.7·<i>D</i><sub><i>c</i></sub> + 0.3·<i>d</i><sub><i>c</i></sub>; &nbsp; "
             "<i>s</i><sub><i>c</i></sub> ← 0.95·<i>s</i><sub><i>c</i></sub> + 0.05·max(0.05, " + fr("<i>D</i><sub><i>c</i></sub>", "Σ <i>D</i>") + ") + <i>β</i>/4",
             "<i>d</i><sub><i>c</i></sub> = GPUs running + GPUs queued for class <i>c</i>; <i>β</i> = 0.05 for long-running jobs while they starve, else 0.")}
{formula("Rule 3 · Preemption budget", "preemptions/h &gt; target ⇒ <i>t</i><sub>preempt</sub> ← 1.3·<i>t</i><sub>preempt</sub>, &nbsp; <i>t</i><sub>reclaim</sub> ← 1.3·<i>t</i><sub>reclaim</sub>")}
{formula("Rule 4 · Starvation of long jobs", "long wait &gt; target ⇒ <i>w</i><sub>age</sub> ← <i>w</i><sub>age</sub> + 0.25, &nbsp; <i>t</i><sub>reclaim</sub> ← 0.85·<i>t</i><sub>reclaim</sub>; &nbsp; else <i>w</i><sub>age</sub> ← 0.97·<i>w</i><sub>age</sub> + 0.03·0.5")}
{formula("Rule 5 · Checkpoint interval (Young, 1974)", "<i>τ</i><sub>opt</sub> = " + sq("2 · <i>C</i> · <i>M</i>") + ", &nbsp; <i>M</i> = " + fr("3600 s", "interruptions per hour"),
             "<i>C</i> = cost of one checkpoint (30 s in the live system), <i>M</i> = mean time between interruptions of long-running jobs (preemptions and failures). "
             "With no interruptions the interval drifts back toward 30 min.")}
{formula("Rule 6 · Packing vs order", "util &lt; target ∧ batch queued ∧ fragmentation &gt; 30% ⇒ <i>w</i> ← 0.9·<i>w</i>; &nbsp; else <i>w</i> ← 0.9·<i>w</i> + 0.1·1.0")}
<h3>Where Young's formula comes from</h3>
<p>Checkpointing every <i>τ</i> seconds costs <i>C</i>/<i>τ</i> of the time. A failure loses on average half an interval of work,
<i>τ</i>/2, once every <i>M</i> seconds. The wasted fraction is <i>W</i>(<i>τ</i>) ≈ <i>C</i>/<i>τ</i> + <i>τ</i>/(2<i>M</i>).
Setting d<i>W</i>/d<i>τ</i> = −<i>C</i>/<i>τ</i>² + 1/(2<i>M</i>) = 0 gives <i>τ</i> = √(2<i>CM</i>). Frequent failures → checkpoint
more often; expensive checkpoints → less often.</p>
{diagram(D.young_chart(), "Young's trade-off: checkpoint overhead falls with τ, lost work rises; the total is lowest where the two are equal.")}
{example("Young's interval", f"<p>Long jobs are interrupted twice an hour → <i>M</i> = 1800 s: <i>τ</i> = √(2·30·1800) = <b>{math.sqrt(2 * 30 * 1800):.0f} s</b> "
                               f"({math.sqrt(2 * 30 * 1800) / 60:.1f} min). Once every 2 h: <i>τ</i> = √(2·30·7200) = {young:.0f} s ({young / 60:.1f} min).</p>")}
{example("an interactive storm", "<p>p95 = 45 s against a 30 s target: <i>e</i> = 0.5, so on a 64-GPU cluster <i>H</i> grows by min(3, 1 + 1) = <b>2 GPUs</b> "
                                  "and the preempt wait falls from 60 s to 48 s in one cycle. Next minute, if p95 is still high, again.</p>")}
{fig("images/live_decisions.png", "The supervisor's decision log explains every change.", width="85%")}
{key("the scheduler is a control system. Targets are the setpoints, parameters are the actuators, and asymmetric, clamped, "
         "smoothed updates keep it stable while the workload changes.")}
{tryit("<b>Live</b> page: start <i>Interactive storm</i>, watch the headroom and preempt-wait chart and the decision log; "
           "then switch autopilot off and compare the p95 KPI.")}
{questions([("p95 = 33 s with a 30 s target. Does Rule 1 change anything?", "e = 0.1 > 0, so yes: H grows by min(3, 1.2)·k and the preempt wait shrinks by 20%."),
                 ("p95 = 25 s with a 30 s target. Does Rule 1 change anything?", "e = −0.17, inside the dead band (−0.3 ≤ e ≤ 0): no change."),
                 ("Why are increases fast and decreases slow?", "Missing a target hurts users now; relaxing slowly avoids oscillating between too much and too little headroom.")])}""")


# ============================================================== Part IV
def ch11() -> str:
    n = M.b07_nccl()
    n1 = M.b07_nccl(message_mb=1)
    f = M.b03_fabric()
    fe = M.b03_fabric(inter="Ethernet 100 GbE per node")
    return chapter("Part IV · Infrastructure", "Interconnects and collective communication", [
        "use the α–β cost model",
        "compare ring and tree all-reduce and find the crossover",
        "compute a hierarchical all-reduce over NVLink and InfiniBand"], f"""
<p>Data-parallel training ends every step with an <b>all-reduce</b>: every GPU contributes its gradients and receives the
sum. Its cost decides how well training scales (Chapter 3). The standard first-order model charges a fixed latency per
message and a time per byte.</p>
{formula("α–β model of one message", "<i>t</i>(<i>n</i>) = <i>α</i> + " + fr("<i>n</i>", "<i>B</i>"),
             "<i>α</i> = per-message latency (µs), <i>n</i> = bytes, <i>B</i> = link bandwidth (bytes/s).")}
{formula("Ring all-reduce", "<i>T</i><sub>ring</sub> = 2(<i>p</i> − 1)·<i>α</i> + 2·" + fr("<i>p</i> − 1", "<i>p</i>") + "·" + fr("<i>n</i>", "<i>B</i>"),
             "reduce-scatter then all-gather around a ring of <i>p</i> participants: bandwidth-optimal (each byte crosses each link about twice), but latency grows linearly with <i>p</i>.")}
{formula("Tree all-reduce", "<i>T</i><sub>tree</sub> = 2·log<sub>2</sub>(<i>p</i>)·<i>α</i> + 2·" + fr("<i>n</i>", "<i>B</i>"),
             "reduce up a binary tree and broadcast down: only log <i>p</i> latency steps, but the full message crosses the busiest link (NCCL pipelines it in chunks).")}
{formula("All-gather (ring)", "<i>T</i><sub>AG</sub> = (<i>p</i> − 1)·<i>α</i> + " + fr("<i>p</i> − 1", "<i>p</i>") + "·" + fr("<i>n</i>", "<i>B</i>"))}
{diagram(D.ring_tree(), "Ring and tree all-reduce: the ring has more latency steps but moves the fewest bytes per link; the tree has log p steps.")}
{chart(n, 0, "All-reduce time vs message size on 64 nodes (α = 6 µs, B = 50 GB/s). Tree wins for small messages, ring for very large ones.")}
{example("64 nodes, α = 6 µs, B = 50 GB/s", f"<p>64 MB: ring {metric(n, 'Ring AllReduce')}, tree {metric(n, 'Tree AllReduce')}. "
                                            f"1 MB: ring {metric(n1, 'Ring AllReduce')}, tree {metric(n1, 'Tree AllReduce')} — latency dominates. "
                                            f"The crossover where ring becomes faster is {metric(n, 'Crossover size')}.</p>")}
<h3>Hierarchical all-reduce</h3>
<p>Real clusters have two tiers: fast NVLink inside a node (450 GB/s per direction on NVLink 4) and slower NICs between nodes
(50 GB/s per GPU for 400 Gb/s InfiniBand). NCCL first reduces inside each node, then all-reduces each GPU's 1/<i>g</i> shard
across nodes, one NIC per GPU (rail-optimised).</p>
{formula("Hierarchical all-reduce", "<i>T</i> = 2" + fr("<i>g</i>−1", "<i>g</i>") + fr("<i>n</i>", "<i>B</i><sub>intra</sub>") + " + 2(<i>g</i>−1)<i>α</i><sub>intra</sub> &nbsp;+&nbsp; 2" +
             fr("<i>N</i>−1", "<i>N</i>") + fr("<i>n</i>/<i>g</i>", "<i>B</i><sub>inter</sub>") + " + 2(<i>N</i>−1)<i>α</i><sub>inter</sub> &nbsp;+&nbsp; [no GPUDirect] 2" + fr("<i>n</i>/<i>g</i>", "<i>B</i><sub>PCIe</sub>"),
             "<i>g</i> = GPUs per node, <i>N</i> = nodes. Without GPUDirect RDMA inter-node data is staged through host memory over PCIe twice.")}
{diagram(D.hierarchical_allreduce(), "Hierarchical all-reduce over two nodes: NVLink inside each node, one network rail per GPU between nodes.")}
{formula("Bus bandwidth (NCCL convention)", "busbw = " + fr("<i>n</i>", "<i>T</i>") + " · " + fr("2(<i>p</i> − 1)", "<i>p</i>"),
             "algorithm bandwidth <i>n</i>/<i>T</i> rescaled so it can be compared with the hardware link speed.")}
{example("10 GB on 16 nodes × 8 GPUs", f"<p>NVLink 4 + InfiniBand NDR: {metric(f, 'AllReduce time')}, bottleneck {metric(f, 'Bottleneck')} "
                                       f"({f['metrics'][1]['sub']}), bus bandwidth {metric(f, 'Bus bandwidth')}. With 100 GbE per node instead: "
                                       f"{metric(fe, 'AllReduce time')} — {float(fe['metrics'][0]['value'].split()[0]) * 1000 / float(f['metrics'][0]['value'].split()[0]):.0f}× slower. "
                                       "The network between nodes, not NVLink, decides scaling.</p>")}
{key("latency (α) dominates small messages and many participants; bandwidth (B) dominates big messages. "
         "That is why NCCL switches between tree and ring, and why topology-aware placement keeps jobs inside NVLink domains and racks.")}
{tryit("<b>Build 07</b> (NCCL): sweep message size and node count. <b>Build 03</b> (fabric): switch NVLink/PCIe and InfiniBand/Ethernet, toggle GPUDirect.")}
{questions([("Ring all-reduce of 1 GB on 8 GPUs with B = 100 GB/s, ignoring α?", "2·(7/8)·1/100 s = 17.5 ms."),
                 ("Why does the tree win for small messages?", "Its latency term grows with log2 p instead of p: 2·6 = 12 α steps on 64 nodes instead of 126."),
                 ("What does GPUDirect RDMA remove?", "The two copies through host memory over PCIe; the NIC reads and writes GPU memory directly.")])}""")


def ch12() -> str:
    p7 = M.b05_power(tdp=700)
    p4 = M.b05_power(tdp=400)
    cm = CostMeter()
    knee = BE.IDLE_W + BE.VOLTAGE_KNEE * (BE.TDP_MAX - BE.IDLE_W)
    t_bal = 25 + 0.075 * 700
    return chapter(None, "Power, heat and the cost meter", [
        "compute performance under a power cap and find the most efficient cap",
        "follow GPU temperature, fan curves and thermal throttling",
        "compute facility power, PUE and the $/hour burn rate"], f"""
<h3>Power capping</h3>
<p>Dynamic power of CMOS logic is <i>P</i> ∝ <i>f</i>·<i>V</i>², and the voltage must rise with the clock (<i>V</i> ∝ <i>f</i>), so
<i>P</i> ∝ <i>f</i>³: the clock falls only with the cube root of the power cut. Below about half of TDP the voltage is at its
minimum and the clock falls linearly.</p>
{formula("Relative speed under a power cap (live simulator and Build 05)",
             "<i>v</i>(<i>c</i>) = (" + fr("<i>c</i> − 70", "700 − 70") + ")<sup>1/3</sup> &nbsp; if <i>c</i> ≥ <i>c</i><sub>knee</sub>; &nbsp;&nbsp; "
             "<i>v</i>(<i>c</i>) = 0.5<sup>1/3</sup>·" + fr("<i>c</i> − 70", "<i>c</i><sub>knee</sub> − 70") + " &nbsp; otherwise",
             f"<i>c</i> = cap in W (H100 SXM: 700 W TDP, 70 W idle), <i>c</i><sub>knee</sub> = 70 + 0.5·(700 − 70) = {knee:.0f} W.")}
{diagram(D.power_curve_chart(), "Why capping is cheap: above the knee speed falls with the cube root of power (blue far above the dashed power line).")}
{formula("Energy efficiency including the server", "<i>η</i>(<i>c</i>) = " + fr("989 TFLOPS · <i>v</i>(<i>c</i>)", "<i>c</i> + 150 W") + " &nbsp; TFLOPS/W",
             "150 W = this GPU's share of CPUs, memory, NICs and fans, which a GPU cap does not reduce. Without it the model would always favour the lowest cap.")}
{chart(p4, 1, "TFLOPS per watt vs cap: the optimum is well below TDP.")}
{example("capping an H100 at 400 W", f"<p>Speed {metric(p4, 'Performance at cap')} of full, efficiency {metric(p4, 'Efficiency')} vs {metric(p7, 'Efficiency')} at 700 W. "
                                     f"Power falls 43% for 19% less speed. The most efficient cap is {metric(p7, 'Most efficient cap')}. "
                                     "Capping is the right tool when power, not GPUs, is the limit.</p>")}
<h3>Temperature and throttling</h3>
{formula("GPU power and temperature (live simulator)", "<i>P</i> = 70 + (<i>c</i> − 70)·<i>u</i>; &nbsp; <i>T</i><sub>target</sub> = 25 + 0.075·<i>P</i> + Δ<sub>fan</sub> + Δ<sub>spike</sub>; &nbsp; "
             "<i>T</i> ← <i>T</i> + (<i>T</i><sub>target</sub> − <i>T</i>)·min(1, Δ<i>t</i>/30 s)",
             "<i>u</i> = utilisation (0–1). Δ<sub>fan</sub>: quiet +10 °C, balanced 0, performance −8 °C. A thermal-spike fault adds 25 °C. "
             "The last step is a first-order lag: temperature approaches its target with a 30 s time constant.")}
{formula("Thermal throttling with hysteresis", "<i>T</i> ≥ 87 °C ⇒ throttled (speed × 0.7); &nbsp; <i>T</i> ≤ 82 °C ⇒ released",
             "The 5 °C gap (hysteresis) prevents rapid on/off switching. A throttled GPU slows its whole job (gang).")}
{example("fan curves at full power", f"<p>At 700 W: balanced fans → <i>T</i> ≈ {t_bal:.1f} °C (fine); quiet fans → {t_bal + 10:.1f} °C ≥ 87 °C → "
                                     f"<b>throttled</b>, the job runs at 70% speed. Performance fans → {t_bal - 8:.1f} °C, but cooling power rises from 5% to 10% of IT power. "
                                     f"A 400 W cap with quiet fans: {25 + 0.075 * 400 + 10:.1f} °C, no throttling.</p>")}
{diagram(D.hysteresis_chart(), "A GPU at full load with quiet fans cycles between 87 °C (throttle on) and 82 °C (throttle off); shaded = throttled at 70% speed.")}
<h3>The cost meter</h3>
{formula("Facility power and burn rate", "PUE = 1.15 + <i>f</i><sub>fan</sub>; &nbsp; <i>P</i><sub>facility</sub> = <i>P</i><sub>IT</sub>·PUE; &nbsp; "
             f"$/h = GPUs<sub>powered</sub> · ${cm.gpu_price_hr:.2f} + <i>P</i><sub>facility</sub>[kW] · ${cm.energy_price:.2f}",
             "<i>f</i><sub>fan</sub> = cooling as a fraction of IT power (quiet 0.02, balanced 0.05, performance 0.10). $2.50/GPU-h stands for amortised hardware and operations. "
             "TFLOPS/W = Σ 989·<i>u</i>·<i>v</i>(<i>c</i>) ÷ IT watts.")}
{example("64 GPUs, 48 busy at ~90%", f"<p>IT power ≈ 48·(70 + 630·0.9) + 16·60 ≈ {(48 * (70 + 630 * 0.9) + 16 * 60) / 1000:.1f} kW; with balanced fans PUE = 1.20 → "
                                    f"{(48 * (70 + 630 * 0.9) + 16 * 60) / 1000 * 1.2:.1f} kW; burn ≈ 64·2.50 + {(48 * (70 + 630 * 0.9) + 16 * 60) / 1000 * 1.2:.1f}·0.12 = "
                                    f"<b>${64 * 2.5 + (48 * (70 + 630 * 0.9) + 16 * 60) / 1000 * 1.2 * 0.12:.0f}/h</b>. Hardware, not energy, dominates the hourly cost.</p>")}
{tryit("<b>Build 05</b>: move the TDP slider and watch job speed, temperatures and $/h on the live cluster. "
           "<b>Build 06</b>: the cost and energy panel. Inject a <i>thermal spike</i> and watch the throttle flag.")}
{questions([("What is the relative speed at a 550 W cap?", f"(480/630)^(1/3) = {BE.power_perf(550):.3f}, i.e. {100 * BE.power_perf(550):.0f}% of full speed."),
                 ("Why is there a 5 °C gap between throttle and release?", "Hysteresis: without it a GPU near 87 °C would switch throttling on and off every tick."),
                 ("PUE is 1.25 and IT power 40 kW. What is the facility power?", "40 × 1.25 = 50 kW.")])}""")


def ch13() -> str:
    io = M.b06_io()
    io2 = M.b06_io(gpus_per_node=8, gb_per_gpu_s=2.0, hit=0.5)
    return chapter(None, "Feeding the GPUs: storage I/O", [
        "compute effective read bandwidth with a local NVMe cache",
        "decide whether a node's GPUs are I/O-starved"], f"""
<p>A GPU can only compute as fast as data arrives. Training reads datasets and checkpoints from shared storage over the
network; a local NVMe cache on each node serves repeated reads much faster.</p>
{formula("Effective read bandwidth with a cache (harmonic mix)", "<i>B</i><sub>eff</sub> = " + fr("1", fr("<i>h</i>", "<i>B</i><sub>NVMe</sub>") + " + " + fr("1 − <i>h</i>", "<i>B</i><sub>net</sub>")),
             "<i>h</i> = cache hit ratio. Time per byte, not bandwidth, adds up: a byte from the cache takes 1/<i>B</i><sub>NVMe</sub>, a miss 1/<i>B</i><sub>net</sub>. "
             "Defaults: NVMe 28 GB/s, network 12.5 GB/s per node.")}
{formula("GPU feed rate", "<i>φ</i> = min(1, " + fr("<i>B</i><sub>eff</sub>", "GPUs × demand per GPU") + ")",
             "Jobs on a node run at <i>φ</i> × their normal speed. Live demand per GPU: batch 1.0, long 0.5, interactive 0.05 GB/s.")}
{diagram(D.io_time_bars(), "The harmonic mix made visible: time to read 1 GB is dominated by the bytes that miss the cache.")}
{chart(io2, 0, "Feed rate vs cache hit ratio for 8 GPUs that each read 2 GB/s.")}
{example("8 GPUs", f"<p>At 0.6 GB/s each (4.8 GB/s per node) and 80% hits: <i>B</i><sub>eff</sub> = {metric(io, 'Effective read bandwidth')}, feed rate "
                   f"{metric(io, 'GPU feed rate')}. At 2 GB/s each (16 GB/s) and 50% hits: <i>B</i><sub>eff</sub> = {metric(io2, 'Effective read bandwidth')}, "
                   f"feed rate {metric(io2, 'GPU feed rate')} — GPUs idle while waiting for data.</p>")}
{key("the slow tier dominates a harmonic mean: raising the hit ratio from 50% to 90% helps far more than a faster cache.")}
{tryit("<b>Build 06</b>: lower the network bandwidth or the hit ratio on the live cluster and watch job speeds and the node heat map.")}
{questions([("With h = 0.9, B_NVMe = 28 and B_net = 12.5 GB/s, what is B_eff?", f"1/(0.9/28 + 0.1/12.5) = {1 / (0.9 / 28 + 0.1 / 12.5):.1f} GB/s.")])}""")


def ch14() -> str:
    a = M.b08_mttr()
    s = M.b08_mttr(async_ckpt=False)
    cr = CanaryRollout()
    return chapter(None, "Reliability: checkpoints, MTTR, prediction, chaos and canaries", [
        "compute checkpoint size, stall, waste and MTTR",
        "compare synchronous and asynchronous checkpoints",
        "forecast an HBM failure from an ECC trend; describe chaos and canary rollouts"], f"""
<p>At scale, failures are routine: a 10,000-GPU job sees a fault every few hours. Reliability engineering is about losing
as little work as possible per failure and recovering fast.</p>
{formula("Checkpoint size", "<i>S</i> = <i>P</i> × bytes per parameter",
             "Mixed-precision Adam keeps ≈ 16 bytes per parameter: 2 (bf16 weights) + 2 (grads) + 12 (fp32 master weights and two Adam moments).")}
{formula("Training stall per checkpoint", "<i>C</i><sub>sync</sub> = " + fr("<i>S</i>", "<i>B</i><sub>storage</sub>") + " &nbsp;&nbsp; <i>C</i><sub>async</sub> = " + fr("<i>S</i>", "<i>B</i><sub>staging</sub>"),
             "Async checkpoints only stall for the copy to host memory (staging) and write to storage in the background.")}
{formula("Wasted GPU time", "<i>W</i>(<i>τ</i>) = " + fr("<i>C</i>", "<i>τ</i>") + " + " + fr("<i>τ</i>/2 + <i>C</i><sub>write</sub>/2 + <i>t</i><sub>restart</sub> + <i>S</i>/<i>B</i><sub>storage</sub>", "<i>M</i>"),
             "first term: checkpoint overhead; second: per failure, half an interval of lost work (plus half a background write if async), restart time and reloading the checkpoint, "
             "once per MTBF <i>M</i>. <i>C</i><sub>write</sub>/2 applies only to async checkpoints.")}
{formula("Mean time to recovery", "MTTR = <i>t</i><sub>restart</sub> + " + fr("<i>S</i>", "<i>B</i><sub>storage</sub>") + " + " + fr("<i>τ</i>", "2"),
             "restart the job, reload the checkpoint, redo the lost half interval.")}
{diagram(D.checkpoint_timeline("fail"), "Anatomy of a failure: restart, reload the checkpoint, redo the lost half interval — together the MTTR.")}
{chart(a, 0, "Wasted GPU time vs checkpoint interval (70B model, MTBF 8 h). Async checkpoints shift the whole curve down and the optimum left.")}
{example("70B model, 16 B/param, 50 GB/s storage, 200 GB/s staging, τ = 30 min, MTBF 8 h",
             f"<p>Checkpoint {metric(a, 'Checkpoint size')}. Stall: sync {metric(s, 'Training stall per checkpoint')}, async {metric(a, 'Training stall per checkpoint')}. "
             f"Waste: sync {metric(s, 'Total waste')}, async {metric(a, 'Total waste')}. MTTR {metric(a, 'MTTR')}. "
             f"Young's optimum: sync {metric(s, 'Optimal interval (Young)')}, async {metric(a, 'Optimal interval (Young)')}.</p>")}
<p>Daly (2006) refined Young's estimate to <i>τ</i> ≈ √(2<i>CM</i>) − <i>C</i> for when <i>C</i> is not small compared with <i>M</i>;
for the numbers in this book the difference is a few seconds.</p>
<h3>Predictive maintenance</h3>
<p>A degrading HBM stack produces a rising count of <i>correctable</i> ECC errors before it fails. The maintenance agent fits
a least-squares line to each GPU's recent counts and forecasts when the count reaches the failure threshold
({BE.ECC_UNCORRECTABLE_AT:.0f} in the simulator).</p>
{formula("Linear trend and time to failure", "<i>b</i> = " + fr("Σ(<i>t</i><sub><i>i</i></sub> − <i>t̄</i>)(<i>y</i><sub><i>i</i></sub> − <i>ȳ</i>)", "Σ(<i>t</i><sub><i>i</i></sub> − <i>t̄</i>)²") +
             " &nbsp;&nbsp; <i>t</i><sub>fail</sub> = " + fr(f"{BE.ECC_UNCORRECTABLE_AT:.0f} − <i>y</i><sub>last</sub>", "<i>b</i>"),
             "<i>y</i> = correctable ECC count at time <i>t</i>; <i>b</i> = errors per second. A positive slope with a short forecast raises an alert: drain the node before the GPU fails.")}
{diagram(D.ecc_chart(), "Predictive maintenance: a least-squares line through noisy ECC counts, extrapolated to the failure threshold.")}
{example("ECC forecast", "<p>Counts of 400, 700 and 1,000 at 0, 1 and 2 h: <i>b</i> = 300 errors/h, so the threshold of 2,000 is reached in "
                         "(2000 − 1000)/300 = <b>3.3 h</b>. Draining now loses one graceful checkpoint instead of an unplanned crash.</p>")}
<h3>Chaos engineering and canary rollouts</h3>
<p>The <b>chaos scheduler</b> injects a random fault (ECC, thermal spike, link drop, straggler) every 15 minutes, to prove the
system recovers. A <b>canary rollout</b> upgrades the GPU driver in waves of {', '.join(f'{w:.1%}' for w in cr.waves)} of the nodes,
each followed by a {cr.soak / 60:.0f}-minute soak.</p>
{formula("Canary rollback rule", "roll back ⇔ <i>v̄</i><sub>upgraded</sub> &lt; 0.95 · <i>v̄</i><sub>baseline</sub> &nbsp; or &nbsp; ≥ 2 faults on upgraded nodes during the soak",
             "<i>v̄</i> = mean benchmark TFLOPS over healthy GPUs. A rollback restores the old driver on every upgraded node.")}
{diagram(D.canary_chart(), "Canary rollout: each wave is soaked before the next; a regression detected after wave 2 rolls every node back.")}
{fig("images/live_faults.png", "Fault injection and recovery in the desktop live tab.", width="80%")}
{tryit("<b>Build 08</b>: checkpoint MTTR model and the sync/async switch on the live cluster. <b>Build 09</b>: predictive maintenance. "
           "<b>Build 11</b>: chaos. <b>Build 12</b>: start a canary rollout of a bad driver and watch it roll back.")}
{questions([("A 7B model at 16 B/param: checkpoint size?", "7e9 × 16 = 112 GB (104 GiB)."),
                 ("Why does an async checkpoint reduce the optimal interval?", "The stall C is smaller, and τ_opt = √(2CM) grows with C, so a cheaper checkpoint can be taken more often."),
                 ("ECC counts rise 50 per hour and stand at 1,900. When is the threshold reached?", "(2000 − 1900)/50 = 2 h.")])}""")


def ch15() -> str:
    t = M.b13_tco()
    c = M.b13_carbon()
    a = Autoscaler()
    cb = CloudBurst()
    return chapter(None, "Elasticity and economics: autoscaling, cloud bursting, TCO and carbon", [
        "describe the autoscaler's scale-up and scale-down rules",
        "model a spot price and decide when to burst to the cloud",
        "compute TCO, cost per GPU-hour, break-even and carbon-aware start times"], f"""
<h3>Autoscaler</h3>
{formula("Scale up and down", f"queued GPUs − free GPUs ≥ {a.scale_up_gpus} ⇒ boot a powered-off node ({a.spin_up:.0f} s); &nbsp; "
             f"node idle ≥ {a.idle_down / 60:.0f} min ∧ queue empty ∧ active nodes &gt; {a.min_nodes} ⇒ power it off",
             "Powered-off nodes cost neither energy nor (in the cost meter) GPU-hours. The boot delay is why some headroom is still needed.")}
<h3>Cloud bursting</h3>
{formula("Spot price (geometric random walk with mean reversion)", "<i>p</i> ← clamp( <i>p</i>·e<sup><i>Z</i></sup> + 0.002·(3 − <i>p</i>), 1.2, 9 ), &nbsp; <i>Z</i> ~ 𝒩(0, (0.02" + sq("Δ<i>t</i>/5") + ")²)",
             "$/GPU-hour, updated every tick Δ<i>t</i> (seconds). Multiplicative noise keeps the price positive; the pull toward $3 keeps it from drifting away.")}
{formula("Burst rule", f"job waited ≥ {cb.threshold_wait:.0f} s ∧ cloud GPUs + job GPUs ≤ {cb.max_gpus} ⇒ run it in the cloud (after {cb.egress_s:.0f} s of data transfer)",
             "Longest-waiting jobs burst first. The cost is GPUs × spot price for the job's duration, so bursting is worth it when waiting costs more than renting.")}
{diagram(D.spot_chart(), "Four hours of the simulated spot price: multiplicative noise with a pull toward $3.")}
<h3>Total cost of ownership</h3>
{formula("Monthly cost and value", "<i>P</i><sub>kW</sub> = " + fr("GPUs · W · (1 + <i>o</i>) · PUE", "1000") + "; &nbsp; cost<sub>month</sub> = <i>P</i><sub>kW</sub> · 730 h · $<sub>kWh</sub> · (0.4 + 0.6<i>u</i>) + " + fr("capex · opex%", "12") +
             "; &nbsp; value<sub>month</sub> = GPUs · 730 · <i>u</i> · <i>v</i>",
             "<i>o</i> = server overhead (CPUs, memory, network: 35%), <i>u</i> = utilisation (idle power ≈ 40% of busy), <i>v</i> = value of a GPU-hour "
             "(cloud-equivalent price or chargeback). Break-even = first month where cumulative value ≥ capex + cumulative cost.")}
{formula("Cost per used GPU-hour", "" + fr("TCO", "GPUs · 730 · months · <i>u</i>"))}
{chart(t, 0, "Cumulative TCO vs value for 512 GPUs over 5 years; the dashed line is straight-line depreciation.")}
{example("512 H100s at $40k, 5 years, 70% utilisation, $2.50/GPU-h value", f"<p>Capex {metric(t, 'Capex')}, 5-year TCO {metric(t, 'TCO')}, "
                                                                          f"cost per used GPU-hour {metric(t, 'Cost per used GPU-hour')}, ROI {metric(t, 'ROI')}, break-even {metric(t, 'Break-even')}. "
                                                                          "Utilisation is the strongest lever: every idle GPU-hour still pays capex.</p>")}
<h3>Carbon-aware scheduling</h3>
{formula("Emissions of a job started at s", "<i>E</i>(<i>s</i>) = <i>P</i><sub>kW</sub> · " + fr("1", "1000") + " ∫<sub><i>s</i></sub><sup><i>s</i>+<i>d</i></sup> <i>I</i>(<i>t</i>) d<i>t</i> &nbsp; kg CO₂; &nbsp; choose <i>s</i>* = argmin <i>E</i>(<i>s</i>) within the deadline window",
             "<i>I</i>(<i>t</i>) = grid carbon intensity (gCO₂/kWh), <i>d</i> = job duration, <i>P</i><sub>kW</sub> = GPUs · W · PUE / 1000.")}
{chart(c, 0, "Synthetic solar-heavy grid: intensity dips at midday. Red band: start now; green band: best start.")}
{example("64 GPUs for 6 h, 24 h window", f"<p>Start now: {metric(c, 'Start now')}. Best start {metric(c, 'Best start')} → {c['metrics'][1]['sub']}: "
                                         f"a {metric(c, 'Saving')} cut just by waiting for the sun.</p>")}
{tryit("<b>Build 07</b>: autoscaler on the live cluster. <b>Build 11</b>: cloud bursting with the spot-price chart. <b>Build 13</b>: TCO and carbon models.")}
{questions([("Why is the spot price modelled with e^Z rather than p + Z?", "Multiplicative steps keep the price positive and make changes proportional to the price, like real markets."),
                 ("Utilisation falls from 70% to 50%. What happens to the cost per used GPU-hour?", "Capex is spread over fewer used hours, so it rises by roughly 70/50 = 1.4× (energy falls slightly).")])}""")


# ============================================================== Part V
def ch16() -> str:
    r = M.b09_3d()
    z0 = M.b09_3d(zero=0)
    return chapter("Part V · LLM workloads", "Training at scale: 3D parallelism", [
        "split a model with data, tensor and pipeline parallelism",
        "compute memory per GPU with ZeRO and activation memory",
        "compute the pipeline bubble and the step time"], f"""
<p>A 70B-parameter model does not fit on one GPU, and one GPU would take years to train it. <b>3D parallelism</b> combines
three ways of splitting the work over DP × TP × PP GPUs:</p>
{table(["Dimension", "Splits", "Communication", "Keep it"], [
        ["Data parallel (DP)", "the batch: every replica sees different data", "gradient all-reduce once per step", "across nodes"],
        ["Tensor parallel (TP)", "each layer's matrices across GPUs", "all-reduce of activations in every layer", "inside one NVLink domain (TP ≤ 8)"],
        ["Pipeline parallel (PP)", "layers into stages", "activations between neighbouring stages", "across nodes, point-to-point"]])}
{diagram(D.parallel3d(), "3D parallelism: TP inside each node, PP across stages, DP across replicas, and the traffic each one creates.")}
{formula("Memory per GPU", "<i>M</i> = " + fr("2<i>P</i>", "TP·PP·[DP]<sub>Z3</sub>") + " + " + fr("2<i>P</i>", "TP·PP·[DP]<sub>Z2</sub>") + " + " + fr("12<i>P</i>", "TP·PP·[DP]<sub>Z1</sub>") + " + <i>A</i>",
             "weights (bf16) + gradients (bf16) + optimizer state (fp32 master weights and two Adam moments). [DP]<sub>Z<i>k</i></sub> = DP if ZeRO stage ≥ <i>k</i>, else 1: "
             "ZeRO-1 shards optimizer state, ZeRO-2 also gradients, ZeRO-3 also weights across data-parallel replicas.")}
{diagram(D.zero_bars(), "Memory per GPU by ZeRO stage for the 70B example: ZeRO-1 is the first configuration that fits in 80 GB.")}
{formula("Activation memory (Korthikanti et al., 2022)", "<i>A</i><sub>layer</sub> = " + fr("<i>s</i>·<i>b</i>·<i>h</i>·(34 + 5<i>a</i><i>s</i>/<i>h</i>)", "TP") + " bytes; &nbsp; <i>A</i> = <i>A</i><sub>layer</sub> · " + fr("<i>L</i>", "PP") + " · min(<i>m</i>, PP)",
             "<i>s</i> = sequence length, <i>b</i> = micro-batch, <i>h</i> = hidden size, <i>a</i> = attention heads, <i>L</i> = layers. With full recomputation only 2<i>sbh</i> per layer is kept. "
             "In 1F1B a stage holds at most PP micro-batches in flight.")}
{formula("Pipeline bubble", "bubble = " + fr("PP − 1", "<i>m</i> + PP − 1") + ", &nbsp; <i>m</i> = " + fr("global batch", "DP · micro-batch"),
             "<i>m</i> = micro-batches per step. The first and last PP − 1 slots of each step leave some stages idle; more micro-batches shrink the bubble.")}
{formula("Step time", "<i>t</i><sub>step</sub> = " + fr("6 · <i>P</i> · tokens · [4/3 if recompute]", "GPUs · peak · MFU") + " · " + fr("1", "1 − bubble"),
             "6<i>P</i> FLOPs per token = 2<i>P</i> forward + 4<i>P</i> backward. MFU = model FLOPs utilisation (45% is typical). Recompute adds one more forward pass.")}
{chart(r, 1, "1F1B pipeline schedule: warm-up forwards (blue), alternating forward/backward, drain. Gaps are the bubble.")}
{example("70B, 80 layers, h = 8192, 64 heads, s = 4096, batch 1024, DP 8 × TP 8 × PP 4, ZeRO-1",
             f"<p>{metric(r, 'GPUs')} GPUs; memory per GPU <b>{metric(r, 'Memory per GPU')}</b> of 80 GB (without ZeRO: {metric(z0, 'Memory per GPU')}, does not fit); "
             f"bubble {metric(r, 'Pipeline bubble')} with <i>m</i> = 128; step time {metric(r, 'Step time')} ({r['metrics'][3]['sub'].split(', ')[1]}).</p>")}
{key("TP goes inside a node, PP across nodes, DP across everything; ZeRO trades extra communication for memory. "
         "The bubble is why you want many micro-batches per step.")}
{tryit("<b>Build 09</b>: change DP/TP/PP, ZeRO and recompute and watch the VRAM bar, the bubble and the step time.")}
{questions([("PP = 8 and 24 micro-batches. What is the bubble?", "7/(24 + 7) = 22.6%."),
                 ("Why must TP stay inside one node?", "TP all-reduces activations in every layer; only NVLink has the bandwidth and latency for that."),
                 ("How many FLOPs does one training step on 4M tokens of a 70B model take?", "6 × 70e9 × 4.19e6 ≈ 1.76e18 FLOPs.")])}""")


def ch17() -> str:
    i = M.b10_inference()
    ic = M.b10_inference(disaggregated=False)
    rf = M.b10_roofline()
    return chapter(None, "Inference serving: roofline, KV cache and disaggregation", [
        "place a kernel on the roofline and decide whether it is compute- or memory-bound",
        "compute prefill time, decode step time, TTFT and TPOT",
        "compare colocated and disaggregated prefill/decode"], f"""
<h3>The roofline</h3>
{formula("Roofline (Williams et al., 2009)", "attainable FLOP/s = min( peak, &nbsp; <i>I</i> × <i>B</i><sub>HBM</sub> ), &nbsp; <i>I</i> = " + fr("FLOPs", "bytes moved") +
             "; &nbsp; ridge <i>I</i>* = " + fr("peak", "<i>B</i><sub>HBM</sub>"),
             "<i>I</i> = arithmetic intensity. Below the ridge a kernel is memory-bound: more FLOPs would not help, fewer bytes would.")}
{chart(rf, 0, "H100 roofline with typical LLM kernels at 70% of the roof.")}
{example("H100 SXM", f"<p>Peak {metric(rf, 'Peak compute')}, HBM {metric(rf, 'HBM bandwidth')}, ridge <b>{metric(rf, 'Ridge point')}</b>. "
                     "Decoding one token at batch 1 reads every weight once for 2 FLOPs per weight (≈ 1 FLOP/byte in bf16): "
                     "deeply memory-bound. Batching 64 requests multiplies the intensity by 64.</p>")}
<h3>Prefill and decode</h3>
<p>Serving an LLM request has two phases. <b>Prefill</b> processes the whole prompt in parallel (compute-bound) and produces the
first token. <b>Decode</b> generates one token at a time; each step reads all weights plus every request's <b>KV cache</b>
(the attention keys and values of all previous tokens), so it is memory-bound.</p>
{diagram(D.request_timeline(), "The life of one LLM request: queueing and prefill decide TTFT; each decode step decides TPOT.")}
{formula("Prefill time", "<i>t</i><sub>prefill</sub> = " + fr("2 · <i>P</i> · prompt tokens", "TP · peak · 0.6"))}
{formula("Decode step time", "<i>t</i><sub>step</sub>(<i>b</i>) = max( " + fr("2<i>P</i> + <i>b</i> · ctx · kv", "TP · <i>B</i><sub>HBM</sub>") + ", &nbsp; " + fr("2<i>P</i> · <i>b</i>", "TP · peak · 0.5") + " )",
             "<i>b</i> = requests in the batch, ctx = average context length (prompt + half the output), kv = KV-cache bytes per token (320 KB for a 70B model with GQA). "
             "Memory term: weights + KV read; compute term: 2<i>P</i> FLOPs per token.")}
{diagram(D.decode_chart(), "Why batching decode is nearly free: the weight read dominates until the batch is large; then KV reads and compute take over.")}
{formula("Batch size from Little's law (continuous batching)", "<i>b</i> = " + fr("<i>λ</i>", "decode replicas") + " · output tokens · TPOT",
             "requests in decode = arrival rate × time each spends decoding. Solved as a fixed point because TPOT itself grows with <i>b</i>; capped at max batch.")}
{formula("Time to first token", "TTFT = <i>t</i><sub>prefill</sub> · (1 + " + fr("<i>ρ</i><sub>p</sub>", "1 − <i>ρ</i><sub>p</sub>") + ") [+ KV transfer], &nbsp; <i>ρ</i><sub>p</sub> = " + fr("<i>λ</i> · <i>t</i><sub>prefill</sub>", "prefill replicas"),
             "M/M/1-style queueing for the prefill pool. TPOT (time per output token) = <i>t</i><sub>step</sub>(<i>b</i>). "
             "Colocated: prefills interrupt decoding, so TPOT is inflated by 1/(1 − <i>ρ</i><sub>p</sub>). Disaggregated: separate pools, plus moving the KV cache (50 GB/s).")}
{chart(i, 1, "Time per output token vs request rate: disaggregation keeps TPOT flat until the decode pool saturates.")}
{example("70B on H100, TP 4, 4 replicas, 8 req/s, prompt 2,000, output 300", table(["", "Disaggregated (2 prefill + 2 decode)", "Colocated (4 replicas)"], [
        ["TTFT", metric(i, "TTFT"), metric(ic, "TTFT")],
        ["TPOT", metric(i, "TPOT"), metric(ic, "TPOT")],
        ["Decode batch", i["metrics"][2]["sub"], ic["metrics"][2]["sub"]]]) +
        "<p>Colocation gives a faster first token (4 replicas share prefill) but slower, burstier decoding; disaggregation gives each phase "
        "its own hardware and SLO. Which wins depends on whether TTFT or TPOT is the binding SLO.</p>")}
{tryit("<b>Build 10</b>: KV-cache disaggregation and roofline models; sweep the request rate and the prefill share.")}
{questions([("A kernel does 50 FLOPs per byte on an H100. Compute- or memory-bound, and its attainable TFLOPS?",
                  f"Memory-bound (50 < {metric(rf, 'Ridge point').split()[0]}): 50 × 3.35 TB/s = 167.5 TFLOPS."),
                 ("Why does decoding get cheaper per token with larger batches?", "The weights are read once per step for all requests in the batch, so the dominant memory cost is shared."),
                 ("ρ_p = 0.75. How much longer than one prefill is the TTFT?", "1 + 0.75/0.25 = 4× the prefill time.")])}""")


def ch18() -> str:
    o = M.b12_occupancy()
    o2 = M.b12_occupancy(regs=128, stride=2)
    return chapter(None, "Inside the GPU: occupancy and memory coalescing", [
        "compute SM occupancy and find the limiting resource",
        "compute the coalescing efficiency of a warp's memory access"], f"""
<p>A GPU streaming multiprocessor (SM) hides memory latency by switching between many resident <b>warps</b> (groups of 32
threads). <b>Occupancy</b> = resident warps ÷ maximum warps (64 on A100/H100). Each block needs registers, shared memory and
warp slots; whichever runs out first limits how many blocks fit.</p>
{formula("Blocks per SM", "blocks = min( ⌊" + fr("64", "<i>w</i>") + "⌋, &nbsp;⌊" + fr("65,536", "<i>r</i><sub>warp</sub> · <i>w</i>") + "⌋, &nbsp;⌊" + fr("smem<sub>SM</sub>", "smem + 1 KB") + "⌋, &nbsp;32 )",
             "<i>w</i> = ⌈threads/32⌉ warps per block; registers are allocated per warp in units of 256: <i>r</i><sub>warp</sub> = ⌈regs · 32 / 256⌉ · 256. "
             "smem<sub>SM</sub> = 228 KB (H100) or 164 KB (A100); 1 KB per block is reserved.")}
{formula("Occupancy", "occ = " + fr("blocks · <i>w</i>", "64"))}
{formula("Coalescing efficiency", "eff = " + fr("32 · elem bytes", "32 B × sectors") + ", &nbsp; sectors = |{ ⌊<i>i</i> · stride · elem / 32⌋ : <i>i</i> = 0…31 }|",
             "A warp's 32 loads are served in 32-byte sectors. Consecutive 4-byte loads (stride 1) need 4 sectors: 100%. Stride 2 needs 8 sectors: 50%.")}
{diagram(D.occupancy_grid(), "Left: the 64 warp slots of one SM filled by 4 blocks of 8 warps. Right: stride-1 vs stride-2 loads and the 32-byte sectors they touch.")}
{example("256 threads/block, 64 registers, 16 KB shared memory on H100", f"<p>8 warps per block; limits: {o['metrics'][1]['sub']}. Occupancy <b>{metric(o, 'Occupancy')}</b>, "
                                                                         f"limited by {metric(o, 'Limiter')}. With 128 registers and stride-2 access: occupancy {metric(o2, 'Occupancy')}, "
                                                                         f"coalescing {metric(o2, 'Coalescing efficiency')}.</p>")}
{chart(o, 0, "Occupancy vs threads per block (64 registers/thread, 16 KB shared memory).")}
{tryit("<b>Build 12</b>: warp/SM profiling model; change registers, threads and stride.")}
{questions([("A kernel uses 32 registers and 128 threads per block, no shared memory, on H100. Occupancy?",
                  f"w = 4, registers/warp = 1024 → 65536/(1024·4) = 16 blocks; warps limit 64/4 = 16; blocks 16 → occupancy 16·4/64 = {M.occupancy('H100 (sm_90)', 128, 32, 0)[1]:.0f}%."),
                 ("Why is stride-2 access half as efficient?", "Each warp touches 8 sectors (256 bytes) to use 128 bytes; half of every sector is wasted.")])}""")


def ch19() -> str:
    r = M.b15_rlhf()
    s = M.b15_speculative()
    return chapter(None, "Post-training: RLHF and speculative decoding", [
        "break an RLHF (PPO) step into generation, scoring and training",
        "compute the speedup of speculative decoding"], f"""
<h3>RLHF with PPO</h3>
<p>Reinforcement learning from human feedback runs four models: the <b>actor</b> (the model being trained) generates answers,
the <b>reward</b> model scores them, a frozen <b>reference</b> model keeps the actor close to where it started, and the
<b>critic</b> estimates values. One PPO step has three phases run in sequence on two GPU pools.</p>
{formula("Phase times", "<i>t</i><sub>gen</sub> = rounds · tokens · max( " + fr("2<i>P</i><sub>actor</sub>", "8 · <i>B</i>") + ", " + fr("2<i>P</i><sub>actor</sub> · <i>b</i>", "8 · peak") + " ); &nbsp; "
             "<i>t</i><sub>score</sub> = " + fr("2(<i>P</i><sub>critic</sub> + <i>P</i><sub>reward</sub> + <i>P</i><sub>ref</sub>) · <i>T</i>", "<i>G</i><sub>train</sub> · peak") + "; &nbsp; "
             "<i>t</i><sub>train</sub> = " + fr("6(<i>P</i><sub>actor</sub> + <i>P</i><sub>critic</sub>) · <i>T</i>", "<i>G</i><sub>train</sub> · peak"),
             "Generation is decode on TP = 8 replicas; <i>b</i> = sequences per replica, capped by KV-cache memory; rounds = ⌈prompts/(replicas · <i>b</i>)⌉. "
             "<i>T</i> = prompts × generated tokens. Peak = 45% MFU, <i>B</i> = 70% of HBM bandwidth.")}
{diagram(D.rlhf_flow(), "RLHF with PPO: generate with the actor, score with three models, update actor and critic, sync the weights back.")}
{chart(r, 0, "One PPO step for four 70B models on 256 GPUs, half of them generating.")}
{example("four 70B models, 256 GPUs, 1,024 prompts × 1,024 tokens", f"<p>Step time {metric(r, 'Step time')}; bottleneck: {metric(r, 'Bottleneck')}; "
                                                                    f"best share of GPUs for generation: {metric(r, 'Best generation share')}. Balancing the two pools is a scheduling problem: "
                                                                    "too few generation GPUs and the trainers wait, too many and generation idles.</p>")}
<h3>Speculative decoding</h3>
<p>A small <b>draft</b> model proposes <i>k</i> tokens; the large <b>target</b> model checks them all in one forward pass and keeps the
longest correct prefix plus one token of its own. Because decode is memory-bound (Chapter 17), checking <i>k</i> tokens costs
about the same as generating one.</p>
{formula("Speedup (Leviathan et al., 2023)", "<i>S</i> = " + fr("1 − <i>α</i><sup><i>k</i>+1</sup>", "(1 − <i>α</i>)(<i>k</i>·<i>c</i> + 1)") +
             " &nbsp;&nbsp; tokens per target pass = " + fr("1 − <i>α</i><sup><i>k</i>+1</sup>", "1 − <i>α</i>"),
             "<i>α</i> = probability a draft token is accepted, <i>k</i> = draft length, <i>c</i> = cost of a draft step relative to a target step.")}
{diagram(D.speculative(), "Speculative decoding: the target verifies four draft tokens in one pass and keeps the accepted prefix plus one token of its own.")}
{chart(s, 0, "Speedup vs draft length for several acceptance rates (c = 0.05).")}
{example("α = 0.7, k = 4, c = 0.05", f"<p>Tokens per target pass {metric(s, 'Tokens per target pass')}, speedup <b>{metric(s, 'Speedup')}</b>; "
                                     f"best <i>k</i> = {metric(s, 'Best k')} ({s['metrics'][2]['sub']}). Longer drafts stop paying off because later tokens are rarely accepted.</p>")}
{tryit("<b>Build 15</b>: RLHF pool split and speculative decoding models; incident replay of the live cluster.")}
{questions([("α = 0.9, k = 4, c = 0.05: speedup?", f"(1 − 0.9^5)/(0.1 · 1.2) = {(1 - 0.9 ** 5) / (0.1 * 1.2):.2f}×."),
                 ("Why is generation often the RLHF bottleneck?", "It is memory-bound decoding, token by token, with a batch limited by KV-cache memory; training is compute-bound and parallel.")])}""")


def ch20() -> str:
    d = M.b14_privacy()
    g = M.b14_georeplication()
    return chapter(None, "Governance and security: privacy, disaster recovery, release gates, TEEs", [
        "relate the DP-SGD noise multiplier to the privacy budget ε",
        "compute RPO and RTO for a region failover",
        "explain model-registry gates and confidential-computing overhead"], f"""
<h3>Differential privacy (DP-SGD)</h3>
<p>DP-SGD clips each example's gradient to norm <i>C</i> and adds Gaussian noise of standard deviation <i>σC</i>. The privacy
budget <i>ε</i> (smaller = more private) bounds how much any single example can change what the model reveals.</p>
{formula("Noise needed (order-of-magnitude bound after Abadi et al., 2016)", "<i>σ</i> ≈ " + fr("2 · <i>q</i> · " + sq("<i>T</i> · ln(1/<i>δ</i>)"), "<i>ε</i>"),
             "<i>q</i> = sampling rate (batch/dataset), <i>T</i> = training steps, <i>δ</i> = failure probability (e.g. 10⁻⁵). For real guarantees use a privacy accountant (e.g. Opacus RDP).")}
{example("ε = 3, δ = 10⁻⁵, q = 0.01, T = 10,000", f"<p><i>σ</i> = {metric(d, 'Noise multiplier σ')}. Halving <i>ε</i> doubles the noise; more steps need more noise (√<i>T</i>).</p>")}
{diagram(D.dp_sgd(), "DP-SGD: clip every example's gradient, sum, add Gaussian noise, then take the optimizer step.")}
<h3>Geo-replication and disaster recovery</h3>
{formula("Recovery point and time objectives", "RPO = 0 (synchronous) or replication lag (asynchronous); &nbsp; RTO = <i>t</i><sub>detect</sub> + <i>t</i><sub>failover</sub>; &nbsp; "
             "full capacity = RTO + (1 − warm) · <i>t</i><sub>scale-up</sub>",
             "RPO = data lost; RTO = time until traffic is served again. warm = fraction of capacity kept running in the standby region.")}
{chart(g, 0, "Region outage drill: detection, failover, scaling the standby, and the data lost (RPO) before the outage.")}
{example("async replication, 30 s lag, 60 s detection, 180 s failover, 50% warm", f"<p>RPO {metric(g, 'RPO')}, RTO {metric(g, 'RTO (serving)')}, full capacity after {metric(g, 'Full capacity')}.</p>")}
<h3>Model registry gates</h3>
<p>A candidate model is promoted only if it passes every gate: accuracy ≥ minimum, toxicity ≤ maximum, p95 latency ≤ maximum,
and regression vs production ≤ maximum. The registry records each model's parent (lineage), so a bad release can be traced
and rolled back.</p>
<h3>Confidential computing (TEE)</h3>
{formula("TEE overhead in the live simulator", "<i>v</i><sub>TEE</sub> = 0.97 · <i>v</i> &nbsp; (single node); &nbsp; 0.97 · 0.95 · <i>v</i> &nbsp; (multi-node)",
             "Encrypting GPU memory traffic and the links between nodes costs a few percent; multi-node jobs pay more because their traffic leaves the trusted boundary.")}
{tryit("<b>Build 13</b>: switch TEE on and watch job speeds. <b>Build 14</b>: DP noise, geo-DR drill and the registry gates.")}
{questions([("What does an RPO of 30 s mean?", "Up to 30 seconds of writes made just before the outage may be lost."),
                 ("ε is lowered from 3 to 1 with everything else fixed. What happens to σ?", "σ ∝ 1/ε, so it triples.")])}""")


# ============================================================== Part VI
def ch21() -> str:
    return chapter("Part VI · Running on real GPUs", "The real backend and the job protocol", [
        "connect the scheduler to real NVIDIA GPUs",
        "make a training script scheduler-aware",
        "map dashboard controls to real actions"], f"""
<p>Everything above runs unchanged on real hardware: the agents talk to a <b>backend</b> interface
(<code>launch</code>, <code>stop</code>, <code>checkpoint</code>, <code>tick</code>, <code>telemetry</code>). <code>SimBackend</code>
simulates GPUs; <code>RealBackend</code> starts real processes and reads <code>nvidia-smi</code>.</p>
{fig("images/diagram_system_architecture.svg", "System architecture: front ends, the controller and agents, and the two backends.", diag=True, width="92%")}
{table(["Mode", "Command"], [
        ["Rehearsal (no GPU)", "<code>python main.py --web --backend dry-run --dry-run-gpus 8</code>"],
        ["One GPU machine", "<code>python main.py --web --backend local</code>"],
        ["Several servers", "each server: <code>python -m gpusched.real.daemon --token T --host 0.0.0.0</code><br>controller: <code>python main.py --web --backend remote --node-urls http://gpu1:7070,… --token T</code>"]])}
<h3>The job protocol</h3>
<p>Each pod runs as a process with <code>CUDA_VISIBLE_DEVICES</code> set to its GPUs and <code>GPUSCHED_JOB_DIR</code> pointing to a
directory kept between restarts. The job and the scheduler talk through two small files, which works on Linux and Windows
without signals:</p>
{table(["File / exit code", "Direction", "Meaning"], [
        ["<code>progress.json</code> {progress, ckpt}", "job → scheduler", "fraction done and fraction saved in the last checkpoint, every few seconds"],
        ["<code>control</code> = checkpoint", "scheduler → job", "save now, update ckpt, delete the file"],
        ["<code>control</code> = stop", "scheduler → job", "save, then exit with code 3 (graceful stop: Suspend, Drain)"],
        ["exit 0", "job", "finished"],
        ["exit 3", "job", "stopped on request; resumes from its checkpoint later"],
        ["other exit code", "job", "failure: requeued from the checkpoint, killed after 3 failures"]])}
{diagram(D.job_protocol(), "The job protocol as a sequence diagram: environment variables in, progress.json out, control requests and exit codes.")}
{formula("Progress seen by the scheduler", "progress<sub>job</sub> = min<sub>pods</sub> progress<sub>pod</sub> × work; &nbsp; ckpt<sub>job</sub> = min<sub>pods</sub> ckpt<sub>pod</sub> × work",
             "A gang job is only as far along as its slowest pod, the same rule as for stragglers (Chapter 4).")}
<p><code>examples/job_template.py</code> implements the protocol in about 60 lines; put your training step where it says
<code>YOUR CODE</code>. Step-by-step setup, troubleshooting and security are in <code>docs/gpu-setup-guide.md</code>.</p>
{table(["Dashboard control", "Real effect"], [
        ["⚡ Allocate / agents start a job", "one process per pod, pinned with CUDA_VISIBLE_DEVICES"],
        ["⏸ Suspend, Drain", "control = stop; killed after a 15 s grace period"],
        ["Preemption, ✖ Terminate", "process killed now; a preempted job restarts from its checkpoint"],
        ["💾 Checkpoint", "control = checkpoint"],
        ["Power cap slider", "nvidia-smi -pl on every GPU (needs root/admin)"],
        ["Telemetry", "nvidia-smi --query-gpu: utilisation, memory, temperature, power, throttle reasons, ECC"],
        ["Failure detection", "uncorrectable ECC rises, a GPU disappears or a node daemon stops answering → fault → restart from checkpoint"]])}
{questions([("Your script exits with code 1 after a crash. What does the scheduler do?", "Treats it as a failure: requeues the job from its last checkpoint; after 3 failures it kills it."),
                 ("Why does the scheduler take the minimum progress over pods?", "All pods of a gang must finish; the slowest pod determines the job's real progress.")])}""")


def ch22() -> str:
    n = 4096
    work = 2 * n ** 3
    tmin = work / 8.1e12
    return chapter(None, "Hands-on: CUDA and the scheduler on a cloud GPU", [
        "get a free NVIDIA GPU in the cloud and check it",
        "compile and run CUDA code with nvcc",
        "run the node daemon and a checkpointing job on real hardware",
        "read the results and fix the usual problems"], f"""
<p>Every chapter so far works without an NVIDIA GPU. This one uses a real one. If your computer has no NVIDIA GPU
(the machine this book was built on has only Intel graphics), rent one for an hour or use a free one. You need nothing
installed locally except a web browser. The notebook <code>examples/cuda_colab.ipynb</code> holds every step; this
chapter explains what each step does and what you should see.</p>
<h3>Where to get a GPU</h3>
{table(["Option", "What you get", "Good for"], [
        ["<b>Google Colab</b> (free tier)", "a Linux VM with one NVIDIA T4 (16 GB), CUDA and nvcc installed; sessions end after some idle time and a few hours of use", "this chapter: everything below runs there"],
        ["Kaggle notebooks", "free T4 or P100 GPUs with a weekly quota", "the same notebook, uploaded"],
        ["Cloud VM (AWS, Google Cloud, Azure)", "your own Linux machine with 1–8 GPUs, root access, billed per hour", "the full dashboard, power caps, several nodes (Chapter 21)"],
        ["GPU rental services", "an SSH login to a GPU machine, often cheaper per hour", "the same as a cloud VM"]])}
<p>With the free option you cannot be root, so the commands that need root (power caps, clock locks, MIG, Appendix E) do
not work there. Everything else in this chapter does.</p>
{diagram(studybook_cuda.cloud_diagram(), "What runs where. Your browser only shows the notebook; the CUDA compiler, the node daemon, the demo job and the GPU all live on the cloud machine.")}

<h3>Step 1: open the notebook on a GPU</h3>
<ol>
<li>Go to <code>colab.research.google.com</code> and sign in with a Google account.</li>
<li><i>File → Open notebook → GitHub</i>. The repository is private: tick <i>Include private repos</i> and allow Colab to
read your GitHub account. Choose <code>gpuscheduller</code> and <code>examples/cuda_colab.ipynb</code>. (Or download the file
and use <i>File → Upload notebook</i>.)</li>
<li><i>Runtime → Change runtime type → T4 GPU → Save</i>. Without this the machine has no GPU and the first cell fails.</li>
<li>Run the cells from top to bottom with <b>Shift+Enter</b>. A cell line starting with <code>!</code> runs a shell command on
the VM; <code>%%writefile name</code> saves the cell as a file.</li>
</ol>
{key("The cloud machine is temporary. When the session ends, every file on it is gone, including compiled programs, checkpoints and the cloned project. Download anything you want to keep.")}

<h3>Step 2: check the GPU (notebook part 1)</h3>
<p><code>nvidia-smi</code> should show a <i>Tesla T4</i>. Its header gives the driver version and the newest CUDA that driver
supports; <code>nvcc --version</code> gives the installed toolkit (Appendix F, <i>Three CUDA versions</i>). The query line shows
compute capability <b>7.5</b>, the number <code>nvcc -arch</code> needs.</p>

<h3>Step 3: compile and run CUDA (parts 2 and 3)</h3>
{table(["Cell", "What it does", "Expected result"], [
        ["<code>%%writefile add.cu</code>", "saves the vector-add program of Appendix F", "<code>Writing add.cu</code>"],
        ["<code>nvcc -O2 -arch=native add.cu -o add && ./add</code>", "compiles for this GPU and runs it", "<code>c[0] = 3.0, c[n-1] = 3.0</code>"],
        ["<code>who.cu</code>", "4 blocks × 64 threads print their indices", "lines like <code>block 2, thread 1 -> i = 129 (warp 0)</code>, blocks in any order"],
        ["<code>-arch=sm_90</code>", "compiles for an H100 only", "<code>CUDA error: no kernel image is available …</code>, caught by the error check"],
        ["CPU vs GPU timing", f"a {n:,} × {n:,} matrix multiply three ways", "the GPU is many times faster than the CPU; the run without synchronize() looks impossibly fast"]])}
<p>The timing cell turns its measurements into a rate with the formula below. The rate falls short of the peak because
no real kernel reaches it and cloud GPUs often run below their boost clock.</p>
{formula("Achieved throughput of a matrix multiply", "rate = " + fr("2<i>n</i>³", "<i>t</i>") + " &nbsp;&nbsp; efficiency = " + fr("rate", "peak"),
             f"For n = {n:,}: 2n³ = {work:.3g} FLOP. At the T4's fp32 peak of 8.1 TFLOP/s that takes at least {tmin * 1e3:.0f} ms.")}
{example("Reading the timing cell", f"Suppose the GPU line shows 25 ms. Rate = {work:.3g} / 0.025 s = {work / 0.025 / 1e12:.1f} TFLOP/s, "
             f"efficiency = {work / 0.025 / 8.1e12:.0%} of the fp32 peak. If the no-synchronize line shows 0.05 ms, it would claim "
             f"{work / 0.05e-3 / 1e12:,.0f} TFLOP/s, far above any GPU: proof that it measured only the launch.")}

<h3>Step 4: GPU commands (part 4)</h3>
<p>The commands of Appendix E on one GPU: <code>nvidia-smi -L</code>, the CSV query, <code>topo -m</code> (a single GPU has no
NVLink, so the matrix is trivial), the clock event reasons, and <code>dmon</code> for five seconds. Run part 4 again while the
demo job of part 5 is running to see utilisation, power and temperature rise.</p>

<h3>Step 5: the scheduler's node daemon on the GPU (part 5)</h3>
<p>Part 5 clones the project and does by hand what the dashboard does through <code>--backend remote</code> (Chapter 21):</p>
<ol>
<li><b>Clone.</b> A private repository needs a GitHub token. Create a <i>fine-grained</i> token with read-only <i>Contents</i>
access to this one repository and paste it into the hidden prompt. It is used once and not stored in the notebook. Delete
the token on GitHub when you are done.</li>
<li><b>Start the daemon</b> (<code>python -u -m gpusched.real.daemon --token …</code>). It prints its name and <code>1 GPU(s)</code>.
<code>/info</code> returns the GPU's name, memory and power limit as read by <code>nvidia-smi</code>.</li>
<li><b>Launch</b> the demo job for 60 s on GPU 0. Every 3 s, <code>/poll</code> shows progress rising, the GPU's utilisation near
100 %, its memory, temperature and power. <code>nvidia-smi --query-compute-apps</code> shows the job's Python process.</li>
<li><b>Checkpoint</b>: <code>ckpt</code> jumps up to the current progress.</li>
<li><b>Suspend</b> (graceful stop): the job saves, exits with <b>code 3</b>, and <code>running</code> becomes false.</li>
<li><b>Resume</b> (<code>resume: true</code>): progress continues from the saved value, not from 0 %. The tail of
<code>output.log</code> shows the job's own messages.</li>
</ol>
{table(["Check", "What it proves"], [
        ["/info shows Tesla T4 with real memory and power limit", "the nvidia-smi parsing of the real backend works on this driver"],
        ["utilisation near 100 % while the job runs", "the job really computes on the GPU it was given (CUDA_VISIBLE_DEVICES)"],
        ["exit code 3 after stop, then resume above 0 %", "the checkpoint protocol works end to end"]])}
<p>These three checks are the first test of the project on real NVIDIA hardware; until now it was tested only with
recorded <code>nvidia-smi</code> output and dry runs. If a reading shows 0 or a step fails, the cell output is the bug report.</p>

<h3>Going further: the full dashboard on a cloud VM</h3>
<p>On a cloud VM or rented GPU machine with SSH access, follow Chapter 21 and <code>docs/gpu-setup-guide.md</code> directly:
<code>python main.py --web --backend local --no-browser</code> on the VM, and <code>ssh -L 8050:127.0.0.1:8050 user@vm</code> from your
computer, then open <code>http://127.0.0.1:8050</code>. With root you can also try the power-cap slider. With several VMs,
run one daemon per VM and <code>--backend remote</code> on one of them.</p>

<h3>Troubleshooting</h3>
{table(["Problem", "Cause and fix"], [
        ["<code>nvidia-smi: command not found</code> / no GPU", "the runtime type is CPU: <i>Runtime → Change runtime type → T4 GPU</i>"],
        ["no GPU available / usage limits", "the free tier has run out for now; try later, use Kaggle, or a paid VM"],
        ["<code>no kernel image is available</code> on add.cu", "compiled for another GPU: use <code>-arch=native</code> (or <code>-arch=sm_75</code> for a T4)"],
        ["git clone: authentication failed", "the token is wrong, expired or lacks read access to this repository"],
        ["<code>No module named gpusched</code>", "the working directory is not the project: run the clone cell (it does <code>%cd gpuscheduller</code>)"],
        ["<code>Address already in use</code> (port 7070)", "a daemon from an earlier run is still alive: run the clean-up cell or <i>Runtime → Restart session</i>"],
        ["everything gone after a break", "the session ended and the VM was deleted: run the notebook again from the top"]])}
{key("Cloud GPUs cost money once you leave a free tier, billed while the machine runs, not only while it computes. Stop or delete paid VMs when you finish, keep the daemon's token secret, and never open port 7070 or 8050 to the internet: use SSH tunnels.")}
{questions([("The timing cell shows 40 ms for the 4,096 × 4,096 fp32 multiply on a T4. What fraction of the 8.1 TFLOP/s peak is that?",
                  f"{work:.3g} FLOP / 0.040 s = {work / 0.04 / 1e12:.1f} TFLOP/s, about {work / 0.04 / 8.1e12:.0%} of the peak."),
                 ("Why does the notebook start the daemon with python -u?",
                  "Python buffers output sent to a pipe, so the daemon's start-up line would not arrive and readline() would wait forever. -u turns the buffering off."),
                 ("After stop, the poll shows code 3 and ckpt 0.68. Where will the job resume, and why not at 0?",
                  "At 68 %: the job saved checkpoint.json before exiting, and on relaunch with resume it reads it back.")])}""")


# ============================================================== appendices
def appendix_formulas() -> str:
    rows = "".join(f"<tr><td>{fid}</td><td>{title}</td><td>{expr}</td></tr>" for fid, _, title, expr in FORMULAS)
    return f"""<section class="brk" id="appA"><div class="chnum">Appendix A</div><h2 class="ch">Formula sheet</h2>
<p>Every formula in the book, in order. Symbols are defined where each formula first appears.</p>
<table class="sheet"><tr><th>No.</th><th>Formula</th><th>Expression</th></tr>{rows}</table></section>"""


GLOSSARY = [
    ("All-reduce", "collective operation in which every participant ends up with the sum (or other reduction) of everyone's data."),
    ("Attained service", "GPU-seconds a job has already received; Tiresias orders by it."),
    ("Backfilling", "starting later jobs ahead of a blocked head if they do not delay its reservation (EASY)."),
    ("Bubble", "idle time of pipeline stages at the start and end of a step."),
    ("Burn rate", "current cost per hour of the cluster: GPU-hours plus energy."),
    ("Canary", "a small first wave of an upgrade, watched before going further."),
    ("Checkpoint", "saved training state from which a job can resume."),
    ("Cordon", "mark a node unschedulable without stopping its running jobs; drain = cordon + stop its jobs gracefully."),
    ("DRF", "dominant resource fairness; with one resource (GPUs) it is max-min fair sharing."),
    ("Entitlement", "a class's guaranteed number of GPUs (share × usable GPUs)."),
    ("Fragmentation", "free GPUs scattered over partly used nodes so that larger jobs cannot use them."),
    ("Gang scheduling", "starting all pods of a job together or not at all."),
    ("Headroom (reserve)", "free GPUs that batch and long-running jobs may not borrow, kept for interactive bursts."),
    ("HBM", "high-bandwidth memory stacked next to the GPU die."),
    ("Hysteresis", "different thresholds for switching on and off, to avoid rapid toggling."),
    ("JCT", "job completion time: completion minus arrival."),
    ("KV cache", "attention keys and values of earlier tokens, kept so each new token need not recompute them."),
    ("MFU", "model FLOPs utilisation: achieved model FLOP/s ÷ peak FLOP/s."),
    ("MIG", "Multi-Instance GPU: hardware partitioning of one GPU into isolated instances."),
    ("MTBF / MTTR", "mean time between failures / mean time to recovery."),
    ("NCCL", "NVIDIA Collective Communications Library (all-reduce, all-gather, …)."),
    ("NUMA / NORMA / UMA", "non-uniform / no-remote / uniform memory access architectures."),
    ("NVLink, NVSwitch", "NVIDIA's GPU-to-GPU links and the switch that connects all GPUs in a node."),
    ("p95", "95th percentile: the value 95% of samples are below."),
    ("Pod", "a group of GPUs of one job that must sit on one node."),
    ("Preemption", "stopping a running job to free GPUs; it restarts from its checkpoint."),
    ("PUE", "power usage effectiveness: facility power ÷ IT power."),
    ("Roofline", "performance bound min(peak, intensity × bandwidth)."),
    ("RPO / RTO", "recovery point objective (data lost) / recovery time objective (downtime)."),
    ("SRPT", "shortest remaining processing time first."),
    ("Straggler", "a slow worker that delays a synchronous job."),
    ("TDP", "thermal design power: the GPU's maximum sustained power (700 W for H100 SXM)."),
    ("TEE", "trusted execution environment (confidential computing)."),
    ("TTFT / TPOT", "time to first token / time per output token in LLM serving."),
    ("ZeRO", "sharding of optimizer state (1), gradients (2) and weights (3) across data-parallel replicas."),
]


def appendix_glossary() -> str:
    return '<section class="brk"><div class="chnum">Appendix B</div><h2 class="ch">Glossary</h2><dl class="gl">' + \
        "".join(f"<dt>{t}</dt><dd>{d}</dd>" for t, d in GLOSSARY) + "</dl></section>"


def appendix_answers() -> str:
    out, cur = [], None
    for chn, q, a in EXERCISES:
        if chn != cur:
            if cur is not None:
                out.append("</ol>")
            out.append(f"<h3>Chapter {chn}</h3><ol class='ans'>")
            cur = chn
        out.append(f"<li><i>{q}</i><br>{a}</li>")
    out.append("</ol>")
    return '<section class="brk"><div class="chnum">Appendix C</div><h2 class="ch">Answers to “Check yourself”</h2>' + "".join(out) + "</section>"


REFS = [
    "Barney, B. <i>Introduction to Parallel Computing</i>. Lawrence Livermore National Laboratory tutorial (hpc.llnl.gov).",
    "Amdahl, G. Validity of the single processor approach to achieving large scale computing capabilities. AFIPS 1967.",
    "Gustafson, J. Reevaluating Amdahl's law. Communications of the ACM, 1988.",
    "Little, J. D. C. A proof for the queuing formula L = λW. Operations Research, 1961.",
    "Lifka, D. The ANL/IBM SP scheduling system (EASY backfilling). JSSPP 1995; Mu'alem & Feitelson, IEEE TPDS 2001.",
    "Ghodsi, A. et al. Dominant Resource Fairness. NSDI 2011.",
    "Gu, J. et al. Tiresias: A GPU cluster manager for distributed deep learning. NSDI 2019.",
    "Mahajan, K. et al. Themis: Fair and efficient GPU cluster scheduling. NSDI 2020.",
    "Young, J. W. A first order approximation to the optimum checkpoint interval. Communications of the ACM, 1974.",
    "Daly, J. T. A higher order estimate of the optimum checkpoint interval for restart dumps. Future Generation Computer Systems, 2006.",
    "Thakur, R., Rabenseifner, R., Gropp, W. Optimization of collective communication operations in MPICH. IJHPCA 2005.",
    "Patarasuk, P., Yuan, X. Bandwidth optimal all-reduce algorithms for clusters of workstations. JPDC 2009.",
    "Williams, S., Waterman, A., Patterson, D. Roofline: an insightful visual performance model. Communications of the ACM, 2009.",
    "Rajbhandari, S. et al. ZeRO: Memory optimizations toward training trillion parameter models. SC 2020.",
    "Narayanan, D. et al. Efficient large-scale language model training on GPU clusters using Megatron-LM. SC 2021.",
    "Korthikanti, V. et al. Reducing activation recomputation in large transformer models. 2022 (MLSys 2023).",
    "Kwon, W. et al. Efficient memory management for LLM serving with PagedAttention. SOSP 2023.",
    "Zhong, Y. et al. DistServe: Disaggregating prefill and decoding for goodput-optimized LLM serving. OSDI 2024.",
    "Leviathan, Y., Kalman, M., Matias, Y. Fast inference from transformers via speculative decoding. ICML 2023.",
    "Schulman, J. et al. Proximal policy optimization algorithms. 2017; Ouyang, L. et al. Training language models to follow instructions with human feedback. NeurIPS 2022.",
    "Abadi, M. et al. Deep learning with differential privacy. ACM CCS 2016.",
]


def appendix_refs() -> str:
    return '<section class="brk"><div class="chnum">Appendix D</div><h2 class="ch">References and further reading</h2><ol>' + \
        "".join(f"<li>{r}</li>" for r in REFS) + "</ol></section>"


CHAPTERS = [ch1, ch2, ch3, ch4, ch5, ch6, ch7, ch8, ch9, ch10, ch11, ch12, ch13, ch14, ch15, ch16, ch17, ch18, ch19, ch20, ch21, ch22]
PARTS = {1: "I · Foundations", 4: "II · Scheduling a GPU cluster", 7: "III · The agentic allocator", 11: "IV · Infrastructure",
         16: "V · LLM workloads", 21: "VI · Real GPUs"}


def toc(titles: list[str]) -> str:
    out, part = [], None
    for i, t in enumerate(titles, 1):
        if i in PARTS:
            if part is not None:
                out.append("</div>")
            out.append(f"<div><b>Part {PARTS[i]}</b>")
            part = i
        out.append(f'<a href="#ch{i}">{i}. {t}</a>')
    out.append("</div><div><b>Appendices</b><a href='#appA'>A. Formula sheet</a><a>B. Glossary</a><a>C. Answers</a><a>D. References</a><a href='#appE'>E. GPU command-line refresher</a><a href='#appF'>F. What is CUDA?</a><a href='#appG'>G. Expert problem set</a><a href='#appH'>H. Expert solutions</a></div>")
    return '<section class="brk"><h2 class="ch">Contents</h2><div class="toc">' + "".join(out) + "</div></section>"


def build() -> str:
    FORMULAS.clear()
    EXERCISES.clear()
    chapters, titles = [], []
    for i, fn in enumerate(CHAPTERS, 1):
        CH["n"], CH["fig"] = i, 0
        html_ = fn()
        chapters.append(html_)
        titles.append(html_.split('<h2 class="ch">', 1)[1].split("</h2>", 1)[0])
    body = cover() + toc(titles) + howto() + "".join(chapters) + appendix_formulas() + appendix_glossary() + appendix_answers() + appendix_refs() + gpu_cli.to_html() + studybook_cuda.to_html() + studybook_expert.to_html()
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>GPU Scheduler Lab — Study Book</title>
<style>{CSS}</style></head><body><div class="wrap">{body}</div></body></html>"""


def main() -> None:
    path = os.path.join(DOCS, "study-book.html")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(build())
    pdf = to_pdf(path)
    print(f"wrote {path} ({len(FORMULAS)} formulas, {len(EXERCISES)} exercises) and {pdf or '(no browser for PDF)'}")


if __name__ == "__main__":
    main()
