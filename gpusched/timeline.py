"""A plan as a timeline page: one row per workload, bars from start to end, deadline marks.

    GET /v1/plans/ID/view           (planning service; viewer role)
    python -m gpusched.timeline plan.json -o plan.html   (from --plan-json output)

Self-contained HTML with an inline SVG: no scripts, no external requests. Every name is escaped.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import sys

ROW, LEFT, RIGHT, TOP = 26, 210, 24, 40
STATUS_CLASS = {"late": "late", "met": "met", "done": "done", "service": "service", "running": "running",
                "unscheduled": "unscheduled"}


def _status(w: dict) -> str:
    if w.get("kind") == "inference" or (w.get("end_h") is None and w.get("start_h") is not None
                                        and w.get("hours") is None):
        return "service"
    if w.get("start_h") is None or w.get("end_h") is None:
        return "unscheduled"
    if w.get("deadline_met") is False:
        return "late"
    if w.get("running"):
        return "running"
    return "met" if w.get("deadline_h") is not None else "done"


def render_html(plan: dict, title: str = "gpusched plan") -> str:
    rows = plan.get("workloads", [])
    ends = [w["end_h"] for w in rows if w.get("end_h") is not None]
    marks = [w["deadline_h"] for w in rows if w.get("deadline_h") is not None]
    horizon = max(ends + marks + [1.0])
    horizon = math.ceil(horizon / 4) * 4 if horizon > 8 else math.ceil(horizon)
    width = 960
    span = width - LEFT - RIGHT

    def x(h: float) -> float:
        return LEFT + span * min(max(h, 0.0), horizon) / horizon

    height = TOP + ROW * len(rows) + 30
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
             f'aria-label="Timeline of {len(rows)} workloads over {horizon:g} hours">']
    step = max(1, round(horizon / 12))
    t = 0
    while t <= horizon + 1e-9:
        parts.append(f'<line class="grid" x1="{x(t):.1f}" y1="{TOP - 8}" x2="{x(t):.1f}" y2="{height - 26}"/>'
                     f'<text class="axis" x="{x(t):.1f}" y="{TOP - 14}" text-anchor="middle">{t:g} h</text>')
        t += step
    for i, w in enumerate(rows):
        y = TOP + i * ROW
        st = _status(w)
        name = html.escape(str(w.get("name", "")))
        shape = html.escape(str(w.get("shape", "")))
        parts.append(f'<text class="label" x="{LEFT - 10}" y="{y + 17}" text-anchor="end">{name}</text>')
        if w.get("start_h") is not None:
            a = w["start_h"]
            b = w["end_h"] if w.get("end_h") is not None else horizon
            tip = f"{name}: {shape}, {a:.1f}-{'' if w.get('end_h') is None else format(b, '.1f')} h"
            if w.get("deadline_h") is not None:
                tip += f", deadline {w['deadline_h']:g} h"
            parts.append(f'<rect class="bar {STATUS_CLASS[st]}" x="{x(a):.1f}" y="{y + 5}" '
                         f'width="{max(2.0, x(b) - x(a)):.1f}" height="{ROW - 10}" rx="3"><title>{tip}</title></rect>')
            if x(b) - x(a) > 90:
                parts.append(f'<text class="inbar" x="{x(a) + 6:.1f}" y="{y + 17}">{shape}</text>')
            for p in w.get("peaks") or []:
                parts.append(f'<rect class="peak" x="{x(p["start_h"]):.1f}" y="{y + 2}" '
                             f'width="{max(2.0, x(p["start_h"] + p["hours"]) - x(p["start_h"])):.1f}" height="3">'
                             f'<title>peak: +{p["extra_replicas"]} replicas</title></rect>')
        if w.get("deadline_h") is not None:
            dx = x(w["deadline_h"])
            parts.append(f'<line class="deadline" x1="{dx:.1f}" y1="{y + 2}" x2="{dx:.1f}" y2="{y + ROW - 2}"/>')
    parts.append("</svg>")
    s = plan.get("optimised", {})
    late = sum(1 for w in rows if _status(w) == "late")
    facts = [f"{len(rows)} workloads", f"makespan {s.get('makespan_h', 0):.1f} h",
             f"{s.get('deadline_misses', 0)} deadline misses",
             "verified" if plan.get("verified") else "NOT verified"]
    legend = "".join(f'<span><i class="bar {c}"></i>{t}</span>' for c, t in
                     (("met", "met deadline"), ("done", "no deadline"), ("late", "late"), ("service", "service"),
                      ("running", "already running")))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ --fg:#1d2433; --muted:#5b6475; --grid:#e3e6ec; --bg:#fff; --met:#2f6fdb; --done:#7a8699; --late:#d9480f;
        --service:#9aa5b8; --running:#0f8a7e; --deadline:#1d2433; --peak:#b8860b; }}
@media (prefers-color-scheme: dark) {{ :root {{ --fg:#e6e9ef; --muted:#9aa3b2; --grid:#2c3240; --bg:#12151c;
        --met:#5b8ff0; --done:#8792a6; --late:#ff7a45; --service:#59647a; --running:#2bb5a5; --deadline:#e6e9ef;
        --peak:#e0b44a; }} }}
body {{ font: 14px/1.45 system-ui, sans-serif; color: var(--fg); background: var(--bg); margin: 24px; }}
h1 {{ font-size: 18px; margin: 0 0 4px; }} .facts {{ color: var(--muted); margin-bottom: 12px; }}
.legend span {{ margin-right: 14px; color: var(--muted); }} .legend i {{ display:inline-block; width:12px;
        height:10px; border-radius:2px; margin-right:5px; vertical-align:-1px; }}
svg text {{ fill: var(--fg); font-size: 12px; }} .axis {{ fill: var(--muted); font-size: 11px; }}
.inbar {{ fill: #fff; font-size: 11px; pointer-events: none; }}
.grid {{ stroke: var(--grid); }} .deadline {{ stroke: var(--deadline); stroke-width: 2; }}
.bar.met {{ fill: var(--met); background: var(--met); }} .bar.done {{ fill: var(--done); background: var(--done); }}
.bar.late {{ fill: var(--late); background: var(--late); }}
.bar.service {{ fill: var(--service); background: var(--service); }}
.bar.running {{ fill: var(--running); background: var(--running); }} .peak {{ fill: var(--peak); }}
</style></head><body>
<h1>{html.escape(title)}</h1>
<div class="facts">{" · ".join(facts)}{f" · {late} late" if late else ""}</div>
<div class="legend">{legend}<span>| deadline</span></div>
{"".join(parts)}
</body></html>
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gpusched.timeline", description=__doc__.split("\n")[0])
    ap.add_argument("plan", help="a plan as JSON (main.py --plan ... --plan-json, or GET /v1/plans/ID)")
    ap.add_argument("-o", "--out", default="plan.html")
    args = ap.parse_args(argv)
    with open(args.plan, encoding="utf-8") as f:
        plan = json.load(f)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(render_html(plan, f"gpusched plan: {plan.get('plan_id', args.plan)}"))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
