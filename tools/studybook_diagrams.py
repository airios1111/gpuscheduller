"""Explanatory diagrams for the study book (pure SVG, no dependencies).

Each public function returns either an SVG string or a chart dict (rendered by build_studybook.svg_line).
Numbers come from the project's models where a diagram shows a quantity.
"""
from __future__ import annotations

import html
import math
import random

from gpusched.live.backend import power_perf
from gpusched.web import models as M

BLUE, TEAL, PURPLE, ORANGE, RED, GREEN, SLATE, PINK = "#2563eb", "#0d9488", "#7c3aed", "#d97706", "#dc2626", "#16a34a", "#64748b", "#db2777"
LIGHT = {BLUE: "#dbeafe", TEAL: "#ccfbf1", PURPLE: "#ede9fe", ORANGE: "#fef3c7", RED: "#fee2e2", GREEN: "#dcfce7", SLATE: "#f1f5f9", PINK: "#fce7f3"}
INK, MUTED = "#0f172a", "#475569"


def _e(s) -> str:
    return html.escape(str(s))


class S:
    """Tiny SVG builder."""

    def __init__(self, w: int = 660, h: int = 260):
        self.w, self.h, self.o = w, h, []

    def rect(self, x, y, w, h, fill="#fff", stroke=SLATE, rx=4, sw=1, dash=None, op=1):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d} opacity="{op}"/>')

    def text(self, x, y, s, size=11, anchor="middle", color=INK, weight="normal", italic=False, bg=False):
        if bg:
            w = len(str(s)) * size * 0.52 + 6
            x0 = x - w / 2 if anchor == "middle" else (x - w if anchor == "end" else x - 3)
            self.o.append(f'<rect x="{x0:.1f}" y="{y - size:.1f}" width="{w:.1f}" height="{size + 4:.1f}" fill="#fff" opacity=".92"/>')
        st = ' font-style="italic"' if italic else ""
        self.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}"{st}>{_e(s)}</text>')

    def box(self, x, y, w, h, title, sub=None, color=BLUE, size=11.5):
        self.rect(x, y, w, h, LIGHT.get(color, "#fff"), color, rx=6, sw=1.4)
        if sub:
            self.text(x + w / 2, y + h / 2 - 3, title, size, weight="bold")
            for i, line in enumerate(sub if isinstance(sub, list) else [sub]):
                self.text(x + w / 2, y + h / 2 + 11 + 11 * i, line, 9.5, color=MUTED)
        else:
            self.text(x + w / 2, y + h / 2 + 4, title, size, weight="bold")

    def line(self, x1, y1, x2, y2, color=SLATE, sw=1.4, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{sw}"{d}/>')

    def arrow(self, x1, y1, x2, y2, color=SLATE, label=None, sw=1.5, dash=None, lpos=0.5, loff=-5, lsize=9.5, both=False):
        self.line(x1, y1, x2, y2, color, sw, dash)
        self._head(x1, y1, x2, y2, color)
        if both:
            self._head(x2, y2, x1, y1, color)
        if label:
            self.text(x1 + (x2 - x1) * lpos, y1 + (y2 - y1) * lpos + loff, label, lsize, color=color, bg=True)

    def _head(self, x1, y1, x2, y2, color):
        a = math.atan2(y2 - y1, x2 - x1)
        p = [(x2, y2), (x2 - 8 * math.cos(a - 0.4), y2 - 8 * math.sin(a - 0.4)), (x2 - 8 * math.cos(a + 0.4), y2 - 8 * math.sin(a + 0.4))]
        self.o.append(f'<polygon points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in p)}" fill="{color}"/>')

    def circle(self, x, y, r, fill="#fff", stroke=SLATE, sw=1.4):
        self.o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def path(self, d, color=SLATE, sw=1.5, fill="none", dash=None):
        dd = f' stroke-dasharray="{dash}"' if dash else ""
        self.o.append(f'<path d="{d}" stroke="{color}" stroke-width="{sw}" fill="{fill}"{dd}/>')

    def brace(self, x1, x2, y, label, color=MUTED, up=False):
        s = -1 if up else 1
        self.path(f"M{x1},{y} v{4 * s} H{x2} v{-4 * s}", color, 1.2)
        self.text((x1 + x2) / 2, y + (16 if not up else -8), label, 10, color=color)

    def svg(self) -> str:
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" '
                f'font-family="Segoe UI, Helvetica, Arial, sans-serif"><rect width="{self.w}" height="{self.h}" fill="#fff"/>{"".join(self.o)}</svg>')


# ================================================================== Part I
def numa_ring() -> str:
    s = S(660, 250)
    lat = M.latency_matrix("numa", 4)
    pos = [(70, 30), (330, 30), (330, 150), (70, 150)]
    for i, (x, y) in enumerate(pos):
        s.box(x, y, 150, 60, f"Socket {i}", ["cores + caches", "local DRAM: 90 ns"], [BLUE, TEAL, PURPLE, ORANGE][i])
    s.arrow(220, 60, 330, 60, SLATE, "+70 ns", both=True)
    s.arrow(405, 90, 405, 150, SLATE, both=True)
    s.text(412, 124, "+70 ns", 9.5, "start", SLATE)
    s.arrow(330, 180, 220, 180, SLATE, "+70 ns", both=True)
    s.arrow(145, 150, 145, 90, SLATE, both=True)
    s.text(138, 124, "+70 ns", 9.5, "end", SLATE)
    s.path("M 200,92 C 260,125 300,125 345,148", RED, 2, dash="5 4")
    s.text(275, 108, f"socket 0 → 2: 2 hops = {lat[0][2]:.0f} ns", 10, color=RED, weight="bold", bg=True)
    s.text(500, 40, "NUMA latency from socket 0", 11, "start", weight="bold")
    for k, (lab, v) in enumerate((("local (0 hops)", lat[0][0]), ("neighbour (1 hop)", lat[0][1]), ("opposite (2 hops)", lat[0][2]))):
        s.text(500, 62 + 18 * k, f"{lab}: {v:.0f} ns", 10.5, "start", MUTED)
    s.text(500, 130, "NORMA (other node)", 11, "start", weight="bold")
    s.text(500, 150, "no load/store path: a message", 10.5, "start", MUTED)
    s.text(500, 166, "≈ 2,500 + 300·hops ns (µs range)", 10.5, "start", MUTED)
    s.text(500, 196, "UMA: one shared bus,", 10.5, "start", MUTED)
    s.text(500, 212, "100 ns × (1 + 0.012·busy cores)", 10.5, "start", MUTED)
    s.text(330, 240, "Ring of 4 sockets: hops = min(|i − j|, S − |i − j|)", 10.5, color=MUTED)
    return s.svg()


def os_models() -> str:
    s = S(660, 230)
    titles = [("SMP", "one queue, one kernel lock", BLUE), ("AMP (master–slave)", "core 0 schedules for all", ORANGE), ("Separate supervisor", "one OS + queue per socket", TEAL)]
    for k, (t, sub, c) in enumerate(titles):
        x0 = 10 + 220 * k
        s.rect(x0, 8, 205, 214, "#fff", "#e2e8f0", 8)
        s.text(x0 + 102, 28, t, 12, weight="bold", color=c)
        s.text(x0 + 102, 43, sub, 9.5, color=MUTED)
    # SMP
    s.box(40, 58, 145, 34, "ready queue 🔒", color=BLUE, size=10.5)
    for i in range(4):
        s.box(22 + 46 * i, 160, 40, 34, f"c{i}", color=BLUE, size=10)
        s.arrow(112, 92, 42 + 46 * i, 160, BLUE)
    s.text(112, 214, "cores wait for the lock", 9.5, color=RED)
    # AMP
    s.box(262, 58, 125, 34, "master c0", ["scheduler + I/O"], ORANGE, 10.5)
    for i in range(3):
        s.box(250 + 52 * i, 160, 44, 34, f"c{i + 1}", color=ORANGE, size=10)
        s.arrow(324, 92, 272 + 52 * i, 160, ORANGE)
    s.text(324, 214, "the master saturates", 9.5, color=RED)
    # separate
    for j in range(2):
        x = 452 + 98 * j
        s.box(x, 58, 84, 34, f"OS + queue {j}", color=TEAL, size=9.5)
        for i in range(2):
            s.box(x + 2 + 42 * i, 160, 38, 34, f"c{2 * j + i}", color=TEAL, size=10)
            s.arrow(x + 42, 92, x + 21 + 42 * i, 160, TEAL)
    s.arrow(536, 75, 550, 75, PURPLE, both=True)
    s.text(543, 115, "steal by message", 9.5, color=PURPLE)
    s.text(543, 214, "scales; pays for imbalance", 9.5, color=GREEN)
    return s.svg()


def queue_system() -> str:
    s = S(660, 200)
    s.text(40, 92, "arrivals", 11, color=MUTED)
    s.text(40, 108, "rate λ", 11, weight="bold")
    s.arrow(80, 100, 150, 100, BLUE)
    for i in range(6):
        s.rect(160 + 32 * i, 82, 28, 36, LIGHT[BLUE] if i >= 2 else "#fff", BLUE, 3)
    s.text(256, 135, "queue (waiting)", 10, color=MUTED)
    s.arrow(355, 100, 405, 100, BLUE)
    s.circle(445, 100, 36, LIGHT[TEAL], TEAL, 1.8)
    s.text(445, 96, "server", 11, weight="bold")
    s.text(445, 111, "rate μ = 1/s", 10, color=MUTED)
    s.arrow(482, 100, 560, 100, BLUE)
    s.text(600, 104, "departures", 11, color=MUTED)
    s.path("M150,62 v-10 H490 v10", MUTED, 1.2)
    s.text(320, 44, "the system: on average L items, each staying W seconds", 10.5, color=INK, weight="bold")
    for x, t in ((120, "Little's law: L = λ·W"), (330, "utilisation: ρ = λ/μ"), (540, "M/M/1: W = s / (1 − ρ)")):
        s.text(x, 172, t, 12, color=PURPLE, weight="bold")
    return s.svg()


def amdahl_bars() -> str:
    p = 0.8
    s = S(660, 225)
    s.text(20, 20, f"Runtime of a program that is P = {p:.0%} parallel (serial part in red)", 11.5, "start", weight="bold")
    scale = 420
    for k, n in enumerate((1, 2, 4, 8, 16)):
        y = 36 + 32 * k
        s.text(70, y + 16, f"N = {n}", 11, "end")
        s.rect(80, y, scale * (1 - p), 22, LIGHT[RED], RED, 2)
        s.rect(80 + scale * (1 - p), y, scale * p / n, 22, LIGHT[BLUE], BLUE, 2)
        sp = M.amdahl(p, n)
        s.text(80 + scale * ((1 - p) + p / n) + 8, y + 16, f"time {(1 - p) + p / n:.2f} → speedup {sp:.2f}×", 10.5, "start", MUTED)
    y = 36 + 32 * 5
    s.text(70, y + 16, "N = ∞", 11, "end")
    s.rect(80, y, scale * (1 - p), 22, LIGHT[RED], RED, 2)
    s.text(80 + scale * (1 - p) + 8, y + 16, f"only the serial part is left → ceiling 1/(1 − P) = {1 / (1 - p):.0f}×", 10.5, "start", RED)
    return s.svg()


# ================================================================== Part II
def _gpus(s, x, y, used, color_used=BLUE, n=8, size=14, gap=3, free_color="#fff"):
    for g in range(n):
        s.rect(x + g * (size + gap), y, size, size, LIGHT[color_used] if g < used else free_color, color_used if g < used else "#94a3b8", 2)


def fragmentation() -> str:
    s = S(660, 220)
    for side, (title, used, col) in enumerate((("Spread: 24 GPUs used", [6, 6, 6, 6], RED), ("Best-fit: the same 24 GPUs", [8, 8, 8, 0], GREEN))):
        x0 = 20 + 330 * side
        s.text(x0 + 150, 20, title, 12, weight="bold")
        for n, u in enumerate(used):
            s.text(x0 + 18, 52 + 30 * n, f"n{n}", 10.5, "end", MUTED)
            _gpus(s, x0 + 26, 40 + 30 * n, u, BLUE)
        free = sum(8 - u for u in used)
        stranded = sum(8 - u for u in used if 0 < 8 - u < 8)
        s.text(x0 + 150, 172, f"free {free}, stranded {stranded} → F = {100 * stranded / free:.0f}%", 11, color=col, weight="bold")
        s.text(x0 + 150, 192, "a 1 × 8-GPU job " + ("cannot start" if stranded == free else "starts on n3"), 11, color=col)
    s.text(330, 213, "□ free GPU   ■ used GPU — same load, very different usefulness of the free capacity", 9.5, color=MUTED)
    return s.svg()


def topology() -> str:
    s = S(660, 250)
    for r in range(2):
        x0 = 15 + 325 * r
        s.rect(x0, 30, 310, 170, "#f8fafc", SLATE, 8)
        s.text(x0 + 155, 22, f"Rack {r}  (racks joined by the spine: −15% if a job spans racks)", 9.5, color=MUTED)
        for n in range(2):
            y0 = 42 + 78 * n
            s.rect(x0 + 10, y0, 290, 66, "#fff", "#94a3b8", 6)
            s.text(x0 + 16, y0 + 13, f"node n{2 * r + n} (nodes joined by InfiniBand: −10% if a job spans nodes)", 8.5, "start", MUTED)
            for d in range(2):
                s.rect(x0 + 20 + 140 * d, y0 + 18, 128, 44, LIGHT[TEAL], TEAL, 5)
                s.text(x0 + 84 + 140 * d, y0 + 57, "NVLink domain", 8.5, color=TEAL)
                _gpus(s, x0 + 28 + 140 * d, y0 + 23, 0, TEAL, 4, 20, 8, "#fff")
    # jobs: two GPUs each drawn as one block (GPU squares are 22 px + 6 px gap)
    for x, y, c, lab in ((43, 67, BLUE, "A"), (99, 67, ORANGE, "B"), (43, 145, ORANGE, "B"), (368, 67, PURPLE, "C"),
                         (368, 145, PURPLE, "C"), (183, 67, RED, "D"), (508, 145, RED, "D")):
        s.rect(x, y - 2, 48, 20, c, c, 3, op=0.6)
        s.text(x + 24, y + 12, lab, 11, color="#fff", weight="bold")
    s.text(330, 222, "A: inside one NVLink domain → v = 1.00      B: spans nodes n0 + n1 (same rack) → 0.90", 10, color=INK)
    s.text(330, 240, "C: spans nodes n2 + n3 (same rack) → 0.90      D: spans racks (n0 + n3) → 0.90 × 0.85 = 0.765", 10, color=INK)
    return s.svg()


def easy_backfill() -> str:
    s = S(660, 270)
    X0, Y0, W, H = 70, 30, 520, 192
    gpus, tmax = 16, 10
    sx, sy = W / tmax, H / gpus

    def blk(t0, t1, g0, g1, label, color, dash=None, op=0.85):
        s.rect(X0 + t0 * sx, Y0 + H - g1 * sy, (t1 - t0) * sx, (g1 - g0) * sy, LIGHT[color], color, 3, 1.4, dash, op)
        s.text(X0 + (t0 + t1) / 2 * sx, Y0 + H - (g0 + g1) / 2 * sy + 4, label, 10, color=INK)

    s.line(X0, Y0 + H, X0 + W, Y0 + H, MUTED)
    s.line(X0, Y0, X0, Y0 + H, MUTED)
    for g in (0, 4, 8, 12, 16):
        s.text(X0 - 6, Y0 + H - g * sy + 4, str(g), 9.5, "end", MUTED)
    for t in range(0, tmax + 1, 2):
        s.text(X0 + t * sx, Y0 + H + 14, f"{t} h", 9.5, color=MUTED)
    s.text(22, Y0 + H / 2, "GPUs", 10, color=MUTED)
    blk(0, 4, 0, 8, "R1 (8 GPUs, to 4 h)", SLATE)
    blk(0, 6, 8, 12, "R2 (4 GPUs, to 6 h)", SLATE)
    blk(4, 9, 0, 8, "HEAD reservation (8 of its 12 GPUs)", PURPLE, "6 3", 0.7)
    blk(4, 9, 12, 16, "HEAD (4 more GPUs)", PURPLE, "6 3", 0.7)
    blk(0, 3, 12, 16, "backfill B1 ✓ (ends 3 h)", GREEN)
    blk(3, 8, 12, 16, "", RED, "4 3", 0.35)
    s.text(X0 + 3.5 * sx, Y0 + 2 * sy + 4, "B2 ✗", 10, color=RED, weight="bold")
    s.line(X0 + 4 * sx, Y0 - 6, X0 + 4 * sx, Y0 + H, PURPLE, 1.6, "5 3")
    s.text(X0 + 4 * sx, Y0 - 10, "t_shadow = 4 h", 10.5, color=PURPLE, weight="bold")
    s.text(330, 262, "Head needs 12, only 4 free. R1 ends at 4 h → 12 free: the shadow time. B1 ends before it ✓; B2 (dashed red, 3–8 h) would hold 4 GPUs the head needs ✗.", 9.2, color=MUTED)
    return s.svg()


def mig_layout() -> str:
    s = S(660, 250)
    X0, cw = 120, 54
    s.text(20, 18, "One A100/H100: 8 memory slices (columns). Valid start offsets per profile:", 11, "start", weight="bold")
    for i in range(8):
        s.text(X0 + cw * i + cw / 2, 36, str(i), 10, color=MUTED)
    rows = [("7g (7 compute)", 8, [0], BLUE), ("4g (4 compute)", 4, [0], ORANGE), ("3g (3 compute)", 4, [0, 4], GREEN),
            ("2g (2 compute)", 2, [0, 2, 4], RED), ("1g (1 compute)", 1, list(range(7)), TEAL)]
    for k, (lab, m, offs, c) in enumerate(rows):
        y = 44 + 26 * k
        s.text(X0 - 8, y + 15, lab, 10, "end")
        for i in range(8):
            s.rect(X0 + cw * i, y, cw - 2, 20, "#f8fafc", "#e2e8f0", 2)
        for j, o in enumerate(offs):
            s.rect(X0 + cw * o + 2, y + 3 + (j % 2) * 0, cw * m - 6, 14, LIGHT[c], c, 3, 1.2, None if j == 0 else "3 2", 0.9)
            s.text(X0 + cw * o + 10, y + 14, f"@{o}", 8.5, "start", c)
    y = 190
    s.text(X0 - 8, y + 18, "Example GPU", 10.5, "end", weight="bold")
    s.rect(X0, y, cw * 4 - 2, 26, LIGHT[ORANGE], ORANGE, 3)
    s.text(X0 + cw * 2, y + 17, "4g @0 (4 compute, slices 0–3)", 10)
    s.rect(X0 + cw * 4, y, cw * 4 - 2, 26, LIGHT[GREEN], GREEN, 3)
    s.text(X0 + cw * 6, y + 17, "3g @4 (3 compute, slices 4–7)", 10)
    s.text(330, 240, "4 + 3 = 7 compute slices, all 8 memory slices: a full, valid GPU. A second 4g could not fit (4g only starts at 0).", 9.5, color=MUTED)
    return s.svg()


# ================================================================== Part III
def budget_bar() -> str:
    s = S(660, 200)
    X0, cw = 20, 9.6
    segs = [("long 30", 30, PURPLE), ("batch 20", 20, TEAL), ("inter. 4", 4, BLUE), ("free, borrowable 6", 6, GREEN), ("headroom 4", 4, ORANGE)]
    x = X0
    s.text(20, 20, "64-GPU cluster at one moment", 11.5, "start", weight="bold")
    for k, (lab, n, c) in enumerate(segs):
        for _ in range(n):
            s.rect(x, 40, cw - 1.5, 26, LIGHT[c], c, 1.5, 1)
            x += cw
        s.text(x - n * cw / 2, 82 + (14 if k == 3 else 0), lab, 9.5, color=c, weight="bold")
    ent = X0 + 30 * cw + 22.4 * cw
    s.line(X0 + 30 * cw, 106, ent, 106, TEAL, 2)
    s.line(ent, 100, ent, 112, TEAL, 2)
    s.text((X0 + 30 * cw + ent) / 2 - 40, 124, "batch entitlement E = 64 × 0.35 = 22.4", 10, color=TEAL)
    s.text(330, 146, "batch budget = min(free, max(E − used, free − H)) = min(10, max(2, 10 − 4)) = 6 GPUs", 11.5, color=INK, weight="bold")
    s.text(330, 166, "interactive jobs may use all 10 free GPUs; a batch job that waited past the reclaim wait may too (starvation guard)", 9.8, color=MUTED)
    s.text(330, 184, "the 4 headroom GPUs stay idle so the next interactive job starts in seconds — the supervisor tunes their number", 9.8, color=MUTED)
    return s.svg()


def tiresias_levels() -> str:
    s = S(660, 215)
    levels = [("Level 0: attained < 1 GPU-h", "served first, FIFO inside", GREEN), ("Level 1: 1–10 GPU-h", "", ORANGE), ("Level 2: > 10 GPU-h", "served last", RED)]
    for k, (t, sub, c) in enumerate(levels):
        y = 20 + 60 * k
        s.rect(150, y, 360, 44, LIGHT[c], c, 6)
        s.text(160, y + 18, t, 11, "start", weight="bold")
        if sub:
            s.text(160, y + 34, sub, 9.5, "start", MUTED)
        for j in range(4 - k):
            s.rect(400 + 24 * j, y + 10, 18, 24, "#fff", c, 3)
    s.arrow(130, 42, 130, 162, SLATE, None)
    s.text(70, 95, "a job sinks as it", 9.5, color=MUTED)
    s.text(70, 108, "receives service", 9.5, color=MUTED)
    s.text(70, 121, "(GPUs × time)", 9.5, color=MUTED)
    s.arrow(535, 162, 535, 42, PURPLE)
    s.text(595, 95, "waited ≥ 1 h:", 9.5, color=PURPLE)
    s.text(595, 108, "promoted to", 9.5, color=PURPLE)
    s.text(595, 121, "level 0", 9.5, color=PURPLE)
    s.text(330, 205, "No runtime estimates needed: short jobs finish while still in level 0; long jobs wait behind them, but never forever.", 9.8, color=MUTED)
    return s.svg()


def bb_tree() -> str:
    s = S(660, 280)
    v = [6 * 4, 4 * 3, 4 * 2]
    s.text(20, 18, f"Window: J1 = 6 GPUs, J2 = 4, J3 = 4; 8 free; w = 1 → values {v[0]}, {v[1]}, {v[2]}", 11, "start", weight="bold")

    def node(x, y, t, sub, c):
        s.box(x - 62, y, 124, 40, t, sub, c, 10.5)

    node(330, 32, "root", "cap 8, value 0", SLATE)
    node(170, 112, "take J1", f"cap 2, value {v[0]}", BLUE)
    node(490, 112, "skip J1", f"bound {v[1]} + {v[2]} = {v[1] + v[2]}", RED)
    node(170, 200, "J2, J3 do not fit", f"leaf: value {v[0]} = best", GREEN)
    s.arrow(330, 72, 170, 112, SLATE, "branch 1", lpos=0.45)
    s.arrow(330, 72, 490, 112, SLATE, "branch 2", lpos=0.55)
    s.arrow(170, 152, 170, 200, SLATE)
    s.line(440, 168, 540, 168, RED, 2)
    s.text(490, 186, f"pruned: {v[1] + v[2]} ≤ best {v[0]}", 10.5, color=RED, weight="bold")
    s.text(490, 202, "(never explored)", 9.5, color=RED)
    s.text(330, 256, "Depth-first: 'take' before 'skip'. The fractional-knapsack bound of the skip branch (20) cannot beat the 24 already found,", 9.5, color=MUTED)
    s.text(330, 270, "so half the tree is cut without visiting it. With w = 0 the values are 6, 4, 4: the skip branch (bound 8 > 6) wins with J2 + J3.", 9.5, color=MUTED)
    return s.svg()


def checkpoint_timeline(kind: str = "preempt") -> str:
    s = S(660, 175)
    X0, W = 30, 600
    tau = 120
    s.line(X0, 70, X0 + W, 70, SLATE, 2)
    for k in range(5):
        x = X0 + 20 + tau * k
        s.line(x, 58, x, 82, BLUE, 2.5)
        s.text(x, 52, "ckpt", 9, color=BLUE)
    fail = X0 + 20 + tau * 2 + 80
    s.rect(X0 + 20 + tau * 2, 62, 80, 16, LIGHT[RED], RED, 2)
    s.text(X0 + 20 + tau * 2 + 40, 98, "lost work", 9.5, color=RED, weight="bold")
    s.text(fail, 40, "⚡ preempted" if kind == "preempt" else "⚡ failure", 11, color=RED, weight="bold")
    if kind == "preempt":
        s.text(330, 124, "lost = (progress − last checkpoint) × GPUs  — here 2/3 of an interval on every GPU of the job", 11, color=INK, weight="bold")
        s.text(330, 144, "a victim that checkpointed just before the preemption loses almost nothing: the supervisor prefers such victims", 10, color=MUTED)
        s.text(330, 162, "on average a random interruption lands in the middle of an interval: expected loss τ/2", 10, color=MUTED)
    else:
        segs = [("restart", 60, ORANGE), ("reload S/B", 50, PURPLE), ("redo lost work", 80, RED)]
        x = fail
        for lab, w, c in segs:
            s.rect(x, 100, w, 20, LIGHT[c], c, 2)
            s.text(x + w / 2, 114, lab, 9, color=INK)
            x += w
        s.brace(fail, x, 126, "MTTR = restart + reload + τ/2 (expected)", RED)
        s.text(330, 166, "checkpoint every τ: overhead C/τ; failure every M: loss (τ/2 + restart + reload)/M", 10, color=MUTED)
    s.brace(X0 + 20 + tau, X0 + 20 + tau * 2, 22, "τ (interval)", BLUE, up=True)
    return s.svg()


def control_regions() -> str:
    s = S(660, 250)
    X0, W, Y0, H = 70, 540, 30, 170
    emin, emax, dmin, dmax = -1.0, 1.5, -1.0, 3.5

    def fx(e):
        return X0 + (e - emin) / (emax - emin) * W

    def fy(d):
        return Y0 + H - (d - dmin) / (dmax - dmin) * H

    s.rect(fx(-1), Y0, fx(-0.3) - fx(-1), H, LIGHT[GREEN], LIGHT[GREEN], 0)
    s.rect(fx(-0.3), Y0, fx(0) - fx(-0.3), H, "#f1f5f9", "#f1f5f9", 0)
    s.rect(fx(0), Y0, fx(1.5) - fx(0), H, LIGHT[RED], LIGHT[RED], 0)
    s.text((fx(-1) + fx(-0.3)) / 2, Y0 + 14, "well within target: relax", 9.5, color=GREEN, weight="bold")
    s.text((fx(-0.3) + fx(0)) / 2, Y0 + 14, "dead band", 9.5, color=MUTED, weight="bold")
    s.text((fx(0) + fx(1.5)) / 2, Y0 + 14, "target missed: react", 9.5, color=RED, weight="bold")
    s.line(X0, fy(0), X0 + W, fy(0), MUTED)
    s.line(fx(0), Y0, fx(0), Y0 + H, MUTED, 1, "3 3")
    pts = [(-1, -0.5), (-0.3, -0.5)]
    s.path(f"M{fx(-1):.1f},{fy(-0.5):.1f} H{fx(-0.3):.1f}", BLUE, 2.5)
    s.path(f"M{fx(-0.3):.1f},{fy(0):.1f} H{fx(0):.1f}", BLUE, 2.5)
    curve = " ".join(f"{fx(e):.1f},{fy(min(3, 1 + 2 * e)):.1f}" for e in [i / 50 for i in range(0, 76)])
    s.o.append(f'<polyline points="{curve}" fill="none" stroke="{BLUE}" stroke-width="2.5"/>')
    del pts
    for d in (-0.5, 0, 1, 2, 3):
        s.text(X0 - 6, fy(d) + 4, f"{d:g}", 9.5, "end", MUTED)
    for e in (-1, -0.5, -0.3, 0, 0.5, 1, 1.5):
        s.text(fx(e), Y0 + H + 14, f"{e:g}", 9.5, color=MUTED)
    s.text(fx(0.25), Y0 + H + 30, "error e = (p95 − target) / target", 10.5, color=INK)
    s.text(22, Y0 + H / 2 - 6, "ΔH", 11, color=BLUE, weight="bold")
    s.text(22, Y0 + H / 2 + 8, "(×k)", 9.5, color=MUTED)
    s.text(fx(1.25), fy(3) + 16, "capped at +3k", 9.5, color=BLUE)
    s.text(fx(0.4), fy(1.8) - 6, "1 + 2e", 10, color=BLUE)
    s.text(fx(-1) + 4, fy(-0.5) + 14, "−0.5k (only if GPUs idle while work waits)", 9, "start", BLUE)
    return s.svg()


def young_chart() -> dict:
    C, Mt = 30.0, 1800.0
    xs = [t for t in range(60, 1501, 15)]
    opt = math.sqrt(2 * C * Mt)
    return {"title": "Young: waste = C/τ + τ/(2M)  (C = 30 s, M = 30 min)", "xlabel": "checkpoint interval τ (s)", "ylabel": "% of time wasted",
            "series": [{"name": "checkpoint overhead C/τ", "color": BLUE, "points": [[t, 100 * C / t] for t in xs]},
                       {"name": "lost work τ/(2M)", "color": RED, "points": [[t, 100 * t / (2 * Mt)] for t in xs]},
                       {"name": "total", "color": INK, "points": [[t, 100 * (C / t + t / (2 * Mt))] for t in xs]}],
            "vlines": [{"x": opt, "label": f"τ* = √(2CM) = {opt:.0f} s"}]}


# ================================================================== Part IV
def ring_tree() -> str:
    s = S(660, 285)
    s.text(165, 18, "Ring (p = 4): 2(p − 1) = 6 steps of n/p bytes", 11, weight="bold")
    cx, cy, r = 165, 125, 70
    pts = [(cx + r * math.cos(math.pi / 2 * k - math.pi / 2), cy + r * math.sin(math.pi / 2 * k - math.pi / 2)) for k in range(4)]
    cols = [BLUE, TEAL, ORANGE, PURPLE]
    for k, (x, y) in enumerate(pts):
        nx, ny = pts[(k + 1) % 4]
        a = math.atan2(ny - y, nx - x)
        s.arrow(x + 24 * math.cos(a), y + 24 * math.sin(a), nx - 24 * math.cos(a), ny - 24 * math.sin(a), SLATE)
    for k, (x, y) in enumerate(pts):
        s.circle(x, y, 22, LIGHT[cols[k]], cols[k], 1.6)
        s.text(x, y + 4, f"GPU{k}", 10, weight="bold")
    s.text(cx, cy - 4, "data cut into", 9.5, color=MUTED)
    s.text(cx, cy + 9, "p chunks", 9.5, color=MUTED)
    s.text(165, 238, "reduce-scatter: p − 1 steps (each GPU ends with 1 summed chunk)", 9.5, color=MUTED)
    s.text(165, 252, "all-gather: p − 1 steps (everyone gets every chunk)", 9.5, color=MUTED)
    s.text(165, 274, "time ≈ 2(p−1)·α + 2(p−1)/p · n/B", 10.5, color=BLUE, weight="bold")
    s.line(330, 10, 330, 280, "#e2e8f0")
    s.text(495, 18, "Tree (p = 8): 2·log₂p = 6 latency steps", 11, weight="bold")
    lv = [[(495, 50)], [(435, 105), (555, 105)], [(405, 160), (465, 160), (525, 160), (585, 160)]]
    for d in range(2):
        for i, (x, y) in enumerate(lv[d]):
            for (cx2, cy2) in lv[d + 1][2 * i: 2 * i + 2]:
                s.arrow(cx2, cy2 - 14, x, y + 14, GREEN)
    for d, row in enumerate(lv):
        for x, y in row:
            s.circle(x, y, 14, LIGHT[GREEN], GREEN)
    for i, (x, y) in enumerate(lv[2]):
        s.line(x - 12, y + 14, x - 18, y + 38, GREEN, 1.2)
        s.line(x + 12, y + 14, x + 18, y + 38, GREEN, 1.2)
    s.text(495, 238, "reduce up log₂p levels, broadcast down log₂p levels", 9.5, color=MUTED)
    s.text(495, 252, "fewer latency steps; each byte crosses ~2 links (pipelined)", 9.5, color=MUTED)
    s.text(495, 274, "time ≈ 2·log₂p·α + 2·n/B", 10.5, color=GREEN, weight="bold")
    return s.svg()


def hierarchical_allreduce() -> str:
    s = S(660, 260)
    for n in range(2):
        x0 = 30 + 340 * n
        s.rect(x0, 30, 260, 120, "#f8fafc", SLATE, 8)
        s.text(x0 + 130, 22, f"node {n}", 11, weight="bold")
        s.rect(x0 + 20, 100, 220, 26, LIGHT[TEAL], TEAL, 5)
        s.text(x0 + 130, 117, "NVSwitch / NVLink  450 GB/s", 10, color=TEAL, weight="bold")
        for g in range(4):
            x = x0 + 22 + 56 * g
            s.rect(x, 44, 46, 36, LIGHT[BLUE], BLUE, 4)
            s.text(x + 23, 60, f"GPU{g}", 9.5, weight="bold")
            s.text(x + 23, 73, f"shard {g}", 8.5, color=MUTED)
            s.line(x + 23, 80, x + 23, 100, TEAL, 1.5)
    for g in range(4):
        xa = 30 + 22 + 56 * g + 23
        xb = 370 + 22 + 56 * g + 23
        y = 168 + 14 * g
        s.path(f"M{xa},150 V{y} H{xb} V150", ORANGE, 1.4)
    s.text(330, 168 + 14 * 4 + 4, "rail g: GPU g of every node shares a switch; one NIC per GPU (50 GB/s)", 9.5, color=ORANGE)
    s.text(330, 244, "① reduce-scatter in node (NVLink) → each GPU owns 1/g of the sum   ② all-reduce its 1/g shard across nodes on its rail", 9.3, color=INK)
    s.text(330, 257, "③ all-gather in node.   The slow network only carries n/g per GPU, and all g NICs work in parallel.", 9.3, color=INK)
    return s.svg()


def power_curve_chart() -> dict:
    caps = list(range(80, 701, 10))
    return {"title": "Relative speed vs power cap: two regimes", "xlabel": "power cap (W)", "ylabel": "% of full speed",
            "series": [{"name": "v(c)", "color": BLUE, "points": [[c, 100 * power_perf(c)] for c in caps]},
                       {"name": "power fraction c/700", "color": SLATE, "dash": True, "points": [[c, 100 * c / 700] for c in caps]}],
            "bands": [{"x0": 80, "x1": 385, "label": "below the 385 W knee: voltage at floor, speed ∝ power", "color": "#fef3c7"},
                      {"x0": 385, "x1": 700, "label": "above: V ∝ f, speed ∝ power^(1/3)", "color": "#dbeafe"}]}


def hysteresis_chart() -> dict:
    t, T, thr = 0.0, 60.0, False
    pts, bands, start = [], [], None
    for _ in range(300):
        target = 30 + 0.075 * (70 + 630 * (0.7 if thr else 1.0)) + 10  # 30 °C inlet, quiet fans (+10), full load
        T += (target - T) * min(1.0, 1 / 30)
        if not thr and T >= 87:
            thr, start = True, t
        elif thr and T <= 82:
            thr = False
            bands.append({"x0": start, "x1": t, "label": "" if bands else "throttled (70% speed)", "color": "#fee2e2"})
        pts.append([t, T])
        t += 1
    return {"title": "Thermal throttling with hysteresis (quiet fans, 30 °C inlet, full load)", "xlabel": "time (s)", "ylabel": "GPU temperature (°C)",
            "series": [{"name": "temperature", "color": RED, "points": pts},
                       {"name": "throttle at 87 °C", "color": INK, "dash": True, "points": [[0, 87], [299, 87]]},
                       {"name": "release at 82 °C", "color": GREEN, "dash": True, "points": [[0, 82], [299, 82]]}],
            "bands": bands, "ymin": 55, "ymax": 95}


def io_time_bars() -> str:
    s = S(660, 190)
    s.text(20, 18, "Time to read 1 GB on one node (NVMe 28 GB/s, network 12.5 GB/s)", 11.5, "start", weight="bold")
    scale = 3600
    for k, h in enumerate((0.5, 0.8, 0.95)):
        y = 36 + 40 * k
        hit, miss = h / 28, (1 - h) / 12.5
        s.text(80, y + 17, f"h = {h:.0%}", 11, "end")
        s.rect(90, y, hit * scale, 24, LIGHT[TEAL], TEAL, 2)
        s.rect(90 + hit * scale, y, miss * scale, 24, LIGHT[RED], RED, 2)
        s.text(90 + (hit + miss) * scale + 8, y + 17, f"{1000 * (hit + miss):.0f} ms → B_eff = {1 / (hit + miss):.1f} GB/s  (misses: {100 * miss / (hit + miss):.0f}% of the time)", 10, "start", MUTED)
    s.text(330, 172, "teal = bytes from the local cache, red = bytes from the network: the slow tier dominates the time", 10, color=MUTED)
    return s.svg()


def ecc_chart() -> dict:
    rng = random.Random(4)
    ts = [i * 0.5 for i in range(9)]
    ys = [400 + 300 * t + rng.uniform(-60, 60) for t in ts]
    mt, my = sum(ts) / len(ts), sum(ys) / len(ys)
    b = sum((t - mt) * (y - my) for t, y in zip(ts, ys)) / sum((t - mt) ** 2 for t in ts)
    a = my - b * mt
    tf = (2000 - a) / b
    return {"title": f"Predictive maintenance: least-squares trend (slope {b:.0f} errors/h)", "xlabel": "hours", "ylabel": "correctable ECC errors",
            "series": [{"name": "samples", "color": BLUE, "marker": True, "points": [[t, y] for t, y in zip(ts, ys)]},
                       {"name": "fitted line", "color": PURPLE, "points": [[0, a], [ts[-1], a + b * ts[-1]]]},
                       {"name": "forecast", "color": PURPLE, "dash": True, "points": [[ts[-1], a + b * ts[-1]], [tf, 2000]]},
                       {"name": "failure threshold 2,000", "color": RED, "dash": True, "points": [[0, 2000], [tf + 2.2, 2000]]}],
            "vlines": [{"x": tf, "label": f"forecast ≈ {tf:.1f} h"}]}


def canary_chart() -> dict:
    waves, soak, reboot = (0.125, 0.25, 0.5, 1.0), 15, 2
    ok, bad, bands = [[0, 0]], [[0, 0]], []
    t = 0
    for i, w in enumerate(waves):
        prev = ok[-1][1]
        ok += [[t, prev], [t, 100 * w]]
        bands.append({"x0": t + reboot, "x1": t + reboot + soak, "label": "soak" if i == 0 else "", "color": "#e0f2fe"})
        t += reboot + soak
        if i == 1:
            bad = [p[:] for p in ok] + [[t, 100 * w], [t, 0], [t + 6, 0]]
    ok.append([t, 100])
    return {"title": "Canary rollout: waves 12.5 / 25 / 50 / 100 % with soaks", "xlabel": "minutes", "ylabel": "% of nodes upgraded",
            "series": [{"name": "healthy rollout", "color": GREEN, "points": ok},
                       {"name": "regression in wave 2 → rollback", "color": RED, "dash": True, "points": bad}],
            "bands": bands, "ymin": 55, "ymax": 95}


def spot_chart() -> dict:
    rng = random.Random(11)
    p, pts = 3.0, []
    for k in range(0, 4 * 3600, 5):
        p = min(9.0, max(1.2, p * math.exp(rng.gauss(0, 0.02 * math.sqrt(5 / 5.0))) + 0.002 * (3.0 - p)))
        if k % 60 == 0:
            pts.append([k / 3600, p])
    return {"title": "Spot price: log-normal random walk pulled back toward $3", "xlabel": "hours", "ylabel": "$ per GPU-hour",
            "series": [{"name": "spot price", "color": ORANGE, "points": pts},
                       {"name": "long-run mean $3", "color": SLATE, "dash": True, "points": [[0, 3], [4, 3]]}]}


# ================================================================== Part V
def parallel3d() -> str:
    s = S(660, 270)
    s.text(330, 16, "DP × TP × PP = 2 replicas shown × 8 × 4 stages", 11.5, weight="bold")
    for d in range(2):
        y0 = 34 + 104 * d
        s.text(16, y0 + 40, f"replica {d}", 10, "start", MUTED)
        for p in range(4):
            x0 = 80 + 140 * p
            s.rect(x0, y0, 120, 72, "#f8fafc", PURPLE, 6)
            s.text(x0 + 60, y0 + 14, f"stage {p}: layers {20 * p}–{20 * p + 19}", 9, color=PURPLE)
            for g in range(8):
                s.rect(x0 + 8 + 13.5 * g, y0 + 22, 11, 20, LIGHT[BLUE], BLUE, 2)
            s.text(x0 + 60, y0 + 58, "TP = 8 in one node", 8.5, color=BLUE)
            if p < 3:
                s.arrow(x0 + 120, y0 + 36, x0 + 140, y0 + 36, ORANGE)
        if d == 0:
            for p in range(4):
                s.arrow(80 + 140 * p + 60, 106, 80 + 140 * p + 60, 138, GREEN, both=True)
    s.text(330, 258, "blue: TP splits each layer's matrices (all-reduce every layer, NVLink)   orange: PP passes activations between stages   green: DP all-reduces gradients", 8.7, color=MUTED)
    return s.svg()


def zero_bars() -> str:
    s = S(660, 205)
    s.text(20, 14, "Memory per GPU: 70B model, DP 8 × TP 8 × PP 4 (80 GB GPU)", 11.5, "start", weight="bold")
    scale = 4.6
    for k, z in enumerate((0, 1, 2, 3)):
        ch = M.b09_3d(zero=z)["charts"][0]
        vals = [(sr["name"], sr["values"][0], sr["color"]) for sr in ch["series"]]
        y = 34 + 34 * k
        s.text(90, y + 16, f"ZeRO-{z}" if z else "no ZeRO", 11, "end")
        x = 100
        for name, v, c in vals:
            s.rect(x, y, v * scale, 22, c, c, 2, op=0.75)
            if v * scale > 34:
                s.text(x + v * scale / 2, y + 15, f"{v:.0f}", 9.5, color="#fff", weight="bold")
            x += v * scale
        tot = sum(v for _, v, _ in vals)
        s.text(600, y + 15, f"{tot:.1f} GB", 10.5, "start", RED if tot > 80 else GREEN, "bold")
    s.line(100 + 80 * scale, 28, 100 + 80 * scale, 170, RED, 1.5, "5 3")
    s.text(100 + 80 * scale, 24, "80 GB limit", 9.5, color=RED)
    for k, (lab, c) in enumerate((("weights", BLUE), ("gradients", TEAL), ("optimizer (fp32 Adam)", PURPLE), ("activations", ORANGE))):
        s.rect(110 + 120 * k, 184, 10, 10, c, c, 1, op=0.75)
        s.text(124 + 120 * k, 193, lab, 9.5, "start", MUTED)
    return s.svg()


def request_timeline() -> str:
    s = S(660, 170)
    X0 = 30
    segs = [("queue", 70, SLATE), ("prefill (compute-bound)", 150, ORANGE), ("KV xfer", 46, PURPLE)]
    x = X0
    for lab, w, c in segs:
        s.rect(x, 50, w, 26, LIGHT[c], c, 3)
        s.text(x + w / 2, 67, lab, 9.5)
        x += w
    s.text(X0, 40, "request arrives", 9.5, "start", MUTED)
    for k in range(15):
        s.rect(x + 2 + 20 * k, 50, 17, 26, LIGHT[BLUE], BLUE, 2)
    s.text(x + 160, 40, "decode: one token per step (memory-bound)", 9.5, color=BLUE)
    s.brace(X0, x + 2 + 17, 84, "TTFT: wait + prefill (+ KV transfer) → first token", ORANGE)
    s.brace(x + 22, x + 39, 84, "", BLUE)
    s.text(x + 30, 118, "TPOT", 10, color=BLUE, weight="bold")
    s.text(330, 150, "TTFT is set by the prefill pool (queueing, prompt length); TPOT by the decode step: weights + KV cache read per token", 9.8, color=MUTED)
    return s.svg()


def decode_chart() -> dict:
    P, bw, peak, ctx, kv = 70e9, 4 * 3350e9, 4 * 989e12, 2150, 320 * 1024
    bs = [2 ** (k / 4) for k in range(0, 41)]
    mem = [[b, 1000 * (2 * P + b * ctx * kv) / bw] for b in bs]
    comp = [[b, 1000 * 2 * P * b / (peak * 0.5)] for b in bs]
    return {"title": "Decode step time vs batch (70B, TP 4 H100, context 2,150)", "xlabel": "requests in the batch b", "ylabel": "ms per step",
            "logx": True, "logy": True,
            "series": [{"name": "memory term: (weights + b·KV)/bandwidth", "color": BLUE, "points": mem},
                       {"name": "compute term: 2P·b/(peak·0.5)", "color": ORANGE, "points": comp},
                       {"name": "step = max of the two", "color": INK, "dash": True, "points": [[m[0], max(m[1], c[1])] for m, c in zip(mem, comp)]}]}


def occupancy_grid() -> str:
    s = S(660, 230)
    blocks, occ, lim, _ = M.occupancy("H100 (sm_90)", 256, 64, 16 * 1024)
    s.text(20, 18, f"One SM: 64 warp slots. 256 threads/block = 8 warps; 64 registers/thread → {blocks} blocks fit ({lim})", 11, "start", weight="bold")
    cols = [BLUE, TEAL, ORANGE, PURPLE, PINK, GREEN, RED, SLATE]
    for i in range(64):
        b = i // 8
        x, y = 20 + (i % 16) * 19, 34 + (i // 16) * 22
        used = b < blocks
        s.rect(x, y, 16, 18, LIGHT[cols[b]] if used else "#fff", cols[b] if used else "#cbd5e1", 2)
    s.text(172, 136, f"occupancy = {blocks} × 8 / 64 = {occ:.0f}%", 11, color=INK, weight="bold")
    s.text(172, 154, "65,536 registers / (64 × 32 per warp × 8 warps) = 4 blocks", 9.5, color=MUTED)
    s.text(490, 34, "Coalescing: 32 threads load 4-byte values", 10.5, weight="bold")
    for k, stride in enumerate((1, 2)):
        y = 50 + 80 * k
        s.text(345, y + 12, f"stride {stride}", 10, "start", MUTED)
        for t in range(16):
            s.rect(400 + 15 * t, y, 12, 12, LIGHT[BLUE], BLUE, 1)
        sectors = len({(i * stride * 4) // 32 for i in range(32)})
        for q in range(8):
            usedq = q < sectors
            s.rect(400 + 30 * q, y + 30, 27, 16, LIGHT[GREEN] if usedq else "#fff", GREEN if usedq else "#cbd5e1", 2)
        s.text(520, y + 62, f"{sectors} sectors of 32 B fetched for 128 B used → {100 * 128 / (sectors * 32):.0f}%", 9.5, color=GREEN if sectors == 4 else RED)
        for t in range(0, 16, 4):
            s.line(406 + 15 * t, y + 12, 413 + 30 * ((t * stride * 4) // 32 % 8), y + 30, SLATE, 0.8)
    s.text(330, 222, "(first 16 threads drawn) — consecutive threads reading consecutive addresses share sectors; strided access wastes bandwidth", 9.3, color=MUTED)
    return s.svg()


def speculative() -> str:
    s = S(660, 200)
    s.text(20, 18, "One round of speculative decoding (k = 4)", 11.5, "start", weight="bold")
    s.text(20, 52, "draft model (cheap)", 10, "start", MUTED)
    toks = ["the", "cat", "sat", "in"]
    for i, t in enumerate(toks):
        s.rect(160 + 70 * i, 36, 60, 26, LIGHT[PURPLE], PURPLE, 4)
        s.text(190 + 70 * i, 54, t, 11)
    s.text(20, 112, "target model: 1 pass", 10, "start", MUTED)
    s.text(20, 126, "checks all 4 at once", 10, "start", MUTED)
    marks = [("✓", GREEN), ("✓", GREEN), ("✓", GREEN), ("✗", RED)]
    for i, (m, c) in enumerate(marks):
        s.arrow(190 + 70 * i, 62, 190 + 70 * i, 96, c)
        s.text(190 + 70 * i, 114, m, 16, color=c, weight="bold")
    s.rect(160 + 70 * 3, 124, 60, 26, LIGHT[BLUE], BLUE, 4)
    s.text(190 + 70 * 3, 142, "on", 11)
    s.text(190 + 70 * 3, 166, "target's own token", 9, color=BLUE)
    s.text(530, 60, "accepted: 3 + 1 = 4 tokens", 11, weight="bold", color=GREEN)
    s.text(530, 78, "for the cost of 1 target pass", 10, color=MUTED)
    s.text(530, 96, "+ 4 draft steps (k·c)", 10, color=MUTED)
    s.text(530, 126, "E[tokens] = 1 + α + … + α^k", 10.5, color=INK)
    s.text(530, 142, "= (1 − α^(k+1)) / (1 − α)", 10.5, color=INK)
    s.text(330, 192, "Token i is kept only if all earlier draft tokens were accepted (probability α^i); the first rejection is replaced by the target's token.", 9.3, color=MUTED)
    return s.svg()


def rlhf_flow() -> str:
    s = S(660, 220)
    s.box(20, 85, 90, 44, "prompts", color=SLATE)
    s.box(150, 85, 120, 44, "actor", ["generate answers"], BLUE)
    s.box(320, 20, 120, 40, "reward model", color=ORANGE, size=10.5)
    s.box(320, 88, 120, 40, "reference model", color=ORANGE, size=10.5)
    s.box(320, 156, 120, 40, "critic", color=ORANGE, size=10.5)
    s.box(490, 85, 150, 44, "PPO update", ["actor + critic (6P per token)"], PURPLE)
    s.arrow(110, 107, 150, 107, SLATE)
    for y in (40, 108, 176):
        s.arrow(270, 107, 320, y, BLUE)
        s.arrow(440, y, 490, 107, ORANGE)
    s.path("M565,129 V208 H210 V129", PURPLE, 1.5, dash="5 3")
    s.text(390, 204, "new actor weights synced to the generation pool", 9.5, color=PURPLE)
    s.text(210, 75, "① generation pool", 9.5, color=BLUE, weight="bold")
    s.text(380, 12, "② scoring: 3 forward passes", 9.5, color=ORANGE, weight="bold")
    s.text(565, 75, "③ training pool", 9.5, color=PURPLE, weight="bold")
    return s.svg()


# ================================================================== Part V–VI governance / protocol
def dp_sgd() -> str:
    s = S(660, 140)
    steps = [("per-example gradients", "g₁ … g_B", BLUE), ("clip each", "‖g‖ ≤ C", ORANGE), ("sum", "Σ gᵢ", TEAL),
             ("add noise", "+ 𝒩(0, σ²C²)", RED), ("average + step", "θ ← θ − η·ḡ", PURPLE)]
    for i, (t, sub, c) in enumerate(steps):
        s.box(12 + 130 * i, 30, 112, 52, t, sub, c, 10.5)
        if i < 4:
            s.arrow(124 + 130 * i, 56, 142 + 130 * i, 56, SLATE)
    s.text(330, 112, "Clipping bounds what any single example can contribute; the Gaussian noise hides whether it was in the batch.", 9.8, color=MUTED)
    s.text(330, 128, "σ grows with √(steps) and 1/ε: privacy costs accuracy.", 9.8, color=MUTED)
    return s.svg()


def job_protocol() -> str:
    s = S(660, 300)
    lanes = [("Scheduler (RealBackend)", 100, BLUE), ("GPUSCHED_JOB_DIR files", 330, TEAL), ("Your job process", 560, PURPLE)]
    for t, x, c in lanes:
        s.box(x - 85, 8, 170, 28, t, color=c, size=10.5)
        s.line(x, 36, x, 292, c, 1, "4 4")
    rows = [(100, 560, "launch: CUDA_VISIBLE_DEVICES, GPUSCHED_* env", BLUE),
            (560, 330, "writes progress.json {progress, ckpt} every few s", PURPLE),
            (330, 100, "polled every tick → progress bar, checkpoint state", TEAL),
            (100, 330, "control = \"checkpoint\"  (💾 Checkpoint)", BLUE),
            (330, 560, "reads control → saves, updates ckpt, deletes file", PURPLE),
            (100, 330, "control = \"stop\"  (⏸ Suspend / Drain)", BLUE),
            (560, 100, "saves state, exit code 3 → suspended", PURPLE),
            (100, 560, "relaunch later: resumes from its checkpoint", BLUE),
            (560, 100, "exit 0 → done   (other codes: failure, requeued)", PURPLE)]
    for k, (a, b, lab, c) in enumerate(rows):
        y = 56 + 27 * k
        s.arrow(a, y, b, y, c, lab, loff=-4, lsize=9)
    return s.svg()
