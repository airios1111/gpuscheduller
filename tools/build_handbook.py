"""Build the complete guide: the study book, the dashboard tutorial and the workload-planner tutorial
merged into one book (docs/gpu-scheduler-guide.html and .pdf).

    python tools/build_handbook.py

Sources:
  * the study book chapters and appendices (tools/build_studybook.py and its modules)
  * the dashboard tutorial lessons (tools/build_docs.py, LESSONS)
  * the planner tutorial (docs/sources/planner-tutorial.html, an HTML export of the
    "GPU Scheduler: Examples and Allocation Results" document) and its figures
    (docs/images/planner_*.png)

The dashboard lessons are renumbered D0-D15 and the planner lessons P0-P8, so that every
cross-reference in the merged book is unambiguous.
"""
from __future__ import annotations

import html
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_docs as BD  # noqa: E402
import build_studybook as SB  # noqa: E402
import gpu_cli  # noqa: E402
import studybook_cuda  # noqa: E402
import studybook_expert  # noqa: E402

ROOT = os.path.dirname(HERE)
DOCS = os.path.join(ROOT, "docs")
PLANNER_SRC = os.path.join(DOCS, "sources", "planner-tutorial.html")

# The planner tutorial's diagrams and charts, by the embed id in the exported document.
FIGURES = {
    "dc6ae7f9-5d95": "images/planner_gpu_anatomy.png",
    "22a26732-0a52": "images/planner_interconnect.png",
    "243d6379-9d9c": "images/planner_amdahl.png",
    "0f8d6a58-829d": "images/planner_roofline.png",
    "1ddd2ad7-4dac": "images/planner_cluster_snapshot.png",
    "4f7780f3-c771": "images/planner_pipeline.png",
    "cce3c98d-1d6f": "images/planner_headline_timeline.png",
    "ca6fea39-a50e": "images/planner_naive_timeline.png",
    "850e7138-1f2d": "images/planner_suite_results.png",
}

EXTRA_CSS = """
.lesson { border: 1px solid #cbd5e1; border-radius: 10px; margin: 0 0 18px; overflow: hidden; }
.lesson .lh { padding: 12px 16px; border-bottom: 1px solid #e2e8f0; background: #f8fafc; }
.lesson .lh h2 { margin: 7px 0 2px; font-size: 18px; } .lesson .lh .meta { color: #64748b; font-size: 12px; }
.lesson .lb { padding: 6px 16px 12px; }
.lesson h4 { margin: 12px 0 5px; font-size: 13px; color: #1d4ed8; text-transform: uppercase; letter-spacing: .4px; }
.lesson ol, .lesson ul { margin: 0; padding-left: 20px; } .lesson li { margin: 3px 0; }
.expect li::marker { content: "✔  "; color: #16a34a; }
.badge { display: inline-block; color: #fff; font-size: 10.5px; font-weight: 700; padding: 3px 8px; border-radius: 4px;
  letter-spacing: .3px; text-transform: uppercase; }
.check { background: #fffbeb; border-left: 4px solid #d97706; padding: 8px 12px; border-radius: 0 6px 6px 0; margin-top: 10px; }
.lesson .img { border: 1px solid #e2e8f0; border-radius: 6px; margin: 10px 0 4px; overflow: hidden; }
.lesson .img img { width: 100%; display: block; }
.take { background: #f8fafc; border-left: 4px solid #2563eb; padding: 12px 16px; border-radius: 0 6px 6px 0; color: #334155; margin: 18px 0; }
.planner h3 { font-size: 16px; } .planner h4 { font-size: 13.5px; margin: 14px 0 5px; color: #334155; break-after: avoid; }
.planner .fig img { border: none; }
.planner li > p { margin: 2px 0; }
.planner table { break-inside: auto; } .planner tr { break-inside: avoid; }
.fx .x .lc { white-space: nowrap; }
"""


# ----------------------------------------------------------------------------- LaTeX -> HTML
_SYMBOLS = {
    "cdot": "·", "times": "×", "approx": "≈", "Rightarrow": "⇒", "beta": "β", "sum": "Σ", "lceil": "⌈",
    "rceil": "⌉", "min": "min", "max": "max", "log": "log", "quad": "&emsp;", "qquad": "&emsp;&emsp;",
    ",": "&thinsp;", " ": " ", "left": "", "right": "",
}


def latex_to_html(src: str) -> str:
    """Render the small LaTeX subset used in the planner tutorial in the study book's formula style:
    \\frac, \\text, \\overline, sub- and superscripts, and a few symbols."""
    pos = 0

    def group() -> str:
        nonlocal pos
        while pos < len(src) and src[pos] == " ":
            pos += 1
        if pos < len(src) and src[pos] == "{":
            pos += 1
            out = parse("}")
            pos += 1
            return out
        return atom()

    def atom() -> str:
        nonlocal pos
        c = src[pos]
        if c == "\\":
            pos += 1
            m = re.match(r"[A-Za-z]+|.", src[pos:])
            name = m.group(0)
            pos += len(name)
            if name == "frac":
                a, b = group(), group()
                return SB.fr(a, b)
            if name in ("text", "mathrm"):
                return f'<span style="font-style:normal">{text_group()}</span>'
            if name == "overline":
                return f'<span style="text-decoration:overline">{group()}</span>'
            return _SYMBOLS.get(name, html.escape(name))
        pos += 1
        if c.isalpha():
            return f"<i>{c}</i>"
        return html.escape(c)

    def text_group() -> str:
        nonlocal pos
        depth, start = 0, pos
        if src[pos] == "{":
            pos += 1
            start = pos
            depth = 1
            while depth:
                depth += {"{": 1, "}": -1}.get(src[pos], 0)
                pos += 1
            return html.escape(src[start:pos - 1].replace("\\ ", " "))
        return atom()

    def parse(stop: str) -> str:
        nonlocal pos
        out = []
        while pos < len(src) and src[pos] != stop:
            c = src[pos]
            if c in "_^":
                pos += 1
                tag = "sub" if c == "_" else "sup"
                out.append(f"<{tag}>{group()}</{tag}>")
            elif c == "{":
                out.append(group())
            else:
                out.append(atom())
        return "".join(out)

    return parse("\0")


# ----------------------------------------------------------------------------- the planner part
def planner_part() -> tuple[str, list[tuple[str, str]]]:
    """The planner tutorial as book chapters, and its (anchor, title) list for the contents."""
    with open(PLANNER_SRC, encoding="utf-8") as f:
        h = f.read()
    h = re.sub(r"<h1[^>]*>.*?</h1>\s*", "", h, count=1, flags=re.S)  # the document title
    h = re.sub(r"<p><time[^>]*>.*?</p>\s*", "", h, count=1, flags=re.S)  # the byline (date, author)

    def formula(m: re.Match) -> str:
        return f'<div class="fx"><div class="x">{latex_to_html(html.unescape(m.group(1)).strip())}</div></div>'

    h = re.sub(r'<pre><code class="language-latex">(.*?)</code></pre>', formula, h, flags=re.S)

    def figure(m: re.Match) -> str:
        src = FIGURES.get(m.group(1))
        cap = m.group(2)
        if not src:
            return f'<div class="fig"><div class="cap">[figure: {cap}]</div></div>'
        return f'<div class="fig"><img src="{src}" alt=""><div class="cap">{cap}</div></div>'

    h = re.sub(r'<figure data-embed="node/([\w-]+)"><figcaption>(.*?)</figcaption></figure>', figure, h, flags=re.S)
    h = re.sub(r'<pre><code class="language-(\w+)">', '<pre><code>', h)
    # "Lesson 3" -> "Lesson P3" everywhere in this part, so it cannot be confused with dashboard lessons.
    h = re.sub(r"\bLesson (\d)\b", r"Lesson P\1", h)
    h = re.sub(r"\bLessons (\d)", r"Lessons P\1", h)
    h = h.replace("9 lessons (0 to 8)", "9 lessons (P0 to P8)")
    # One chapter per h2, each on a new page.
    chapters, toc = [], []
    parts = re.split(r'(<h2 id="[^"]*">.*?</h2>)', h, flags=re.S)
    intro = parts[0]
    for i in range(1, len(parts), 2):
        title = re.sub(r"<[^>]+>", "", parts[i])
        anchor = f"p{len(toc)}"
        toc.append((anchor, html.unescape(title)))
        chapters.append(f'<section class="brk planner" id="{anchor}"><div class="chnum">Part VIII · Planning workloads</div>'
                        f'<h2 class="ch">{title}</h2>{parts[i + 1]}</section>')
    return intro + "".join(chapters), toc


# ----------------------------------------------------------------------------- the dashboard part
def dashboard_part() -> str:
    body = BD.tutorial_html()
    body = body.split('<div class="wrap">', 1)[1].rsplit("</div></body>", 1)[0]
    body = re.sub(r'<div class="hero">.*?</div>', "", body, count=1, flags=re.S)
    body = re.sub(r"<h3>Contents</h3><div class=\"toc\">.*?</div></div>", "", body, count=1, flags=re.S)
    body = re.sub(r"LESSON (\d+) ·", r"LESSON D\1 ·", body)
    intro = ('<section class="brk" id="partVII"><div class="part">Part VII · Hands-on: the dashboard</div>'
             '<h2 class="ch">The GPU cluster dashboard, lesson by lesson</h2>'
             "<p>Sixteen lessons (about 3 hours) from the first launch to real GPUs. Every expected value was produced "
             "by the deterministic simulator and models, so you should see the same numbers. Start the dashboard with "
             "<code>python main.py --web</code> and open http://127.0.0.1:8050.</p></section>")
    return intro + body


# ----------------------------------------------------------------------------- book
def cover() -> str:
    bands = "".join(f'<span style="background:{c}"></span>' for c in ("#2563eb", "#0d9488", "#7c3aed", "#d97706", "#dc2626"))
    return f"""<div class="cover"><div class="bands">{bands}</div>
<h1 style="margin-top:70px">GPU Scheduler Lab</h1><div class="sub">The Complete Guide · theory, hands-on dashboard and workload planning</div>
<div class="blurb">One book in eight parts. Parts I–VI are the study book: parallel computing, scheduling, the agentic
allocator, infrastructure, LLM workloads and real GPUs, with formulas, worked examples and exercises. Part VII is the
hands-on dashboard tutorial. Part VIII teaches the workload planner through its examples, from GPU hardware to the
allocation of 45 workloads on 256 GPUs. The appendices collect the formulas, glossary, answers, references, the GPU
command-line refresher, CUDA and the expert problem set.</div></div>"""


def toc(sb_titles: list[str], planner_toc: list[tuple[str, str]]) -> str:
    out, part = [], None
    for i, t in enumerate(sb_titles, 1):
        if i in SB.PARTS:
            if part is not None:
                out.append("</div>")
            out.append(f"<div><b>Part {SB.PARTS[i]}</b>")
            part = i
        out.append(f'<a href="#ch{i}">{i}. {t}</a>')
    out.append("</div><div><b>Part VII · Hands-on: the dashboard</b>")
    out += [f'<a href="#l{l["id"]}">D{l["id"]}. {html.escape(l["title"])}</a>' for l in BD.LESSONS]
    out.append("</div><div><b>Part VIII · Planning workloads</b>")
    out += [f'<a href="#{a}">{html.escape(t)}</a>' for a, t in planner_toc]
    out.append("</div><div><b>Appendices</b><a href='#appA'>A. Formula sheet</a><a>B. Glossary</a><a>C. Answers</a>"
               "<a>D. References</a><a href='#appE'>E. GPU command-line refresher</a><a href='#appF'>F. What is CUDA?</a>"
               "<a href='#appG'>G. Expert problem set</a><a href='#appH'>H. Expert solutions</a></div>")
    return '<section class="brk"><h2 class="ch">Contents</h2><div class="toc">' + "".join(out) + "</div></section>"


def how_to_read() -> str:
    return ("<section class='brk'><h2 class='ch'>How this guide fits together</h2>"
            "<p>The guide merges three documents that used to be separate:</p>"
            + SB.table(["Part", "Was", "Read it when"], [
                ["I–VI", "the study book", "you want the concepts, the formulas and why the scheduler behaves as it does"],
                ["VII", "the dashboard tutorial (lessons D0–D15)", "you want to drive the live dashboard step by step"],
                ["VIII", "the workload-planner tutorial (lessons P0–P8)", "you want to size, order and place real workloads and check the plan"],
            ]) +
            "<p>Parts VII and VIII stand on their own; they refer back to chapters of Parts I–VI where the theory is "
            "explained in depth. The original study book's own reading guide follows.</p></section>")


def build() -> str:
    SB.FORMULAS.clear()
    SB.EXERCISES.clear()
    chapters, titles = [], []
    for i, fn in enumerate(SB.CHAPTERS, 1):
        SB.CH["n"], SB.CH["fig"] = i, 0
        h = fn()
        chapters.append(h)
        titles.append(h.split('<h2 class="ch">', 1)[1].split("</h2>", 1)[0])
    planner, planner_toc = planner_part()
    planner = ('<section class="brk" id="partVIII"><div class="part">Part VIII · Planning workloads</div>'
               '<h2 class="ch">The workload planner, from GPUs to allocations</h2>'
               "<p>Nine lessons and the worked examples behind <code>python main.py --plan</code>: GPU hardware and the "
               "scaling laws (P0), the cluster and shapes, deadlines and scoring, how the planner searches, one plan "
               "computed by hand, the 20-level suite, exercises with answers, and how the planner compares with other "
               "tools.</p></section>" + planner)
    appendices = (SB.appendix_formulas() + SB.appendix_glossary() + SB.appendix_answers() + SB.appendix_refs()
                  + gpu_cli.to_html() + studybook_cuda.to_html() + studybook_expert.to_html())
    body = (cover() + toc(titles, planner_toc) + how_to_read() + SB.howto() + "".join(chapters)
            + dashboard_part() + planner + appendices)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>GPU Scheduler Lab — The Complete Guide</title>
<style>{SB.CSS}{EXTRA_CSS}</style></head><body><div class="wrap">{body}</div></body></html>"""


def main() -> None:
    path = os.path.join(DOCS, "gpu-scheduler-guide.html")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(build())
    pdf = BD.to_pdf(path)
    print(f"wrote {path} and {pdf or '(no browser for PDF)'}")


if __name__ == "__main__":
    main()
