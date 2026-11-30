"""The study book is generated from the models; check it builds and quotes the models' numbers."""
import math
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from gpusched.live.backend import power_perf  # noqa: E402
from gpusched.web import models as M  # noqa: E402

# The book generators in tools/ use Python 3.12 f-string syntax; the gpusched package itself runs on 3.10+.
DOCS_PYTHON = sys.version_info >= (3, 12)
if DOCS_PYTHON:
    import build_studybook as SB  # noqa: E402
needs_docs_python = unittest.skipUnless(DOCS_PYTHON, "rebuilding the docs needs Python 3.12+")


@needs_docs_python
class TestStudyBook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = SB.build()

    def test_structure(self):
        self.assertEqual(self.html.count('<div class="chnum">Chapter '), 22)
        self.assertGreaterEqual(len(SB.FORMULAS), 60)
        self.assertGreaterEqual(len(SB.EXERCISES), 45)
        self.assertEqual(len({f[0] for f in SB.FORMULAS}), len(SB.FORMULAS))  # formula ids unique
        for img in ("diagram_hierarchy.svg", "diagram_feedback_loop.svg", "live_decisions.png"):
            self.assertTrue(os.path.exists(os.path.join(ROOT, "docs", "images", img)), img)

    def test_cli_refresher(self):
        import gpu_cli
        self.assertIn('id="appE"', self.html)
        self.assertIn('id="appF"', self.html)
        self.assertEqual(self.html.count('<b>Figure F.'), 3)
        with open(gpu_cli.MD_PATH, encoding="utf-8") as f:
            self.assertEqual(f.read(), gpu_cli.to_markdown(), "run python tools/gpu_cli.py")
        for sec in gpu_cli.SECTIONS:
            for cmd, desc, tag in sec["rows"]:
                self.assertIn(tag, ("", *gpu_cli.TAGS), cmd)

    def test_expert_problems(self):
        import studybook_expert as X
        self.assertIn('id="appG"', self.html)
        self.assertIn('id="appH"', self.html)
        self.assertEqual(len(X.problems()), len(X.solutions()))
        e = X.p2()  # EASY delays B (not the head) by 83 s: checked on the lab's simulator
        self.assertEqual(e["strict"]["starts"], {"R": 0, "A": 10, "B": 20, "C": 35})
        self.assertEqual(e["backfill"]["starts"], {"R": 0, "A": 10, "B": 103, "C": 3})
        m = X.p11()  # the hand-made 5-GPU MIG layout is valid; the lab's packer needs 6
        self.assertEqual(X.check_mig_layout(X.OPTIMAL_MIG), m["req"])
        self.assertEqual((len(X.OPTIMAL_MIG), m["ffd"]), (5, 6))
        self.assertEqual(X.p3()["xA"], 12.0)
        self.assertEqual(X.p1()["choice"]["c"], 4)
        self.assertEqual(X.p10()["n15"], 39)
        for snippet in ("B 103", "slice <b>4</b>", "strategy-proof", "5,124 tokens/s"):
            self.assertIn(snippet, self.html)
        with open(os.path.join(ROOT, "docs", "expert-exam.html"), encoding="utf-8") as f:
            exam = f.read()
        self.assertIn("Beating first-fit decreasing", exam)
        self.assertEqual(exam, X.exam_html(), "run python tools/studybook_expert.py")
        self.assertLess(exam.index('id="appG"'), exam.index('<section class="brk" id="appH"'))  # solutions come last
        self.assertEqual(exam.count(">Explanation<"), len(X.problems()))
        self.assertEqual(len(X.studybook_expert_explain.explanations(X)), len(X.problems()))
        self.assertNotIn("are in Appendix H", exam)

    def test_colab_notebook(self):
        import json
        import make_colab
        with open(make_colab.PATH, encoding="utf-8") as f:
            nb = json.load(f)
        self.assertEqual(nb, make_colab.build(), "run python tools/make_colab.py")
        for c in nb["cells"]:  # the Python cells must at least parse (IPython magics and ! lines removed)
            if c["cell_type"] == "code" and not c["source"][0].startswith("%%"):
                code = "".join(ln for ln in c["source"] if not ln.lstrip().startswith(("!", "%")))
                compile(code, "cell", "exec")

    def test_every_formula_is_explained(self):
        from studybook_explain import EXPLAIN
        titles = [f[2] for f in SB.FORMULAS]
        self.assertEqual([t for t in titles if t not in EXPLAIN], [])
        self.assertEqual([t for t in EXPLAIN if t not in titles], [])  # no stale entries
        self.assertEqual(self.html.count('<div class="ux">'), len(titles))
        for t, d in EXPLAIN.items():
            self.assertTrue(d["terms"] and d["why"] and d["moves"] and d["limits"], t)

    def test_quotes_model_numbers(self):
        for value in ("19.64×", "77.1 GB", "1.45 TFLOPS/W", "295 FLOP/B", "2.31×", "month 43", "9.5 min", "2.0 GB"):
            self.assertIn(value, self.html)

    def test_formulas_match_code(self):
        self.assertAlmostEqual(M.amdahl(0.95, 1024), 1 / (0.95 / 1024 + 0.05))
        self.assertAlmostEqual(power_perf(550), (480 / 630) ** (1 / 3))
        self.assertAlmostEqual(power_perf(300), 0.5 ** (1 / 3) * 230 / 315)
        r, t, _ = M.nccl_times(64, 2 ** 20, 6e-6, 50e9)
        self.assertAlmostEqual(r, 2 * 63 * 6e-6 + 2 * 63 / 64 * 2 ** 20 / 50e9)
        self.assertAlmostEqual(t, 2 * 6 * 6e-6 + 2 * 2 ** 20 / 50e9)
        self.assertIn("329 s", self.html)  # Young: sqrt(2*30*1800)
        self.assertEqual(round(math.sqrt(2 * 30 * 1800)), 329)


if __name__ == "__main__":
    unittest.main()


@needs_docs_python
class TestCompleteGuide(unittest.TestCase):
    """The merged guide: study book + dashboard tutorial + planner tutorial in one book."""

    def test_merged_guide(self):
        import build_docs as BD
        import build_handbook as HB

        html = HB.build()
        self.assertEqual(html.count('<div class="chnum">Chapter '), 22)  # every study-book chapter
        for lesson in BD.LESSONS:  # every dashboard lesson, renumbered D0-D15
            self.assertIn(f"LESSON D{lesson['id']} ·", html)
        for n in range(9):  # every planner lesson, renumbered P0-P8
            self.assertIn(f"Lesson P{n}:", html)
        self.assertNotIn("language-latex", html)  # all formulas converted
        self.assertNotIn("[figure:", html)  # every diagram found
        for src in HB.FIGURES.values():
            self.assertIn(src, html)
            self.assertTrue(os.path.exists(os.path.join(ROOT, "docs", src)), src)
        self.assertIn('id="appH"', html)  # appendices at the end
