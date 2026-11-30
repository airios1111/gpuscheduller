"""Run the CUDA programs of cuda/ on the CPU emulator, and the CUDA job under the real node code.

CI sets GPUSCHED_REQUIRE_NATIVE=1, so there a missing compiler is a failure, not a skip.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from gpusched.real.node import LocalNode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUDA = os.path.join(ROOT, "cuda")


class CudaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
        if not cls.cxx:
            if os.environ.get("GPUSCHED_REQUIRE_NATIVE"):
                raise RuntimeError("no C++ compiler")
            raise unittest.SkipTest("no C++ compiler")
        cls.dir = tempfile.mkdtemp(prefix="gpusched-cuda-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, ignore_errors=True)

    def build(self, name, edit=None):
        src = os.path.join(CUDA, name)
        out = os.path.join(self.dir, re.sub(r"\W", "_", name) + ("_edit" if edit else "") + ".exe")
        if edit:
            with open(src, encoding="utf-8") as f:
                text = f.read()
            changed = edit(text)
            self.assertNotEqual(text, changed)
            src = os.path.join(self.dir, "edited.cu")
            with open(src, "w", encoding="utf-8") as f:
                f.write(changed)
        elif os.path.exists(out):
            return out
        cmd = [self.cxx, "-O1", "-std=c++17", "-DCUDA_EMU", "-I", CUDA, "-I", os.path.join(CUDA, "emu"), "-x", "c++",
               src, "-o", out] + (["-static"] if sys.platform == "win32" else ["-pthread"])
        r = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return out

    def run_prog(self, name, *args, edit=None):
        return subprocess.run([self.build(name, edit), *map(str, args)], capture_output=True, text=True, timeout=120)

    def test_kernels(self):
        # sizes that do not divide the block and tile sizes, so the edges are tested too
        for name, *args in [("vadd", 5000), ("vadd", 1), ("matmul", 70), ("matmul", 64), ("matmul", 3),
                            ("reduce", 20001), ("reduce", 5), ("transpose", 100), ("transpose", 33),
                            ("softmax", 4, 700), ("softmax", 2, 3), ("histogram", 20001),
                            ("streams", 10001, 3), ("streams", 2, 4)]:
            with self.subTest(name, args=args):
                r = self.run_prog(name + ".cu", *args)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn("PASS", r.stdout)
                self.assertNotIn("FAIL", r.stdout)

    def test_emulator_notices_missing_barriers(self):
        # Remove each barrier in turn: the program must fail, or the checks above prove nothing.
        for name, args in [("matmul", [70]), ("reduce", [20001]), ("transpose", [100]), ("softmax", [4, 700]),
                           ("histogram", [20001])]:
            with open(os.path.join(CUDA, name + ".cu"), encoding="utf-8") as f:
                n = len(re.findall(r"^\s+__syncthreads\(\);", f.read(), re.M))
            self.assertGreater(n, 0)
            for k in range(n):
                def drop(text, k=k):
                    hits = list(re.finditer(r"__syncthreads\(\);", text))
                    return text[:hits[k].start()] + ";" + text[hits[k].end():]
                with self.subTest(name, barrier=k):
                    self.assertNotEqual(self.run_prog(name + ".cu", *args, edit=drop).returncode, 0)

    # ---- the job
    def job(self, d, *args, seconds="60", **kw):
        env = dict(os.environ, GPUSCHED_JOB_DIR=d, GPUSCHED_SECONDS=seconds)
        return subprocess.run([self.build("job/gpujob.cu"), *map(str, args)], env=env, capture_output=True, text=True,
                              timeout=120, **kw)

    def checksum(self, out):
        return re.search(r"checksum (\w+)", out).group(1)

    def test_job_result_does_not_depend_on_interruptions(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            whole = self.job(a, "--size", 50, "--steps", 400)
            self.assertEqual(whole.returncode, 0, whole.stderr)
            stops = 0
            for _ in range(60):
                with open(os.path.join(b, "control"), "w") as f:
                    f.write("stop")
                r = self.job(b, "--size", 50, "--steps", 400)
                if r.returncode == 0:
                    break
                self.assertEqual(r.returncode, 3, r.stderr)
                stops += 1
                if stops == 5:  # then let it finish
                    r = self.job(b, "--size", 50, "--steps", 400)
                    break
            self.assertEqual(stops, 5)
            self.assertIn("resumed at step", r.stdout)
            self.assertEqual(self.checksum(whole.stdout), self.checksum(r.stdout))

    def test_job_refuses_a_damaged_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "control"), "w") as f:
                f.write("stop")
            self.assertEqual(self.job(d, "--size", 50).returncode, 3)
            self.assertEqual(self.job(d, "--size", 40).returncode, 4)
            path = os.path.join(d, "checkpoint.bin")
            with open(path, "r+b") as f:
                f.seek(5000)
                f.write(b"\xff\x00\xff")
            self.assertEqual(self.job(d, "--size", 50).returncode, 4)
            with open(path, "r+b") as f:
                f.truncate(30)
            self.assertEqual(self.job(d, "--size", 50).returncode, 4)

    def test_job_waits_for_a_half_written_request(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "control"), "w").close()
            self.assertEqual(self.job(d, "--size", 20, "--steps", 3).returncode, 0)
            self.assertTrue(os.path.exists(os.path.join(d, "control")))

    def test_job_arguments(self):
        with tempfile.TemporaryDirectory() as d:
            for bad in (["--size", "2"], ["--size", "x"], ["--steps"], ["--nope", "1"]):
                self.assertEqual(self.job(d, *bad).returncode, 2, bad)
            self.assertEqual(self.job(d, seconds="soon").returncode, 2)

    def test_job_under_the_node(self):
        exe = self.build("job/gpujob.cu")
        self.assertRaises(ValueError, LocalNode, dry_run_gpus=1, demo_binary=exe + ".missing")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            node = LocalNode("n", dry_run_gpus=2, workdir=d, demo_binary=exe)

            def until(what, cond):
                end = time.monotonic() + 30
                while time.monotonic() < end:
                    p = node.poll()["jobs"]["j/0"]
                    if cond(p):
                        return p
                    time.sleep(0.05)
                with open(os.path.join(d, "j", "pod0", "output.log")) as f:
                    self.fail(f"{what}: {p} {f.read()}")

            node.launch("j", 0, [1], seconds=600)
            until("progress", lambda p: p["progress"] > 0)
            self.assertEqual(node.checkpoint("j"), 1)
            first = until("checkpoint", lambda p: p["ckpt"] > 0)
            node.stop("j", graceful=True)
            p = until("stop", lambda p: not p["running"])
            self.assertEqual(p["code"], 3)
            self.assertGreaterEqual(p["ckpt"], first["ckpt"])
            node.forget("j")
            node.launch("j", 0, [1], seconds=600, resume=True)
            again = until("resume", lambda q: q["progress"] > 0)
            self.assertGreaterEqual(again["progress"], p["ckpt"] - 1e-5)
            node.forget("j")
            node.launch("j", 0, [1], seconds=1)
            p = until("finish", lambda p: not p["running"])
            self.assertEqual((p["code"], p["progress"]), (0, 1.0))
            node.forget("j")


if __name__ == "__main__":
    unittest.main()
