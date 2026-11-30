"""Generate examples/cuda_colab.ipynb: run Appendix F's CUDA example and the project on a free cloud GPU.

    python tools/make_colab.py

The add.cu cell is taken from studybook_cuda.VECTOR_ADD, so the book and the notebook stay identical.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from studybook_cuda import VECTOR_ADD  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "examples", "cuda_colab.ipynb")
REPO = "airios1111/gpuscheduller"

CELLS = [
    ("md", f"""# CUDA and the GPU scheduler on a real GPU (Google Colab)

Companion to Appendices E and F of the [study book](https://github.com/{REPO}/blob/main/docs/study-book.pdf).
It needs no GPU on your own computer.

**First:** *Runtime → Change runtime type → T4 GPU → Save*. Then run the cells from top to bottom (Shift+Enter).

| Part | What you do |
|---|---|
| 1 | Check the GPU, the driver and `nvcc` |
| 2 | Compile and run the vector-add program from Appendix F |
| 3 | Experiments: block sizes, a wrong architecture, timing CPU vs GPU |
| 4 | GPU commands from Appendix E |
| 5 | Run this project's node daemon and demo job on the real GPU |
| 6 | Run the CUDA kernel suite, the CUDA job and the CUDA planner engine (`docs/cuda.md`) |"""),
    ("md", "## 1. Check the GPU, the driver and nvcc\n\nThe `nvidia-smi` header shows the driver version and the newest CUDA it supports; "
           "`nvcc --version` shows the installed toolkit (Appendix F, *Three CUDA versions*)."),
    ("code", "!nvidia-smi\n!nvcc --version\n!nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv"),
    ("md", "## 2. Compile and run the vector-add program\n\nThe same program as Appendix F. `-arch=native` compiles for the GPU in "
           "this machine (a T4 has compute capability 7.5)."),
    ("code", "%%writefile add.cu\n" + VECTOR_ADD.strip() + "\n"),
    ("code", "!nvcc -O2 -arch=native add.cu -o add && ./add"),
    ("md", "Expected output: `c[0] = 3.0, c[n-1] = 3.0`."),
    ("md", """## 3. Experiments

**a) The thread index.** Every thread computes `i = blockIdx.x * blockDim.x + threadIdx.x`. This version prints a few of them.
Note that blocks do not run in a fixed order."""),
    ("code", r'''%%writefile who.cu
#include <cstdio>
__global__ void who() {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x < 2) printf("block %d, thread %d -> i = %d (warp %d)\n", blockIdx.x, threadIdx.x, i, threadIdx.x / 32);
}
int main() { who<<<4, 64>>>(); cudaDeviceSynchronize(); return 0; }'''),
    ("code", "!nvcc -arch=native who.cu -o who && ./who"),
    ("md", """**b) A wrong architecture.** Compiling only for a newer GPU (compute capability 9.0, H100) produces a program
the T4 cannot run. The error check in `add.cu` catches it: *no kernel image is available for execution on the device*
(Appendix F, *Common CUDA errors*). Without that check, the program would silently print wrong numbers."""),
    ("code", "!nvcc -O2 -arch=sm_90 add.cu -o add_h100 && ./add_h100"),
    ("md", """**c) Timing, and why `synchronize()` matters.** A matrix multiply on the CPU vs the GPU. The first GPU timing
leaves out `torch.cuda.synchronize()` and measures only the launch (Appendix F, Check yourself, question 4)."""),
    ("code", '''import time, torch

n = 4096
a_cpu = torch.randn(n, n)
t = time.perf_counter(); a_cpu @ a_cpu; cpu = time.perf_counter() - t

a = a_cpu.cuda(); (a @ a); torch.cuda.synchronize()          # warm-up: first call loads cuBLAS
t = time.perf_counter(); a @ a; wrong = time.perf_counter() - t                            # launch only
t = time.perf_counter(); a @ a; torch.cuda.synchronize(); gpu = time.perf_counter() - t    # launch + run

flops = 2 * n**3
print(f"CPU:                      {cpu*1e3:8.1f} ms  ({flops/cpu/1e12:5.2f} TFLOP/s)")
print(f"GPU without synchronize:  {wrong*1e3:8.3f} ms  <- misleading: the kernel has not finished")
print(f"GPU with synchronize:     {gpu*1e3:8.1f} ms  ({flops/gpu/1e12:5.2f} TFLOP/s, fp32)")'''),
    ("md", "## 4. GPU commands from Appendix E\n\nColab gives you one GPU and no root on the host, so the power, clock and MIG commands are not available here."),
    ("code", '''!nvidia-smi -L
!nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit --format=csv
!nvidia-smi topo -m
!nvidia-smi -q -d PERFORMANCE | head -30
!nvidia-smi dmon -s pucm -c 5'''),
    ("md", f"""## 5. This project on a real GPU

Part 5 runs the scheduler's **node daemon** on this GPU, asks it for its GPUs (`/info`), starts the built-in **demo job**
(which loads the GPU with PyTorch), watches its progress, asks it to checkpoint, and suspends it. This is the same
HTTP interface the dashboard uses with `--backend remote` (see `docs/gpu-setup-guide.md`).

The repository is private, so cloning needs a GitHub token with read access to it
(GitHub → Settings → Developer settings → Fine-grained tokens, *Contents: read-only* on `{REPO}`).
The token is typed into a hidden prompt and is not saved in the notebook."""),
    ("code", f'''import getpass, os, subprocess
if not os.path.isdir("gpuscheduller"):
    token = getpass.getpass("GitHub token (hidden): ")
    r = subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://x-access-token:{{token}}@github.com/{REPO}.git"],
                       capture_output=True, text=True)
    err = r.stderr.replace(token, "***") if token else r.stderr   # never print the token
    del token
    print(err or "cloned")
%cd gpuscheduller
!git log --oneline -1'''),
    ("code", '''import json, subprocess, sys, time, urllib.request

TOKEN = "colab-test"
daemon = subprocess.Popen([sys.executable, "-u", "-m", "gpusched.real.daemon", "--token", TOKEN, "--workdir", "/content/runs"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print(daemon.stdout.readline().strip())       # "gpusched node daemon '...' on http://127.0.0.1:7070 — 1 GPU(s)"

def call(path, body=None):
    req = urllib.request.Request("http://127.0.0.1:7070" + path, method="POST" if body is not None else "GET",
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"X-Gpusched-Token": TOKEN, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())

print(json.dumps(call("/info"), indent=1))'''),
    ("code", '''# start the demo job (pod 0, GPU 0, 60 s of work) and watch it
print(call("/launch", {"job_id": "demo1", "pod": 0, "gpus": [0], "seconds": 60}))
for k in range(8):
    time.sleep(3)
    p = call("/poll")
    job, gpu = p["jobs"]["demo1/0"], p["gpus"][0]
    print(f"progress {job['progress']:5.1%}  ckpt {job['ckpt']:5.1%}  running={job['running']}  "
          f"GPU util {gpu['util']:.0f}%  mem {gpu['mem_gb']:.1f} GB  {gpu['temp_c']:.0f} °C  {gpu['power_w']:.0f} W")
!nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv'''),
    ("code", '''# 💾 Checkpoint, then ⏸ Suspend (graceful stop: the job saves and exits with code 3)
print("checkpoint:", call("/checkpoint", {"job_id": "demo1"}))
time.sleep(3)
print("after checkpoint:", call("/poll")["jobs"]["demo1/0"])
print("stop:", call("/stop", {"job_id": "demo1", "graceful": True}))
for _ in range(10):
    time.sleep(2)
    job = call("/poll")["jobs"]["demo1/0"]
    if not job["running"]:
        break
print("after stop:", job, "→ exit code 3 means 'stopped by the scheduler, checkpoint saved'")'''),
    ("code", '''# ▶ Resume: relaunch with resume=True; the job continues from its checkpoint instead of 0 %
print(call("/launch", {"job_id": "demo1", "pod": 0, "gpus": [0], "seconds": 60, "resume": True}))
time.sleep(4)
print("resumed at:", call("/poll")["jobs"]["demo1/0"])
!tail -5 /content/runs/demo1/pod0/output.log'''),
    ("code", '''# clean up
call("/forget", {"job_id": "demo1"})
daemon.terminate()
print("daemon stopped")'''),
    ("md", """## 6. The project's own CUDA code

This code was developed without a GPU: this is where it runs on one. Every line should say **PASS** (kernels),
**identical to Python** (planner engines) and the same checksum twice (the job). See `docs/cuda.md`."""),
    ("code", "# the kernel suite: vector add, matmul against cuBLAS, reduction, transpose, softmax, histogram, streams\n"
             "!cd cuda && make -j4 all && make check"),
    ("code", "# races and out-of-bounds accesses that a CPU cannot find\n"
             "!cd cuda && for t in memcheck racecheck; do compute-sanitizer --tool $t ./build/matmul 128; "
             "compute-sanitizer --tool $t ./build/softmax 8 700; compute-sanitizer --tool $t ./build/reduce 100000; done"),
    ("code", "# the planner's simulator on the CPU and on the GPU\n"
             "!python -m gpusched.native build && python -m gpusched.native build --cuda\n"
             "!python -m gpusched.native bench examples/workload.json -n 20000\n"
             "!python -m gpusched.planner examples/workload.json --engine cuda --budget 100 --exact-limit 0"),
    ("code", '''# the CUDA job: 100,000 steps in one go, then with a stop and a resume; the checksums must be equal
import os, pathlib, subprocess, tempfile, time
def gpujob(d, stop_after=None):
    p = subprocess.Popen(["cuda/build/gpujob", "--steps", "100000"], env=dict(os.environ, GPUSCHED_JOB_DIR=d),
                         stdout=subprocess.PIPE, text=True)
    if stop_after:
        time.sleep(stop_after)
        pathlib.Path(d, "control").write_text("stop")
    print(p.communicate()[0].strip(), "| exit code", p.returncode)
gpujob(tempfile.mkdtemp())
d = tempfile.mkdtemp()
gpujob(d, stop_after=1.5)      # exit code 3: stopped, checkpoint saved
gpujob(d)                      # resumes and finishes'''),
    ("md", """## What to report back

If anything in part 5 or 6 fails or a GPU reading shows `None`, copy the cell output: it is the first test of the project's
`nvidia-smi` parsing and of its CUDA code on real NVIDIA hardware. You can also run the test suite here: `!python -m unittest discover tests`."""),
]


def build() -> dict:
    cells = []
    for kind, src in CELLS:
        lines = src.split("\n")
        source = [ln + "\n" for ln in lines[:-1]] + [lines[-1]]
        c = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "source": source}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        cells.append(c)
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


def main() -> None:
    with open(PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(build(), f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"wrote {PATH}")


if __name__ == "__main__":
    main()
