"""Appendix F of the study book: what CUDA is, how it runs, and where it meets the scheduler."""
from __future__ import annotations

import html

from studybook_diagrams import BLUE, GREEN, LIGHT, MUTED, ORANGE, PURPLE, RED, SLATE, TEAL, S


def _fig(svg: str, n: int, cap: str) -> str:
    return f'<div class="chart">{svg}<div class="cap"><b>Figure F.{n}.</b> {cap}</div></div>'


def _pre(code: str) -> str:
    return f"<pre>{html.escape(code.strip())}</pre>"


def stack_diagram() -> str:
    s = S(660, 250)
    layers = [("Your training / inference code", "train.py", PURPLE),
              ("Framework", "PyTorch · TensorFlow · JAX", BLUE),
              ("CUDA libraries", "cuBLAS · cuDNN · NCCL · cuFFT · …", TEAL),
              ("CUDA runtime", "reads CUDA_VISIBLE_DEVICES; allocate, copy, launch kernels, streams", ORANGE),
              ("NVIDIA driver", "kernel module + libcuda; also provides nvidia-smi", SLATE),
              ("GPU hardware", "SMs, HBM, NVLink", GREEN)]
    for k, (t, sub, c) in enumerate(layers):
        y = 10 + 39 * k
        s.rect(30, y, 400, 33, LIGHT[c], c, 5)
        s.text(45, y + 15, t, 11.5, "start", c, "bold")
        s.text(45, y + 28, sub, 9.5, "start", MUTED)
    # what the scheduler touches
    s.rect(460, 10, 185, 110, "#fff", RED, 6, 1.4, "5 3")
    s.text(552, 30, "The scheduler", 11.5, color=RED, weight="bold")
    s.text(552, 50, "starts your process with", 9.5, color=MUTED)
    s.text(552, 66, "CUDA_VISIBLE_DEVICES=4,5", 9.5, color=RED, weight="bold")
    s.text(552, 86, "CUDA then shows the job only", 9.5, color=MUTED)
    s.text(552, 100, "those GPUs, as cuda:0 and cuda:1", 9.5, color=MUTED)
    s.arrow(460, 100, 432, 143, RED)
    s.rect(460, 175, 185, 62, "#fff", SLATE, 6, 1.4, "5 3")
    s.text(552, 196, "It reads the GPUs only", 9.5, color=MUTED)
    s.text(552, 212, "through nvidia-smi", 9.5, color=SLATE, weight="bold")
    s.text(552, 228, "(never calls CUDA itself)", 9.5, color=MUTED)
    s.arrow(460, 206, 432, 206, SLATE)
    return s.svg()


def host_device_diagram() -> str:
    s = S(660, 215)
    s.rect(20, 30, 200, 150, LIGHT[BLUE], BLUE, 8)
    s.text(120, 50, "Host: CPU + RAM", 12, color=BLUE, weight="bold")
    s.rect(440, 30, 200, 150, LIGHT[GREEN], GREEN, 8)
    s.text(540, 50, "Device: GPU + HBM", 12, color=GREEN, weight="bold")
    steps = [(70, "① cudaMalloc: reserve GPU memory", 220, 440, BLUE),
             (98, "② cudaMemcpy host → device", 220, 440, BLUE),
             (126, "③ kernel<<<grid, block>>>(…)", 220, 440, PURPLE),
             (154, "④ cudaMemcpy device → host", 440, 220, GREEN)]
    for y, lab, a, b, c in steps:
        s.arrow(a, y, b, y, c, lab, loff=-4, lsize=9.5)
    s.text(120, 110, "prepares data,", 10, color=MUTED)
    s.text(120, 124, "launches kernels,", 10, color=MUTED)
    s.text(120, 138, "waits for results", 10, color=MUTED)
    s.text(540, 110, "~1000× more threads", 10, color=MUTED)
    s.text(540, 124, "than CPU cores, ~3 TB/s", 10, color=MUTED)
    s.text(540, 138, "memory (H100) vs ~0.3 TB/s", 10, color=MUTED)
    s.text(330, 207, "Copies are slow compared with GPU memory: keep data on the GPU between kernels.", 10.5, color=RED)
    return s.svg()


def hierarchy_diagram() -> str:
    s = S(660, 255)
    # grid of blocks
    s.text(120, 16, "Grid (one kernel launch)", 11.5, color=PURPLE, weight="bold")
    for r in range(3):
        for c in range(4):
            x, y = 20 + 52 * c, 28 + 40 * r
            hi = (r, c) == (1, 2)
            s.rect(x, y, 46, 34, LIGHT[ORANGE] if hi else LIGHT[PURPLE], ORANGE if hi else PURPLE, 3, 1.6 if hi else 1)
            s.text(x + 23, y + 21, f"block {4 * r + c}", 8.5, color=ORANGE if hi else PURPLE)
    s.text(120, 160, "blocks run in any order, on any SM", 9.5, color=MUTED)
    # one block → warps
    s.arrow(225, 82, 252, 82, ORANGE)
    s.rect(124, 68, 46, 34, "none", ORANGE, 3, 2.2)
    s.text(340, 16, "One block (e.g. 256 threads)", 11.5, color=ORANGE, weight="bold")
    s.rect(255, 28, 175, 136, LIGHT[ORANGE], ORANGE, 5)
    for w in range(8):
        y = 34 + 16 * w
        s.rect(262, y, 160, 12, "#fff", ORANGE, 2, 0.8)
        for t in range(32):
            s.rect(264 + t * 4.9, y + 2, 3.6, 8, ORANGE if w == 0 else "#fde68a", ORANGE, 0.5, 0.3)
    s.text(342, 178, "8 warps × 32 threads", 9.5, color=MUTED)
    s.text(342, 192, "shared memory + barrier for the block", 9.5, color=MUTED)
    # SM
    s.arrow(430, 40, 470, 40, TEAL, "1 warp")
    s.text(560, 16, "Streaming multiprocessor (SM)", 11.5, color=TEAL, weight="bold")
    s.rect(475, 28, 170, 136, LIGHT[TEAL], TEAL, 5)
    s.text(560, 50, "4 warp schedulers", 10, color=TEAL)
    s.text(560, 66, "each issues 1 instruction", 9.5, color=MUTED)
    s.text(560, 80, "for 32 threads at once (SIMT)", 9.5, color=MUTED)
    s.text(560, 102, "up to 64 resident warps", 10, color=TEAL)
    s.text(560, 118, "registers: 64 K × 32 bit", 9.5, color=MUTED)
    s.text(560, 132, "shared mem / L1: 256 KB", 9.5, color=MUTED)
    s.text(560, 152, "H100: 132 SMs per GPU", 10, color=TEAL, weight="bold")
    s.rect(20, 210, 625, 36, "#fff", SLATE, 6)
    s.text(332, 226, "thread index:  i = blockIdx.x · blockDim.x + threadIdx.x", 11, color=PURPLE, weight="bold")
    s.text(332, 241, "block 6, thread 37, 256 threads per block  →  i = 6 · 256 + 37 = 1573", 10, color=MUTED)
    return s.svg()


def cloud_diagram() -> str:
    s = S(660, 250)
    s.rect(15, 60, 150, 120, LIGHT[SLATE], SLATE, 8)
    s.text(90, 82, "Your computer", 12, color=SLATE, weight="bold")
    s.text(90, 104, "web browser only", 10, color=MUTED)
    s.text(90, 120, "no NVIDIA GPU,", 10, color=MUTED)
    s.text(90, 134, "no CUDA needed", 10, color=MUTED)
    s.rect(225, 10, 420, 230, LIGHT[GREEN], GREEN, 8)
    s.text(435, 30, "Colab virtual machine (Linux) with an NVIDIA T4", 12, color=GREEN, weight="bold")
    s.arrow(165, 110, 240, 110, SLATE, "cells / output", both=True, loff=-6)
    s.box(240, 45, 180, 46, "Notebook kernel", "runs your cells (Python, !shell)", PURPLE, 11)
    s.box(445, 45, 185, 46, "nvcc + CUDA toolkit", "parts 1-3: add.cu, who.cu", ORANGE, 11)
    s.box(240, 120, 180, 46, "Node daemon :7070", "part 5, HTTP + token", BLUE, 11)
    s.box(445, 120, 185, 46, "Demo job (PyTorch)", "CUDA_VISIBLE_DEVICES=0", TEAL, 11)
    s.rect(240, 190, 390, 38, "#fff", GREEN, 5, 1.4)
    s.text(435, 207, "Tesla T4: 40 SMs · 16 GB · 8.1 TFLOP/s fp32 · 65 fp16 tensor", 10.5, color=GREEN, weight="bold")
    s.text(435, 221, "read by nvidia-smi (parts 1, 4, 5)", 9.5, color=MUTED)
    s.arrow(420, 68, 445, 68, ORANGE)
    s.arrow(330, 91, 330, 120, BLUE, "/launch /poll", lpos=0.5, loff=0, lsize=9)
    s.arrow(420, 143, 445, 143, BLUE)
    s.arrow(537, 166, 537, 190, TEAL)
    return s.svg()


VECTOR_ADD = r"""
// add.cu — compile: nvcc -O2 -arch=native add.cu -o add    run: ./add
#include <cstdio>
#include <cuda_runtime.h>

__global__ void add(const float* a, const float* b, float* c, int n) {   // runs on the GPU
    int i = blockIdx.x * blockDim.x + threadIdx.x;                       // this thread's element
    if (i < n) c[i] = a[i] + b[i];                                       // guard: last block may overhang
}

int main() {
    const int n = 1 << 20;                     // 1,048,576 elements
    size_t bytes = n * sizeof(float);
    float *a, *b, *c;
    cudaMallocManaged(&a, bytes);              // "unified" memory: usable from CPU and GPU,
    cudaMallocManaged(&b, bytes);              // the driver migrates pages on demand
    cudaMallocManaged(&c, bytes);
    for (int i = 0; i < n; i++) { a[i] = 1.0f; b[i] = 2.0f; }

    int threads = 256;
    int blocks = (n + threads - 1) / threads;  // 4096 blocks: round up to cover n
    add<<<blocks, threads>>>(a, b, c, n);      // launch is asynchronous ...
    cudaError_t err = cudaDeviceSynchronize(); // ... so wait, and check for errors
    if (err != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(err)); return 1; }

    printf("c[0] = %.1f, c[n-1] = %.1f\n", c[0], c[n - 1]);   // 3.0, 3.0
    cudaFree(a); cudaFree(b); cudaFree(c);
    return 0;
}
"""

TORCH = r"""
import torch

print(torch.cuda.is_available(), torch.cuda.device_count())   # True, number of *visible* GPUs
dev = torch.device("cuda:0")              # the first GPU in CUDA_VISIBLE_DEVICES

x = torch.randn(8192, 8192, device=dev)   # allocated directly in GPU memory
y = x @ x                                 # one call → a cuBLAS matrix-multiply kernel
torch.cuda.synchronize()                  # GPU work is asynchronous; wait before timing
print(torch.cuda.memory_allocated() / 2**30, "GiB in use")

model = MyModel().to(dev)                 # copy the weights to the GPU once
for batch in loader:
    batch = batch.to(dev, non_blocking=True)   # copy each batch; pinned memory lets it overlap
    loss = model(batch).loss
    loss.backward()                       # gradients computed by CUDA kernels
"""

ERRORS = [
    ("<code>CUDA out of memory</code>",
     "the job needs more GPU memory than is free. Reduce the batch size, use mixed precision or activation "
     "checkpointing (Chapter 16), or check with <code>nvidia-smi</code> that no other process holds memory."),
    ("<code>torch.cuda.is_available()</code> is <code>False</code>",
     "a CPU-only PyTorch build, no NVIDIA driver, or <code>CUDA_VISIBLE_DEVICES</code> set to an empty value."),
    ("<code>CUDA driver version is insufficient for CUDA runtime version</code>",
     "the program was built for a newer CUDA than the driver supports (compare the CUDA version in the "
     "<code>nvidia-smi</code> header). Update the driver, or install a build for an older CUDA."),
    ("<code>no kernel image is available for execution on the device</code>",
     "the program was not compiled for this GPU's <i>compute capability</i> (e.g. 8.0 = A100, 9.0 = H100). "
     "Install a build that includes it, or compile with the right <code>-arch</code>."),
    ("<code>device-side assert triggered</code>",
     "a check inside a kernel failed, most often an index out of range (a label ≥ the number of classes). Kernels "
     "run asynchronously, so the error appears later than its cause: run with <code>CUDA_LAUNCH_BLOCKING=1</code> to "
     "see the line that caused it."),
    ("<code>NCCL error</code> / timeout in multi-GPU jobs",
     "a GPU or link failed, or one rank crashed or is far slower (a straggler, Chapter 13). Run with "
     "<code>NCCL_DEBUG=INFO</code> and check every rank's log."),
]

QUIZ = [
    ("A kernel is launched with 512 threads per block on 3,000,000 elements. How many blocks are needed, and how "
     "many threads do nothing?",
     "⌈3,000,000 / 512⌉ = 5,860 blocks = 3,000,320 threads, so 320 threads fail the <code>if (i &lt; n)</code> test and do nothing."),
    ("A job was given GPUs 4 and 5 by the scheduler. Which device names does it use in PyTorch?",
     "<code>cuda:0</code> and <code>cuda:1</code>. <code>CUDA_VISIBLE_DEVICES=4,5</code> renumbers the visible GPUs from 0."),
    ("<code>nvidia-smi</code> shows \"CUDA Version: 12.4\" but <code>nvcc</code> is not installed. Can PyTorch with "
     "CUDA 12.1 run?",
     "Yes. 12.4 is the newest CUDA the driver supports; PyTorch brings its own 12.1 runtime and needs no toolkit."),
    ("Why does timing <code>y = x @ x</code> in PyTorch without <code>torch.cuda.synchronize()</code> give a "
     "misleadingly small number?",
     "The launch returns immediately and the kernel runs asynchronously; the timer stops before the GPU has finished."),
]


def to_html() -> str:
    errs = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in ERRORS)
    quiz = "".join(f"<li><i>{q}</i><br><span style='color:#475569'>Answer: {a}</span></li>" for q, a in QUIZ)
    return f"""<section class="brk" id="appF"><div class="chnum">Appendix F</div><h2 class="ch">What is CUDA?</h2>
<p><b>CUDA</b> (Compute Unified Device Architecture) is NVIDIA's platform for running general-purpose programs on its
GPUs, not just graphics. Released in 2007, it is the layer almost every AI framework is built on. It runs only on
NVIDIA GPUs. It is not one thing but five:</p>
<table><tr><th style="width:22%">Part</th><th>What it is</th></tr>
<tr><td><b>Programming model</b></td><td>You write a <b>kernel</b>, a function that thousands of GPU threads run at the same time, each on its own piece of the data.</td></tr>
<tr><td><b>Language</b></td><td>CUDA C/C++: C++ with a few additions (<code>__global__</code> marks a kernel, <code>kernel&lt;&lt;&lt;blocks, threads&gt;&gt;&gt;(…)</code> launches it), compiled by <code>nvcc</code>. Python can write kernels too (Triton, Numba, CuPy).</td></tr>
<tr><td><b>Runtime and driver</b></td><td>Find the GPUs, allocate and copy memory, launch kernels, order work in <i>streams</i>, synchronise.</td></tr>
<tr><td><b>Libraries</b></td><td>Tuned code you call instead of writing kernels: <b>cuBLAS</b> (matrix maths), <b>cuDNN</b> (neural-network layers), <b>NCCL</b> (all-reduce and other GPU-to-GPU communication, Chapter 12), cuFFT, cuSPARSE, TensorRT.</td></tr>
<tr><td><b>Tools</b></td><td><code>nvcc</code>, the Nsight profilers <code>nsys</code> and <code>ncu</code>, <code>compute-sanitizer</code>, <code>cuda-gdb</code>.</td></tr></table>
{_fig(stack_diagram(), 1, "The CUDA software stack. Your code rarely calls CUDA directly; the framework and its libraries do. The scheduler works only at the edges: it chooses the GPUs with CUDA_VISIBLE_DEVICES and reads them with nvidia-smi.")}

<h3>Why a GPU, and what CUDA has to manage</h3>
<p>A CPU has tens of complex cores, each fast at one instruction stream. A GPU has thousands of simple lanes that apply
the same instruction to different data. That suits the large, regular array operations of deep learning (Chapter 1:
SIMD/SIMT). The price is that the GPU is a separate <b>device</b> with its own memory, driven by the CPU, the
<b>host</b>:</p>
{_fig(host_device_diagram(), 2, "The basic CUDA program: allocate on the device, copy in, launch a kernel, copy out. The launch is asynchronous: the CPU continues until it asks for the result.")}

<h3>Threads, blocks, warps and SMs</h3>
<p>A launch creates a <b>grid</b> of <b>blocks</b>; each block has up to 1,024 <b>threads</b>. The GPU assigns every block
to one <b>SM</b> (streaming multiprocessor), which runs its threads in <b>warps</b> of 32 that execute the same
instruction together (SIMT). Threads in one block can share fast on-chip memory and wait for each other at a
barrier (<code>__syncthreads()</code>); different blocks cannot, so the GPU may run them in any order. That is what
lets the same program use a 20-SM laptop GPU or a 132-SM H100. Each thread works out which element is its own from its
indices. How many warps fit on an SM at once (the <b>occupancy</b>) and whether neighbouring threads read neighbouring
addresses (<b>coalescing</b>) decide much of a kernel's speed (Chapter 21).</p>
{_fig(hierarchy_diagram(), 3, "From a kernel launch down to the hardware. Every thread computes its own index from blockIdx, blockDim and threadIdx. The SM figures are for the H100.")}

<h3>Memory, from fastest to largest</h3>
<table><tr><th>Memory</th><th>Visible to</th><th>Size (H100)</th><th>Notes</th></tr>
<tr><td>Registers</td><td>one thread</td><td>64 K × 32-bit per SM</td><td>fastest; too many per thread lowers occupancy</td></tr>
<tr><td>Shared memory / L1</td><td>one block</td><td>up to 228 KB shared, 256 KB together per SM</td><td>managed by the programmer; used for tiling matrix multiplies</td></tr>
<tr><td>L2 cache</td><td>whole GPU</td><td>50 MB</td><td>automatic</td></tr>
<tr><td>Global memory (HBM)</td><td>whole GPU, and the host by copying</td><td>80 GB, ~3.35 TB/s</td><td>what <code>nvidia-smi</code> reports as memory used</td></tr>
<tr><td>Host memory</td><td>CPU; GPU over PCIe or NVLink-C2C</td><td>hundreds of GB</td><td>PCIe Gen5 x16 ≈ 64 GB/s per direction: about 50× slower than HBM</td></tr></table>

<h3>A complete CUDA C++ program</h3>
<p>Adding two arrays of a million numbers, one element per thread:</p>
{_pre(VECTOR_ADD)}

<h3>The same idea from Python</h3>
<p>Most people never write a kernel. A framework moves tensors to the GPU and calls CUDA libraries for each
operation:</p>
{_pre(TORCH)}
<p>Every operation queues one or more kernels on a <b>stream</b> and returns at once. The GPU works through the queue
while Python prepares the next step; reading a value back to the CPU (<code>loss.item()</code>, <code>print</code>)
forces a wait. For several GPUs, <code>torchrun</code> starts one process per GPU and NCCL carries the gradients between
them (Chapter 12, all-reduce).</p>

<h3>Three “CUDA versions”</h3>
<table><tr><th>Version</th><th>Where you see it</th><th>Meaning</th></tr>
<tr><td>Driver's CUDA version</td><td>header of <code>nvidia-smi</code></td><td>the <b>newest</b> CUDA this driver supports; nothing more is installed by it</td></tr>
<tr><td>Toolkit</td><td><code>nvcc --version</code></td><td>compiler and libraries; only needed to build CUDA code yourself</td></tr>
<tr><td>Framework build</td><td><code>torch.version.cuda</code></td><td>the CUDA runtime bundled with PyTorch; needs a driver that supports at least this version</td></tr>
<tr><td>Compute capability</td><td><code>nvidia-smi --query-gpu=compute_cap --format=csv</code></td><td>the GPU generation's feature level (8.0 A100, 8.9 RTX 4090/L40S, 9.0 H100/H200, 10.0 B200); code must be compiled for it</td></tr></table>

<h3>Where CUDA meets this project</h3>
<ul>
<li><b><code>CUDA_VISIBLE_DEVICES</code></b> is the whole interface between the scheduler and CUDA. CUDA reads it once at
process start and hides every other GPU. A pod given GPUs 4 and 5 sees them as <code>cuda:0</code> and <code>cuda:1</code>,
cannot touch the others, and needs no scheduler-specific code. That is why a job's GPUs can only change when it
restarts (from its checkpoint), never while it runs.</li>
<li><b>The demo job</b> uses PyTorch with CUDA, if installed, to really load its GPUs; otherwise it only sleeps.</li>
<li><b>The scheduler never calls CUDA.</b> It reads the GPUs with <code>nvidia-smi</code> (part of the driver), so the
controller runs on machines without a GPU or CUDA at all.</li>
<li><b>Utilisation</b> in the dashboard comes from <code>nvidia-smi</code> and means “a kernel was running”, not “the GPU was
working at full speed”. A memory-bound kernel (Chapter 11, roofline) can show 100 % while using a fraction of the GPU's compute.</li>
</ul>

<h3>Common CUDA errors</h3>
<table><tr><th style="width:36%">Message</th><th>Usual cause and fix</th></tr>{errs}</table>

<h3>Beyond NVIDIA</h3>
<p>AMD's <b>ROCm/HIP</b> copies CUDA's model almost name for name (<code>hipMalloc</code>, <code>hipcc</code>; the
<code>hipify</code> tool translates CUDA source). Intel uses <b>oneAPI/SYCL</b>, Apple <b>Metal</b>, and <b>OpenCL</b> and
<b>Vulkan</b> work across vendors. PyTorch supports several of them behind the same <code>"cuda"</code>-style device API.
CUDA's lead in AI comes less from the language than from its libraries (cuDNN, NCCL) and tools.</p>

<h3>Try it on a real GPU</h3>
<p>Chapter 22 walks through it step by step. This notebook compiles and runs the program above, repeats the experiments of this appendix and
runs the scheduler's node daemon on a free cloud GPU: <code>examples/cuda_colab.ipynb</code>. Open it in Google Colab
(<i>File → Open notebook → GitHub</i>), choose <i>Runtime → Change runtime type → T4 GPU</i>, and run the cells in order.</p>

<h3>Check yourself</h3>
<ol class="ans">{quiz}</ol>
</section>"""
