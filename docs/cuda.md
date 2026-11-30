# CUDA code

Three things in this project are written in CUDA C++:

| What | Where | Needs a GPU to use it? |
|---|---|---|
| [Kernel suite](#kernel-suite): vector add, matmul, reduction, transpose, softmax, histogram, streams | `cuda/*.cu` | yes; a CPU emulator runs the same source for testing |
| [A job the scheduler can run](#a-cuda-job-for-the-scheduler): checkpoints, stops, resumes | `cuda/job/gpujob.cu` | yes; also builds for the emulator |
| [Planner engines](#planner-engines): the planner's simulator in C++ and CUDA | `gpusched/native/` | the CPU engine does not; the CUDA engine does |

> **Status.** This code was written on a machine without an NVIDIA GPU.
> - **Run:** the kernels and the job, on the CPU emulator; the CPU planner engine, natively.
> - **Compiled only:** the `nvcc` builds (CI compiles all of them). They have not run on a GPU yet, and
>   no GPU speeds are claimed here. Part 6 of `examples/cuda_colab.ipynb` runs everything on a T4.

## Kernel suite

```bash
cd cuda
make check          # nvcc: build, run and verify on the GPU (ARCH=sm_75 for a given architecture)
make emu-check      # g++: the same programs on the CPU emulator, small sizes
```

Every program checks its result against the CPU and prints `PASS` or `FAIL`; the exit code is the number of failures.

| Program | Shows |
|---|---|
| `vadd` | one element per thread, the grid-stride loop, a refused launch |
| `matmul` | naive, 32×32 tiles in shared memory, tiles plus 4×4 register blocks, and cuBLAS for comparison |
| `reduce` | warp shuffles, shared memory across warps, one atomic per block |
| `transpose` | coalesced writes, padding against bank conflicts |
| `softmax` | reusing the reduction inside a block; subtracting the maximum against overflow |
| `histogram` | global atomics against per-block bins |
| `streams` | overlapping copies and compute with pinned memory |

**The emulator** (`cuda/emu/cuda_runtime.h`) runs each CUDA thread as a fiber and switches at barriers and
shuffles, in shuffled orders. It tests logic, not speed. `tests/test_cuda.py` removes every
`__syncthreads()` in turn and requires the program to fail, so the checks would notice a missing barrier.
It cannot find every race: use `compute-sanitizer --tool racecheck` on a GPU for that.

## A CUDA job for the scheduler

`gpujob` solves a heat equation on its GPU and follows the [job protocol](real-backend.md), with no Python
in the process. Make it the demo job of a node:

```bash
cd cuda && make build/gpujob && cd ..
python -m gpusched.real.daemon --token SECRET --demo-binary cuda/build/gpujob
```

Jobs submitted without a command then run it; `--allow-commands` is not needed. As a custom command it
also takes `--size N`, `--steps K` and `--ckpt-every SECONDS`.

- **Checkpoint:** one file with the grid, the step and a checksum, written whole or not at all. If
  writing fails, the previous one is kept.
- **Resume:** the final result is the same bit for bit, however often the job was interrupted. A
  damaged checkpoint is refused (exit code 4) rather than overwritten.
- **Multi-GPU pods:** it computes on the pod's first GPU only.

## Planner engines

The planner spends nearly all its time simulating candidate plans. `gpusched/native/plansim.h` is that
simulator in C++; it compiles for the CPU (all cores) and for CUDA (one GPU thread per candidate).

```bash
python -m gpusched.native build               # CPU engine: needs g++ or clang++
python -m gpusched.native build --cuda        # CUDA engine: needs nvcc
python -m gpusched.native bench examples/workload.json

gpuplan examples/workload.json --engine native               # the same plan as Python, sooner
gpuplan examples/workload.json --engine native --chains 64   # many local searches at once
gpuplan examples/workload.json --engine cuda                 # the same, batched on the GPU (256 chains)
```

Start and end times equal the Python simulator's to the last bit (`tests/test_native.py`: every example
without quotas, 40 random clusters, pinned, resized and unavailable nodes). The chosen plan is always
recomputed in Python and replayed under the verifier; a disagreement is an error, not a plan.

Measured on an 8-thread desktop CPU:

| | Python | `native` | `native --chains 64` |
|---|---|---|---|
| Candidate plans per second, `examples/workload.json` | about 900 | about 150,000 | |
| Planning 10 benchmark instances (budget 300, no exhaustive search) | 9.3 s | 0.67 s, identical plans | 19 s; better plans on 7 of 10, worse on none |

The published planner benchmark uses the Python engine without chains; its figures do not change.

**When to use which.** `native` is safe to use everywhere. Chains spend the speed on more search. Expect
`cuda` to pay off only with large batches: simulation is full of branches, so a GPU thread is far slower
than a CPU core, and only numbers can make up for it. Measure with `bench`.

**More search.** A compiled engine makes `--algorithm portfolio --budget 3000` affordable: see
[research-algorithms.md](research-algorithms.md).

**Limits.** Team quotas and nodes with more than 64 GPUs need the Python engine: `native` and `cuda`
refuse them, `auto` falls back to Python. `--workers` is ignored with a compiled engine, and `--split`
does not accept one. The planning service and `gpuplan-sync` use the Python engine.
