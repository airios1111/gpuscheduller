# Real GPU backend

The agent hierarchy, both dashboards and every operator control work against real NVIDIA GPUs
through `RealBackend`. This is the same `Backend` interface the simulator implements, so nothing
above it changes.

> **Status.** The real backend was built and tested on a machine *without* NVIDIA GPUs:
> - The `nvidia-smi` parsing is tested against recorded sample output.
> - Process management, checkpoint/resume, kill, graceful stop and the HTTP node daemon are tested
>   end to end in **dry-run** mode: real processes, simulated telemetry.
>
> Run it on a GPU machine first with a short demo job (below) before trusting it with real work.

**New to this? Follow the step-by-step [GPU setup guide](gpu-setup-guide.md).**
See [diagrams.md](diagrams.md#6-real-backend-one-job-end-to-end) for the sequence diagram.


## Three ways to run

| Mode | Command | Use it to |
|---|---|---|
| Dry run | `python main.py --web --backend dry-run --dry-run-gpus 8` | try the real control path on any machine. Jobs are real processes; GPU telemetry is simulated |
| One GPU machine | `python main.py --web --backend local` | schedule jobs onto this machine's GPUs (needs `nvidia-smi`) |
| A cluster | on every GPU server: `python -m gpusched.real.daemon --token SECRET --host 0.0.0.0`<br/>on the controller: `python main.py --web --backend remote --node-urls http://gpu1:7070,http://gpu2:7070 --token SECRET` | drive several GPU servers from one dashboard |

The web dashboard opens at <http://127.0.0.1:8050>. With a real backend:
- The header shows **real GPUs** or **real · dry run**.
- The clock runs in real time; speed, step and reset are disabled.
- The random workload generator is off: jobs come from you.

## Submitting work

- **Demo job (default).** Any submitted job without a command runs `gpusched/real/demo_job.py`
  for the job's runtime. With PyTorch + CUDA installed it keeps the GPU busy with FP16 matrix
  multiplies; otherwise it sleeps. Either way it reports progress, checkpoints and resumes.
- **Your own command.** Start the server (and every node daemon) with `--allow-commands`, then
  type the command in *Lifecycle controls → Submit a job*. It is off by default because it lets
  anyone who can reach the dashboard run commands on your GPU servers.

Python API:

```python
from gpusched.real import RealBackend, LocalNode, RemoteNode
from gpusched.live import LiveController
import time

be = RealBackend([LocalNode("box", allow_commands=True)])      # or RemoteNode(url, token), ...
ctrl = LiveController.for_backend(be)
job = ctrl.submit_new("batch", gpus_per_pod=2, work=600, command="python train.py --epochs 3")
last = time.monotonic()
while job.state not in ("done", "killed"):
    time.sleep(1); now = time.monotonic(); ctrl.advance(now - last); last = now
```

## The job protocol (make your own jobs scheduler-aware)

Each pod is started with these environment variables:

| Variable | Meaning |
|---|---|
| `CUDA_VISIBLE_DEVICES` | the GPUs assigned to this pod |
| `GPUSCHED_JOB_DIR` | a working directory for the files below |
| `GPUSCHED_SECONDS` | expected runtime (the job's work) |
| `GPUSCHED_RANK`, `GPUSCHED_WORLD` | pod index and number of pods (multi-node jobs) |
| `GPUSCHED_JOB_ID` | the scheduler's job id |

The protocol works the same on Linux and Windows and needs no signals:
1. **Report progress.** Write `progress.json` = `{"progress": 0.0–1.0, "ckpt": 0.0–1.0}` every few seconds. `ckpt` is the progress saved in your last checkpoint.
2. **Answer requests.** Check a file called `control` regularly:
   - `checkpoint`: save your state, update `ckpt`, delete the file.
   - `stop`: save your state and exit with code **3**. This is a graceful stop, used by *Interrupt* and *Drain*.
3. **Resume.** When restarted, continue from your checkpoint. The directory is kept between restarts.
4. **Finish.** Exit **0** when done. Any other exit code is treated as a failure: the job is requeued from its checkpoint, and killed after 3 failures.

`gpusched/real/demo_job.py` is a complete, 100-line reference implementation, and
[`examples/job_template.py`](../examples/job_template.py) is a template to copy for your own script.

## What each control does on real hardware

| Control | Real effect |
|---|---|
| Allocate / class agents start a job | spawns one process per pod with `CUDA_VISIBLE_DEVICES` |
| Suspend (interrupt), Drain | graceful: `control = stop` → job checkpoints and exits; killed after a 15 s grace period |
| Preempt, Terminate (kill) | the process is killed immediately; it restarts from its last checkpoint |
| Checkpoint | `control = checkpoint` |
| Mark GPU faulty (fault / repair) | administrative: the scheduler stops using the GPU until you repair it |
| Power cap (TDP slider) | `nvidia-smi -i N -pl W` on every GPU (needs admin/root on the node) |
| Telemetry, GPU map | `nvidia-smi --query-gpu=…`: utilisation, VRAM, temperature, power, throttle reasons, ECC |
| Failure detection | uncorrectable ECC count increases, a GPU disappears from `nvidia-smi`, or a node daemon is unreachable → `gpu_fault`; the job restarts from its checkpoint |
| Thermal spike, straggler, HBM degradation, link drop, fan curve, I/O, TEE | simulator only (the dashboard reports *not possible on real hardware*) |

## Security

- The dashboard and node daemons bind to **127.0.0.1** by default. Use `--host 0.0.0.0` only on a
  trusted network, or reach them through an SSH tunnel.
- Every daemon request must carry `X-Gpusched-Token`. The token is compared in constant time.
- Custom commands are refused unless `--allow-commands` is set on the controller *and* the node.
- The web dashboard itself has no login. Do not expose it beyond your machine or a trusted network.

## Limitations

- Every node must have the same number of GPUs.
- NVLink domains come from `nvidia-smi topo -m`: GPUs joined by `NV#` links form a domain.
- No container runtime, cgroups or Kubernetes integration: pods are plain processes. A Kubernetes
  backend would implement the same `launch/stop/checkpoint/tick` methods with pod objects.
- Multi-node jobs start one process per pod with rank and world size in the environment. Setting
  up NCCL rendezvous (master address and port) is left to your launcher.
