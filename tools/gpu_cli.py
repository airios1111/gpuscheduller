"""GPU command-line refresher: one source for docs/gpu-cli-refresher.md and Appendix E of the study book.

    python tools/gpu_cli.py        # rewrite docs/gpu-cli-refresher.md

Each row is (command, what it does, tag). Tag: "" = safe to run any time,
"root" = needs root/admin, "disrupt" = needs root/admin AND can disturb running jobs.
"""
from __future__ import annotations

import html
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD_PATH = os.path.join(ROOT, "docs", "gpu-cli-refresher.md")

TAGS = {"root": "🔑 root/admin", "disrupt": "⚠️ root/admin, disturbs jobs"}

TOP10 = [
    ("nvidia-smi", "everything at a glance: driver, GPUs, memory, utilisation, processes"),
    ("nvidia-smi -L", "list the GPUs (and MIG devices) with their UUIDs"),
    ("nvidia-smi dmon -s pucm", "live per-GPU power, temperature, utilisation, clocks and memory, one line per second"),
    ("nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv", "which processes use which GPU memory"),
    ("nvidia-smi --query-gpu=index,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv -l 5", "a CSV log line per GPU every 5 s"),
    ("nvidia-smi topo -m", "how the GPUs are connected (NVLink, PCIe, CPU sockets)"),
    ("nvidia-smi -q -d PERFORMANCE", "why the clocks are low right now (power cap, thermal, idle)"),
    ("nvidia-smi -q -d ECC", "memory error counters"),
    ("CUDA_VISIBLE_DEVICES=0,1 python train.py", "run a program on GPUs 0 and 1 only"),
    ("sudo dmesg -T | grep -i xid", "driver error (Xid) messages in the Linux kernel log"),
]

SECTIONS = [
    {"title": "1. Look at the GPUs",
     "intro": "<code>nvidia-smi</code> comes with the NVIDIA driver on Linux and Windows. Without options it prints one "
              "table: the driver version, the highest CUDA version that driver supports, then one block per GPU and a "
              "list of the processes using the GPUs. Use <code>-i N</code> to limit any command to GPU N (index, UUID or PCI bus id).",
     "rows": [
         ("nvidia-smi", "summary table of all GPUs and their processes", ""),
         ("nvidia-smi -L", "one line per GPU (and MIG device) with its UUID", ""),
         ("nvidia-smi -q", "every detail the driver knows, for every GPU (long)", ""),
         ("nvidia-smi -q -i 0", "the same for GPU 0 only", ""),
         ("nvidia-smi -q -d MEMORY,UTILIZATION", "only some sections; others: TEMPERATURE, POWER, CLOCK, ECC, PERFORMANCE, COMPUTE, PIDS, ROW_REMAPPER", ""),
         ("nvidia-smi --help", "all options; <code>nvidia-smi COMMAND --help</code> for sub-commands such as <code>topo</code>, <code>nvlink</code>, <code>mig</code>", ""),
     ]},
    {"title": "2. Watch them live",
     "intro": "Utilisation is the share of time in the last sample period during which at least one kernel ran. It does "
              "not tell you how much of the GPU each kernel used, so 100 % can still be a slow program.",
     "rows": [
         ("nvidia-smi -l 1", "repeat the summary every second (Ctrl+C to stop)", ""),
         ("watch -n 1 nvidia-smi", "the same, redrawn in place (Linux)", ""),
         ("nvidia-smi dmon -s pucm", "one line per GPU per second. <code>p</code> power and temperature, <code>u</code> utilisation, "
                                     "<code>c</code> clocks, <code>m</code> memory; add <code>v</code> (throttle violations), <code>e</code> (ECC, PCIe errors), <code>t</code> (PCIe traffic)", ""),
         ("nvidia-smi dmon -s u -d 5 -c 12", "utilisation every 5 s, 12 samples, then stop", ""),
         ("nvidia-smi pmon -s um", "per process: SM and memory utilisation, frame buffer use", ""),
         ("nvtop", "interactive top-like viewer with graphs (separate package: <code>apt install nvtop</code>)", ""),
     ]},
    {"title": "3. Query fields for scripts and logs",
     "intro": "The query interface is what scripts and this project use: fixed field names, CSV output, and "
              "<code>[N/A]</code> where a GPU does not support a field. <code>nounits</code> drops the units so the "
              "numbers parse directly.",
     "rows": [
         ("nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw,power.limit "
          "--format=csv,noheader,nounits", "one CSV line per GPU (this is what the scheduler polls)", ""),
         ("nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 10 -f gpu-log.csv",
          "log every 10 s to a file", ""),
         ("nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,clocks_event_reasons.active --format=csv",
          "current and maximum SM clock, and a bit mask of why the clock is reduced (old drivers: <code>clocks_throttle_reasons.active</code>)", ""),
         ("nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv",
          "PCIe generation and lane count actually in use (a GPU at x4 instead of x16 is a hardware problem)", ""),
         ("nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv", "compute processes per GPU", ""),
         ("nvidia-smi --help-query-gpu", "the list of every field you can ask for", ""),
     ]},
    {"title": "4. Choose which GPUs a program sees",
     "intro": "CUDA programs see only the GPUs listed in <code>CUDA_VISIBLE_DEVICES</code>, renumbered from 0. The "
              "scheduler uses exactly this to pin each pod: a job given GPUs 4 and 5 sees them as <code>cuda:0</code> and "
              "<code>cuda:1</code>. Set <code>CUDA_DEVICE_ORDER=PCI_BUS_ID</code> so CUDA numbers GPUs the same way as "
              "<code>nvidia-smi</code> (by default CUDA puts the fastest GPU first).",
     "rows": [
         ("CUDA_VISIBLE_DEVICES=0,1 python train.py", "Linux/macOS shell: only GPUs 0 and 1", ""),
         ("$env:CUDA_VISIBLE_DEVICES=\"0,1\"; python train.py", "Windows PowerShell", ""),
         ("set CUDA_VISIBLE_DEVICES=0,1 && python train.py", "Windows cmd.exe", ""),
         ("CUDA_VISIBLE_DEVICES=GPU-3f2a... python train.py", "by UUID (from <code>nvidia-smi -L</code>); also works for MIG devices (<code>MIG-...</code>)", ""),
         ("CUDA_VISIBLE_DEVICES= python train.py", "empty: the program sees no GPU (runs on CPU)", ""),
         ("torchrun --nproc_per_node=4 train.py", "PyTorch: start 4 processes, one per visible GPU; add <code>--nnodes</code>, <code>--node_rank</code>, <code>--master_addr</code> for several servers", ""),
     ]},
    {"title": "5. Processes: who is using the GPU",
     "intro": "A GPU that shows memory in use but no process usually belongs to a process in another container or user "
              "namespace, or to a zombie process that still holds the device.",
     "rows": [
         ("nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv", "process ids per GPU", ""),
         ("sudo fuser -v /dev/nvidia*", "Linux: every process that has a GPU device open, including ones nvidia-smi does not show", "root"),
         ("ps -o pid,user,etime,cmd -p PID", "Linux: who started the process and how long ago", ""),
         ("kill -TERM PID", "Linux: ask a process to stop (it can save first)", ""),
         ("kill -9 PID", "Linux: kill at once; work since the last checkpoint is lost", ""),
         ("taskkill /PID PID /F", "Windows: kill a process", ""),
     ]},
    {"title": "6. Topology and interconnect",
     "intro": "<code>nvidia-smi topo -m</code> prints a matrix of how each pair of GPUs is connected. From fastest to slowest: "
              "<b>NV#</b> (# NVLink links), <b>PIX</b> (one PCIe switch), <b>PXB</b> (several PCIe switches), <b>PHB</b> (through "
              "the CPU's PCIe host bridge), <b>NODE</b> (between host bridges in one CPU socket), <b>SYS</b> (across CPU sockets). "
              "The scheduler reads it to find the NVLink domains (Chapter 5). It also shows each GPU's CPU and NUMA affinity.",
     "rows": [
         ("nvidia-smi topo -m", "connection matrix, CPU affinity and NUMA node per GPU", ""),
         ("nvidia-smi topo -p2p r", "which GPU pairs can read each other's memory directly (peer-to-peer)", ""),
         ("nvidia-smi nvlink -s", "state and speed of every NVLink link", ""),
         ("nvidia-smi nvlink -e", "NVLink error counters (recent drivers; older drivers: <code>-ec</code>)", ""),
         ("lspci | grep -i nvidia", "Linux: the GPUs on the PCIe bus, with their bus ids", ""),
         ("sudo lspci -vv -s BUS_ID | grep -i lnksta", "Linux: negotiated PCIe speed and width of one device", "root"),
         ("numactl --cpunodebind=0 --membind=0 python train.py", "Linux: keep a program on the CPU socket next to its GPU (Chapter 1)", ""),
     ]},
    {"title": "7. Power, clocks and modes",
     "intro": "These change settings for everyone on the machine and need root (Linux) or an administrator prompt "
              "(Windows). Most settings return to their defaults after a reboot or driver reload.",
     "rows": [
         ("nvidia-smi -q -d POWER", "current draw, current limit, and the allowed minimum and maximum limit", ""),
         ("sudo nvidia-smi -i 0 -pl 300", "cap GPU 0 at 300 W (the dashboard's power slider does this on every GPU)", "root"),
         ("sudo nvidia-smi -pm 1", "Linux: persistence mode, keeps the driver loaded so jobs start faster (<code>0</code> = off)", "root"),
         ("sudo nvidia-smi -lgc 1200,1800", "lock the graphics clock between 1200 and 1800 MHz (steady benchmarks)", "root"),
         ("sudo nvidia-smi -rgc", "remove the clock lock", "root"),
         ("sudo nvidia-smi -i 0 -c EXCLUSIVE_PROCESS", "compute mode: only one process may use GPU 0 (<code>DEFAULT</code> = shared)", "root"),
         ("nvidia-smi -q -d PERFORMANCE", "the clock event reasons: idle, power cap, thermal slowdown, …", ""),
         ("nvidia-smi -i 0 -dm 1", "Windows, data-centre GPUs only: TCC driver model (compute only, no display); <code>0</code> = WDDM. Needs a reboot", "disrupt"),
     ]},
    {"title": "8. MIG: split one GPU into several",
     "intro": "Multi-Instance GPU (A100, H100, H200, B200 and later) divides one GPU into up to 7 isolated parts, each "
              "with its own memory and SMs (Chapter 6). Turning MIG on or off needs the GPU to be idle. Profile ids differ "
              "between GPU models, so always look them up with <code>-lgip</code> first.",
     "rows": [
         ("sudo nvidia-smi -i 0 -mig 1", "turn MIG on for GPU 0 (some systems also need a GPU reset or reboot)", "disrupt"),
         ("nvidia-smi mig -lgip", "the instance profiles this GPU offers (e.g. 1g.10gb, 3g.40gb) with their ids and how many fit", ""),
         ("sudo nvidia-smi mig -i 0 -cgi 9,9 -C", "create two instances with profile id 9 (3g.40gb on an 80 GB H100) and their compute instances", "root"),
         ("nvidia-smi mig -lgi", "list the instances that exist", ""),
         ("nvidia-smi -L", "the MIG devices and their <code>MIG-...</code> UUIDs, for <code>CUDA_VISIBLE_DEVICES</code>", ""),
         ("sudo nvidia-smi mig -i 0 -dci && sudo nvidia-smi mig -i 0 -dgi", "delete the compute instances, then the GPU instances", "disrupt"),
         ("sudo nvidia-smi -i 0 -mig 0", "turn MIG off", "disrupt"),
     ]},
    {"title": "9. Errors and health",
     "intro": "Corrected ECC errors are normal in small numbers; a fast-growing count predicts a failure (Chapter 13). "
              "Any <b>uncorrected</b> error means the job's results on that GPU cannot be trusted: drain it. Xid messages "
              "in the kernel log are the driver's error codes. Common ones: 13 and 43 (the program faulted, usually a bug), "
              "48 (double-bit memory error), 63 and 64 (memory row remapping), 74 (NVLink error), 79 (GPU fell off the bus).",
     "rows": [
         ("nvidia-smi -q -d ECC", "corrected and uncorrected error counts, since the last reboot (volatile) and for life (aggregate)", ""),
         ("nvidia-smi -q -d ROW_REMAPPER", "A100 and later: memory rows replaced by spares; <i>pending</i> = a reset is needed", ""),
         ("nvidia-smi -q -d PAGE_RETIREMENT", "older GPUs (V100 and before): retired memory pages", ""),
         ("sudo dmesg -T | grep -i xid", "Linux: Xid errors with time stamps", "root"),
         ("sudo nvidia-smi -r -i 0", "reset GPU 0 (no process may be using it)", "disrupt"),
         ("sudo nvidia-bug-report.sh", "Linux: collect a full diagnostic archive for NVIDIA support", "root"),
         ("dcgmi diag -r 1", "DCGM health check, quick (seconds); <code>-r 3</code> runs the long tests (about 30 min) that load the GPUs", ""),
         ("dcgmi health -c", "DCGM: check the health watches for problems", ""),
     ]},
    {"title": "10. Driver, CUDA and framework versions",
     "intro": "Three different versions are easily confused. The <b>driver</b> version is set by the installed driver. "
              "The <b>CUDA version</b> in the <code>nvidia-smi</code> header is the newest CUDA that driver supports, not an "
              "installed toolkit. The <b>toolkit</b> (<code>nvcc</code>) and the CUDA build of PyTorch are separate; PyTorch "
              "brings its own CUDA runtime and only needs a new enough driver.",
     "rows": [
         ("nvidia-smi --query-gpu=driver_version --format=csv,noheader", "driver version", ""),
         ("cat /proc/driver/nvidia/version", "Linux: the loaded kernel driver's version", ""),
         ("nvcc --version", "installed CUDA toolkit (compiler), if any", ""),
         ("python -c \"import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())\"",
          "PyTorch: its version, its CUDA build, whether it sees a GPU, and how many", ""),
         ("python -c \"import torch; print(torch.cuda.memory_summary())\"", "PyTorch: memory allocator report (run inside your program to see its usage)", ""),
     ]},
    {"title": "11. Containers and cluster schedulers",
     "intro": "Real clusters usually run jobs through one of these. They play the role this project's scheduler plays: "
              "they decide which GPUs a job gets and set <code>CUDA_VISIBLE_DEVICES</code> or mount only those devices.",
     "rows": [
         ("docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi", "Docker with the NVIDIA Container Toolkit: check that a container sees the GPUs", ""),
         ("docker run --rm --gpus '\"device=0,1\"' IMAGE CMD", "Docker: only GPUs 0 and 1", ""),
         ("sinfo -o \"%N %G\"", "Slurm: GPUs (generic resources) per node", ""),
         ("srun --gres=gpu:2 nvidia-smi", "Slurm: run a command on 2 GPUs", ""),
         ("sbatch --gpus=8 --time=04:00:00 job.sh", "Slurm: queue a batch job with 8 GPUs and a 4 h time limit (the limit makes backfill possible, Chapter 6)", ""),
         ("squeue -u $USER; scancel JOBID", "Slurm: your queued and running jobs; cancel one", ""),
         ("kubectl describe node NODE | grep nvidia.com/gpu", "Kubernetes: GPUs a node offers and has allocated (NVIDIA device plugin)", ""),
         ("resources: {limits: {nvidia.com/gpu: 1}}", "Kubernetes: what a pod spec asks for to get one GPU", ""),
     ]},
    {"title": "12. Profiling",
     "intro": "When a job is slow but the GPU shows high utilisation, a profiler shows what the kernels actually do "
              "(compute-bound or memory-bound, Chapter 11 roofline).",
     "rows": [
         ("nsys profile -o report python train.py", "Nsight Systems: timeline of CPU, GPU kernels, copies and NCCL communication", ""),
         ("nsys stats report.nsys-rep", "text summary of the slowest kernels and copies", ""),
         ("ncu --set full -k KERNEL_NAME -c 1 -o kernel python train.py", "Nsight Compute: one kernel in detail (occupancy, memory throughput, roofline)", ""),
         ("NCCL_DEBUG=INFO torchrun --nproc_per_node=8 train.py", "print which links and algorithms NCCL (multi-GPU communication) chose", ""),
     ]},
    {"title": "13. The same things through this project",
     "intro": "The scheduler itself runs only three GPU commands (<code>gpusched/real/nvsmi.py</code>): the CSV query of "
              "section 3 at every poll, <code>nvidia-smi topo -m</code> once at start, and <code>nvidia-smi -i N -pl W</code> "
              "for the power slider. Everything else goes through its node daemon.",
     "rows": [
         ("python main.py --web --backend local", "dashboard driving this machine's GPUs", ""),
         ("python main.py --web --backend dry-run --dry-run-gpus 8", "rehearse without GPUs (simulated readings, real processes)", ""),
         ("python -m gpusched.real.daemon --token SECRET --host 0.0.0.0", "node daemon on a GPU server, port 7070", ""),
         ("python main.py --web --backend remote --node-urls http://gpu1:7070,http://gpu2:7070 --token SECRET", "dashboard driving several servers", ""),
         ("curl -H \"X-Gpusched-Token: SECRET\" http://gpu1:7070/info", "ask a daemon for its GPUs and NVLink groups", ""),
         ("curl -H \"X-Gpusched-Token: SECRET\" http://gpu1:7070/poll", "its jobs and current GPU readings", ""),
         ("echo stop > runs/JOB/pod0/control", "what <b>⏸ Suspend</b> does: the job saves and exits with code 3 (<code>checkpoint</code> saves without stopping)", ""),
         ("cat runs/JOB/pod0/progress.json", "the job's reported progress and last checkpoint", ""),
     ]},
]

WARN = ("Commands marked 🔑 need root (Linux, <code>sudo</code>) or an administrator prompt (Windows). Commands marked ⚠️ "
        "also stop or disturb running jobs: drain the GPU first (<b>Drain node</b> in the dashboard).")


def _md_inline(s: str) -> str:
    """The small HTML subset used above → Markdown."""
    for a, b in (("<code>", "`"), ("</code>", "`"), ("<b>", "**"), ("</b>", "**"), ("<i>", "*"), ("</i>", "*")):
        s = s.replace(a, b)
    return s


def _md_cmd(c: str) -> str:
    return "`" + c.replace("|", "\\|") + "`"


def to_markdown() -> str:
    out = ["# GPU command-line refresher", "",
           "The commands you need to inspect, control and debug NVIDIA GPUs, from `nvidia-smi` to Slurm. "
           "They work the same on Linux and Windows unless a row says otherwise. This page is also Appendix E of the "
           "[study book](study-book.pdf); to connect the scheduler to GPUs, see the [setup guide](gpu-setup-guide.md).", "",
           "> " + _md_inline(WARN), "",
           "> Generated by `python tools/gpu_cli.py`; edit that file, not this one.", "",
           "## The ten you will use most", "", "| Command | What it does |", "|---|---|"]
    out += [f"| {_md_cmd(c)} | {_md_inline(d)} |" for c, d in TOP10]
    for sec in SECTIONS:
        out += ["", f"## {sec['title']}", "", _md_inline(sec["intro"]), "", "| Command | What it does |", "|---|---|"]
        for c, d, tag in sec["rows"]:
            mark = f" {TAGS[tag].split()[0]}" if tag else ""
            out.append(f"| {_md_cmd(c)}{mark} | {_md_inline(d).replace('|', chr(92) + '|')} |")
    return "\n".join(out) + "\n"


def to_html(chnum: str = "Appendix E") -> str:
    def rows(items):
        return "".join(
            f"<tr><td><code class='cli'>{html.escape(c)}</code>{' ' + TAGS[t].split()[0] if t else ''}</td><td>{d}</td></tr>"
            for c, d, t in items)

    head = "<table class='cli'><tr><th style='width:52%'>Command</th><th>What it does</th></tr>"
    body = [f'<section class="brk" id="appE"><div class="chnum">{chnum}</div><h2 class="ch">GPU command-line refresher</h2>',
            "<p>The commands you need to inspect, control and debug NVIDIA GPUs, from <code>nvidia-smi</code> to Slurm. They "
            "work the same on Linux and Windows unless a row says otherwise.</p>",
            f"<div class='key'><b>Before you type</b><br>{WARN}</div>",
            "<h3>The ten you will use most</h3>", head, rows([(c, d, "") for c, d in TOP10]), "</table>"]
    for sec in SECTIONS:
        body += [f"<h3>{sec['title']}</h3><p>{sec['intro']}</p>", head, rows(sec["rows"]), "</table>"]
    return "".join(body) + "</section>"


def main() -> None:
    with open(MD_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(to_markdown())
    print(f"wrote {MD_PATH}")


if __name__ == "__main__":
    main()
