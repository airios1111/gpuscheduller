"""Demo workload for the real backend: checkpointable, resumable, reports progress.

The scheduler starts it with these environment variables:
    CUDA_VISIBLE_DEVICES   GPUs assigned to this pod
    GPUSCHED_JOB_DIR       working directory (progress.json, checkpoint.json, control)
    GPUSCHED_SECONDS       how long the job should compute in total
    GPUSCHED_RANK / GPUSCHED_WORLD   pod index and pod count

Protocol (works on Linux and Windows, no signals needed):
- writes progress.json  {"progress": 0..1, "ckpt": 0..1}  about once a second
- if a file named `control` contains "checkpoint": saves checkpoint.json, deletes `control`
- if it contains "stop": saves checkpoint.json and exits with code 3 (stopped by scheduler)
- on start it resumes from checkpoint.json if present; exits 0 when done.

If PyTorch with CUDA is installed it keeps the GPU busy with matrix multiplies;
otherwise it just sleeps, so the scheduling logic can be tested anywhere.
Your own jobs can follow the same file protocol (see docs/real-backend.md).
"""
from __future__ import annotations

import json
import os
import sys
import time

STOPPED = 3


def _write(path: str, data: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def main() -> int:
    d = os.environ.get("GPUSCHED_JOB_DIR", ".")
    total = float(os.environ.get("GPUSCHED_SECONDS", "60"))
    ckpt_path, prog_path, ctl_path = (os.path.join(d, n) for n in ("checkpoint.json", "progress.json", "control"))
    done = 0.0
    if os.path.exists(ckpt_path):
        with open(ckpt_path, encoding="utf-8") as f:
            done = float(json.load(f).get("progress", 0.0)) * total
    ckpt = done / total if total else 1.0

    step = None
    try:  # optional real GPU load
        import torch  # type: ignore

        if torch.cuda.is_available():
            a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)

            def step():
                (a @ a).sum().item()
    except Exception:  # noqa: BLE001 - torch missing or no CUDA: sleep instead
        step = None

    last_report = 0.0
    t_prev = time.monotonic()
    while done < total:
        if step:
            step()
        else:
            time.sleep(0.1)
        now = time.monotonic()
        done += now - t_prev
        t_prev = now
        if os.path.exists(ctl_path):
            with open(ctl_path, encoding="utf-8") as f:
                cmd = f.read().strip()
            os.remove(ctl_path)
            if cmd in ("checkpoint", "stop"):
                ckpt = min(1.0, done / total)
                _write(ckpt_path, {"progress": ckpt, "time": time.time()})
            if cmd == "stop":
                _write(prog_path, {"progress": ckpt, "ckpt": ckpt, "state": "stopped"})
                return STOPPED
        if now - last_report >= 0.5:
            last_report = now
            _write(prog_path, {"progress": min(1.0, done / total), "ckpt": ckpt})
    _write(prog_path, {"progress": 1.0, "ckpt": ckpt, "state": "done"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
