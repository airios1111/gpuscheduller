"""Template: make your own training script work with the GPU scheduler.

Copy this file, put your model code where it says YOUR CODE, and submit it from the dashboard
(Lifecycle controls -> Submit a job -> command:  python /path/to/my_job.py).
The dashboard and node daemons must be started with --allow-commands.

What the scheduler gives you (environment variables):
    CUDA_VISIBLE_DEVICES   the GPUs this pod may use (PyTorch sees them as cuda:0, cuda:1, ...)
    GPUSCHED_JOB_DIR       a directory kept between restarts: put your checkpoint here
    GPUSCHED_SECONDS       the runtime you asked for
    GPUSCHED_RANK, GPUSCHED_WORLD   pod index and number of pods (multi-node jobs)
    GPUSCHED_JOB_ID        the scheduler's job id

What you give back (all files in GPUSCHED_JOB_DIR):
    progress.json  {"progress": 0..1, "ckpt": 0..1}   write it every few seconds
    control        read it: "checkpoint" -> save, delete the file;  "stop" -> save, exit 3
    exit code      0 = done, 3 = stopped on request, anything else = failure (job is requeued)
"""
import json
import os
import sys
import time

JOB_DIR = os.environ.get("GPUSCHED_JOB_DIR", ".")
TOTAL_STEPS = 1000                                   # YOUR CODE: how many steps the job has
CKPT = os.path.join(JOB_DIR, "my_checkpoint.json")    # YOUR CODE: e.g. a torch.save() file


def save_checkpoint(step):
    # YOUR CODE: torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, CKPT)
    with open(CKPT + ".tmp", "w") as f:
        json.dump({"step": step}, f)
    os.replace(CKPT + ".tmp", CKPT)                    # atomic: never leaves a half-written file


def load_checkpoint():
    # YOUR CODE: state = torch.load(CKPT); model.load_state_dict(state["model"]); ...
    if os.path.exists(CKPT):
        with open(CKPT) as f:
            return json.load(f)["step"]
    return 0


def report(step, saved_step):
    tmp = os.path.join(JOB_DIR, "progress.json.tmp")
    with open(tmp, "w") as f:
        json.dump({"progress": step / TOTAL_STEPS, "ckpt": saved_step / TOTAL_STEPS}, f)
    os.replace(tmp, os.path.join(JOB_DIR, "progress.json"))


def read_control():
    path = os.path.join(JOB_DIR, "control")
    try:
        with open(path) as f:
            request = f.read().strip()
    except OSError:
        return None
    os.remove(path)
    return request


def main():
    step = saved = load_checkpoint()                   # resume where the last run stopped
    last_report = 0.0
    while step < TOTAL_STEPS:
        time.sleep(0.05)                               # YOUR CODE: one training step
        step += 1

        if time.monotonic() - last_report > 2:         # every ~2 s: report, then obey requests
            last_report = time.monotonic()
            request = read_control()
            if request in ("checkpoint", "stop"):
                save_checkpoint(step)
                saved = step
            report(step, saved)
            if request == "stop":
                return 3                               # graceful stop: the scheduler resumes us later
    save_checkpoint(step)
    report(step, step)
    return 0


if __name__ == "__main__":
    sys.exit(main())
