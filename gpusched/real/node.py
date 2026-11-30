"""Process management on one GPU node, local (in-process) or remote (HTTP to node_daemon)."""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Optional

from .nvsmi import FakeSMI, NvidiaSMI

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STOPPED = 3


class LocalNode:
    """Runs pods as child processes pinned to GPUs with CUDA_VISIBLE_DEVICES."""

    def __init__(self, name: str = "local", smi=None, dry_run_gpus: int = 0, workdir: str = "runs",
                 allow_commands: bool = False, grace: float = 15.0, demo_binary: str = ""):
        if smi is None:
            smi = FakeSMI(dry_run_gpus) if dry_run_gpus else NvidiaSMI()
        self.name = name
        self.smi = smi
        self.workdir = os.path.abspath(workdir)
        self.allow_commands = allow_commands
        self.grace = grace
        self.demo_binary = os.path.abspath(demo_binary) if demo_binary else ""
        if self.demo_binary and not os.path.isfile(self.demo_binary):
            raise ValueError(f"no such program: {self.demo_binary}")
        self.procs: dict[str, dict] = {}  # "job/pod" -> {proc, gpus, dir, deadline, log}

    # --- inventory ----------------------------------------------------------
    def info(self) -> dict:
        gpus = self.smi.query()
        return {"name": self.name, "dry_run": bool(getattr(self.smi, "fake", False)),
                "gpus": [{"index": g["index"], "name": g["name"], "mem_total_gb": g["mem_total_gb"],
                          "power_limit_w": g["power_limit_w"]} for g in gpus],
                "domains": self.smi.domains(len(gpus))}

    # --- lifecycle ----------------------------------------------------------
    def launch(self, job_id: str, pod: int, gpus: list[int], seconds: float, command: str = "",
               resume: bool = False, world: int = 1) -> str:
        key = f"{job_id}/{pod}"
        if key in self.procs and self.procs[key]["proc"].poll() is None:
            raise RuntimeError(f"{key} is already running")
        if command and not self.allow_commands:
            raise PermissionError("custom commands are disabled on this node (start it with --allow-commands)")
        d = os.path.join(self.workdir, job_id, f"pod{pod}")
        if not resume and os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)
        for stale in ("control", "progress.json"):
            p = os.path.join(d, stale)
            if os.path.exists(p):
                os.remove(p)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(str(g) for g in gpus), GPUSCHED_JOB_DIR=d,
                   GPUSCHED_SECONDS=str(seconds), GPUSCHED_RANK=str(pod), GPUSCHED_WORLD=str(world),
                   GPUSCHED_JOB_ID=job_id)
        if command:
            args = command if os.name == "nt" else shlex.split(command)
            cwd = d
        elif self.demo_binary:  # a compiled demo job, e.g. cuda/job/gpujob.cu
            args, cwd = [self.demo_binary], d
        else:
            args = [sys.executable, "-m", "gpusched.real.demo_job"]
            cwd = ROOT
            env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
        log = open(os.path.join(d, "output.log"), "ab")
        proc = subprocess.Popen(args, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        self.procs[key] = {"proc": proc, "gpus": list(gpus), "dir": d, "deadline": None, "log": log,
                           "stopping": False}
        if isinstance(self.smi, FakeSMI):
            self.smi.busy.update(gpus)
        return f"{key} started (pid {proc.pid}) on GPUs {gpus}"

    def _control(self, key: str, cmd: str) -> None:
        # Written whole or not at all: a job that read a half-written file would delete it and lose the command.
        path = os.path.join(self.procs[key]["dir"], "control")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write(cmd)
        for attempt in range(50):
            try:
                return os.replace(path + ".tmp", path)
            except PermissionError:  # Windows: the job has the old one open right now
                if attempt == 49:
                    raise
                time.sleep(0.01)

    def checkpoint(self, job_id: str) -> int:
        n = 0
        for key, p in self.procs.items():
            if key.startswith(job_id + "/") and p["proc"].poll() is None:
                self._control(key, "checkpoint")
                n += 1
        return n

    def stop(self, job_id: str, graceful: bool = False) -> int:
        """graceful: ask the job to checkpoint and exit, kill it after the grace period. Otherwise kill now."""
        n = 0
        for key, p in list(self.procs.items()):
            if not key.startswith(job_id + "/"):
                continue
            if p["proc"].poll() is None:
                p["stopping"] = True
                if graceful:
                    self._control(key, "stop")
                    p["deadline"] = time.monotonic() + self.grace
                else:
                    p["proc"].kill()
                n += 1
        return n

    def forget(self, job_id: str) -> None:
        for key in [k for k in self.procs if k.startswith(job_id + "/")]:
            p = self.procs.pop(key)
            if p["proc"].poll() is None:
                p["proc"].kill()
            try:
                p["proc"].wait(timeout=5)  # so its files are free again and no zombie is left
            except subprocess.TimeoutExpired:
                pass
            p["log"].close()
            if isinstance(self.smi, FakeSMI):
                self.smi.busy.difference_update(p["gpus"])

    def poll(self) -> dict:
        jobs = {}
        for key, p in self.procs.items():
            rc = p["proc"].poll()
            if rc is None and p["deadline"] and time.monotonic() > p["deadline"]:
                p["proc"].kill()
            prog = {}
            try:
                with open(os.path.join(p["dir"], "progress.json"), encoding="utf-8") as f:
                    prog = json.load(f)
            except (OSError, ValueError):
                pass
            if rc is not None and isinstance(self.smi, FakeSMI):
                self.smi.busy.difference_update(p["gpus"])
            jobs[key] = {"running": rc is None, "code": rc, "stopping": p["stopping"],
                         "progress": float(prog.get("progress", 0.0)), "ckpt": float(prog.get("ckpt", 0.0))}
        return {"jobs": jobs, "gpus": self.smi.query()}

    def set_power_limit(self, watts: float) -> list[str]:
        return [self.smi.set_power_limit(g["index"], watts) for g in self.smi.query()]


class RemoteNode:
    """Same methods as LocalNode, over HTTP to `python -m gpusched.real.daemon` on the GPU node."""

    def __init__(self, url: str, token: str, timeout: float = 10.0):
        self.url = url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.name = self.url

    def _call(self, path: str, body: Optional[dict] = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method="POST" if data is not None else "GET",
                                     headers={"X-Gpusched-Token": self.token, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            e.close()
            raise RuntimeError(f"{self.url}{path}: HTTP {e.code} {detail}") from None
        if "error" in out:
            raise RuntimeError(out["error"])
        return out

    def info(self) -> dict:
        return self._call("/info")

    def launch(self, job_id, pod, gpus, seconds, command="", resume=False, world=1) -> str:
        return self._call("/launch", {"job_id": job_id, "pod": pod, "gpus": gpus, "seconds": seconds,
                                      "command": command, "resume": resume, "world": world})["result"]

    def checkpoint(self, job_id) -> int:
        return self._call("/checkpoint", {"job_id": job_id})["result"]

    def stop(self, job_id, graceful=False) -> int:
        return self._call("/stop", {"job_id": job_id, "graceful": graceful})["result"]

    def forget(self, job_id) -> None:
        self._call("/forget", {"job_id": job_id})

    def poll(self) -> dict:
        return self._call("/poll")

    def set_power_limit(self, watts) -> list[str]:
        return self._call("/power", {"watts": watts})["result"]
