# Connecting the scheduler to real GPUs: step-by-step instructions

This guide takes you from a fresh copy of the project to the dashboard driving real NVIDIA GPUs:
first on one machine, then across several servers. Every step ends with a check that tells you it
worked. For the design and the full protocol, see [real-backend.md](real-backend.md). For the
`nvidia-smi` and other GPU commands you will use along the way, see the [GPU command-line refresher](gpu-cli-refresher.md).

| Step | What you do | Time |
|---|---|---|
| 1 | Check the prerequisites | 5 min |
| 2 | Rehearse with a dry run (no GPU needed) | 5 min |
| 3 | Connect one GPU machine | 5 min |
| 4 | Connect several GPU servers | 15 min |
| 5 | Run your own training script | 15 min |
| 6 | Keep it running (service, SSH tunnel) | optional |

> **Tested so far:** this was built on a machine without NVIDIA GPUs. Everything below was tested
> with dry-run nodes and recorded `nvidia-smi` output. On your first real run, use the short demo job
> in step 3 before you trust it with real work.

---

## Step 1: Prerequisites

On **every GPU server**:

1. **Install the NVIDIA driver.** This command should list your GPUs:
   ```bash
   nvidia-smi
   ```
2. **Install Python 3.10 or newer.** No packages are needed. `python --version` should show 3.10+.
3. **Copy the project**, for example with `git clone https://github.com/airios1111/gpuscheduller.git`.
   Use the same version on every machine.
4. **All servers need the same number of GPUs.** Mixed nodes are not supported yet.
5. **Optional:** install PyTorch with CUDA. The built-in demo job then really loads the GPUs.
   Without it, the demo job just sleeps.

On the **controller** (the machine that runs the dashboard; it can be one of the GPU servers or
your laptop), you only need Python 3.10+ and the project.

✅ **Check:** `nvidia-smi` lists your GPUs on each server, and `python main.py --help` prints the options.

---

## Step 2: Rehearse with a dry run

A dry run uses the real control path: jobs are real processes and the scheduler really launches,
checkpoints, stops and resumes them. Only the GPU readings are simulated. It works on any machine.

```bash
python main.py --web --backend dry-run --dry-run-gpus 8
```

The browser opens <http://127.0.0.1:8050>. Then:

1. The header says **real · dry run**, and the clock runs in real time.
2. Open **Lifecycle controls → ➕ Submit a job**. Choose *Batch*, pods 1 × GPUs 1, minutes 2, and click **Submit**.
3. In the **queues** the job goes to *running*, and its GPU turns green on the GPU map.
4. Click the job in the tables or on the map to select it, then click **⏸ Suspend**. It saves a
   checkpoint and becomes *suspended*. Click **▶ Resume**: it continues from its checkpoint instead
   of starting over.
5. Stop the dashboard with **Ctrl+C** in the terminal.

✅ **Check:** the event log shows `started`, `interrupted at NN% — progress saved`, `started` and `finished`.

---

## Step 3: Connect one GPU machine

Run the dashboard **on the GPU machine itself**:

```bash
python main.py --web --backend local
```

1. The header says **real GPUs**, and the GPU map shows one tile per GPU. Each tile shows its
   real utilisation, memory, temperature and power from `nvidia-smi`.
2. Submit a short demo job, as in step 2 (Batch, 1 × 1 GPU, 2 minutes).
3. In a second terminal, run `nvidia-smi`. The demo job's `python` process appears on the GPU
   the dashboard chose. If PyTorch is installed, the GPU's utilisation goes up.

✅ **Check:** the job finishes, and its GPU tile turns from green back to free.

**Working from another computer?** The dashboard only listens on the machine itself (127.0.0.1).
Use an SSH tunnel from your computer, then open <http://127.0.0.1:8050> there:
```bash
ssh -L 8050:127.0.0.1:8050 user@gpu-box
```

---

## Step 4: Connect several GPU servers

Each GPU server runs a small **node daemon**. The dashboard runs on one controller and talks to
all of them over HTTP. Every request carries a shared secret token.

### 4a. Choose a token

Pick a long random secret and use the same one everywhere. For example:
```bash
python -c "import secrets; print(secrets.token_hex(16))"
```

### 4b. Start a daemon on every GPU server

```bash
python -m gpusched.real.daemon --token YOUR_TOKEN --host 0.0.0.0
```

| Option | Meaning |
|---|---|
| `--token` | the shared secret (required) |
| `--host 0.0.0.0` | accept connections from other machines (default 127.0.0.1 = this machine only) |
| `--port 7070` | port (default 7070) |
| `--workdir runs` | where job folders and logs are kept (default `runs/` in the current folder) |
| `--allow-commands` | allow your own commands (step 5) |
| `--dry-run N` | simulate N GPUs, for testing without NVIDIA |

**Open port 7070 to the controller only.** On Linux with ufw, that is `sudo ufw allow from CONTROLLER_IP to any port 7070`.

✅ **Check from the controller:** the daemon answers with its name and GPUs.
```bash
curl -H "X-Gpusched-Token: YOUR_TOKEN" http://gpu1:7070/info
# {"name": "gpu1", "dry_run": false, "gpus": [{"index": 0, "name": "NVIDIA H100 ...", ...}], "domains": [[0, 1, ...]]}
```
Without the token header it answers **401**. That is correct: the token protection is working.

### 4c. Start the dashboard on the controller

```bash
python main.py --web --backend remote --node-urls http://gpu1:7070,http://gpu2:7070 --token YOUR_TOKEN
```

✅ **Check:** the GPU map shows one row per server (n0 = gpu1, n1 = gpu2, …). A job that asks
for more GPUs than one server has (e.g. 2 pods × 8 GPUs) starts one process on each server,
with `GPUSCHED_RANK` and `GPUSCHED_WORLD` set.

---

## Step 5: Run your own training script

1. **Allow commands.** Restart the dashboard *and* every daemon with `--allow-commands`.
   It is off by default because anyone who can reach the dashboard could then run commands on your servers.
2. **Make the script scheduler-aware.** Copy [`examples/job_template.py`](../examples/job_template.py)
   and put your training code where it says `YOUR CODE`. The template already does the four things the scheduler needs:
   - it reports progress in `progress.json`,
   - saves a checkpoint when asked (`control` file = `checkpoint`),
   - saves and exits with code **3** when asked to stop (`control` = `stop`),
   - and resumes from its checkpoint when restarted.
3. **Use only the GPUs you are given.** The scheduler sets `CUDA_VISIBLE_DEVICES`, so
   in PyTorch just use `cuda:0`, `cuda:1`, … They are the assigned GPUs.
4. **Submit it.** Under *Lifecycle controls → ➕ Submit a job*, set the pods, GPUs and minutes, and type the
   command in the *command* box. Use an
   **absolute path**. The job runs inside its own folder, not the project folder.
   ```
   python /home/me/train/my_job.py --epochs 3
   ```
   On Windows, use for example `python C:\train\my_job.py`.
5. **Watch it.** Its output goes to `runs/<job id>/pod0/output.log` on the server that runs it.

✅ **Check:** click **⏸ Suspend**, then **▶ Resume**. In `output.log` and in the progress bar, the
job continues from its checkpoint. A script that exits with any code other than 0 or 3 is
restarted from its checkpoint, and killed after 3 failures.

The template was tested this way: a job interrupted at 12% saved its checkpoint, resumed
from it and finished.

---

## Step 6: Keep it running (optional)

**Run the daemon as a Linux service** so it survives logouts and reboots. Create
`/etc/systemd/system/gpusched-node.service`:

```ini
[Unit]
Description=GPU scheduler node daemon
After=network-online.target

[Service]
User=gpuuser
WorkingDirectory=/opt/gpuscheduller
ExecStart=/usr/bin/python3 -m gpusched.real.daemon --token YOUR_TOKEN --host 0.0.0.0
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

Then:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now gpusched-node
```

To keep the token out of the file, put `ExecStart=... --token ${GPUSCHED_TOKEN}` and set it with
`EnvironmentFile=/etc/gpusched.env`, a file only root can read.

**Run the dashboard without a browser** on a server with `--no-browser`. Use `--port` to pick
another port.

---

## What each button does on real GPUs

| Button | Real effect |
|---|---|
| **⚡ Allocate** / the agents start a job | one process per pod, pinned with `CUDA_VISIBLE_DEVICES` |
| **⏸ Suspend**, Drain node | graceful stop: the job checkpoints and exits; it is killed if it has not stopped after 15 s |
| Preemption, **✖ Terminate** | the process is killed at once; a preempted job restarts from its last checkpoint |
| **💾 Checkpoint** | asks the job to save now |
| Mark GPU faulty / repair | the scheduler stops / resumes using that GPU |
| Power cap slider | `nvidia-smi -pl` on every GPU; needs root/admin on the servers |
| Thermal spike, straggler, link drop, HBM, I/O, TEE | simulator only; the dashboard says *not possible on real hardware* |

---

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `cannot start the local backend: ...` | `nvidia-smi` is not installed or not on the PATH. Run `nvidia-smi` in the same terminal. |
| `cannot start the remote backend: ... HTTP 401` | the token differs between the dashboard and a daemon |
| `... connection refused` / timeout | the daemon is not running, listens on 127.0.0.1 (add `--host 0.0.0.0`), or a firewall blocks port 7070 |
| Job fails at once, `exit code(s) [2]` | Python could not find the script. Use an absolute path (step 5). |
| Job refused: *custom commands are disabled* | add `--allow-commands` to the dashboard **and** every daemon |
| Job stays queued with free GPUs | the autopilot keeps a few GPUs as **interactive headroom** (a quarter of the cluster at most; 0 on machines with 1–3 GPUs). Select the job and click **⚡ Allocate**, submit it as *Interactive*, or lower the *Interactive headroom* slider. |
| Job restarts again and again | it exits with a code other than 0 or 3. See `runs/<job>/pod0/output.log`. |
| Power cap has no effect | the daemon or dashboard needs root/admin rights to change GPU power limits |
| A whole server turns red | its daemon stopped answering. Running jobs there restart from their checkpoints elsewhere. |

## Security checklist

- [ ] Long random token, the same on the dashboard and every daemon
- [ ] Daemons reachable only from the controller (firewall), or only through SSH tunnels
- [ ] The dashboard is **not** exposed to the internet: it has no login, so keep it on 127.0.0.1 and use an SSH tunnel
- [ ] `--allow-commands` only when you need your own commands
