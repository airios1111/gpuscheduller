# Running the planner in production

The workload planner decides **what to ask for**: how many GPUs each job gets, on which GPU pool,
in what order, under which placement policy. A production scheduler (Slurm, or Kubernetes with
Kueue) **runs** the jobs. This page covers the pieces that connect the two at enterprise scale:

```
 workload descriptions ──► planning service (gpuplan-serve) ──► plan + verification
        ▲                         │ POST /v1/export
        │ current state           ▼
   gpuplan-replan ◄──── Slurm sbatch scripts / Kueue manifests ──► Slurm or Kubernetes + Kueue
```

| Piece | Command / module | What it does |
|---|---|---|
| Planner CLI | `gpuplan` (`python main.py --plan`) | plan a description, print or write JSON, export |
| Planning service | `gpuplan-serve` (`gpusched.plan_service`) | the planner behind an authenticated HTTP API |
| Exporters | `--export slurm\|kueue`, `POST /v1/export` | sbatch scripts, or Kueue flavours, queues, priority classes and Jobs |
| Re-planning | `gpuplan-replan` (`gpusched.replan`), `POST /v1/replan` | move a description forward in time from what actually happened |
| Schema | `gpusched/schema/workload-description.schema.json`, `GET /v1/schema` | the description format, version 1 |

## Install

```bash
pip install .                    # Python 3.10+, no third-party dependencies
gpuplan examples/workload.json   # plan the example
docker build -t gpusched-planner .   # the service image (non-root, port 8070)
```

## Describing workloads for production

The full format is in [workload-planner.md](workload-planner.md). The keys that matter for a live
cluster:

```json
{
  "schema_version": 1,
  "cluster": {"pools": [
    {"name": "h100", "nodes": 16, "gpus_per_node": 8, "gpu": "H100-80GB", "price_per_gpu_hour": 4.0},
    {"name": "a100", "nodes": 32, "gpus_per_node": 8, "gpu": "A100-80GB", "price_per_gpu_hour": 1.6}],
    "unavailable_nodes": ["n7", "n31"]},
  "planning": {"duration_margin": 1.2},
  "running": [
    {"name": "llama-70b-sft", "gpus": 24, "remaining_h": 3.5, "nodes": ["n1", "n2", "n3"],
     "priority": 3, "deadline_h": 10, "pool": "h100"}],
  "workloads": [
    {"name": "eval", "kind": "batch", "gpus": 4, "hours": 1, "count": 3, "after": "llama-70b-sft",
     "image": "registry.example.com/evals:2.1", "command": "python -m evals.run --suite full",
     "env": {"WANDB_PROJECT": "evals"}}]
}
```

- **`running`**: jobs already running. They keep their shape and nodes, start at time 0 and are
  never reordered. Get them from `squeue` or the Kueue Workload objects.
- **`cluster.unavailable_nodes`**: failed, cordoned or drained nodes. Node names are `n0`, `n1`, …
  in pool order. Keep a mapping from your real hostnames to these names in your integration.
- **`planning.duration_margin`**: every run time is multiplied by it. Estimates are optimistic; 1.1–1.3
  is a sensible range. The exporters add a further `time_slack` (default 1.25) to wall-clock limits.
- **`command`, `image`, `env`**: used only by the exporters.

## The planning service

```bash
export GPUSCHED_TOKEN=$(openssl rand -hex 32)
gpuplan-serve --host 0.0.0.0 --port 8070 --workers 4 --audit-log /var/log/gpusched/audit.jsonl
```

```bash
curl -s -H "Authorization: Bearer $GPUSCHED_TOKEN" -H "Content-Type: application/json" \
     -d @request.json http://planner:8070/v1/plan
```

| Endpoint | Body | Returns |
|---|---|---|
| `POST /v1/plan` | `{"description": {...}, "options": {...}}` | the plan: every workload's shape, pool, start, end, nodes and jobs; the baseline; `verified`; `plan_id` |
| `POST /v1/export` | as `/v1/plan`, plus `"format": "slurm"\|"kueue"` and optional `export_options` | `{"files": {name: content}}` |
| `POST /v1/replan` | `{"description", "plan", "elapsed_h", "down": [...], "plan_now": true}` | the description of now, and with `plan_now` its plan |
| `GET /v1/plans` | | recent plans (summaries: who, when, size, misses), newest first; `?limit=N` |
| `GET /v1/plans/{id}` | | a plan from the plan store |
| `GET /v1/plans/{id}/view` | | the plan as a timeline page (HTML, no scripts) |
| `GET /v1/schema` | | the JSON schema |
| `GET /v1/whoami` | | the caller's subject and role |
| `GET /v1/audit` | | the last audit records of this replica (admin); `?limit=N` |
| `GET /healthz`, `/readyz` | | liveness; readiness is 503 while every planning slot is busy |
| `GET /metrics` | | Prometheus: requests, plans by outcome, plan-time histogram, in-flight plans |

`options`: `objective`, `budget` (search steps, default 300), `time_limit` (seconds, default 30,
capped by `--max-time-limit`), `seed`, `exact_limit`, `verify` (default true), `risk_samples`
(deadline probabilities, up to 2,000), `workers` (parallel search processes, up to
`--search-workers`).

**Errors.** 400 invalid description or options (the message names the field), 401 missing or bad
credentials, 403 role too low, 404, 405, 413 body or workload count over the limit, 429 all planning
slots busy (retry after the `Retry-After` seconds), 500 with a `request_id` that matches the log line.

### Single sign-on and roles

The service accepts OIDC tokens from your identity provider as well as the static token:

```bash
gpuplan-serve --host 0.0.0.0 --oidc-issuer https://idp.example.com/realms/ml --oidc-audience gpusched \
  --oidc-jwks https://idp.example.com/realms/ml/protocol/openid-connect/certs \
  --roles-claim groups --role-map "ml-platform-admins=admin,ml-engineers=planner,ml-readers=viewer"
```

| Role | Can |
|---|---|
| `viewer` | read plans, the plan list, timelines, the schema, `whoami` |
| `planner` | also make plans, exports and re-plans |
| `admin` | also read the audit log; the static token is admin |

Tokens must be RS256 (keys from the JWKS file or URL, refreshed every 10 minutes and on an unknown
key id) or HS256 (`--oidc-hs256-secret-file`), with the right `iss` and `aud`, an `exp`, and `nbf`
if present (60 s leeway). A token cannot choose its algorithm: RS256 needs JWKS keys, HS256 needs the
secret, and `none` is refused. `--default-role` grants a role to valid tokens without a mapped
group; without it they are refused. The audit log and request log record the token's subject.

### Plan store and high availability

`--store` chooses where plans are kept: `memory` (default, lost on restart), `dir:PATH` (one JSON
file per plan, written atomically) or `sqlite:PATH` (one replica). With `dir:` on a ReadWriteMany
volume, every replica can serve every plan id; plans are immutable files with unique names, so no
locking is needed.

**Kubernetes.** [`deploy/kubernetes/planner-service.yaml`](../deploy/kubernetes/planner-service.yaml)
runs three replicas spread over nodes and zones, with a shared ReadWriteMany volume for plans and
per-pod audit files, rolling updates without downtime, a PodDisruptionBudget of two, probes,
Prometheus annotations, a read-only root filesystem and a non-root user. The static token comes from
a Secret; edit the `--oidc-*` arguments for your identity provider.

## Handing plans to the scheduler

```bash
gpuplan desc.json --export slurm --export-dir plan-slurm && ./plan-slurm/submit.sh
gpuplan desc.json --export kueue --export-dir plan-k8s && ./plan-k8s/apply.sh
```

**Slurm.** One `.sbatch` per workload: `--gres=gpu:N`, `--nodes`, `--exclusive` for whole nodes,
`--partition` named after the pool, `--time` from the planned hours × `time_slack`, a job array for
independent replicas. `submit.sh` submits in the planned order, chains dependencies with
`--dependency=afterok`, and keeps the planned order with `--nice`. Partition names must match
your site; set `--account` with `export_options`.

**Kueue.** `00-kueue-setup.yaml` holds a ResourceFlavor per pool (nodes labelled
`gpusched.io/pool=<pool>`), one ClusterQueue with each pool's GPU quota, a LocalQueue and a
WorkloadPriorityClass per planned rank. Each workload is a suspended Indexed Job, which Kueue admits
as one gang. Services become Deployments, which need Kueue's pod integration enabled. `apply.sh` applies
dependency waves with `kubectl wait`. For torchrun or MPI wiring, put the same labels on your JobSet or
PyTorchJob template.

## Re-planning on a rolling horizon

Plans assume the given durations; reality drifts. Re-plan on a schedule (every 15–60 minutes)
and whenever a node fails or urgent work arrives.

**Automatically, from the scheduler.** List your hostnames in `node_names` (in the cluster or
each pool) and run:

```bash
gpuplan-sync slurm week.json --plan --export slurm --export-dir plan-now --every 900
gpuplan-sync kueue week.json --plan --export kueue --export-dir plan-now --every 900
```

It reads running GPU jobs and unavailable nodes (`squeue`/`sinfo`, or `kubectl get pods/nodes`),
takes the running ones out of the waiting work, pins them to their nodes and re-plans. Remaining
times come from the planned hours the exporters wrote into each job (Slurm comment, Kubernetes
annotations), from a `remaining_h=` override, or else from the time limit. Training that sets
`checkpoint_h` may be checkpointed and resized. `--squeue`, `--sinfo`, `--pods` and `--nodes` read
saved output instead of running the commands.

**By hand, from the previous plan:**

1. Read the current state from the scheduler: running jobs, their nodes and an estimate of their
   remaining time; unavailable nodes; newly submitted work.
2. Build the description of *now*. `gpuplan-replan desc.json plan.json --elapsed H --down n5` does
   this from the previous plan: finished jobs are dropped, started jobs become `running` entries on
   their nodes, jobs on failed nodes are re-queued, and times shift by `H`. Prefer real remaining
   times from the scheduler when you have them.
3. Plan it and export only the jobs that have not been submitted yet.

## Scale and timing

Measured on a laptop CPU (one core per plan):

| Workloads | GPUs | One plan evaluation | Recommended |
|---|---|---|---|
| ≤ 50 | ≤ 256 | milliseconds; small problems are solved exactly | defaults |
| 300 | 384 | ≈ 0.2 s | `time_limit` 60 s: a few hundred plans tried |
| 600 | 1,024 | ≈ 2–4 s | `time_limit` 60–120 s, `--workers` to try more seeds |
| 2,000 | 2,048 | ≈ 8 s | `time_limit` 300 s, or `--split pool` |
| 5,000 | 4,096 | about a minute | split the problem; the search is then mostly greedy |

The 600-workload and larger figures were measured before backfill was made about twice as fast.
`--workers N` (or the `workers` option) shares the seed allocations among N processes and then
runs N local searches. On a 300-workload test it tried three to four times as many plans but did
not find a better one; see [planner-comparison.md](planner-comparison.md#5-real-traces-and-large-clusters).

The final plan is always verified in full, which adds roughly the time of a few evaluations at
large sizes. The topology-aware placement policy and multi-pod jobs use a slower general path than
first-fit, best-fit and spread.

## Security

- Every `/v1/` route needs a credential when one is configured: the static token (compared in
  constant time) or an OIDC token, and each route needs a role. The service refuses to listen on a
  non-loopback address without authentication.
- The timeline page escapes every name, runs no scripts and is served with
  `Content-Security-Policy: default-src 'none'`.
- The service runs no jobs and executes nothing from requests. Exported `command` strings are written
  into scripts for your scheduler, so review them before running and treat descriptions as trusted input.
- Bodies over `--max-body`, descriptions over `--max-workloads` and time limits over
  `--max-time-limit` are refused before any planning starts.
- Terminate TLS in front of the service (ingress, mesh or reverse proxy).

## Observability

- **Logs:** one JSON line per request on stderr (`request_id`, method, route, status, ms, client).
  Unexpected errors log a traceback under the same `request_id`.
- **Audit:** with `--audit-log`, one JSON line per plan: time, client, sha256 of the description,
  cluster size, objective, verified, misses, unfinished, seconds and `plan_id`.
- **Metrics:** `gpusched_requests_total`, `gpusched_plans_total{outcome}`, `gpusched_plan_seconds`
  (histogram), `gpusched_plans_in_flight`, `gpusched_uptime_seconds`, `gpusched_build_info`.
  Alert on `outcome="failed_verification"` (it should never happen) and on 429 rates.

## Versioning

`gpusched.__version__` follows semantic versioning. Descriptions carry `schema_version` (currently 1);
a planner refuses a version it does not understand. Unknown keys are always rejected, so typos fail fast.

## Limits to know

- The planner plans; it does not preempt, migrate or react to failures by itself. Re-plan
  (`gpuplan-sync`); a running job may be checkpointed and resized at the start of a plan.
- Sizing is first-order (MFU, Amdahl with link penalties, bandwidth-bound decode). Calibrate it
  from finished runs (`gpuplan-calibrate history.json` or `--sacct`), or feed measured numbers
  (`gpus` + `hours`, `parallel_fraction`).
- Deadlines assume the planned run times. Check how robust a plan is with `--risk 300`, and add
  `planning.duration_margin` where the probability of meeting a deadline is too low.
- Peak replicas from `qps_profile` are planned, but scaling the Deployment at those times is left
  to you (the Kueue export prints when; use `kubectl scale`, a cron scaler or an autoscaler).
- A shape never spans pools, and right-sizing needs a single-pool cluster.
- Above about 2,000 workloads per plan, split the problem (by pool, team or time window).
