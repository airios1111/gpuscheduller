"""The planning service: the workload planner behind an HTTP API, for platforms and pipelines.

    python -m gpusched.plan_service --port 8070 --token-file /run/secrets/gpusched-token \\
        --audit-log /var/log/gpusched/audit.jsonl

Endpoints (JSON in, JSON out):

    POST /v1/plan      {"description": {...}, "options": {...}}  -> the plan (Plan.to_dict) + plan_id
    POST /v1/export    {"description", "options", "format": "slurm" | "kueue", "export_options"} -> {"files"}
    POST /v1/replan    {"description", "plan", "elapsed_h", "down": [...], "plan_now": bool}
    GET  /v1/plans/ID  a plan made earlier by this process (in-memory, last 256)
    GET  /v1/schema    the JSON schema of the description (gpusched/schema/workload-description.schema.json)
    GET  /healthz      liveness;  GET /readyz  readiness (503 while every planning slot is busy)
    GET  /metrics      Prometheus text format

options: objective, budget (default 300), time_limit (s, default 30, at most --max-time-limit),
seed, exact_limit, verify (default true).

Security and limits
  * Bearer-token auth on /v1/* when a token is configured (--token-file or GPUSCHED_TOKEN), compared in
    constant time. /healthz, /readyz and /metrics are open so probes and scrapers work; put the service
    behind TLS (a reverse proxy or service mesh) when it leaves the host.
  * Bodies over --max-body bytes get 413; descriptions over --max-workloads workloads get 413.
  * At most --workers plans run at once; further requests get 429 with Retry-After.
  * Every request is logged as one JSON line on stderr; every plan is appended to the audit log
    (time, client, sha256 of the description, outcome, plan_id).
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from . import __version__
from . import planner as P

SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema", "workload-description.schema.json")


class Config:
    def __init__(self, token: Optional[str] = None, workers: int = 2, max_body: int = 4 << 20,
                 max_workloads: int = 5000, default_time_limit: float = 30.0, max_time_limit: float = 300.0,
                 audit_log: Optional[str] = None, keep_plans: int = 256):
        self.token = token or None
        self.workers = workers
        self.max_body = max_body
        self.max_workloads = max_workloads
        self.default_time_limit = default_time_limit
        self.max_time_limit = max_time_limit
        self.audit_log = audit_log
        self.keep_plans = keep_plans


class HttpError(Exception):
    def __init__(self, status: int, message: str, headers: Optional[dict] = None):
        super().__init__(message)
        self.status, self.message, self.headers = status, message, headers or {}


class Metrics:
    """Counters and a duration summary, rendered in the Prometheus text format."""

    BUCKETS = (0.1, 0.5, 1, 2, 5, 10, 30, 60, 120, 300)

    def __init__(self):
        self.lock = threading.Lock()
        self.requests: dict = {}  # (path, status) -> count
        self.plans = {"ok": 0, "failed_verification": 0, "error": 0}
        self.buckets = [0] * (len(self.BUCKETS) + 1)
        self.plan_seconds_sum = 0.0
        self.in_flight = 0
        self.started = time.time()

    def request(self, path: str, status: int) -> None:
        with self.lock:
            key = (path, status)
            self.requests[key] = self.requests.get(key, 0) + 1

    def plan(self, outcome: str, seconds: float) -> None:
        with self.lock:
            self.plans[outcome] = self.plans.get(outcome, 0) + 1
            self.plan_seconds_sum += seconds
            for i, b in enumerate(self.BUCKETS):
                if seconds <= b:
                    self.buckets[i] += 1
                    break
            else:
                self.buckets[-1] += 1

    def render(self) -> str:
        with self.lock:
            out = ["# HELP gpusched_requests_total HTTP requests by route and status.",
                   "# TYPE gpusched_requests_total counter"]
            out += [f'gpusched_requests_total{{route="{p}",status="{s}"}} {n}' for (p, s), n in sorted(self.requests.items())]
            out += ["# HELP gpusched_plans_total Plans made, by outcome.", "# TYPE gpusched_plans_total counter"]
            out += [f'gpusched_plans_total{{outcome="{k}"}} {v}' for k, v in self.plans.items()]
            out += ["# HELP gpusched_plan_seconds Time to make and verify a plan.", "# TYPE gpusched_plan_seconds histogram"]
            acc = 0
            for b, n in zip(self.BUCKETS, self.buckets):
                acc += n
                out.append(f'gpusched_plan_seconds_bucket{{le="{b}"}} {acc}')
            acc += self.buckets[-1]
            out += [f'gpusched_plan_seconds_bucket{{le="+Inf"}} {acc}', f"gpusched_plan_seconds_sum {self.plan_seconds_sum:.3f}",
                    f"gpusched_plan_seconds_count {acc}",
                    "# HELP gpusched_plans_in_flight Plans being made now.", "# TYPE gpusched_plans_in_flight gauge",
                    f"gpusched_plans_in_flight {self.in_flight}",
                    "# HELP gpusched_uptime_seconds Seconds since the service started.", "# TYPE gpusched_uptime_seconds gauge",
                    f"gpusched_uptime_seconds {time.time() - self.started:.0f}",
                    f'gpusched_build_info{{version="{__version__}"}} 1']
        return "\n".join(out) + "\n"


class Service:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.metrics = Metrics()
        self.slots = threading.BoundedSemaphore(cfg.workers)
        self.plans: OrderedDict = OrderedDict()
        self.audit_lock = threading.Lock()

    # ---------------------------------------------------------------- helpers
    def _options(self, opts: dict) -> dict:
        if not isinstance(opts, dict):
            raise HttpError(400, "options must be an object")
        unknown = set(opts) - {"objective", "budget", "time_limit", "seed", "exact_limit", "verify", "risk_samples",
                               "workers"}
        if unknown:
            raise HttpError(400, f"unknown options: {', '.join(sorted(unknown))}")
        tl = opts.get("time_limit", self.cfg.default_time_limit)
        if not isinstance(tl, (int, float)) or tl <= 0:
            raise HttpError(400, "time_limit must be a positive number of seconds")
        if tl > self.cfg.max_time_limit:
            raise HttpError(400, f"time_limit is at most {self.cfg.max_time_limit:g} s on this service")
        budget = opts.get("budget", 300)
        if not isinstance(budget, int) or not 0 <= budget <= 100_000:
            raise HttpError(400, "budget must be an integer from 0 to 100000")
        risk_samples = opts.get("risk_samples", 0)
        if not isinstance(risk_samples, int) or not 0 <= risk_samples <= 2000:
            raise HttpError(400, "risk_samples must be an integer from 0 to 2000")
        return {"risk_samples": risk_samples, "objective": opts.get("objective"), "budget": budget, "time_limit": float(tl),
                "seed": int(opts.get("seed", 0)), "exact_limit": int(opts.get("exact_limit", P.EXACT_LIMIT)),
                "verify": bool(opts.get("verify", True))}

    def _spec(self, description) -> P.PlanSpec:
        if not isinstance(description, dict):
            raise HttpError(400, "description must be a JSON object (the workload description)")
        n = len(description.get("workloads", []) or []) + len(description.get("running", []) or [])
        if n > self.cfg.max_workloads:
            raise HttpError(413, f"{n} workloads; this service plans at most {self.cfg.max_workloads}")
        try:
            return P.parse_spec(description)
        except P.SpecError as e:
            raise HttpError(400, f"invalid description: {e}") from None

    def make_plan(self, body: dict, client: str) -> tuple:
        description = body.get("description", body if "cluster" in body else None)
        opts = self._options(body.get("options", {}))
        spec = self._spec(description)
        if opts["objective"]:
            if opts["objective"] not in P.OBJECTIVES:
                raise HttpError(400, f"objective must be one of {', '.join(P.OBJECTIVES)}")
            spec.objective = opts["objective"]
        if not self.slots.acquire(blocking=False):
            raise HttpError(429, "all planning slots are busy; retry shortly", {"Retry-After": "5"})
        t0 = time.perf_counter()
        with self.metrics.lock:
            self.metrics.in_flight += 1
        try:
            plan = P.optimize(spec, opts["budget"], opts["seed"], verify=opts["verify"],
                              exact_limit=opts["exact_limit"], time_limit=opts["time_limit"])
        except Exception:
            self.metrics.plan("error", time.perf_counter() - t0)
            raise
        finally:
            with self.metrics.lock:
                self.metrics.in_flight -= 1
            self.slots.release()
        seconds = time.perf_counter() - t0
        ok = plan.report.ok or not opts["verify"]
        self.metrics.plan("ok" if ok else "failed_verification", seconds)
        plan_id = uuid.uuid4().hex
        result = plan.to_dict()
        result.update({"plan_id": plan_id, "version": __version__, "seconds": round(seconds, 3),
                       "exact": plan.exact})
        if opts["risk_samples"]:
            from . import risk

            result["risk"] = risk.assess(plan, opts["risk_samples"])
        self.plans[plan_id] = result
        while len(self.plans) > self.cfg.keep_plans:
            self.plans.popitem(last=False)
        self.audit({"event": "plan", "plan_id": plan_id, "client": client,
                    "description_sha256": hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest(),
                    "workloads": len(spec.workloads), "gpus": spec.cluster.total_gpus, "objective": spec.objective,
                    "verified": plan.report.ok, "misses": plan.best.misses, "unfinished": plan.best.unfinished,
                    "seconds": round(seconds, 3)})
        return plan, result

    def audit(self, record: dict) -> None:
        if not self.cfg.audit_log:
            return
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **record}
        with self.audit_lock, open(self.cfg.audit_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    # ---------------------------------------------------------------- routes
    def route(self, method: str, path: str, body: Optional[dict], client: str) -> tuple:
        """(status, content_type, payload, headers)"""
        if path == "/healthz":
            return 200, "application/json", {"status": "ok", "version": __version__}, {}
        if path == "/readyz":
            free = self.slots.acquire(blocking=False)
            if free:
                self.slots.release()
            return (200 if free else 503), "application/json", {"ready": free}, {}
        if path == "/metrics":
            return 200, "text/plain; version=0.0.4", self.metrics.render(), {}
        if not path.startswith("/v1/"):
            raise HttpError(404, f"no route {path}")
        if method == "GET" and path == "/v1/schema":
            with open(SCHEMA_PATH, encoding="utf-8") as f:
                return 200, "application/json", json.load(f), {}
        if method == "GET" and path.startswith("/v1/plans/"):
            plan = self.plans.get(path.rsplit("/", 1)[1])
            if plan is None:
                raise HttpError(404, "unknown plan id (plans are kept in memory, the most recent 256)")
            return 200, "application/json", plan, {}
        if method != "POST":
            raise HttpError(405, f"{method} is not allowed on {path}")
        if body is None:
            raise HttpError(400, "send a JSON object")
        if path == "/v1/plan":
            _, result = self.make_plan(body, client)
            return 200, "application/json", result, {}
        if path == "/v1/export":
            fmt = body.get("format")
            if fmt not in ("slurm", "kueue"):
                raise HttpError(400, 'format must be "slurm" or "kueue"')
            plan, result = self.make_plan(body, client)
            from . import exporters

            eo = body.get("export_options", {}) or {}
            allowed = {"slurm": {"time_slack", "account"}, "kueue": {"namespace", "queue", "cluster_queue", "time_slack"}}[fmt]
            if set(eo) - allowed:
                raise HttpError(400, f"export_options for {fmt}: {', '.join(sorted(allowed))}")
            with tempfile.TemporaryDirectory() as d:
                fn = exporters.export_slurm if fmt == "slurm" else exporters.export_kueue
                paths = fn(plan, d, **eo)
                paths.append(os.path.join(d, "README.txt"))
                files = {}
                for p in paths:
                    if os.path.exists(p):
                        with open(p, encoding="utf-8") as f:
                            files[os.path.basename(p)] = f.read()
            return 200, "application/json", {"plan_id": result["plan_id"], "format": fmt, "files": files}, {}
        if path == "/v1/replan":
            from . import replan

            for k in ("description", "plan", "elapsed_h"):
                if k not in body:
                    raise HttpError(400, f"replan needs {k}")
            try:
                new = replan.advance(body["description"], body["plan"], float(body["elapsed_h"]), body.get("down") or [])
            except (KeyError, TypeError, ValueError) as e:
                raise HttpError(400, f"cannot advance the plan: {e}") from None
            out = {"description": new}
            if body.get("plan_now"):
                _, out["plan"] = self.make_plan({"description": new, "options": body.get("options", {})}, client)
            return 200, "application/json", out, {}
        raise HttpError(404, f"no route {path}")


def make_handler(service: Service):
    cfg = service.cfg

    class Handler(BaseHTTPRequestHandler):
        server_version = f"gpusched-planner/{__version__}"
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # replaced by one JSON line per request
            pass

        def _send(self, status: int, ctype: str, payload, headers: dict, rid: str) -> None:
            data = payload if isinstance(payload, (bytes, str)) else json.dumps(payload, default=lambda x: None)
            data = data.encode("utf-8") if isinstance(data, str) else data
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Request-Id", rid)
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _handle(self, method: str) -> None:
            t0, rid = time.perf_counter(), uuid.uuid4().hex[:16]
            path = self.path.split("?", 1)[0]
            client = self.client_address[0]
            status = 500
            try:
                if path.startswith("/v1/") and cfg.token:
                    auth = self.headers.get("Authorization", "")
                    given = auth[7:] if auth.startswith("Bearer ") else ""
                    if not hmac.compare_digest(given.encode(), cfg.token.encode()):
                        raise HttpError(401, "missing or wrong bearer token", {"WWW-Authenticate": "Bearer"})
                body = None
                length = int(self.headers.get("Content-Length") or 0)
                if length > cfg.max_body:
                    raise HttpError(413, f"body over {cfg.max_body} bytes")
                if length:
                    raw = self.rfile.read(length)
                    try:
                        body = json.loads(raw)
                    except json.JSONDecodeError as e:
                        raise HttpError(400, f"invalid JSON: {e}") from None
                    if not isinstance(body, dict):
                        raise HttpError(400, "send a JSON object")
                status, ctype, payload, headers = service.route(method, path, body, client)
                self._send(status, ctype, payload, headers, rid)
            except HttpError as e:
                status = e.status
                if status == 413:  # the body was not read: do not reuse this connection
                    self.close_connection = True
                    e.headers = {**e.headers, 'Connection': 'close'}
                self._send(status, "application/json", {"error": e.message, "request_id": rid}, e.headers, rid)
            except Exception as e:  # never leak a traceback to the client; log it
                status = 500
                sys.stderr.write(json.dumps({"level": "error", "request_id": rid, "error": repr(e),
                                             "trace": traceback.format_exc()}) + "\n")
                self._send(500, "application/json", {"error": "internal error", "request_id": rid}, {}, rid)
            finally:
                route = path if not path.startswith("/v1/plans/") else "/v1/plans/:id"
                service.metrics.request(route, status)
                sys.stderr.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "level": "info",
                                             "request_id": rid, "method": method, "path": route, "status": status,
                                             "ms": round((time.perf_counter() - t0) * 1000, 1), "client": client}) + "\n")

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

        def do_PUT(self):
            self._handle("PUT")

        def do_DELETE(self):
            self._handle("DELETE")

    return Handler


def serve(host: str, port: int, cfg: Config) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), make_handler(Service(cfg)))
    srv.daemon_threads = True
    return srv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gpusched.plan_service", description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8070)
    ap.add_argument("--token-file", help="file holding the bearer token (default: $GPUSCHED_TOKEN; none = no auth)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="plans at once")
    ap.add_argument("--max-body", type=int, default=4 << 20, help="largest request body, bytes")
    ap.add_argument("--max-workloads", type=int, default=5000)
    ap.add_argument("--time-limit", type=float, default=30.0, help="default search time per plan, s")
    ap.add_argument("--max-time-limit", type=float, default=300.0, help="largest time_limit a client may ask for, s")
    ap.add_argument("--audit-log", help="append one JSON line per plan here")
    args = ap.parse_args(argv)
    token = None
    if args.token_file:
        with open(args.token_file, encoding="utf-8") as f:
            token = f.read().strip()
    token = token or os.environ.get("GPUSCHED_TOKEN") or None
    if not token and args.host not in ("127.0.0.1", "localhost", "::1"):
        print("refusing to listen on a non-loopback address without a token (--token-file or GPUSCHED_TOKEN)",
              file=sys.stderr)
        return 2
    cfg = Config(token, args.workers, args.max_body, args.max_workloads, args.time_limit, args.max_time_limit,
                 args.audit_log)
    srv = serve(args.host, args.port, cfg)
    sys.stderr.write(json.dumps({"level": "info", "msg": "gpusched planner listening", "host": args.host,
                                 "port": args.port, "auth": bool(token), "workers": args.workers,
                                 "version": __version__}) + "\n")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
