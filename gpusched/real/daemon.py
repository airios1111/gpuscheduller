"""Node daemon: run one per GPU node so a central controller can drive it over HTTP.

    python -m gpusched.real.daemon --token SECRET                 # real GPUs, 127.0.0.1:7070
    python -m gpusched.real.daemon --token SECRET --host 0.0.0.0  # reachable from the controller
    python -m gpusched.real.daemon --token SECRET --dry-run 8     # no GPUs: simulated telemetry

Every request must carry the header `X-Gpusched-Token: SECRET`. The daemon starts
processes on this machine, so only expose it on a trusted network (or through an SSH
tunnel), and only pass --allow-commands if the controller may run arbitrary commands.
"""
from __future__ import annotations

import argparse
import hmac
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .node import LocalNode


def make_server(node: LocalNode, token: str, host: str = "127.0.0.1", port: int = 7070) -> ThreadingHTTPServer:
    if not token:
        raise ValueError("a token is required")
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def _reply(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorised(self) -> bool:
            if hmac.compare_digest(self.headers.get("X-Gpusched-Token", ""), token):
                return True
            self._reply(401, {"error": "bad or missing token"})
            return False

        def do_GET(self):
            if not self._authorised():
                return
            with lock:
                if self.path == "/info":
                    return self._reply(200, node.info())
                if self.path == "/poll":
                    return self._reply(200, node.poll())
            self._reply(404, {"error": "not found"})

        def do_POST(self):
            if not self._authorised():
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                with lock:
                    if self.path == "/launch":
                        r = node.launch(body["job_id"], int(body["pod"]), [int(g) for g in body["gpus"]],
                                        float(body["seconds"]), body.get("command", ""), bool(body.get("resume")),
                                        int(body.get("world", 1)))
                    elif self.path == "/stop":
                        r = node.stop(body["job_id"], bool(body.get("graceful")))
                    elif self.path == "/checkpoint":
                        r = node.checkpoint(body["job_id"])
                    elif self.path == "/forget":
                        r = node.forget(body["job_id"])
                    elif self.path == "/power":
                        r = node.set_power_limit(float(body["watts"]))
                    else:
                        return self._reply(404, {"error": "not found"})
                self._reply(200, {"result": r})
            except (KeyError, ValueError, PermissionError, RuntimeError) as e:
                self._reply(400, {"error": str(e)})

    return ThreadingHTTPServer((host, port), Handler)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="gpusched GPU node daemon")
    p.add_argument("--token", required=True, help="shared secret; the controller sends it with every request")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7070)
    p.add_argument("--name", default=None)
    p.add_argument("--workdir", default="runs")
    p.add_argument("--dry-run", type=int, default=0, metavar="GPUS", help="simulate this many GPUs (no NVIDIA needed)")
    p.add_argument("--allow-commands", action="store_true", help="allow jobs with custom commands")
    p.add_argument("--demo-binary", default="", metavar="PATH",
                   help="run this program as the demo job instead of the Python one (see cuda/job)")
    a = p.parse_args(argv)
    import socket

    node = LocalNode(a.name or socket.gethostname(), dry_run_gpus=a.dry_run, workdir=a.workdir,
                     allow_commands=a.allow_commands, demo_binary=a.demo_binary)
    srv = make_server(node, a.token, a.host, a.port)
    info = node.info()
    print(f"gpusched node daemon '{info['name']}' on http://{a.host}:{a.port} — {len(info['gpus'])} GPU(s)"
          + (" [dry run]" if info["dry_run"] else ""))
    srv.serve_forever()


if __name__ == "__main__":
    main()
