"""The planning service: HTTP API, auth, limits, metrics and the audit log, against a live server."""
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from gpusched import plan_service as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKEN = "test-token-123"


def example(name="workload.json"):
    with open(os.path.join(ROOT, "examples", name), encoding="utf-8") as f:
        return json.load(f)


class TestPlanService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = os.path.join(tempfile.mkdtemp(), "audit.jsonl")
        cfg = S.Config(token=TOKEN, workers=2, max_body=200_000, max_workloads=50, default_time_limit=10,
                       max_time_limit=20, audit_log=cls.audit)
        cls.srv = S.serve("127.0.0.1", 0, cfg)
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def call(self, method, path, body=None, token=TOKEN, raw=None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(self.base + path, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                text = r.read().decode()
                is_json = r.headers["Content-Type"].startswith("application/json")
                return r.status, (json.loads(text) if is_json else text)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def test_plan_and_fetch(self):
        status, plan = self.call("POST", "/v1/plan", {"description": example(), "options": {"budget": 50}})
        self.assertEqual(status, 200)
        self.assertTrue(plan["verified"])
        self.assertEqual(plan["optimised"]["deadline_misses"], 0)
        status, again = self.call("GET", f"/v1/plans/{plan['plan_id']}")
        self.assertEqual((status, again["plan_id"]), (200, plan["plan_id"]))
        with open(self.audit, encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        self.assertIn(plan["plan_id"], [r["plan_id"] for r in records])
        self.assertEqual(len(records[-1]["description_sha256"]), 64)

    def test_auth(self):
        self.assertEqual(self.call("POST", "/v1/plan", {"description": example()}, token=None)[0], 401)
        self.assertEqual(self.call("POST", "/v1/plan", {"description": example()}, token="wrong")[0], 401)
        self.assertEqual(self.call("GET", "/healthz", token=None)[0], 200)  # probes need no token

    def test_errors_and_limits(self):
        bad = {"cluster": {"nodes": 1}, "workloads": [{"name": "x", "kind": "nope"}]}
        status, err = self.call("POST", "/v1/plan", {"description": bad})
        self.assertEqual(status, 400)
        self.assertIn("kind must be one of", err["error"])
        self.assertEqual(self.call("POST", "/v1/plan", raw=b"{not json")[0], 400)
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", self.srv.server_address[1], timeout=30)
        conn.putrequest("POST", "/v1/plan")
        conn.putheader("Authorization", f"Bearer {TOKEN}")
        conn.putheader("Content-Length", "300000")
        conn.endheaders()  # announce a body over the limit; the server answers before reading it
        self.assertEqual(conn.getresponse().status, 413)
        conn.close()
        too_many = {"cluster": {"nodes": 2},
                    "workloads": [{"name": f"w{i}", "kind": "batch", "gpus": 1, "hours": 1} for i in range(60)]}
        self.assertEqual(self.call("POST", "/v1/plan", {"description": too_many})[0], 413)
        self.assertEqual(self.call("POST", "/v1/plan", {"description": example(),
                                                        "options": {"time_limit": 999}})[0], 400)
        self.assertEqual(self.call("GET", "/v1/plans/nope")[0], 404)
        self.assertEqual(self.call("GET", "/v1/plan")[0], 405)

    def test_export_and_replan(self):
        status, out = self.call("POST", "/v1/export", {"description": example("pipeline.json"), "format": "slurm",
                                                       "options": {"budget": 30}})
        self.assertEqual(status, 200)
        self.assertIn("--dependency=afterok", out["files"]["submit.sh"])
        status, out = self.call("POST", "/v1/export", {"description": example("mixed-pools.json"), "format": "kueue",
                                                       "export_options": {"namespace": "ml"},
                                                       "options": {"budget": 30}})
        self.assertEqual(status, 200)
        self.assertIn("00-kueue-setup.yaml", out["files"])
        _, plan = self.call("POST", "/v1/plan", {"description": example(), "options": {"budget": 30}})
        status, out = self.call("POST", "/v1/replan", {"description": example(), "plan": plan, "elapsed_h": 4,
                                                       "plan_now": True, "options": {"budget": 30}})
        self.assertEqual(status, 200)
        self.assertEqual(out["description"]["running"][0]["name"], "llama-70b-sft")
        self.assertTrue(out["plan"]["verified"])

    def test_schema_and_metrics(self):
        status, schema = self.call("GET", "/v1/schema")
        self.assertEqual((status, schema["title"]), (200, "gpusched workload description"))
        self.call("POST", "/v1/plan", {"description": example(), "options": {"budget": 10}})
        status, text = self.call("GET", "/metrics", token=None)
        self.assertEqual(status, 200)
        self.assertIn('gpusched_plans_total{outcome="ok"}', text)
        self.assertIn('gpusched_requests_total{route="/v1/plan",status="200"}', text)
        self.assertIn("gpusched_plan_seconds_count", text)

    def test_examples_match_the_schema_keys(self):
        """Every key used in the shipped examples is declared in the schema."""
        with open(S.SCHEMA_PATH, encoding="utf-8") as f:
            schema = json.load(f)
        top = set(schema["properties"])
        folder = os.path.join(ROOT, "examples", "workloads")
        names = ["workload.json", "pipeline.json", "mixed-pools.json"] + [os.path.join("workloads", f)
                                                                         for f in os.listdir(folder)]
        kinds = {o["properties"]["kind"]["const"]: set(o["properties"]) for o in schema["$defs"]["workload"]["oneOf"]}
        common = set(schema["$defs"]["common"])
        for n in names:
            d = example(n)
            self.assertLessEqual({k for k in d if not k.startswith("_")}, top, n)
            for w in d["workloads"]:
                self.assertLessEqual(set(w) - {"name"}, kinds[w["kind"]] | common, (n, w.get("name")))


if __name__ == "__main__":
    unittest.main()
