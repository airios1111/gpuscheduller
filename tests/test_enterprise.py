"""OIDC/JWT authentication and roles, plan stores and the timeline page of the planning service."""
import base64
import hashlib
import hmac
import json
import os
import random
import tempfile
import time
import unittest
import urllib.error
import urllib.request

from gpusched import auth as A
from gpusched import plan_service as S
from gpusched import store as ST
from gpusched.timeline import render_html

ISS, AUD = "https://idp.example.test", "gpusched"


def b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _prime(bits: int, rng: random.Random) -> int:
    def probable(n):
        if n % 2 == 0:
            return False
        d, r = n - 1, 0
        while d % 2 == 0:
            d, r = d // 2, r + 1
        for _ in range(24):
            x = pow(rng.randrange(2, n - 1), d, n)
            if x in (1, n - 1):
                continue
            for _ in range(r - 1):
                x = pow(x, 2, n)
                if x == n - 1:
                    break
            else:
                return False
        return True
    while True:
        n = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if all(n % p for p in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31)) and probable(n):
            return n


def rsa_key(seed=7):
    rng = random.Random(seed)
    e = 65537
    while True:
        p, q = _prime(512, rng), _prime(512, rng)
        phi = (p - 1) * (q - 1)
        if p != q and phi % e:
            return p * q, e, pow(e, -1, phi)


N, E, D = rsa_key()


def rs256(claims: dict, kid="k1", d=D, n=N, header=None) -> str:
    h = b64(json.dumps(header or {"alg": "RS256", "kid": kid, "typ": "JWT"}).encode())
    p = b64(json.dumps(claims).encode())
    k = (n.bit_length() + 7) // 8
    t = A._SHA256_PREFIX + hashlib.sha256(f"{h}.{p}".encode()).digest()
    em = b"\x00\x01" + b"\xff" * (k - len(t) - 3) + b"\x00" + t
    sig = pow(int.from_bytes(em, "big"), d, n).to_bytes(k, "big")
    return f"{h}.{p}.{b64(sig)}"


def hs256(claims: dict, secret: bytes, alg="HS256") -> str:
    h = b64(json.dumps({"alg": alg, "typ": "JWT"}).encode())
    p = b64(json.dumps(claims).encode())
    return f"{h}.{p}.{b64(hmac.new(secret, f'{h}.{p}'.encode(), hashlib.sha256).digest())}"


def claims(**kw):
    c = {"iss": ISS, "aud": AUD, "sub": "alice", "exp": time.time() + 600, "roles": ["planner"]}
    c.update(kw)
    return c


class TestJwt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.jwks = os.path.join(cls.dir.name, "jwks.json")
        with open(cls.jwks, "w", encoding="utf-8") as f:
            json.dump({"keys": [{"kty": "RSA", "kid": "k1", "use": "sig", "n": b64(N.to_bytes(128, "big")),
                                 "e": b64(E.to_bytes(3, "big"))}]}, f)
        cls.auth = A.Authenticator("static-secret", ISS, AUD, cls.jwks, "hs-secret", "groups",
                                   {"ml-admins": "admin", "ml-eng": "planner"})

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def bearer(self, t):
        return self.auth.authenticate(f"Bearer {t}")

    def test_rs256_and_role_mapping(self):
        who = self.bearer(rs256(claims(groups=["ml-eng", "other"])))
        self.assertEqual((who.subject, who.role, who.via), ("alice", "planner", "oidc"))
        self.assertEqual(self.bearer(rs256(claims(groups=["ml-eng", "ml-admins"]))).role, "admin")
        self.assertEqual(self.bearer(rs256(claims(groups="viewer"))).role, "viewer")  # a role name maps to itself
        self.assertEqual(self.bearer(rs256(claims(aud=["x", AUD], groups=["ml-eng"]))).role, "planner")

    def test_static_token_and_hs256(self):
        self.assertEqual(self.bearer("static-secret").role, "admin")
        self.assertEqual(self.bearer(hs256(claims(groups=["ml-eng"]), b"hs-secret")).role, "planner")

    def test_rejections(self):
        bad = {
            "wrong static token": "nope",
            "expired": rs256(claims(groups=["ml-eng"], exp=time.time() - 3600)),
            "not yet valid": rs256(claims(groups=["ml-eng"], nbf=time.time() + 3600)),
            "no exp": rs256({k: v for k, v in claims(groups=["ml-eng"]).items() if k != "exp"}),
            "other issuer": rs256(claims(groups=["ml-eng"], iss="https://evil.test")),
            "other audience": rs256(claims(groups=["ml-eng"], aud="something-else")),
            "no role": rs256(claims(groups=["marketing"])),
            "tampered": rs256(claims(groups=["ml-eng"]))[:-6] + "AAAAAA",
            "alg none": b64(b'{"alg":"none"}') + "." + b64(json.dumps(claims(groups=["ml-admins"])).encode()) + ".",
            "other key": rs256(claims(groups=["ml-eng"]), d=rsa_key(9)[2], n=rsa_key(9)[0]),
            "HS256 signed with wrong secret": hs256(claims(groups=["ml-eng"]), b"guess"),
            "unknown alg": hs256(claims(groups=["ml-eng"]), b"hs-secret", alg="HS512"),
        }
        for name, tok in bad.items():
            with self.subTest(name), self.assertRaises(A.AuthError):
                self.bearer(tok)
        with self.assertRaises(A.AuthError):
            self.auth.authenticate("Basic abc")

    def test_alg_confusion_without_hs_secret(self):
        """With only RS256 keys configured, an HS256 token (even one signed with the public key) is refused."""
        rs_only = A.Authenticator(None, ISS, AUD, self.jwks, None, "groups", {"ml-eng": "planner"})
        pub = json.dumps({"n": N, "e": E}).encode()
        with self.assertRaises(A.AuthError):
            rs_only.authenticate("Bearer " + hs256(claims(groups=["ml-eng"]), pub))
        self.assertEqual(rs_only.authenticate("Bearer " + rs256(claims(groups=["ml-eng"]))).role, "planner")

    def test_config_errors(self):
        with self.assertRaises(ValueError):
            A.Authenticator(None, None, None, self.jwks)  # OIDC without issuer and audience
        with self.assertRaises(ValueError):
            A.Authenticator("t", role_map={"x": "superuser"})


class TestRolesOverHttp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.audit = os.path.join(cls.dir.name, "audit.jsonl")
        auth = A.Authenticator("static-secret", ISS, AUD, None, "hs-secret", "roles")
        cfg = S.Config(token="static-secret", workers=2, default_time_limit=5, audit_log=cls.audit, auth=auth,
                       store=ST.DirStore(os.path.join(cls.dir.name, "plans")), search_workers=1)
        cls.srv = S.serve("127.0.0.1", 0, cfg)
        import threading

        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.dir.cleanup()

    def call(self, method, path, role=None, body=None, raw=False):
        headers = {"Content-Type": "application/json"}
        if role:
            headers["Authorization"] = "Bearer " + hs256(claims(sub=f"{role}-user", roles=[role]), b"hs-secret")
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                payload = r.read().decode()
                return r.status, (payload if raw else json.loads(payload)), dict(r.headers)
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read().decode()), dict(e.headers)

    DESC = {"cluster": {"nodes": 1, "gpus_per_node": 8},
            "workloads": [{"name": "<b>x</b>", "kind": "batch", "gpus": 2, "hours": 1, "deadline_h": 4}]}

    def test_roles(self):
        self.assertEqual(self.call("GET", "/v1/plans")[0], 401)
        st, who, _ = self.call("GET", "/v1/whoami", "viewer")
        self.assertEqual((st, who["role"], who["subject"]), (200, "viewer", "viewer-user"))
        self.assertEqual(self.call("POST", "/v1/plan", "viewer", {"description": self.DESC})[0], 403)
        st, plan, _ = self.call("POST", "/v1/plan", "planner", {"description": self.DESC})
        self.assertEqual(st, 200)
        pid = plan["plan_id"]
        st, listing, _ = self.call("GET", "/v1/plans", "viewer")
        self.assertEqual(listing["plans"][0]["plan_id"], pid)
        self.assertEqual(listing["plans"][0]["subject"], "planner-user")
        self.assertEqual(self.call("GET", f"/v1/plans/{pid}", "viewer")[1]["plan_id"], pid)
        st, page, headers = self.call("GET", f"/v1/plans/{pid}/view", "viewer", raw=True)
        self.assertEqual(st, 200)
        self.assertIn("<svg", page)
        self.assertNotIn("<b>x</b>", page)  # names are escaped
        self.assertIn("&lt;b&gt;x&lt;/b&gt;", page)
        self.assertIn("default-src 'none'", headers["Content-Security-Policy"])
        self.assertEqual(self.call("GET", "/v1/audit", "planner")[0], 403)
        st, audit, _ = self.call("GET", "/v1/audit", "admin")
        self.assertEqual(audit["records"][-1]["subject"], "planner-user")
        self.assertEqual(self.call("GET", "/v1/plans/ffffffffffffffff", "viewer")[0], 404)
        self.assertEqual(self.call("GET", "/v1/plans/..%2F..%2Fetc", "viewer")[0], 404)
        self.assertEqual(self.call("POST", "/v1/plan", "planner",
                                   {"description": self.DESC, "options": {"workers": 4}})[0], 400)
        self.assertEqual(self.call("GET", "/healthz")[0], 200)  # probes stay open


class TestStores(unittest.TestCase):
    def check(self, store):
        a, b = "a" * 32, "b" * 32
        store.put(a, {"workloads": [1, 2], "optimised": {"deadline_misses": 0}, "verified": True}, "alice")
        time.sleep(0.02)
        store.put(b, {"workloads": [1]}, "bob")
        self.assertEqual(store.get(a)["workloads"], [1, 2])
        self.assertIsNone(store.get("c" * 32))
        lst = store.list(10)
        self.assertEqual([x["plan_id"] for x in lst], [b, a])
        self.assertEqual((lst[1]["subject"], lst[1]["workloads"], lst[1]["deadline_misses"]), ("alice", 2, 0))

    def test_memory_dir_sqlite(self):
        self.check(ST.MemoryStore())
        with tempfile.TemporaryDirectory() as d:
            self.check(ST.open_store(f"dir:{d}/plans"))
            self.assertIsNone(ST.DirStore(f"{d}/plans").get("../../x"))
            self.check(ST.open_store(f"sqlite:{d}/plans.db"))
            again = ST.SqliteStore(f"{d}/plans.db")  # survives a restart
            self.assertEqual(len(again.list()), 2)
        mem = ST.MemoryStore(keep=2)
        for k in "abc":
            mem.put(k * 16, {})
        self.assertIsNone(mem.get("a" * 16))
        with self.assertRaises(ValueError):
            ST.open_store("redis:x")


class TestTimeline(unittest.TestCase):
    def test_render(self):
        from gpusched import planner as P

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        plan = P.optimize(P.load_spec(os.path.join(root, "examples", "serving-peaks.json"))).to_dict()
        page = render_html(plan, "demo")
        self.assertTrue(page.startswith("<!doctype html>"))
        self.assertEqual(page.count('class="label"'), len(plan["workloads"]))
        self.assertIn("peak: +", page)
        self.assertNotIn("<script", page)


if __name__ == "__main__":
    unittest.main()
