"""Authentication and roles for the planning service: static tokens and OIDC (JWT) bearer tokens.

Roles, each including the ones before it:

    viewer    read plans, the plan list, timelines and the schema
    planner   also make plans, exports and re-plans
    admin     also read the audit log

Credentials, any combination:

* a static bearer token (--token-file / GPUSCHED_TOKEN): the admin role, for automation;
* OIDC access or ID tokens (--oidc-issuer, --oidc-audience, and --oidc-jwks FILE-or-URL for RS256 keys
  or --oidc-hs256-secret-file for a shared secret). The signature, `iss`, `aud`, `exp` and `nbf` are
  checked (60 s leeway). Roles come from a claim (--roles-claim, default "roles"; "groups" for many
  identity providers), mapped by --role-map "ml-platform-admins=admin,ml-engineers=planner".
  A claim value that is already a role name (viewer, planner, admin) maps to itself.

Only RS256 and HS256 are accepted, and only with the matching kind of key configured, so a token
cannot pick its own algorithm ("none", or HS256 signed with a public key). Standard library only.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

ROLES = ("viewer", "planner", "admin")
_SHA256_PREFIX = bytes.fromhex("3031300d060960864801650304020105000420")  # DER DigestInfo for SHA-256


class AuthError(Exception):
    pass


@dataclass(frozen=True)
class Principal:
    subject: str
    role: str
    via: str = "token"
    claims: dict = field(default_factory=dict, compare=False)

    def can(self, role: str) -> bool:
        return ROLES.index(self.role) >= ROLES.index(role)


def _b64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def rsa_verify(n: int, e: int, message: bytes, signature: bytes) -> bool:
    """RSASSA-PKCS1-v1_5 with SHA-256 (RS256)."""
    k = (n.bit_length() + 7) // 8
    if len(signature) != k or k < 128:  # 1024-bit keys at least
        return False
    s = int.from_bytes(signature, "big")
    if s >= n:
        return False
    em = pow(s, e, n).to_bytes(k, "big")
    t = _SHA256_PREFIX + hashlib.sha256(message).digest()
    if k < len(t) + 11:
        return False
    expected = b"\x00\x01" + b"\xff" * (k - len(t) - 3) + b"\x00" + t
    return hmac.compare_digest(em, expected)


class Jwks:
    """RSA keys by kid, from a JWKS file or URL (re-fetched every `ttl` seconds, or on an unknown kid)."""

    def __init__(self, source: str, ttl: float = 600.0):
        self.source, self.ttl = source, ttl
        self.keys: dict = {}
        self.loaded = 0.0
        self.lock = threading.Lock()

    def _load(self) -> None:
        if self.source.startswith(("https://", "http://")):
            with urllib.request.urlopen(self.source, timeout=10) as r:  # the operator's own identity provider
                data = json.load(r)
        else:
            with open(self.source, encoding="utf-8") as f:
                data = json.load(f)
        keys = {}
        for k in data.get("keys", []):
            if k.get("kty") == "RSA" and k.get("use", "sig") == "sig" and "n" in k and "e" in k:
                keys[k.get("kid", "")] = (int.from_bytes(_b64(k["n"]), "big"), int.from_bytes(_b64(k["e"]), "big"))
        self.keys, self.loaded = keys, time.time()

    def get(self, kid: str) -> Optional[tuple]:
        with self.lock:
            if not self.loaded or time.time() - self.loaded > self.ttl or (kid not in self.keys and
                                                                          time.time() - self.loaded > 30):
                self._load()
            if kid in self.keys:
                return self.keys[kid]
            return next(iter(self.keys.values())) if not kid and len(self.keys) == 1 else None


class Authenticator:
    def __init__(self, static_token: Optional[str] = None, issuer: Optional[str] = None,
                 audience: Optional[str] = None, jwks: Optional[str] = None, hs256_secret: Optional[str] = None,
                 roles_claim: str = "roles", role_map: Optional[dict] = None, default_role: Optional[str] = None,
                 leeway: float = 60.0):
        self.static_token = static_token or None
        self.issuer, self.audience = issuer, audience
        self.jwks = Jwks(jwks) if jwks else None
        self.hs256 = hs256_secret.encode() if hs256_secret else None
        self.roles_claim, self.leeway = roles_claim, leeway
        self.role_map = dict(role_map or {})
        if default_role is not None and default_role not in ROLES:
            raise ValueError(f"default role must be one of {', '.join(ROLES)}")
        self.default_role = default_role
        for v in self.role_map.values():
            if v not in ROLES:
                raise ValueError(f"role map values must be one of {', '.join(ROLES)}")
        if (self.jwks or self.hs256) and not (issuer and audience):
            raise ValueError("OIDC needs an issuer and an audience")

    @property
    def enabled(self) -> bool:
        return bool(self.static_token or self.jwks or self.hs256)

    @staticmethod
    def parse_role_map(text: str) -> dict:
        out = {}
        for part in (text or "").split(","):
            if part.strip():
                k, _, v = part.partition("=")
                out[k.strip()] = v.strip()
        return out

    def authenticate(self, header: str) -> Principal:
        if not header.startswith("Bearer "):
            raise AuthError("missing bearer token")
        token = header[7:].strip()
        if self.static_token and hmac.compare_digest(token.encode(), self.static_token.encode()):
            return Principal("static-token", "admin", "token")
        if token.count(".") == 2 and (self.jwks or self.hs256):
            return self._jwt(token)
        raise AuthError("wrong bearer token")

    def _jwt(self, token: str) -> Principal:
        h64, p64, s64 = token.split(".")
        try:
            header, claims, sig = json.loads(_b64(h64)), json.loads(_b64(p64)), _b64(s64)
        except (ValueError, json.JSONDecodeError):
            raise AuthError("malformed token") from None
        if not isinstance(header, dict) or not isinstance(claims, dict):
            raise AuthError("malformed token")
        signed = f"{h64}.{p64}".encode()
        alg = header.get("alg")
        if alg == "RS256" and self.jwks:
            key = self.jwks.get(header.get("kid", ""))
            if key is None or not rsa_verify(key[0], key[1], signed, sig):
                raise AuthError("bad token signature")
        elif alg == "HS256" and self.hs256:
            if not hmac.compare_digest(hmac.new(self.hs256, signed, hashlib.sha256).digest(), sig):
                raise AuthError("bad token signature")
        else:
            raise AuthError(f"token algorithm {alg!r} is not accepted here")
        now = time.time()
        if not isinstance(claims.get("exp"), (int, float)) or now > claims["exp"] + self.leeway:
            raise AuthError("token expired")
        if isinstance(claims.get("nbf"), (int, float)) and now + self.leeway < claims["nbf"]:
            raise AuthError("token not yet valid")
        if claims.get("iss") != self.issuer:
            raise AuthError("token from another issuer")
        aud = claims.get("aud")
        if self.audience not in (aud if isinstance(aud, list) else [aud]):
            raise AuthError("token for another audience")
        values = claims.get(self.roles_claim, [])
        values = [values] if isinstance(values, str) else values if isinstance(values, list) else []
        roles = [self.role_map.get(v, v) for v in values if isinstance(v, str)]
        roles = [r for r in roles if r in ROLES] or ([self.default_role] if self.default_role else [])
        if not roles:
            raise AuthError(f"token has no gpusched role (claim {self.roles_claim!r})")
        role = max(roles, key=ROLES.index)
        return Principal(str(claims.get("sub", "?")), role, "oidc", claims)
