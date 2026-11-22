"""GPU telemetry and topology from `nvidia-smi`, plus a fake provider for dry runs.

Only the documented CSV query interface is used:

    nvidia-smi --query-gpu=<fields> --format=csv,noheader,nounits
    nvidia-smi topo -m

Fields that a driver does not know (e.g. `clocks_event_reasons.active` on drivers
older than ~535, where it was called `clocks_throttle_reasons.active`) are detected
and dropped automatically. "[N/A]" / "[Not Supported]" values become None.
"""
from __future__ import annotations

import re
import subprocess
from typing import Callable, Optional

FIELDS = [
    "index", "uuid", "name", "memory.total", "memory.used", "utilization.gpu", "temperature.gpu",
    "power.draw", "power.limit", "clocks_event_reasons.active",
    "ecc.errors.corrected.volatile.total", "ecc.errors.uncorrected.volatile.total",
]
ALTERNATIVES = {"clocks_event_reasons.active": "clocks_throttle_reasons.active"}

# Bits of clocks_event_reasons / clocks_throttle_reasons (NVML nvmlClocksEventReason*).
SW_POWER_CAP = 0x4
HW_SLOWDOWN = 0x8
SW_THERMAL = 0x20
HW_THERMAL = 0x40
HW_POWER_BRAKE = 0x80
THERMAL_MASK = HW_SLOWDOWN | SW_THERMAL | HW_THERMAL


def _value(text: str):
    s = text.strip()
    if s in ("", "[N/A]", "N/A", "[Not Supported]", "Not Supported", "[Unknown Error]"):
        return None
    if s.startswith("0x"):
        try:
            return int(s, 16)
        except ValueError:
            return None
    try:
        return float(s)
    except ValueError:
        return s


def parse_query(text: str, fields: list[str]) -> list[dict]:
    """Parse `--format=csv,noheader,nounits` output into one dict per GPU."""
    rows = []
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) > len(fields):  # a GPU name containing commas: re-join the name column
            extra = len(parts) - len(fields)
            i = fields.index("name") if "name" in fields else 0
            parts = parts[:i] + [", ".join(parts[i:i + extra + 1])] + parts[i + extra + 1:]
        row = {f: _value(v) for f, v in zip(fields, parts)}
        if "name" in row and row["name"] is not None:
            row["name"] = str(row["name"])
        if "uuid" in row and row["uuid"] is not None:
            row["uuid"] = str(row["uuid"])
        rows.append(row)
    return rows


def normalise(row: dict) -> dict:
    """Map raw nvidia-smi fields to the telemetry dict the controller uses."""
    reasons = row.get("clocks_event_reasons.active", row.get("clocks_throttle_reasons.active")) or 0
    reasons = int(reasons) if isinstance(reasons, (int, float)) else 0
    return {
        "index": int(row.get("index") or 0),
        "name": row.get("name") or "GPU",
        "uuid": row.get("uuid"),
        "mem_total_gb": (row.get("memory.total") or 0) / 1024.0,
        "mem_gb": (row.get("memory.used") or 0) / 1024.0,
        "util": float(row.get("utilization.gpu") or 0.0),
        "temp_c": float(row.get("temperature.gpu") or 0.0),
        "power_w": float(row.get("power.draw") or 0.0),
        "power_limit_w": float(row.get("power.limit") or 0.0),
        "throttled": bool(reasons & THERMAL_MASK),
        "power_capped": bool(reasons & (SW_POWER_CAP | HW_POWER_BRAKE)),
        "ecc": float(row.get("ecc.errors.corrected.volatile.total") or 0.0),
        "ecc_uncorrected": float(row.get("ecc.errors.uncorrected.volatile.total") or 0.0),
    }


def parse_topology(text: str) -> list[list[int]]:
    """NVLink groups from `nvidia-smi topo -m`: GPUs joined by any NV# link share a group."""
    rows = []
    for line in text.splitlines():
        m = re.match(r"^GPU(\d+)\s+(.*)$", line)  # the header row starts with whitespace
        if m:
            rows.append((int(m.group(1)), m.group(2).split()))
    if not rows:
        return []
    n = len(rows)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, cells in rows:
        for j, cell in enumerate(cells[:n]):
            if j != i and re.fullmatch(r"NV\d+", cell):
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values())


class NvidiaSMI:
    """Telemetry from the real `nvidia-smi` binary."""

    fake = False

    def __init__(self, exe: str = "nvidia-smi", runner: Optional[Callable] = None):
        self.exe = exe
        self.run = runner or (lambda args: subprocess.run(args, capture_output=True, text=True, timeout=15))
        self.fields: Optional[list[str]] = None

    def _query(self, fields: list[str]):
        return self.run([self.exe, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"])

    def _detect(self) -> list[str]:
        fields = list(FIELDS)
        for _ in range(len(FIELDS)):
            r = self._query(fields)
            if r.returncode == 0:
                return fields
            bad = re.search(r'Field "([^"]+)" is not a valid field', (r.stdout or "") + (r.stderr or ""))
            if not bad:
                raise RuntimeError(f"nvidia-smi failed: {(r.stderr or r.stdout).strip()}")
            name = bad.group(1)
            alt = ALTERNATIVES.get(name)
            fields = [alt if f == name and alt else f for f in fields if f != name or alt]
            ALTERNATIVES.pop(name, None)
        raise RuntimeError("could not find a working nvidia-smi query")

    def query(self) -> list[dict]:
        if self.fields is None:
            self.fields = self._detect()
        r = self._query(self.fields)
        if r.returncode != 0:
            raise RuntimeError(f"nvidia-smi failed: {(r.stderr or r.stdout).strip()}")
        return [normalise(row) for row in parse_query(r.stdout, self.fields)]

    def domains(self, n: int) -> list[list[int]]:
        r = self.run([self.exe, "topo", "-m"])
        groups = parse_topology(r.stdout) if r.returncode == 0 else []
        return groups or [[i] for i in range(n)]

    def set_power_limit(self, gpu: int, watts: float) -> str:
        r = self.run([self.exe, "-i", str(gpu), "-pl", str(int(watts))])
        return (r.stdout or r.stderr).strip() or ("ok" if r.returncode == 0 else "failed")


class FakeSMI:
    """Dry-run telemetry for machines without NVIDIA GPUs. Jobs still run as real processes."""

    fake = True

    def __init__(self, gpus: int = 4, name: str = "Simulated GPU (dry run)"):
        self.n = gpus
        self.name = name
        self.busy: set[int] = set()
        self.temp = [32.0] * gpus
        self.limit = 700.0

    def query(self) -> list[dict]:
        out = []
        for i in range(self.n):
            util = 92.0 if i in self.busy else 0.0
            self.temp[i] += ((30 + 0.45 * util) - self.temp[i]) * 0.3
            out.append({"index": i, "name": self.name, "uuid": f"GPU-fake-{i}", "mem_total_gb": 80.0,
                        "mem_gb": 60.0 if util else 0.5, "util": util, "temp_c": self.temp[i],
                        "power_w": 70 + (self.limit - 70) * util / 100, "power_limit_w": self.limit,
                        "throttled": False, "power_capped": False, "ecc": 0.0, "ecc_uncorrected": 0.0})
        return out

    def domains(self, n: int) -> list[list[int]]:
        return [list(range(n))]

    def set_power_limit(self, gpu: int, watts: float) -> str:
        self.limit = float(watts)
        return f"(dry run) GPU {gpu} power limit {watts:.0f} W"
