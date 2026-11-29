"""Calibrate the planner's sizing from job history.

The planner sizes training as 6 x params x tokens FLOPs at an assumed model-FLOPs utilisation (MFU,
40% by default). Real runs differ by model, method and code. This module reads finished runs and
works out the MFU each one actually achieved, so the planner can use measured numbers:

    achieved MFU = FLOPs / (GPUs x peak FLOP/s x hours x 3600 x scaling efficiency)

where the scaling efficiency is the planner's own speedup(n) / n for that GPU count and topology,
so a calibrated plan reproduces the measured runtimes.

Input: a JSON list (or CSV) of runs with params_b, tokens_b, method, gpus, hours and optionally gpu,
topology, gpus_per_node, parallel_fraction; or the output of Slurm's accounting

    sacct -P -n -X -o JobName,ElapsedRaw,AllocTRES,State,Comment

where the job's comment carries the model description, e.g. "params_b=8,tokens_b=1.2,method=lora".

    python -m gpusched.calibrate history.json -o calibration.json
    python -m gpusched.calibrate --sacct sacct.txt --gpu H100-80GB -o calibration.json
    python main.py --plan desc.json --calibration calibration.json

The output is {"planning": {"mfu": {"full": ..., "lora": ..., "qlora": ...}}, "report": {...}}; the
planner uses the method's MFU for every training workload that does not set its own `mfu`.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from typing import Optional

from . import planner as P

MIN_MFU, MAX_MFU = 0.02, 0.9  # outside this range a record is almost certainly mislabelled


def achieved_mfu(r: dict, default_gpu: str = "H100-80GB") -> Optional[float]:
    """The MFU a finished run achieved, under the planner's scaling model; None if the record lacks data."""
    try:
        params, tokens = float(r["params_b"]), float(r["tokens_b"])
        gpus, hours = int(r["gpus"]), float(r["hours"])
    except (KeyError, TypeError, ValueError):
        return None
    if gpus < 1 or hours <= 0 or params <= 0 or tokens <= 0:
        return None
    method = r.get("method", "full") or "full"
    if method not in P.TRAIN_METHODS:
        return None
    gpu = P.GPU_TYPES.get(r.get("gpu") or default_gpu)
    if gpu is None:
        return None
    gpn = int(r.get("gpus_per_node", 8) or 8)
    topo = r.get("topology", "nvswitch") or "nvswitch"
    p = float(r.get("parallel_fraction", 0.999) or 0.999)
    flops = 6 * params * 1e9 * tokens * 1e9 * P.TRAIN_METHODS[method][1]
    speed = P.speedup(gpus, p, gpn, topo)  # the planner's effective number of GPUs
    return flops / (gpu.tflops * 1e12 * 3600 * hours * speed)


def calibrate(records: list, default_gpu: str = "H100-80GB") -> dict:
    """Median achieved MFU per training method (and over all), with a report of what was used."""
    by_method: dict = {}
    used, skipped = 0, []
    for i, r in enumerate(records):
        m = achieved_mfu(r, default_gpu)
        if m is None or not MIN_MFU <= m <= MAX_MFU:
            skipped.append({"record": i, "name": r.get("name", ""), "mfu": None if m is None else round(m, 3)})
            continue
        by_method.setdefault(r.get("method", "full") or "full", []).append(m)
        used += 1
    mfu = {k: round(statistics.median(v), 4) for k, v in sorted(by_method.items())}
    report = {"records": len(records), "used": used, "skipped": skipped,
              "per_method": {k: {"runs": len(v), "median": round(statistics.median(v), 4),
                                 "min": round(min(v), 4), "max": round(max(v), 4)} for k, v in sorted(by_method.items())}}
    if not mfu:
        raise ValueError("no usable runs: each record needs params_b, tokens_b, gpus, hours (and a known gpu)")
    return {"planning": {"mfu": mfu}, "report": report}


def parse_sacct(text: str) -> list:
    """Records from `sacct -P -n -X -o JobName,ElapsedRaw,AllocTRES,State,Comment` (completed jobs only)."""
    out = []
    for line in text.splitlines():
        parts = line.split("|")
        if len(parts) < 5:
            continue
        name, elapsed, tres, state, comment = parts[:5]
        if not state.startswith("COMPLETED"):
            continue
        m = re.search(r"gres/gpu(?::[\w.-]+)?=(\d+)", tres)
        if not m or not elapsed.isdigit():
            continue
        r = {"name": name, "gpus": int(m.group(1)), "hours": int(elapsed) / 3600}
        for kv in comment.split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                r[k.strip()] = v.strip()
        out.append(r)
    return out


def load_records(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        if path.lower().endswith(".csv"):
            return list(csv.DictReader(f))
        data = json.load(f)
    return data["runs"] if isinstance(data, dict) else data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gpusched.calibrate", description=__doc__.split("\n")[0])
    ap.add_argument("history", nargs="?", help="JSON list or CSV of finished runs")
    ap.add_argument("--sacct", help="output of sacct -P -n -X -o JobName,ElapsedRaw,AllocTRES,State,Comment")
    ap.add_argument("--gpu", default="H100-80GB", help="GPU type of runs that do not name one")
    ap.add_argument("-o", "--out", help="write the calibration here (default: stdout)")
    args = ap.parse_args(argv)
    if not args.history and not args.sacct:
        ap.error("give a history file or --sacct")
    records = load_records(args.history) if args.history else []
    if args.sacct:
        with open(args.sacct, encoding="utf-8") as f:
            records += parse_sacct(f.read())
    try:
        result = calibrate(records, args.gpu)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    text = json.dumps(result, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        rep = result["report"]
        print(f"wrote {args.out}: MFU {result['planning']['mfu']} from {rep['used']} of {rep['records']} runs")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
