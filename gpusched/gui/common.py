"""Shared GUI helpers."""
from __future__ import annotations

import math

PALETTE = [
    "#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2", "#edc948", "#b07aa1", "#ff9da7",
    "#9c755f", "#86bcb6", "#8cd17d", "#f1ce63", "#a0cbe8", "#ffbe7d", "#d37295", "#79706e",
    "#499894", "#d4a6c8", "#b6992d", "#fabfd2",
]
FREE_COLOR = "#e9ecef"
FREE_OUTLINE = "#c3c8ce"


def job_color(seq: int) -> str:
    return PALETTE[seq % len(PALETTE)]


def inverse(mapping: dict, value: str) -> str:
    """Display label for an internal value in a {label: value} mapping."""
    for label, v in mapping.items():
        if v == value:
            return label
    return next(iter(mapping))


def fmt(value) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "—"
        return f"{value:,.1f}"
    return str(value)


def parse_quotas(text: str) -> dict:
    """'team-a=8, team-b=16' -> {'team-a': 8, 'team-b': 16}"""
    quotas = {}
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"quota entry {part!r} must look like team=GPUs")
        team, value = part.split("=", 1)
        quotas[team.strip()] = int(value.strip())
    return quotas


def format_quotas(quotas) -> str:
    return ", ".join(f"{k}={v}" for k, v in (quotas or {}).items())
