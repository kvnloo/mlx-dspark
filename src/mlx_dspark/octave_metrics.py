"""Octave ``CommandTargetAdapter`` stdout contract for ``mlx-dspark`` (pure stdlib, no ``mlx``).

``kvnloo/octave`` reads the last non-empty stdout line as a JSON object::

    {"ok": bool, "value": <number, lower wins>, "detail": str,
     "descriptor": {...}, "metrics": {name: number}}

``value`` is milliseconds per generated token (``1000.0 / decode_tok_s``, lower wins), matching
``kvnloo/lfm3-mlx`` and ``engram.octave_bridge``. Guards judge ``metrics``.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from typing import Any, TextIO

REQUIRED_METRICS: tuple[str, ...] = (
    "decode_tok_s",
    "prefill_tok_s",
    "accept_len",
    "peak_rss_gb",
    "near_tie_mismatch_pct",
    "large_margin_mismatches",
    "vram_gb",
)


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int | float)
        and math.isfinite(float(value))
    )


def success_payload(
    metrics: Mapping[str, Any],
    descriptor: Mapping[str, Any],
    detail: str = "ok",
) -> dict[str, Any]:
    """Validate required numeric metrics and emit an Octave-compatible success payload."""
    missing = [k for k in REQUIRED_METRICS if k not in metrics]
    if missing:
        raise ValueError(f"missing metrics: {missing}")
    bad = [k for k, v in metrics.items() if not _is_finite_number(v)]
    if bad:
        raise ValueError(f"non-finite or non-numeric metrics: {bad}")
    decode_tok_s = float(metrics["decode_tok_s"])
    if decode_tok_s <= 0.0:
        raise ValueError("decode_tok_s must be > 0")
    if float(metrics["near_tie_mismatch_pct"]) < 0.0 or float(metrics["large_margin_mismatches"]) < 0.0:
        raise ValueError("mismatch metrics must be >= 0")
    return {
        "ok": True,
        "value": 1000.0 / decode_tok_s,
        "detail": str(detail),
        "descriptor": dict(descriptor),
        "metrics": {str(k): float(v) for k, v in metrics.items()},
    }


def failure_payload(detail: str) -> dict[str, Any]:
    """Fail closed: no value, no metrics. Octave treats ``ok=false`` as a rejection."""
    return {
        "ok": False,
        "detail": str(detail),
        "descriptor": {},
        "metrics": {},
    }


def from_dspark_summary(
    summary: Mapping[str, Any],
    *,
    descriptor: Mapping[str, Any] | None = None,
    near_tie_mismatch_pct: float = 0.0,
    large_margin_mismatches: int = 0,
    peak_rss_gb: float = 0.0,
    vram_gb: float = 0.0,
    detail: str = "ok",
) -> dict[str, Any]:
    """Convert an ``mlx-dspark`` benchmark or ``x_mlx_dspark`` summary dict into an Octave payload.

    Accepts either ``decode_tok_s`` / ``tok_s`` / ``gen_tps`` for decode throughput,
    ``prefill_tok_s`` / ``prompt_tps`` for prefill throughput, and ``accept_len`` /
    ``mean_accept`` / ``accept`` for speculative acceptance length.
    """
    decode_tok_s = next(
        (summary[k] for k in ("decode_tok_s", "tok_s", "gen_tps") if k in summary and summary[k] is not None),
        None,
    )
    if decode_tok_s is None:
        return failure_payload("missing decode throughput field (decode_tok_s / tok_s / gen_tps)")
    prefill_tok_s = next(
        (summary[k] for k in ("prefill_tok_s", "prompt_tps") if k in summary and summary[k] is not None),
        0.0,
    )
    accept_len = next(
        (summary[k] for k in ("accept_len", "mean_accept", "accept") if k in summary and summary[k] is not None),
        1.0,
    )
    metrics: dict[str, Any] = {
        "decode_tok_s": decode_tok_s,
        "prefill_tok_s": prefill_tok_s,
        "accept_len": accept_len,
        "peak_rss_gb": peak_rss_gb,
        "near_tie_mismatch_pct": near_tie_mismatch_pct,
        "large_margin_mismatches": large_margin_mismatches,
        "vram_gb": vram_gb,
    }
    for opt in ("roofline_ratio", "cap", "cached_tokens", "draft_head_bits", "fold_bits", "target_bits"):
        if opt in summary and _is_finite_number(summary[opt]):
            metrics[opt] = summary[opt]
    desc = dict(descriptor or {})
    for key in ("model", "drafter", "quant_profile", "chip", "mlx_version"):
        if key in summary and key not in desc and summary[key] is not None:
            desc[key] = summary[key]
    return success_payload(metrics, desc, detail=detail)


def emit(payload: Mapping[str, Any], out: TextIO | None = None) -> None:
    """Write ``payload`` as one deterministic JSON line and flush."""
    stream = sys.stdout if out is None else out
    stream.write(json.dumps(dict(payload), sort_keys=True) + "\n")
    stream.flush()
