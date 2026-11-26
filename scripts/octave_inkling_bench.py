#!/usr/bin/env python3
"""Octave CommandTargetAdapter CLI wrapper for Inkling 2 Studio MLX benchmarks.

Supports ``--dry-run`` (model-free plan + JSON validation without loading weights or MLX) and
live paired warm benchmarking with ``--quant-profile`` or ``--layer-bits-json`` (e.g. a
Fisher-allocated per-layer map produced by GCP Rung 2B).
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
from pathlib import Path
from typing import Any

from mlx_dspark.octave_metrics import emit, failure_payload, from_dspark_summary

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini"
DEFAULT_PROMPTS: tuple[str, ...] = (
    "Write a concise Python function to compute the greatest common divisor of two integers.",
    "Solve 3x + 7 = 28 and show each step briefly.",
)


def parse_layer_bits_json(path: str | Path) -> tuple[dict[int, int], int | None]:
    """Load ``{layer_idx: bits}`` (and optional ``head_bits``) from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "layer_bits" in raw:
        mapping = raw["layer_bits"]
        head_bits = int(raw["head_bits"]) if raw.get("head_bits") is not None else None
    elif isinstance(raw, dict):
        mapping = raw
        head_bits = None
    else:
        raise ValueError("layer_bits JSON must be an object mapping layer indices to bit widths")
    if isinstance(mapping, list):
        parsed = {idx: int(b) for idx, b in enumerate(mapping)}
    elif isinstance(mapping, dict):
        parsed = {int(k): int(v) for k, v in mapping.items()}
    else:
        raise ValueError("layer_bits field must be a dict or list of bit widths")
    return parsed, head_bits


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Octave CommandTargetAdapter for Inkling 2 on MLX.")
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF repo or local checkpoint path")
    p.add_argument("--drafter", default=None, help="Optional DFlash/DSpark drafter override")
    p.add_argument("--quant-profile", default=None, help="Named profile (uniform8, protect_gate, loop_mixed_6_8, loop_mixed_4_8)")
    p.add_argument("--layer-bits-json", default=None, help="JSON file with per-layer bit widths (and optional head_bits)")
    p.add_argument("--head-bits", type=int, default=None, help="Optional output-head bit override (0, 6, or 8)")
    p.add_argument("--max-tokens", type=int, default=128, help="Decode tokens per measured prompt")
    p.add_argument("--num-layers", type=int, default=24, help="Layer count for --dry-run plan validation")
    p.add_argument("--dry-run", action="store_true", help="Validate plan and emit contract JSON without loading weights")
    return p


def _peak_rss_gb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = float(1024**3) if sys.platform == "darwin" else float(1024**2)
    return round(usage / divisor, 4)


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    layer_bits: dict[int, int] | None = None
    head_bits: int | None = args.head_bits
    if args.layer_bits_json:
        try:
            layer_bits, json_head = parse_layer_bits_json(args.layer_bits_json)
            if head_bits is None:
                head_bits = json_head
        except (OSError, ValueError, TypeError) as exc:
            emit(failure_payload(f"invalid --layer-bits-json: {exc}"))
            return 2

    if args.dry_run:
        from mlx_dspark.inkling_kernels import resolve_dense_bit_plan

        try:
            plan_layers, plan_head, tag = resolve_dense_bit_plan(
                args.num_layers,
                quant_profile=args.quant_profile,
                layer_bits=layer_bits,
                head_bits=head_bits,
            )
        except ValueError as exc:
            emit(failure_payload(str(exc)))
            return 2
        payload: dict[str, Any] = {
            "ok": True,
            "dry_run": True,
            "descriptor": {
                "model": args.model,
                "quant_profile": tag,
                "layer_bits": list(plan_layers),
                "head_bits": plan_head,
                "machine": platform.machine(),
            },
            "metrics": {},
            "detail": "dry_run plan validated",
        }
        emit(payload)
        return 0

    try:
        import mlx.core as mx

        from mlx_dspark.generate import dflash_generate, speculative_generate
        from mlx_dspark.load import load_dflash_pair, load_pair

        if args.drafter and "dflash" in args.drafter.lower():
            target, tok, drafter, _cfg = load_dflash_pair(args.model, drafter=args.drafter)
            gen_fn = dflash_generate
        else:
            target, tok, drafter, _cfg = load_pair(args.model, drafter=args.drafter)
            gen_fn = speculative_generate
        if args.quant_profile or layer_bits is not None or head_bits is not None:
            from mlx_dspark.inkling_kernels import install_dense_bits

            install_dense_bits(
                target.model.language_model,
                quant_profile=args.quant_profile,
                layer_bits=layer_bits,
                head_bits=head_bits,
            )
        # Warmup pass before timed decode
        gen_fn(target, tok, drafter, DEFAULT_PROMPTS[0], max_new_tokens=32)
        results = [gen_fn(target, tok, drafter, p, max_new_tokens=args.max_tokens) for p in DEFAULT_PROMPTS]
        decode_tps = sum(r.tokens_per_sec for r in results) / len(results)
        accept = sum(r.mean_accept_len for r in results) / len(results)
        vram_gb = round(mx.get_peak_memory() / float(1024**3), 4) if hasattr(mx, "get_peak_memory") else 0.0
        payload = from_dspark_summary(
            {
                "decode_tok_s": decode_tps,
                "prefill_tok_s": 0.0,
                "accept_len": accept,
                "model": args.model,
                "quant_profile": args.quant_profile or "released",
                "mlx_version": getattr(mx, "__version__", ""),
            },
            peak_rss_gb=_peak_rss_gb(),
            vram_gb=vram_gb,
        )
        emit(payload)
        return 0 if payload.get("ok") else 1
    except Exception as exc:  # noqa: BLE001 — fail closed on Octave stdout contract
        emit(failure_payload(f"benchmark failed: {exc}"))
        return 1


if __name__ == "__main__":
    raise SystemExit(run())
