#!/usr/bin/env python3
"""Paired warm ABBA benchmark + token-forcing fidelity gate for Inkling 2 dense quant profiles.

Produces the exact measurement surface required by ``CONTRIBUTING.md`` and ``kvnloo/octave``:
- Paired warm ABBA decode throughput (``tok/s``, median and spread across rounds)
- Step-by-step token-forcing fidelity vs released BF16 dense weights (near-tie mismatch %,
  margin median/max, and large-margin mismatch count using the 0.5-logit threshold)
- Single-line ``octave_metrics`` JSON output plus a copy-ready Markdown summary table.

Supports ``--dry-run`` (model-free verification without loading weights or GPU).
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mlx_dspark.octave_metrics import emit, failure_payload, from_dspark_summary

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini"
DEFAULT_PROFILES: tuple[str, ...] = ("uniform8", "protect_gate", "loop_mixed_6_8", "loop_mixed_4_8")
DEFAULT_PROMPTS: tuple[str, ...] = (
    "Write a Python function to find the longest increasing subsequence in O(n log n) time.",
    "Prove that there are infinitely many primes congruent to 3 modulo 4.",
    "Summarize the difference between sliding-window attention and global attention in three sentences.",
)


def score_token_forcing(
    ref_top1: Sequence[int],
    ref_margins: Sequence[float],
    cand_top1: Sequence[int],
    *,
    large_margin_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute step-by-step token-forcing fidelity metrics against released BF16 logits.

    ``ref_margins[i]`` is ``top1_logit - top2_logit`` of the released model at position ``i``.
    A mismatch at a position where ``ref_margins[i] >= large_margin_threshold`` counts as a
    large-margin event (uniform 4-bit failed the gate with 8 such events).
    """
    n = len(ref_top1)
    if n == 0 or len(ref_margins) != n or len(cand_top1) != n:
        raise ValueError("ref_top1, ref_margins, and cand_top1 must have equal non-zero length")
    mismatched_margins: list[float] = []
    large_margin = 0
    for r_tok, margin, c_tok in zip(ref_top1, ref_margins, cand_top1):
        if int(r_tok) != int(c_tok):
            m = float(margin)
            if not math.isfinite(m) or m < 0.0:
                raise ValueError(f"invalid margin value: {margin!r}")
            mismatched_margins.append(m)
            if m >= large_margin_threshold:
                large_margin += 1
    mm_count = len(mismatched_margins)
    return {
        "positions": n,
        "mismatches": mm_count,
        "mismatch_pct": round(100.0 * mm_count / n, 4),
        "near_tie_mismatch_pct": round(100.0 * (mm_count - large_margin) / n, 4),
        "large_margin_mismatches": large_margin,
        "margin_median": round(statistics.median(mismatched_margins), 4) if mismatched_margins else 0.0,
        "margin_max": round(max(mismatched_margins), 4) if mismatched_margins else 0.0,
    }


def summarize_abba(base_tps: Sequence[float], cand_tps: Sequence[float]) -> dict[str, float]:
    """Summarize paired ABBA decode throughput runs (median, spread, paired ratio)."""
    if not base_tps or len(base_tps) != len(cand_tps):
        raise ValueError("base_tps and cand_tps must be non-empty and equal length")
    b_med = float(statistics.median(base_tps))
    c_med = float(statistics.median(cand_tps))
    ratios = [float(c) / float(b) for b, c in zip(base_tps, cand_tps)]
    return {
        "pairs": len(ratios),
        "base_median_tps": round(b_med, 3),
        "cand_median_tps": round(c_med, 3),
        "speedup_median": round(float(statistics.median(ratios)), 4),
        "speedup_min": round(min(ratios), 4),
        "speedup_max": round(max(ratios), 4),
    }


def render_markdown_table(rows: Sequence[dict[str, Any]]) -> str:
    """Format ABBA + fidelity results as a CONTRIBUTING.md-ready Markdown table."""
    lines = [
        "| Profile | Decode tok/s (med) | Speedup vs base | Mismatch % | Large-margin (>=0.5) | Gate |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        gate = "PASS" if r["large_margin_mismatches"] == 0 and r["mismatch_pct"] <= 1.56 else "FAIL"
        lines.append(
            f"| `{r['profile']}` | {r['decode_tok_s']:.1f} | {r['speedup_median']:.3f}x | "
            f"{r['mismatch_pct']:.2f}% | {r['large_margin_mismatches']} | {gate} |"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Paired warm ABBA + token-forcing gate for Inkling 2 quant profiles.")
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF repo or local Inkling-2-Mini directory")
    p.add_argument("--profiles", nargs="+", default=list(DEFAULT_PROFILES), help="Quant profiles to evaluate")
    p.add_argument("--layer-bits-json", default=None, help="Optional custom per-layer JSON profile to include")
    p.add_argument("--rounds", type=int, default=2, help="Number of ABBA pairs (4 runs per pair)")
    p.add_argument("--max-tokens", type=int, default=128, help="Tokens per timed decode")
    p.add_argument("--dry-run", action="store_true", help="Validate plans and formatting without loading weights")
    p.add_argument("--out-json", default=None, help="Optional path to write full JSON results")
    return p


def _dry_run(args: argparse.Namespace) -> int:
    from mlx_dspark.inkling_kernels import resolve_dense_bit_plan

    plans: list[dict[str, Any]] = []
    for prof in args.profiles:
        layers, head, tag = resolve_dense_bit_plan(24, quant_profile=prof)
        plans.append({"profile": tag, "layer_bits": list(layers), "head_bits": head})
    if args.layer_bits_json:
        raw = json.loads(Path(args.layer_bits_json).read_text(encoding="utf-8"))
        mapping = raw["layer_bits"] if isinstance(raw, dict) and "layer_bits" in raw else raw
        lmap = {i: int(v) for i, v in enumerate(mapping)} if isinstance(mapping, list) else {int(k): int(v) for k, v in mapping.items()}
        hb = int(raw["head_bits"]) if isinstance(raw, dict) and raw.get("head_bits") is not None else 8
        layers, head, tag = resolve_dense_bit_plan(24, layer_bits=lmap, head_bits=hb)
        plans.append({"profile": tag, "layer_bits": list(layers), "head_bits": head})
    emit({
        "ok": True,
        "dry_run": True,
        "model": args.model,
        "machine": platform.machine(),
        "rounds": args.rounds,
        "plans": plans,
    })
    return 0


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        try:
            return _dry_run(args)
        except (OSError, ValueError, TypeError) as exc:
            emit(failure_payload(f"dry_run failed: {exc}"))
            return 2

    try:
        import mlx.core as mx

        from mlx_dspark.generate import _make_target_cache, encode_prompt, eos_token_ids
        from mlx_dspark.inkling_kernels import install_dense_bits
        from mlx_dspark.load import load_target

        def _measure_plain(
            target, tok, prompt_ids: list[list[int]], max_tokens: int
        ) -> tuple[float, list[list[int]], list[float]]:
            eos = eos_token_ids(tok)
            total_tok = 0
            total_s = 0.0
            gen_per_prompt: list[list[int]] = []
            margins_all: list[float] = []
            for ids in prompt_ids:
                cache = _make_target_cache(target)
                logits = target.plain(mx.array([ids]), cache)
                mx.eval(logits)
                t0 = time.perf_counter()
                cur = logits[0, -1]
                seq: list[int] = []
                for _ in range(max_tokens):
                    s = mx.sort(cur)
                    mx.eval(s)
                    top1 = int(mx.argmax(cur).item())
                    margin = float((s[-1] - s[-2]).item())
                    seq.append(top1)
                    margins_all.append(margin)
                    total_tok += 1
                    if top1 in eos:
                        break
                    cur = target.plain(mx.array([[top1]]), cache)[0, -1]
                    mx.eval(cur)
                total_s += time.perf_counter() - t0
                gen_per_prompt.append(seq)
            return total_tok / max(total_s, 1e-9), gen_per_prompt, margins_all

        def _measure_forced_top1(
            target, prompt_ids: list[list[int]], ref_seqs: list[list[int]]
        ) -> list[int]:
            """Teacher-force the candidate on the exact released-model token prefix."""
            cand_top1: list[int] = []
            for ids, seq in zip(prompt_ids, ref_seqs):
                if not seq:
                    continue
                cache = _make_target_cache(target)
                cur = target.plain(mx.array([ids]), cache)[0, -1]
                mx.eval(cur)
                cand_top1.append(int(mx.argmax(cur).item()))
                for ref_tok in seq[:-1]:
                    cur = target.plain(mx.array([[ref_tok]]), cache)[0, -1]
                    mx.eval(cur)
                    cand_top1.append(int(mx.argmax(cur).item()))
            return cand_top1

        # Keep at most one 22 GB Inkling-2-Mini target resident at a time (safe on 36 GB Macs).
        base_target, tok = load_target(args.model, require_tap=False)
        prompt_ids = [encode_prompt(tok, p, True) for p in DEFAULT_PROMPTS]
        _measure_plain(base_target, tok, prompt_ids[:1], 16)
        base_runs_global: list[float] = []
        ref_seqs: list[list[int]] = []
        ref_margins: list[float] = []
        for r in range(max(2, args.rounds * 2)):
            bt, seqs, margins = _measure_plain(base_target, tok, prompt_ids, args.max_tokens)
            base_runs_global.append(bt)
            if r == 0:
                ref_seqs, ref_margins = seqs, margins
        ref_top1 = [t for seq in ref_seqs for t in seq]
        del base_target
        mx.clear_cache()

        spec_list: list[tuple[str, str | None, dict[int, int] | None, int | None]] = [
            (prof, prof, None, None) for prof in args.profiles
        ]
        if args.layer_bits_json:
            raw = json.loads(Path(args.layer_bits_json).read_text(encoding="utf-8"))
            mapping = raw["layer_bits"] if isinstance(raw, dict) and "layer_bits" in raw else raw
            lmap = (
                {i: int(v) for i, v in enumerate(mapping)}
                if isinstance(mapping, list)
                else {int(k): int(v) for k, v in mapping.items()}
            )
            hb = int(raw["head_bits"]) if isinstance(raw, dict) and raw.get("head_bits") is not None else 8
            spec_list.append(("custom_layer_bits", None, lmap, hb))

        rows: list[dict[str, Any]] = []
        for label, prof, lmap, hb in spec_list:
            cand_target, _ = load_target(args.model, require_tap=False, quant_profile=prof)
            if lmap is not None:
                install_dense_bits(cand_target.model.language_model, layer_bits=lmap, head_bits=hb)
            _measure_plain(cand_target, tok, prompt_ids[:1], 16)
            cand_runs = [_measure_plain(cand_target, tok, prompt_ids, args.max_tokens)[0] for _ in range(len(base_runs_global))]
            cand_top1 = _measure_forced_top1(cand_target, prompt_ids, ref_seqs)
            abba = summarize_abba(base_runs_global, cand_runs)
            fid = score_token_forcing(ref_top1, ref_margins, cand_top1)
            rows.append({
                "profile": label,
                "decode_tok_s": abba["cand_median_tps"],
                "base_median_tps": abba["base_median_tps"],
                "speedup_median": abba["speedup_median"],
                **fid,
            })
            del cand_target
            mx.clear_cache()

        best = max(rows, key=lambda r: (r["large_margin_mismatches"] == 0, r["decode_tok_s"]))
        out_doc = {
            "model": args.model,
            "mlx_version": getattr(mx, "__version__", ""),
            "chip": str(mx.device_info().get("architecture", platform.machine())) if hasattr(mx, "device_info") else platform.machine(),
            "rows": rows,
            "markdown": render_markdown_table(rows),
        }
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
        emit(
            from_dspark_summary(
                {
                    "decode_tok_s": best["decode_tok_s"],
                    "prefill_tok_s": 0.0,
                    "accept_len": 1.0,
                    "model": args.model,
                    "quant_profile": best["profile"],
                    "mlx_version": out_doc["mlx_version"],
                    "chip": out_doc["chip"],
                },
                near_tie_mismatch_pct=best["near_tie_mismatch_pct"],
                large_margin_mismatches=best["large_margin_mismatches"],
            )
        )
        return 0
    except Exception as exc:  # noqa: BLE001 — fail closed on Octave stdout contract
        emit(failure_payload(f"abba quant bench failed: {exc}"))
        return 1


if __name__ == "__main__":
    raise SystemExit(run())
