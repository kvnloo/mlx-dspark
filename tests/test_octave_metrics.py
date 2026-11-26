"""Model-free pure-stdlib tests for mlx_dspark.octave_metrics."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from mlx_dspark import octave_metrics as om


def test_octave_metrics_is_pure_stdlib_without_mlx():
    mod_path = Path(__file__).resolve().parents[1] / "src" / "mlx_dspark" / "octave_metrics.py"
    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('octave_metrics_standalone', {str(mod_path)!r}); "
        "om = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(om); "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
        "p = om.success_payload({'decode_tok_s': 80.0, 'prefill_tok_s': 465.0, "
        "'accept_len': 4.28, 'peak_rss_gb': 22.0, 'near_tie_mismatch_pct': 1.1, "
        "'large_margin_mismatches': 0, 'vram_gb': 21.5}, {'quant_profile': 'protect_gate'}); "
        "assert p['ok'] is True and abs(p['value'] - 12.5) < 1e-9"
    )
    res = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_success_payload_validates_required_finite_and_positive_fields():
    base = {
        "decode_tok_s": 100.0,
        "prefill_tok_s": 500.0,
        "accept_len": 4.2,
        "peak_rss_gb": 22.1,
        "near_tie_mismatch_pct": 1.05,
        "large_margin_mismatches": 0,
        "vram_gb": 21.8,
    }
    p = om.success_payload(base, {"model": "Inkling-2-Mini", "quant_profile": "protect_gate"})
    assert p["ok"] is True
    assert p["value"] == pytest.approx(10.0)
    assert p["descriptor"]["quant_profile"] == "protect_gate"
    assert all(isinstance(v, float) for v in p["metrics"].values())

    with pytest.raises(ValueError, match="missing metrics"):
        om.success_payload({k: v for k, v in base.items() if k != "accept_len"}, {})
    with pytest.raises(ValueError, match="non-finite"):
        om.success_payload({**base, "decode_tok_s": float("nan")}, {})
    with pytest.raises(ValueError, match="non-finite"):
        om.success_payload({**base, "large_margin_mismatches": True}, {})
    with pytest.raises(ValueError, match="decode_tok_s"):
        om.success_payload({**base, "decode_tok_s": 0.0}, {})
    with pytest.raises(ValueError, match="mismatch"):
        om.success_payload({**base, "near_tie_mismatch_pct": -0.1}, {})


def test_from_dspark_summary_and_emit():
    p = om.from_dspark_summary(
        {
            "tok_s": 83.0,
            "prompt_tps": 465.0,
            "mean_accept": 4.28,
            "roofline_ratio": 0.78,
            "model": "thinkingmachines/Inkling-2-Mini",
            "quant_profile": "loop_mixed_6_8",
        },
        near_tie_mismatch_pct=1.12,
        large_margin_mismatches=0,
        peak_rss_gb=20.4,
        vram_gb=19.8,
    )
    assert p["ok"] is True
    assert p["value"] == pytest.approx(1000.0 / 83.0)
    assert p["metrics"]["roofline_ratio"] == pytest.approx(0.78)
    assert p["descriptor"]["quant_profile"] == "loop_mixed_6_8"

    buf = io.StringIO()
    om.emit(p, out=buf)
    lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0]) == p

    fail = om.from_dspark_summary({"prompt_tps": 400.0})
    assert fail == om.failure_payload("missing decode throughput field (decode_tok_s / tok_s / gen_tps)")


def test_octave_inkling_bench_cli_dry_run_and_layer_bits_json(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "octave_inkling_bench.py"
    bits_file = tmp_path / "fisher_bits.json"
    bits_file.write_text(
        json.dumps({"layer_bits": {"0": 6, "22": 0, "23": 0}, "head_bits": 8}),
        encoding="utf-8",
    )
    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dry-run",
            "--quant-profile",
            "protect_gate",
            "--layer-bits-json",
            str(bits_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout.strip().splitlines()[-1])
    assert out["ok"] is True and out["dry_run"] is True
    assert out["descriptor"]["layer_bits"][0] == 6
    assert out["descriptor"]["layer_bits"][22:] == [0, 0]
    assert out["descriptor"]["head_bits"] == 8

    bad = subprocess.run(
        [sys.executable, str(script), "--dry-run", "--quant-profile", "does_not_exist"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2
    assert json.loads(bad.stdout.strip().splitlines()[-1])["ok"] is False


def test_inkling_quant_ab_scoring_abba_and_dry_run(tmp_path):
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts" / "inkling_quant_ab.py"
    spec = importlib.util.spec_from_file_location("inkling_quant_ab_mod", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)

    fid = mod.score_token_forcing(
        ref_top1=[1, 2, 3, 4, 5],
        ref_margins=[0.9, 0.08, 0.7, 0.05, 1.2],
        cand_top1=[1, 9, 3, 8, 7],
    )
    assert fid["positions"] == 5
    assert fid["mismatches"] == 3
    assert fid["large_margin_mismatches"] == 1
    assert fid["near_tie_mismatch_pct"] == pytest.approx(40.0)
    assert fid["margin_max"] == pytest.approx(1.2)

    abba = mod.summarize_abba([36.0, 36.2, 35.8], [46.8, 47.0, 46.6])
    assert abba["pairs"] == 3
    assert abba["speedup_median"] > 1.29

    md = mod.render_markdown_table([
        {
            "profile": "protect_gate",
            "decode_tok_s": 46.8,
            "speedup_median": 1.30,
            "mismatch_pct": 1.10,
            "large_margin_mismatches": 0,
        },
        {
            "profile": "loop_mixed_4_8",
            "decode_tok_s": 51.0,
            "speedup_median": 1.42,
            "mismatch_pct": 2.10,
            "large_margin_mismatches": 2,
        },
    ])
    assert "| `protect_gate` |" in md and "| PASS |" in md
    assert "| `loop_mixed_4_8` |" in md and "| FAIL |" in md

    bits_file = tmp_path / "bits.json"
    bits_file.write_text(json.dumps({"layer_bits": [8] * 22 + [0, 0], "head_bits": 8}), encoding="utf-8")
    res = subprocess.run(
        [sys.executable, str(script), "--dry-run", "--profiles", "uniform8", "protect_gate", "--layer-bits-json", str(bits_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout.strip().splitlines()[-1])
    assert out["ok"] is True and len(out["plans"]) == 3
