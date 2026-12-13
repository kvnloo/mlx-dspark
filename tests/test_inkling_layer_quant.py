"""Model-free tests for Inkling 2 layer-aware dense quantization profiles."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest
from test_inkling_fused import _tiny_bf16_model, _walk

from mlx_dspark import inkling_fused as F
from mlx_dspark import inkling_kernels as K
from mlx_dspark.target import Target


def test_resolve_dense_bit_plan_inkling2_mini_24_layers():
    u_layers, u_head, u_tag = K.resolve_dense_bit_plan(24, bits=8)
    assert u_layers == (8,) * 24 and u_head == 8 and u_tag == "uniform8"

    pg_layers, pg_head, pg_tag = K.resolve_dense_bit_plan(24, quant_profile="protect_gate")
    assert pg_layers[:22] == (8,) * 22
    assert pg_layers[22:] == (0, 0)
    assert pg_head == 8 and pg_tag == "protect_gate"

    c6_layers, c6_head, c6_tag = K.resolve_dense_bit_plan(24, quant_profile="core_6_outer_8")
    assert c6_layers[0:6] == (8,) * 6
    assert c6_layers[6:18] == (6,) * 12
    assert c6_layers[18:24] == (8,) * 6
    assert c6_head == 8 and c6_tag == "core_6_outer_8"

    m6_layers, m6_head, m6_tag = K.resolve_dense_bit_plan(24, quant_profile="loop_mixed_6_8")
    assert m6_layers[0:6] == (6,) * 6
    assert m6_layers[6:18] == (8,) * 12
    assert m6_layers[18:22] == (6,) * 4
    assert m6_layers[22:24] == (0, 0)
    assert m6_head == 8 and m6_tag == "loop_mixed_6_8"

    m4_layers, m4_head, m4_tag = K.resolve_dense_bit_plan(24, quant_profile="loop_mixed_4_8")
    assert m4_layers[0:6] == (4,) * 6
    assert m4_layers[6:18] == (8,) * 12
    assert m4_layers[18:22] == (4,) * 4
    assert m4_layers[22:24] == (0, 0)
    assert m4_head == 8 and m4_tag == "loop_mixed_4_8"

    # Explicit overrides and validation guards
    ov_layers, ov_head, ov_tag = K.resolve_dense_bit_plan(
        24, quant_profile="protect_gate", layer_bits={0: 6, 21: 0}, head_bits=0
    )
    assert ov_layers[0] == 6 and ov_layers[21] == 0 and ov_layers[22] == 0 and ov_layers[10] == 8
    assert ov_head == 0 and ov_tag == "protect_gate+custom"

    with pytest.raises(ValueError, match="4-bit"):
        K.resolve_dense_bit_plan(24, bits=4)
    with pytest.raises(ValueError, match="unknown quant_profile"):
        K.resolve_dense_bit_plan(24, quant_profile="nonexistent")
    with pytest.raises(ValueError, match="out of range"):
        K.resolve_dense_bit_plan(24, layer_bits={24: 8})
    with pytest.raises(ValueError, match="head_bits"):
        K.resolve_dense_bit_plan(24, quant_profile="protect_gate", head_bits=4)


@pytest.mark.parametrize(
    ("profile", "expected_layers"),
    [
        ("protect_gate", [8, 8, 8, 8, 0, 0]),
        ("loop_mixed_6_8", [6, 6, 8, 8, 0, 0]),
        ("loop_mixed_4_8", [4, 4, 8, 8, 0, 0]),
    ],
)
def test_install_dense_bits_profiles_and_fused_exact_equivalence(profile, expected_layers):
    model = _tiny_bf16_model()
    lm = model.language_model
    n_expected = sum(len(K.DENSE_PROJECTIONS) for b in expected_layers if b > 0) + 1

    assert K.install_dense_bits(lm, quant_profile=profile) == n_expected
    # Idempotent on exact same profile; fails closed on conflicting profile
    assert K.install_dense_bits(lm, quant_profile=profile) == 0
    with pytest.raises(ValueError, match="already quantized"):
        K.install_dense_bits(lm, quant_profile="uniform8")

    pol = K.dense_policy(lm)
    assert pol is not None
    assert pol["tag"] == profile
    assert pol["layer_bits"] == expected_layers
    assert pol["head_bits"] == 8

    for layer, expected_b in zip(lm.model.layers, expected_layers):
        attn = layer.self_attn
        for name in K.DENSE_PROJECTIONS:
            mod = getattr(attn, name)
            if expected_b == 0:
                assert type(mod) is nn.Linear
            else:
                assert isinstance(mod, nn.QuantizedLinear) and mod.bits == expected_b
        assert type(attn.r_proj) is nn.Linear

    assert type(lm.lm_head) is nn.Linear
    assert isinstance(K.dense_head(lm), nn.QuantizedLinear) and K.dense_head(lm).bits == 8

    # All exact fused kernels remain bit-identical under mixed per-layer quantization on Metal
    # (MLX's CPU GatherMM for Inkling's bf16 MoE experts supports float32 only, so full forward
    # runs on GPU while the quantized head path is verified on both devices).
    if mx.metal.is_available() and mx.default_device() == mx.gpu:
        F.install(lm, enabled=False)
        ref, ref_states = _walk(lm, None)
        got, got_states = _walk(lm, F.EXACT_KINDS)
        assert all(bool(mx.array_equal(a, b)) for a, b in zip(got, ref))
        assert all(bool(mx.array_equal(a, b)) for a, b in zip(got_states, ref_states))
    else:
        h = mx.zeros((1, 4, lm.config.hidden_size), dtype=mx.bfloat16)
        logits = lm._logits_from_norm(h)
        mx.eval(logits)
        assert logits.dtype == mx.float32 and logits.shape == (1, 4, lm.config.unpadded_vocab_size)


def test_install_dense_bits_head_zero_and_six_bit_head():
    lm_bf16_head = _tiny_bf16_model().language_model
    n = K.install_dense_bits(lm_bf16_head, quant_profile="protect_gate", head_bits=0)
    assert n == 4 * len(K.DENSE_PROJECTIONS)
    assert K.dense_head(lm_bf16_head) is None
    assert K.dense_policy(lm_bf16_head)["head_bits"] == 0

    lm_q6_head = _tiny_bf16_model().language_model
    n6 = K.install_dense_bits(lm_q6_head, quant_profile="protect_gate", head_bits=6)
    assert n6 == 4 * len(K.DENSE_PROJECTIONS) + 1
    assert K.dense_head(lm_q6_head).bits == 6
    assert lm_q6_head.__dict__[K._DENSE_HEAD_KERNEL] is False
    h = mx.zeros((1, 4, lm_q6_head.config.hidden_size), dtype=mx.bfloat16)
    out = lm_q6_head._logits_from_norm(h)
    mx.eval(out)
    assert out.dtype == mx.float32 and out.shape == (1, 4, 60)


def test_target_threads_quant_profile_env_and_calibration_tag(monkeypatch):
    class _Tok:
        eos_token_id = 0

    monkeypatch.setenv("MLX_DSPARK_INKLING_FUSED", "0")
    monkeypatch.setenv("MLX_DSPARK_INKLING_QUANT_PROFILE", "loop_mixed_6_8")
    t = Target(_tiny_bf16_model(), _Tok())
    assert t.quant_profile == "loop_mixed_6_8"
    assert t.target_bits == 8
    assert "|qp=loop_mixed_6_8" in t.calibration_tag

    # Uniform target_bits=8 without profile preserves legacy |tb8 tag
    monkeypatch.delenv("MLX_DSPARK_INKLING_QUANT_PROFILE", raising=False)
    t_u8 = Target(_tiny_bf16_model(), _Tok(), target_bits=8)
    assert t_u8.quant_profile == "uniform8"
    assert "|tb8" in t_u8.calibration_tag
    assert "|qp=" not in t_u8.calibration_tag
