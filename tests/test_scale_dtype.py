"""scale_dtype: quantized scales / biases in another float dtype than the activations
(the fp16-scales-under-bf16 cliff found by itsthecsguy/loopy). Model-free, tiny shapes."""

import io

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_dspark import scale_dtype

GS, BITS = 64, 4


class Tiny(nn.Module):
    def __init__(self, scale_dtype_=None):
        super().__init__()
        mx.random.seed(0)
        self.embed_tokens = nn.Embedding(32, 128)
        self.embed_tokens.weight = self.embed_tokens.weight.astype(mx.bfloat16)
        lin = nn.Linear(128, 64, bias=False)
        lin.weight = lin.weight.astype(mx.bfloat16)
        self.proj = nn.QuantizedLinear.from_linear(lin, group_size=GS, bits=BITS)
        if scale_dtype_ is not None:
            self.proj.scales = self.proj.scales.astype(scale_dtype_)
            self.proj.biases = self.proj.biases.astype(scale_dtype_)
        mx.eval(self.parameters())


def _qmm(x, q):
    return mx.quantized_matmul(x, q.weight, q.scales, q.biases, transpose=True,
                               group_size=q.group_size, bits=q.bits)


def test_consistent_checkpoint_has_no_cliff():
    m = Tiny()
    assert m.proj.scales.dtype == mx.bfloat16
    r = scale_dtype.scan(m)
    assert r["activation_dtype"] == "bfloat16"
    assert r["quantized"] == 1 and r["scales"] == {"bfloat16": 1}
    assert r["mismatched"] == 0 and r["paths"] == [] and r["cliff"] is False


def test_fp16_scales_under_bf16_activations_is_the_cliff():
    m = Tiny(mx.float16)
    r = scale_dtype.scan(m)
    assert r["cliff"] is True and r["lossy"] is True
    assert r["paths"] == ["proj"] and r["mismatched"] == 1
    assert r["scales"] == {"float16": 1} and r["biases"] == {"float16": 1}
    # an explicit activation dtype overrides the embedding's
    assert scale_dtype.scan(m, act_dtype=mx.float16)["cliff"] is False


def test_unify_restores_the_bf16_kernel_and_rounds_exactly_like_a_cast():
    m = Tiny(mx.float16)
    x = mx.random.normal((1, 128)).astype(mx.bfloat16)
    # the mechanism: bf16 x with fp16 scales promotes the whole matmul to float32
    assert _qmm(x, m.proj).dtype == mx.float32
    s16, b16 = m.proj.scales, m.proj.biases
    assert scale_dtype.unify(m) == 1
    assert m.proj.scales.dtype == mx.bfloat16 and m.proj.biases.dtype == mx.bfloat16
    assert _qmm(x, m.proj).dtype == mx.bfloat16
    want = mx.dequantize(m.proj.weight, s16.astype(mx.bfloat16), b16.astype(mx.bfloat16),
                         group_size=GS, bits=BITS)
    got = mx.dequantize(m.proj.weight, m.proj.scales, m.proj.biases, group_size=GS, bits=BITS)
    assert mx.array_equal(got, want)
    assert scale_dtype.scan(m)["cliff"] is False
    assert scale_dtype.unify(m) == 0                  # idempotent


def test_flagged_module_keeps_its_scale_dtype():
    m = Tiny(mx.float32)
    m.proj._mlx_dspark_keep_scale_dtype = True        # like Inkling's fp32 head copies
    r = scale_dtype.scan(m)
    assert r["quantized"] == 0 and r["cliff"] is False
    assert scale_dtype.unify(m) == 0 and m.proj.scales.dtype == mx.float32


@pytest.mark.parametrize("mode", ["mxfp8", "nvfp4"])
def test_uint8_scale_modes_are_ignored(mode):
    m = Tiny()
    try:
        m.proj = nn.QuantizedLinear(128, 64, bias=False, mode=mode)
    except (ValueError, TypeError) as e:
        pytest.skip(f"{mode} not in this mlx: {e}")
    assert m.proj.scales.dtype == mx.uint8
    r = scale_dtype.scan(m)
    assert r["quantized"] == 0 and r["cliff"] is False
    assert scale_dtype.unify(m) == 0


def test_activation_dtype_comes_from_the_largest_embedding():
    m = Tiny()
    m.pos = nn.Embedding(4, 128)                      # small float32 table: not the token stream
    assert scale_dtype.activation_dtype(m) == mx.bfloat16
    q = Tiny()
    q.embed_tokens = nn.QuantizedEmbedding.from_embedding(q.embed_tokens, group_size=GS,
                                                          bits=BITS)
    assert q.embed_tokens.scales.dtype == mx.bfloat16
    assert scale_dtype.activation_dtype(q) == mx.bfloat16
    assert scale_dtype.scan(q)["quantized"] == 2       # the packed embedding is counted too


def test_check_at_load_warns_by_default_and_changes_nothing(monkeypatch):
    monkeypatch.delenv(scale_dtype.ENV, raising=False)
    m = Tiny(mx.float16)
    out = io.StringIO()
    r = scale_dtype.check_at_load(m, "some/ckpt", stream=out)
    assert r["cliff"] is True and r["unified"] == 0
    assert m.proj.scales.dtype == mx.float16
    note = out.getvalue()
    assert "some/ckpt" in note and scale_dtype.ENV in note and "proj" in note


def test_check_at_load_is_silent_on_a_consistent_model(monkeypatch):
    monkeypatch.setenv(scale_dtype.ENV, "1")
    m = Tiny()
    before = m.proj.scales
    out = io.StringIO()
    r = scale_dtype.check_at_load(m, stream=out)
    assert r["cliff"] is False and r["unified"] == 0 and out.getvalue() == ""
    assert m.proj.scales is before


def test_check_at_load_unifies_with_the_env(monkeypatch):
    monkeypatch.setenv(scale_dtype.ENV, "1")
    m = Tiny(mx.float16)
    out = io.StringIO()
    r = scale_dtype.check_at_load(m, stream=out)
    assert r["unified"] == 1 and m.proj.scales.dtype == mx.bfloat16
    assert "cast 1" in out.getvalue()


def test_load_target_calls_the_check():
    import inspect

    from mlx_dspark import load

    src = inspect.getsource(load.load_target)
    assert "check_at_load(model" in src
    assert src.index("check_at_load(model") < src.index("target = Target(")
