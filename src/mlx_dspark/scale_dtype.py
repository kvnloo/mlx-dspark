"""Quantized scales / biases stored in a different float dtype than the activations.

MLX's affine quantized matmuls (``mx.quantized_matmul``, ``mx.gather_qmm``) promote ``x``,
``scales`` and ``biases`` to one result type. A checkpoint whose scales and biases are float16
while the model runs in bfloat16 (or the reverse) therefore leaves the fast same-dtype kernels:
bf16 with fp16 promotes to float32, so every projection runs the float32 kernel and returns
float32. Credit: the finding and its measurement are from itsthecsguy/loopy (MIT / Apache-2.0),
``scripts/inkling2_base_mlx/README.md``, "Fast MLX runner": on an Inkling-2-Mini-Base-3bit MLX
build with float16 expert scales/biases and bfloat16 activations, ``gather_qmm`` took 95.5 ms
per 48 MoE visits, 8.3 ms after the scales and biases were re-stored as bfloat16. No loopy code
is included.

mlx-dspark's own builders keep one dtype (``hadamard_pack`` casts every float tensor to the
pack's dtype; Inkling's experts carry uint8 NVFP4 / MXFP8 scales), so this guards third-party
MLX checkpoints. :func:`scan` reads attributes only (no evaluation); :func:`unify` casts the
mismatching scales / biases to the activation dtype and is opt-in, because fp16 -> bf16 drops
mantissa bits and changes the model's numbers (the checkpoint's own weights stop being the ones
served). :func:`check_at_load` is what ``load.load_target`` calls: it warns by default and
unifies only with ``MLX_DSPARK_UNIFY_SCALE_DTYPE=1``, so a consistent checkpoint loads unchanged.

Skipped on purpose: uint8 scales (NVFP4 / MXFP8 / MXFP4), non-affine modes, and any module
flagged with ``_mlx_dspark_keep_scale_dtype`` — the 8-bit head copies Inkling's drafting and
``--target-bits 8`` build keep float32 scales by design (the ``head_q8_f32`` kernel reads them).
"""

from __future__ import annotations

import os
import sys

import mlx.core as mx

KEEP_ATTR = "_mlx_dspark_keep_scale_dtype"
ENV = "MLX_DSPARK_UNIFY_SCALE_DTYPE"
MAX_PATHS = 16                      # mismatching module paths reported by scan()
_FLOATS = (mx.float16, mx.bfloat16, mx.float32)


def _array(module, name: str):
    v = module.get(name) if isinstance(module, dict) else None
    return v if isinstance(v, mx.array) else None


def _is_float(a) -> bool:
    return a is not None and a.dtype in _FLOATS


def _quantized_affine(module) -> bool:
    """A packed affine-quantized module: uint32 ``weight`` with float ``scales`` (NVFP4 / MXFP8
    carry uint8 scales and are left out), mode affine or not stated."""
    if getattr(module, KEEP_ATTR, False):
        return False
    if getattr(module, "mode", "affine") not in ("affine", None):
        return False
    w, s = _array(module, "weight"), _array(module, "scales")
    return w is not None and w.dtype == mx.uint32 and _is_float(s)


def activation_dtype(model):
    """The dtype the token embedding emits (the residual stream's dtype): the largest-vocabulary
    module whose class name ends in ``Embedding`` — its float scales' dtype when it is packed
    (``nn.QuantizedEmbedding``, ``hadamard_pack.HadamardEmbedding``), else its weight's dtype.
    None when there is no such module."""
    best, rows = None, -1
    for _, m in model.named_modules():
        if not type(m).__name__.endswith("Embedding"):
            continue
        w, s = _array(m, "weight"), _array(m, "scales")
        if w is None:
            continue
        dt = s.dtype if _is_float(s) else (w.dtype if w.dtype in _FLOATS else None)
        if dt is not None and int(w.shape[0]) > rows:
            best, rows = dt, int(w.shape[0])
    return best


def _name(dt) -> str:
    return str(dt).rsplit(".", 1)[-1]


def scan(model, act_dtype=None) -> dict:
    """Count the float scale / bias dtypes of the model's affine-quantized modules against the
    activation dtype (``act_dtype`` or :func:`activation_dtype`). Attribute reads only.

    Returns ``{"activation_dtype", "quantized", "scales", "biases", "mismatched",
    "paths", "cliff", "lossy"}``: dtype counts by name, the number of modules whose scales or
    biases differ from the activation dtype, the first :data:`MAX_PATHS` of their paths, whether
    any differ (``cliff``), and whether casting them would lose precision (``lossy``; only
    upcasts to float32 are exact)."""
    act = act_dtype if act_dtype is not None else activation_dtype(model)
    scales: dict[str, int] = {}
    biases: dict[str, int] = {}
    paths: list[str] = []
    quantized = mismatched = 0
    lossy = False
    for path, m in model.named_modules():
        if not _quantized_affine(m):
            continue
        quantized += 1
        s, b = _array(m, "scales"), _array(m, "biases")
        scales[_name(s.dtype)] = scales.get(_name(s.dtype), 0) + 1
        if _is_float(b):
            biases[_name(b.dtype)] = biases.get(_name(b.dtype), 0) + 1
        if act is None:
            continue
        off = [a.dtype for a in (s, b) if _is_float(a) and a.dtype != act]
        if off:
            mismatched += 1
            lossy = lossy or act != mx.float32
            if len(paths) < MAX_PATHS:
                paths.append(path)
    return {
        "activation_dtype": _name(act) if act is not None else None,
        "quantized": quantized,
        "scales": scales,
        "biases": biases,
        "mismatched": mismatched,
        "paths": paths,
        "cliff": mismatched > 0,
        "lossy": lossy,
    }


def unify(model, dtype=None) -> int:
    """Cast the float scales / biases of every affine-quantized module that differs from
    ``dtype`` (default: :func:`activation_dtype`) to it, in place. Returns the number of modules
    changed. Opt-in: fp16 <-> bf16 rounds the stored values, so the served weights change."""
    act = dtype if dtype is not None else activation_dtype(model)
    if act is None:
        return 0
    changed = 0
    for _, m in model.named_modules():
        if not _quantized_affine(m):
            continue
        cast = []
        for name in ("scales", "biases"):
            a = _array(m, name)
            if _is_float(a) and a.dtype != act:
                m[name] = a.astype(act)
                cast.append(m[name])
        if cast:
            mx.eval(cast)
            changed += 1
    return changed


def unify_requested() -> bool:
    return os.environ.get(ENV, "").strip() == "1"


def check_at_load(model, label: str = "", *, unify_scales: bool | None = None,
                  stream=None) -> dict:
    """:func:`scan` the freshly loaded ``model``; on a mismatch print one note to stderr (which
    modules, what it costs, how to opt in), or with ``unify_scales`` (default: ``ENV`` == 1)
    cast them and say so. Returns the scan, plus ``"unified"`` (modules changed)."""
    report = scan(model)
    report["unified"] = 0
    if not report["cliff"]:
        return report
    stream = stream if stream is not None else sys.stderr
    want = unify_requested() if unify_scales is None else unify_scales
    where = f"{label}: " if label else ""
    found = (f"{report['mismatched']} of {report['quantized']} quantized modules store "
             f"scales/biases as {report['scales']} / {report['biases']} while the model runs in "
             f"{report['activation_dtype']} (e.g. {', '.join(report['paths'][:3])})")
    if want:
        report["unified"] = unify(model)
        print(f"[mlx-dspark] {where}{found}; cast {report['unified']} of them to "
              f"{report['activation_dtype']} ({ENV}=1"
              f"{', rounds the stored values' if report['lossy'] else ''}).", file=stream)
    else:
        print(f"[mlx-dspark] {where}{found}. MLX's quantized matmuls then promote to float32 and "
              f"leave their fast kernels (itsthecsguy/loopy measured an MoE expert path at "
              f"95.5 ms vs 8.3 ms with matching dtypes). "
              f"{ENV}=1 casts them at load"
              f"{' (rounds the stored values)' if report['lossy'] else ''}; or re-store the "
              f"checkpoint with matching dtypes.", file=stream)
    return report
