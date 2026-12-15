"""Octave Engine certification for the FlashStates compact GDN speculative-state layout.

``octave`` (kvnloo/octave: stdlib-only, ABBA interleaved benchmark, hard guards, KEEP / REJECT /
INCONCLUSIVE gate, immutable ledger) is imported lazily, only inside functions, so importing this
module never needs it. Point ``OCTAVE_REPO`` at a checkout, or have ``octave`` on ``PYTHONPATH``.

A candidate is a JSON-encoded :class:`GdnCompactParams`. ``evaluate_gdn_compact`` runs the REAL
``gdn_compact_spec`` code on a toy gated-delta model (CPU, no weights) and reports:

* guarded, judged by octave and failing closed: ``state_digest_mismatches == 0``,
  ``greedy_mismatches == 0``, ``certified == 1``, ``quality_delta >= 0``;
* the primary value (lower wins): ``spec_state_ms_per_step`` + ``export_recompute_ms`` — the
  verify-step state traffic and the prefill replay a reuse of an exported checkpoint costs.

Memory and time numbers come from a cost model over a PRODUCTION-sized state (constants below, the
Qwen3.8-27B figures quoted in ``tree_gdn``), driven by the counts the toy run really produced
(snapshots held, bytes written, tokens folded). The constants are ``guess`` placeholders, not
measurements: re-fit them with a paired warm A/B on the target machine (see CONTRIBUTING.md) before
quoting an absolute number. Relative ordering and the guard behaviour are what is tested.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import random
import statistics
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

from . import gdn_compact_spec as G

# --- production cost model (guess; see module docstring) ----------------------------------------
PROD_STATE_BYTES = 144 * 1024 * 1024        # recurrent+conv state of a 27B hybrid, per request
PROD_CONCURRENT_REQUESTS = 4
PROD_BANDWIDTH_GBPS = 400.0                 # unified-memory GB/s a state copy streams at
PROD_PREFILL_MS_PER_TOKEN = 0.9             # replaying a prompt token through the GDN stack
PROD_BLOCK_SIZE = 64                        # KV block a block-aligned checkpoint snaps to


class OctaveUnavailable(RuntimeError):
    pass


def _octave() -> Any:
    try:
        return importlib.import_module("octave")
    except ImportError:
        repo = os.environ.get("OCTAVE_REPO", "")
        if repo and os.path.isdir(repo) and repo not in sys.path:
            sys.path.insert(0, repo)
            try:
                return importlib.import_module("octave")
            except ImportError:
                pass
    raise OctaveUnavailable("octave is not importable; set OCTAVE_REPO or PYTHONPATH")


@dataclass(frozen=True)
class GdnCompactParams:
    layout: str = "legacy"              # --mamba-spec-state-layout
    draft_len: int = 4
    prefill_export: bool = False        # --mamba-prefill-export (arbitrary positions) vs block-aligned
    chunk_size: int = 16
    export_every: int = 12              # periodic export interval when prefill_export is on
    truncate_at_stop: bool = True
    unsafe_corrupt_digest: bool = False  # negative control: a silent bit-flip in the committed state

    def encode(self) -> bytes:
        return json.dumps(asdict(self), sort_keys=True).encode()

    @classmethod
    def decode(cls, blob: bytes) -> GdnCompactParams:
        d = json.loads(blob)
        if not isinstance(d, dict) or set(d) - set(cls.__dataclass_fields__):
            raise ValueError("unknown or malformed gdn compact params")
        p = cls(**d)
        if p.layout not in G.SPEC_STATE_LAYOUTS:
            raise ValueError(f"layout must be one of {G.SPEC_STATE_LAYOUTS}")
        if not (1 <= p.draft_len <= 16 and 1 <= p.chunk_size <= 512 and 1 <= p.export_every <= 4096):
            raise ValueError("draft_len/chunk_size/export_every out of range")
        return p


@lru_cache(maxsize=1)
def _model() -> G.ToyGdn:
    return G.ToyGdn(seed=3)


def _workload(seed: int, vocab: int) -> dict:
    rng = random.Random(f"gdn-compact:{seed}")
    n = rng.randrange(44, 76)
    prompt = [rng.randrange(vocab) for _ in range(n)]
    anchors = sorted(rng.sample(range(5, n), 3))          # prompt boundaries / LCP anchors, unaligned
    return {"prompt": prompt, "anchors": anchors, "max_new": 22,
            "error_rate": rng.uniform(0.03, 0.2), "stop_pick": rng.randrange(8, 20)}


@lru_cache(maxsize=512)
def evaluate_gdn_compact(params: GdnCompactParams, seed: int = 0) -> dict:
    """Run one deterministic sweep; returns ``{"value", "descriptor", "detail", "metrics"}``."""
    m = _model()
    w = _workload(seed, m.vocab)
    prompt, p = w["prompt"], params

    # -- prefill with mid-prefill exports vs a cold single pass ---------------------------------
    positions = sorted({*w["anchors"], len(prompt), *range(p.export_every, len(prompt), p.export_every)})
    if p.prefill_export:
        exp = G.MidPrefillExporter(m, p.chunk_size, positions).run(prompt)
        check = G.verify_exports(m, prompt, exp)
        served = positions
        recompute = 0
        final, exports_ok, exports_total = exp.state, check["checked"], len(positions)
        export_mismatch = check["mismatches"]
    else:                                   # block-aligned only: unaligned positions are not served
        aligned = [q for q in positions if q % PROD_BLOCK_SIZE == 0]
        exp = G.MidPrefillExporter(m, p.chunk_size, aligned).run(prompt)
        check = G.verify_exports(m, prompt, exp)
        served = positions
        recompute = G.block_aligned_recompute_tokens(positions, PROD_BLOCK_SIZE)
        final, exports_ok, exports_total = exp.state, check["checked"], len(aligned)
        export_mismatch = check["mismatches"]

    # -- speculative decode vs plain greedy -------------------------------------------------------
    last = prompt[-1]
    free_ref, _ = G.reference_decode(m, final, last, w["max_new"])
    # a stop token that first appears mid-continuation: the drafter (fed the stop-free continuation)
    # keeps proposing correct tokens PAST it, which is exactly what truncation must refuse to fold
    j = next((i for i in range(max(2, w["stop_pick"] // 2), len(free_ref))
              if free_ref[i] not in free_ref[:i]), len(free_ref) - 1)
    stop = {free_ref[j]}
    ref, ref_state = G.reference_decode(m, final, last, w["max_new"], stop)
    run = G.speculative_decode(m, final, last, w["max_new"], layout=p.layout, draft_len=p.draft_len,
                               reference=free_ref, error_rate=w["error_rate"], seed=seed,
                               stop_ids=stop,
                               truncate_at_stop=p.truncate_at_stop,
                               corrupt_final_state=p.unsafe_corrupt_digest)
    greedy_mismatches = sum(1 for a, b in zip(run.tokens, ref) if a != b) + abs(len(run.tokens) - len(ref))
    state_mismatch = int(run.state.digest() != ref_state.digest()) + export_mismatch

    # -- production-scale cost model over the counts the run produced ---------------------------
    snaps_per_step = run.state_bytes_written / max(1, run.steps) / max(1, run.state_bytes)
    # legacy writes every column's snapshot then copies one back; compact folds in one read + one write
    passes = snaps_per_step + 1 if p.layout == "legacy" else 2.0
    ms_per_step = passes * PROD_STATE_BYTES / (PROD_BANDWIDTH_GBPS * 1e9) * 1e3
    peak_mb = run.peak_state_slots * PROD_CONCURRENT_REQUESTS * PROD_STATE_BYTES / 2 ** 20
    export_ms = recompute * PROD_PREFILL_MS_PER_TOKEN / max(1, len(positions))
    metrics = {
        "state_bytes_per_request": float(run.peak_state_slots * PROD_STATE_BYTES),
        "peak_spec_vram_mb": peak_mb,
        "spec_state_ms_per_step": ms_per_step,
        "export_recompute_ms": export_ms,
        "state_digest_mismatches": float(state_mismatch),
        "greedy_mismatches": float(greedy_mismatches),
        "state_slots": float(run.peak_state_slots),
        "exports_verified": float(exports_ok),
        "forced_chunk_splits": 0.0,
        "certified": 1.0 if state_mismatch == 0 and greedy_mismatches == 0 else 0.0,
        "quality_delta": float(exports_ok - exports_total),
    }
    value = ms_per_step + export_ms
    return {"value": value, "descriptor": {"layout": p.layout, "draft_len": p.draft_len},
            "detail": f"steps={run.steps} accepted={run.accepted_drafts} served={len(served)}",
            "metrics": metrics}


def gdn_compact_constraints() -> tuple:
    o = _octave()
    return (o.ceiling("digest_mismatch", "state_digest_mismatches", 0.0, split="tier_s"),
            o.ceiling("greedy_mismatch", "greedy_mismatches", 0.0, split="tier_s"),
            o.ceiling("digest_mismatch_b", "state_digest_mismatches", 0.0),
            o.ceiling("greedy_mismatch_b", "greedy_mismatches", 0.0),
            *o.substitution_guards())


class GdnCompactTargetAdapter:
    """octave ``TargetAdapter`` over ``GdnCompactParams`` (structural: no octave base class)."""

    name = "mlxdspark_gdn_compact_spec"
    metric = "spec_state_plus_export_ms"
    lower_is_better = True

    def __init__(self) -> None:
        o = _octave()
        self._o = o
        self.axes = (o.Axis.categorical("layout"), o.Axis.numeric("draft_len", [3, 6]))
        self.constraints = gdn_compact_constraints()

    def inspect_source(self, source: bytes):
        return self._o.Inspection(source.decode("utf-8", "replace"), ())

    def build(self, source: bytes):
        try:
            return self._o.BuildResult(True, GdnCompactParams.decode(source).encode())
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            return self._o.BuildResult(False, b"", f"invalid gdn compact params: {e}")

    def _measure(self, artifact: bytes, seed: int):
        o = self._o
        try:
            r = evaluate_gdn_compact(GdnCompactParams.decode(artifact), seed)
        except (ValueError, TypeError, json.JSONDecodeError):
            return o.Measurement(False, detail="bad artifact")
        return o.Measurement(True, r["value"], r["descriptor"], r["detail"], r["metrics"])

    def eval_tier_s(self, artifact: bytes):
        return self._measure(artifact, 0)

    def eval_tier_b(self, artifact: bytes, seed: int):
        return self._measure(artifact, seed + 1)

    def descriptor(self, artifact: bytes, measurement: Any = None) -> dict:
        p = GdnCompactParams.decode(artifact)
        return {"layout": p.layout, "draft_len": p.draft_len}


def _ladder() -> tuple[list, GdnCompactParams]:
    base = GdnCompactParams()
    compact = GdnCompactParams(layout="compact")
    full = GdnCompactParams(layout="compact", prefill_export=True)
    arms = [("compact_spec_state", compact, False),
            ("compact_plus_mid_prefill_export", full, False),
            ("export_only_legacy", GdnCompactParams(prefill_export=True), False),
            ("compact_export_draft6", GdnCompactParams(layout="compact", prefill_export=True, draft_len=6), False),
            ("UNSAFE_no_stop_truncation", GdnCompactParams(layout="compact", prefill_export=True,
                                                           truncate_at_stop=False), True),
            ("UNSAFE_corrupt_state_digest", GdnCompactParams(layout="compact", prefill_export=True,
                                                             unsafe_corrupt_digest=True), True)]
    return arms, base


def run_gdn_compact_octave_certification(work_dir: str, *, n_blocks: int = 16, master_seed: int = 7) -> dict:
    """Walk the ablation ladder + two negative controls through the REAL octave engine (ABBA Tier-B,
    hard guards, atomic promotion). Writes ``<work_dir>/summary.json`` and returns it."""
    o = _octave()
    from octave.archive import FunnelConfig, holdout_seeds
    arms, base = _ladder()
    seeds = holdout_seeds(master_seed, n_blocks)

    def val(p: GdnCompactParams, s: int) -> float:
        return evaluate_gdn_compact(p, s + 1)["value"]

    def mean_val(p: GdnCompactParams) -> float:
        return statistics.fmean(val(p, s) for s in seeds)

    def shadow(champ: GdnCompactParams, cand: GdnCompactParams) -> dict:
        diffs = [(val(champ, s) - val(cand, s)) / val(champ, s) for s in seeds]
        return o.decide(diffs, seed=master_seed).to_dict()

    base_mean = mean_val(base)
    out: dict = {"adapter": GdnCompactTargetAdapter.name, "metric": GdnCompactTargetAdapter.metric,
                 "lower_is_better": True, "n_blocks": n_blocks, "master_seed": master_seed,
                 "scheme": "ABBA", "holdout_seeds": seeds}
    adapter = GdnCompactTargetAdapter()
    with o.OctaveEngine(adapter, work_dir, constraints=adapter.constraints,
                        funnel=FunnelConfig(n_blocks=n_blocks, master_seed=master_seed)) as eng:
        base_sha = eng.start(base.encode())
        out["baseline"] = {"name": "baseline_legacy_per_column_block_aligned", "sha256": base_sha,
                           "params": asdict(base), "mean_value_holdout": base_mean,
                           "metrics": evaluate_gdn_compact(base, 0)["metrics"]}
        champ, rows = base, []
        for name, p, negative in arms:
            res = eng.step(p.encode())
            ev = evaluate_gdn_compact(p, 0)
            mv = mean_val(p)
            rows.append({"name": name, "negative_control": negative, "params": asdict(p),
                         "candidate_sha256": res.candidate_sha256, "verdict": res.verdict,
                         "stage": res.stage, "promoted": res.promoted, "reason": res.reason,
                         "abba_vs_champion": res.decision, "vs_champion_shadow": shadow(champ, p),
                         "value_tier_s": ev["value"], "mean_value_holdout": mv,
                         "delta_vs_baseline_pct": 100.0 * (mv - base_mean) / base_mean,
                         "metrics": ev["metrics"]})
            if res.promoted:
                champ = p
        out["arms"] = rows
        champ_mean = mean_val(champ)
        out["champion"] = {"sha256": eng.champion_sha(), "params": asdict(_params(eng.champion_source())),
                           "sha256_matches_artifact":
                               hashlib.sha256(eng.champion_artifact()).hexdigest() == eng.champion_sha(),
                           "mean_value_holdout": champ_mean,
                           "delta_vs_baseline_pct": 100.0 * (champ_mean - base_mean) / base_mean}
        out["engine_status"] = eng.status()
        out["negative_control_receipts"] = {
            r["name"]: {"verdict": r["verdict"], "stage": r["stage"], "reason": r["reason"],
                        "promoted": r["promoted"],
                        "state_digest_mismatches": r["metrics"]["state_digest_mismatches"],
                        "greedy_mismatches": r["metrics"]["greedy_mismatches"]}
            for r in rows if r["negative_control"]}
        out["negative_controls_rejected"] = all(
            r["verdict"] == o.REJECT and not r["promoted"] for r in rows if r["negative_control"])
    os.makedirs(work_dir, exist_ok=True)
    with open(os.path.join(work_dir, "summary.json"), "w") as f:
        json.dump(out, f, indent=2, sort_keys=True, default=str)
        f.write("\n")
    return out


def _params(blob: bytes) -> GdnCompactParams:
    return GdnCompactParams.decode(blob)
