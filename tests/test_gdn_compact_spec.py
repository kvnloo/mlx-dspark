"""FlashStates compact speculative state + mid-prefill export for hybrid GDN caches: bit-exact
state parity, the (1 + K)x memory cut, the stop-truncation guard, and the octave certification.
Model-free (a toy gated-delta stack on the CPU stream); octave tests need OCTAVE_REPO."""
import os
import random

import mlx.core as mx
import pytest

from mlx_dspark import gdn_compact_spec as G
from mlx_dspark import octave_gdn_spec as O


@pytest.fixture(scope="module")
def model():
    return G.ToyGdn(seed=3)


def _prompt(n, seed=0, vocab=61):
    r = random.Random(seed)
    return [r.randrange(vocab) for _ in range(n)]


def _setup(model, n=45, seed=1, max_new=22):
    prompt = _prompt(n, seed)
    state = model.fold(model.init_state(), prompt)
    free, _ = G.reference_decode(model, state, prompt[-1], max_new)
    return prompt, state, free


def _stop_midrun(free, lo=3):
    j = next(i for i in range(lo, len(free)) if free[i] not in free[:i])
    return {free[j]}


# ----------------------------------------------------------------------------- mid-prefill export
@pytest.mark.parametrize("chunk", [1, 7, 16, 64])
def test_mid_prefill_export_is_bit_exact_vs_cold_prefill(model, chunk):
    prompt = _prompt(50)
    positions = [3, 13, 16, 29, 50]            # unaligned, on a chunk edge, and the prompt end
    res = G.MidPrefillExporter(model, chunk, positions).run(prompt)
    assert sorted(res.checkpoints) == positions
    assert res.forced_splits == 0
    assert res.chunks == -(-len(prompt) // chunk)       # chunks keep their natural size
    check = G.verify_exports(model, prompt, res)
    assert check["mismatches"] == 0 and check["checked"] == len(positions)
    for p, ck in res.checkpoints.items():
        assert ck.num_tokens == p
        assert ck.digest() == model.fold(model.init_state(), prompt[:p]).digest()


def test_exported_checkpoint_resumes_to_the_cold_final_state(model):
    prompt = _prompt(40)
    res = G.MidPrefillExporter(model, 16, [23]).run(prompt)
    resumed = G.MidPrefillExporter(model, 16).run(prompt[23:], init=res.checkpoints[23])
    cold = model.fold(model.init_state(), prompt)
    assert resumed.state.digest() == cold.digest()


def test_export_rejects_positions_outside_the_stream(model):
    with pytest.raises(ValueError):
        G.MidPrefillExporter(model, 8, [0]).run(_prompt(10))
    with pytest.raises(ValueError):
        G.MidPrefillExporter(model, 8, [11]).run(_prompt(10))


def test_block_aligned_scheme_replays_the_tokens_past_the_last_block():
    assert G.block_aligned_recompute_tokens([5, 64, 70, 130], 64) == 5 + 0 + 6 + 2


# ------------------------------------------------------------------------ speculative layouts
@pytest.mark.parametrize("layout", G.SPEC_STATE_LAYOUTS)
@pytest.mark.parametrize("k", [1, 4, 7])
def test_both_layouts_match_plain_greedy_tokens_and_state(model, layout, k):
    prompt, state, free = _setup(model)
    stop = _stop_midrun(free)
    ref, ref_state = G.reference_decode(model, state, prompt[-1], 22, stop)
    run = G.speculative_decode(model, state, prompt[-1], 22, layout=layout, draft_len=k,
                               reference=free, error_rate=0.1, seed=3, stop_ids=stop)
    assert run.tokens == ref
    assert run.state.digest() == ref_state.digest()
    assert run.state.num_tokens == ref_state.num_tokens


@pytest.mark.parametrize("k", [2, 4, 8])
def test_compact_layout_holds_one_slot_where_legacy_holds_one_plus_k(model, k):
    prompt, state, free = _setup(model)
    kw = {"draft_len": k, "reference": free, "error_rate": 0.05, "seed": 2}
    legacy = G.speculative_decode(model, state, prompt[-1], 22, layout="legacy", **kw)
    compact = G.speculative_decode(model, state, prompt[-1], 22, layout="compact", **kw)
    assert compact.peak_state_slots == 1
    assert legacy.peak_state_slots == 1 + 1 + k          # base + one snapshot per verify column
    assert legacy.peak_state_slots * compact.state_bytes // compact.peak_state_slots \
        == (2 + k) * state.nbytes
    assert compact.state_bytes_written == compact.steps * state.nbytes
    assert legacy.state_bytes_written > compact.state_bytes_written
    assert compact.tokens == legacy.tokens


def test_stop_truncation_keeps_tokens_past_the_stop_out_of_the_state(model):
    prompt, state, free = _setup(model)
    stop = _stop_midrun(free, lo=3)
    ref, ref_state = G.reference_decode(model, state, prompt[-1], 22, stop)
    kw = {"layout": "compact", "draft_len": 8, "reference": free, "error_rate": 0.0, "seed": 0, "stop_ids": stop}
    safe = G.speculative_decode(model, state, prompt[-1], 22, **kw)
    unsafe = G.speculative_decode(model, state, prompt[-1], 22, truncate_at_stop=False, **kw)
    assert safe.state.digest() == ref_state.digest()
    assert unsafe.tokens == ref                           # the client still sees the right tokens
    assert unsafe.state.digest() != ref_state.digest()    # but the state swallowed the junk
    assert unsafe.state.num_tokens > ref_state.num_tokens


def test_truncate_acceptance_at_stop_cuts_after_the_stop_and_at_the_budget():
    assert G.truncate_acceptance_at_stop([5, 6, 7, 8], {7}) == [5, 6, 7]
    assert G.truncate_acceptance_at_stop([5, 6, 7, 8], {9}) == [5, 6, 7, 8]
    assert G.truncate_acceptance_at_stop([5, 6, 7, 8], {7}, budget=2) == [5, 6]
    assert G.truncate_acceptance_at_stop([5, 6], (), budget=0) == []


def test_exact_state_invariant_fails_closed():
    G.ExactState(12, 10, 5, 2).check()
    for bad in (G.ExactState(13, 10, 5, 2), G.ExactState(16, 10, 5, 6), G.ExactState(9, 10, 5, -1)):
        with pytest.raises(G.SpecStateError):
            bad.check()


def test_manager_tracks_exact_state_across_steps_and_refuses_a_second_slot(model):
    mgr = G.CompactSpecStateManager(model)
    s0 = model.fold(model.init_state(), _prompt(12))
    slot = mgr.open("a", s0)
    with pytest.raises(G.SpecStateError):
        mgr.open("a", s0)
    preds = mgr.verify("a", 3, [4, 5, 6])
    assert (slot.exact.step_start, slot.exact.step_len, slot.exact.column) == (12, 4, 0)
    out = mgr.fold_accepted("a", [3, 4], preds[:2])
    assert out.consumed == 2 and slot.base.num_tokens == 14 and slot.exact.num_tokens == 14
    assert mgr.state_slots("a") == 1
    assert mgr.close("a").digest() == model.fold(s0, [3, 4]).digest()
    assert mgr.state_slots("a") == 0


def test_manager_refuses_to_fold_more_than_the_verify_step_covered(model):
    mgr = G.CompactSpecStateManager(model)
    mgr.open("a", model.init_state())
    mgr.verify("a", 1, [2])
    with pytest.raises(G.SpecStateError):
        mgr.fold_accepted("a", [1, 2, 3, 4], [9, 9, 9, 9])


# --------------------------------------------------------------------------- config + cache glue
def test_config_parsing_and_positions():
    c = G.MambaSpecConfig.parse("compact", "prompt, anchors, every:32")
    assert c.spec_state_layout == "compact"
    assert c.positions(80, anchors=[7, 55, 500]) == [7, 32, 55, 64, 80]
    assert G.MambaSpecConfig.parse().prefill_export == ()
    for bad in (("ring", ""), ("compact", "every:0"), ("compact", "nope")):
        with pytest.raises(ValueError):
            G.MambaSpecConfig.parse(*bad)


class _Conv:
    def __init__(self, arrs):
        self.state = arrs


class _KV:
    keys = mx.zeros((1, 1, 2, 2))
    state = (keys, keys)


class _Entry:
    def __init__(self, conv):
        self.caches = (_KV(), conv)


def test_inkling_cache_helpers_snapshot_only_the_recurrent_half_and_restore_exactly():
    from mlx_dspark import inkling_cache as C

    entries = [_Entry(_Conv([mx.arange(6.0).reshape(2, 3), mx.ones((2,))])) for _ in range(2)]
    ck = C.export_checkpoint(entries, num_tokens=17)
    assert len(ck.parts) == 2 and all(j == 1 for _, j, _ in ck.parts) and ck.num_tokens == 17
    for e in entries:                                    # keep decoding: the live state moves on
        e.caches[1].state = [mx.zeros((2, 3)), mx.zeros((2,))]
    G.restore_recurrent_caches(entries, ck)
    for e in entries:
        a, b = e.caches[1].state
        assert bool(mx.array_equal(a, mx.arange(6.0).reshape(2, 3))) and bool(mx.array_equal(b, mx.ones((2,))))


def test_inkling_cache_fold_helper_delegates_to_the_manager(model):
    from mlx_dspark import inkling_cache as C

    mgr = G.CompactSpecStateManager(model)
    s0 = model.fold(model.init_state(), _prompt(6))
    mgr.open("r", s0)
    preds = mgr.verify("r", 2, [3])
    out = C.fold_accepted_state(mgr, "r", [2, 3], preds, stop_ids=(), budget=None)
    assert out.consumed == 2


def test_params_roundtrip_and_reject_unknown_fields():
    assert O.GdnCompactParams.decode(O.GdnCompactParams().encode()) == O.GdnCompactParams()
    with pytest.raises(ValueError):
        O.GdnCompactParams.decode(b'{"layout": "ring"}')
    with pytest.raises(ValueError):
        O.GdnCompactParams.decode(b'{"nope": 1}')


# --------------------------------------------------------------------------- the cost evaluator
def test_evaluator_shows_the_memory_and_traffic_cut_with_zero_mismatches():
    legacy = O.evaluate_gdn_compact(O.GdnCompactParams(), 4)["metrics"]
    compact = O.evaluate_gdn_compact(O.GdnCompactParams(layout="compact", prefill_export=True), 4)["metrics"]
    for m in (legacy, compact):
        assert m["state_digest_mismatches"] == 0 and m["greedy_mismatches"] == 0 and m["certified"] == 1
    assert legacy["state_bytes_per_request"] == (2 + 4) * compact["state_bytes_per_request"]
    assert compact["peak_spec_vram_mb"] < legacy["peak_spec_vram_mb"]
    assert compact["spec_state_ms_per_step"] < legacy["spec_state_ms_per_step"]
    assert compact["export_recompute_ms"] == 0 < legacy["export_recompute_ms"]


def test_evaluator_negative_controls_trip_the_digest_guards():
    bad = O.evaluate_gdn_compact(O.GdnCompactParams(layout="compact", unsafe_corrupt_digest=True), 4)
    assert bad["metrics"]["state_digest_mismatches"] >= 1 and bad["metrics"]["certified"] == 0
    seen = [O.evaluate_gdn_compact(O.GdnCompactParams(layout="compact", truncate_at_stop=False), s)
            ["metrics"]["state_digest_mismatches"] for s in range(2, 10)]
    assert max(seen) >= 1


# ------------------------------------------------------------------------------ real octave
needs_octave = pytest.mark.skipif(
    not (os.environ.get("OCTAVE_REPO") and os.path.isdir(os.environ["OCTAVE_REPO"])),
    reason="OCTAVE_REPO not set")


@needs_octave
def test_octave_certification_keeps_compact_and_rejects_both_negative_controls(tmp_path):
    out = O.run_gdn_compact_octave_certification(str(tmp_path / "w"), n_blocks=12, master_seed=7)
    verdicts = {a["name"]: (a["verdict"], a["promoted"]) for a in out["arms"]}
    assert verdicts["compact_spec_state"] == ("KEEP", True)
    assert verdicts["compact_plus_mid_prefill_export"] == ("KEEP", True)
    for name in ("UNSAFE_no_stop_truncation", "UNSAFE_corrupt_state_digest"):
        assert verdicts[name] == ("REJECT", False)
    assert out["negative_controls_rejected"] is True
    assert out["champion"]["sha256_matches_artifact"] is True
    assert out["champion"]["params"]["layout"] == "compact"
    assert out["champion"]["delta_vs_baseline_pct"] < -50
    for f in ("summary.json", "decision.tsv", "evidence.db"):
        assert (tmp_path / "w" / f).exists()
