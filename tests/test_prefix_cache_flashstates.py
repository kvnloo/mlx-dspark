"""Model-free tests for the FlashStates / EvolvingInfra additions to ``PrefixCache`` (unit-GDS
eviction, 3-tier leaf-last protection, exact ``PrefillCostModel``, agent-aware compaction and
finished-subagent eviction) and the octave certification bridge. No weights are ever loaded:
layer caches are the stubs from ``octave_prefix``. The Octave tests need a checkout and skip
cleanly without ``OCTAVE_REPO``."""

from __future__ import annotations

import json
import os
import random

import pytest

from mlx_dspark import octave_prefix as op
from mlx_dspark.prefix_cache import PrefillCostModel, PrefixCache

_DEAD, _INNER, _LEAF = 0, 1, 2


def _toks(seed, n):
    r = random.Random(seed)
    return [r.randrange(1, 50000) for _ in range(n)]


def _serve(pc, sid, prompt, clk=None):
    """acquire -> prefill the miss -> checkpoint, like one engine request. Returns reuse."""
    cache, _ctx, reuse = pc.acquire(prompt, session_id=sid)
    stable = len(prompt) - 2
    op._advance(cache, prompt, stable)
    pc.checkpoint(cache, None, stable, prompt, session_id=sid)
    return reuse


def _pc(clock=None, **kw):
    kw.setdefault("slots", 4)
    kw.setdefault("max_ram_bytes", 0)
    return PrefixCache(op._make_cache, None, min_reuse=16, checkpoint=True, max_rungs=4,
                       clock=clock, **kw)


def _slot(pc, sid):
    return next(s for s in pc._slots if s.session_id == sid)


# -- PrefillCostModel ----------------------------------------------------------------------

def test_cost_model_exact_formula_and_zero_when_nothing_to_prefill():
    m = PrefillCostModel()
    assert (m.per_token, m.per_token_per_100k) == (1.862e-5, 3.33e-6)
    a, b = 1000, 51000
    want = (b - a) * 1.862e-5 + 3.33e-6 * (b * b - a * a) / 2e5
    assert m.seconds(a, b) == pytest.approx(want)
    assert m.seconds(500, 500) == 0.0 and m.seconds(900, 100) == 0.0


def test_cost_model_is_convex_in_context_length():
    m = PrefillCostModel()
    assert m.seconds(100_000, 120_000) > m.seconds(0, 20_000)    # same delta, deeper = dearer


@pytest.mark.parametrize("kw", [{"per_token": -1.0}, {"per_token": float("nan")},
                                {"per_token": float("inf")}, {"per_token": 0.0,
                                                                   "per_token_per_100k": 0.0}])
def test_cost_model_rejects_bad_coefficients(kw):
    with pytest.raises(ValueError):
        PrefillCostModel(**kw)


# -- back-compat + validation --------------------------------------------------------------

def test_defaults_are_legacy_lru():
    info = _pc().info()
    assert info["eviction"] == "lru" and info["leaf_last"] is False
    assert info["gds_clock_L"] == 0.0


@pytest.mark.parametrize("kw", [{"eviction": "fifo"}, {"leaf_idle_seconds": -1},
                                {"leaf_idle_seconds": float("nan")}])
def test_constructor_validation(kw):
    with pytest.raises(ValueError):
        _pc(**kw)


# -- GDS vs LRU under noisy short queries --------------------------------------------------

def _noisy_run(eviction):
    clk = op._Clock()
    pc = _pc(clock=clk, eviction=eviction)
    heavy = [_toks(i, 2000) for i in range(3)]
    for i, h in enumerate(heavy):
        clk.t += 1
        _serve(pc, f"h{i}", h)
    for q in range(8):                                  # a burst of one-turn noise
        clk.t += 1
        _serve(pc, f"n{q}", _toks(900 + q, 100))
    clk.t += 1
    return [_serve(pc, f"h{i}", heavy[i] + _toks(77 + i, 50)) for i in range(3)]


def test_gds_keeps_expensive_prefixes_that_lru_loses_to_noise():
    lru, gds = _noisy_run("lru"), _noisy_run("gds")
    assert lru == [0, 0, 0]                              # noise flushed every heavy slot
    assert all(r >= 1900 for r in gds)                   # cost-per-byte kept them


# -- 3 tiers, branch protection, idle demotion, leaf-only clock -----------------------------

def _branch(clk, **kw):
    pc = _pc(clock=clk, leaf_last=True, **kw)
    parent = _toks(1, 1500)
    _serve(pc, "A", parent)
    return pc, parent


def test_single_live_child_makes_parent_inner_two_children_make_it_leaf():
    clk = op._Clock()
    pc, parent = _branch(clk)
    a = _slot(pc, "A")
    assert pc._tier(a, clk.t) == _LEAF                   # fresh leaf
    _serve(pc, "B", parent + _toks(2, 300))
    assert pc._tier(a, clk.t) == _INNER                  # one live child: interior of a chain
    _serve(pc, "C", parent + _toks(3, 300))
    assert pc._tier(a, clk.t) == _LEAF                   # branch point shared by 2 children
    assert pc._tier(_slot(pc, "B"), clk.t) == _LEAF


def test_idle_leaf_is_demoted_and_dead_wins_over_everything():
    clk = op._Clock()
    pc, _parent = _branch(clk, leaf_idle_seconds=30.0)
    a = _slot(pc, "A")
    assert pc._tier(a, clk.t) == _LEAF
    assert pc._tier(a, clk.t + 31) == _INNER             # idle past the window
    assert pc.mark_dead(a.sid) is True and pc._tier(a, clk.t) == _DEAD
    assert pc.mark_dead(10**9) is False


def test_leaf_last_evicts_inner_before_leaf_and_clock_rises_on_leaf_only():
    clk = op._Clock()
    pc = _pc(clock=clk, slots=2, eviction="gds", leaf_last=True)
    base = _toks(5, 1500)
    _serve(pc, "A", base)
    clk.t += 1
    _serve(pc, "B", base + _toks(6, 300))                # A becomes INNER (one live child)
    clk.t += 1
    assert pc.info()["gds_clock_L"] == 0.0
    _serve(pc, "X", _toks(7, 1500))                      # over the cap: evict the INNER slot
    info = pc.info()
    assert info["inner_evictions"] == 1 and info["leaf_evictions"] == 0
    assert info["gds_clock_L"] == 0.0                    # inner eviction never inflates L
    assert {s.session_id for s in pc._slots} == {"B", "X"}
    clk.t += 1
    _serve(pc, "Y", _toks(8, 1500))                      # now only leaves exist
    info = pc.info()
    assert info["leaf_evictions"] == 1 and info["gds_clock_L"] > 0.0


def test_dead_slots_are_evicted_first_even_under_plain_lru():
    pc = _pc(slots=3)
    for i in range(3):
        _serve(pc, f"s{i}", _toks(i, 1200))
    newest = pc._slots[0]
    assert pc.mark_dead(newest.sid)
    _serve(pc, "s9", _toks(9, 1200))
    assert pc.info()["dead_evictions"] == 1
    assert newest not in pc._slots                        # the dead one went, not the LRU tail


# -- RAM budget (_maybe_spill) and shed ordering -------------------------------------------

def test_enforce_ram_keeps_the_budget_and_drops_dead_before_live():
    pc = _pc(slots=16, enforce_ram=True, max_ram_bytes=1)
    _serve(pc, "a", _toks(1, 1200))
    assert pc.ram_bytes() <= 1                            # a hard budget: even a lone slot goes
    pc = _pc(slots=16, enforce_ram=True)
    for i in range(3):
        _serve(pc, f"s{i}", _toks(i, 1200))
    one = max(pc._slot_bytes(s) for s in pc._slots)
    dead = _slot(pc, "s1")
    pc.mark_dead(dead.sid)
    pc.max_ram_bytes = pc.ram_bytes() - one // 2          # must free about one slot
    pc._maybe_spill()
    assert dead not in pc._slots and len(pc._slots) == 2
    assert pc.ram_bytes() <= pc.max_ram_bytes
    assert pc.info()["dead_evictions"] == 1


def test_legacy_lru_without_l2_never_enforces_the_budget():
    pc = _pc(slots=16, max_ram_bytes=1)
    for i in range(3):
        _serve(pc, f"s{i}", _toks(i, 1200))
    assert len(pc._slots) == 3                            # unchanged legacy behaviour


def test_shed_warn_drops_dead_slots_first_in_policy_mode():
    pc = _pc(slots=8, eviction="gds")
    for i in range(3):
        _serve(pc, f"s{i}", _toks(i, 1200))
    dead = _slot(pc, "s0")
    pc.mark_dead(dead.sid)
    out = pc.shed("warn")
    assert dead not in pc._slots and len(pc._slots) == 2
    assert out["prefix_bytes_freed"] > 0
    assert pc.shed("critical")["action"] == "emptied" and not pc._slots


# -- evict_session / on_compaction ---------------------------------------------------------

def test_evict_session_drops_a_finished_subagent_but_keeps_the_parent():
    pc = _pc(slots=8, eviction="gds", leaf_last=True)
    parent = _toks(1, 1500)
    _serve(pc, "parent", parent)
    _serve(pc, "sub", parent + _toks(2, 300))
    assert pc.evict_session("sub") == 1
    assert [s.session_id for s in pc._slots] == ["parent"]
    assert pc.info()["session_evictions"] == 1


def test_evict_session_preserves_a_shared_ancestor_a_live_slot_extends():
    pc = _pc(slots=8, eviction="gds", leaf_last=True)
    parent = _toks(1, 1500)
    _serve(pc, "main", parent)
    _serve(pc, "sub", parent + _toks(2, 300))
    assert pc.evict_session("main") == 0                  # sub still extends it
    assert {s.session_id for s in pc._slots} == {"main", "sub"}
    assert pc.evict_session("sub") == 1
    assert pc.evict_session("main") == 1                  # now nothing extends it


def test_evict_session_deferred_marks_dead_instead_of_dropping():
    pc = _pc(slots=8, eviction="gds")
    _serve(pc, "sub", _toks(1, 1500))
    assert pc.evict_session("sub", immediate=False) == 1
    assert pc._slots and all(s.dead for s in pc._slots)
    assert pc.info()["session_evictions"] == 0


def test_on_compaction_retires_pre_compaction_history_but_keeps_the_kept_prefix():
    pc = _pc(slots=8, eviction="gds", leaf_last=True)
    sysp = _toks(1, 1200)
    _serve(pc, "other", sysp + _toks(2, 200))
    old = sysp + _toks(3, 600)
    _serve(pc, "agent", old)
    summary = sysp + _toks(4, 100)                        # compacted history shares only sysp
    assert pc.on_compaction("agent", summary) == 1
    assert [s.session_id for s in pc._slots] == ["other"]
    assert pc.info()["compaction_evictions"] == 1
    assert pc.on_compaction("ghost", summary) == 0


def test_session_ownership_blocks_collapsing_another_sessions_slot():
    pc = _pc(slots=8, eviction="gds", leaf_last=True)
    parent = _toks(1, 1500)
    _serve(pc, "main", parent)
    _serve(pc, "sub", parent + _toks(2, 300))
    assert len(pc._slots) == 2                            # sub did not replace main's slot


# -- exact restore invariant ---------------------------------------------------------------

def test_restores_equal_a_cold_prefill():
    clk = op._Clock()
    pc = _pc(clock=clk, eviction="gds", leaf_last=True)
    base = _toks(1, 1500)
    _serve(pc, "A", base)
    prompt = base + _toks(2, 200)
    cache, _ctx, reuse = pc.acquire(prompt, session_id="B")
    assert reuse > 0 and op._restore_ok(cache, prompt, reuse)


# -- CLI / server plumbing -----------------------------------------------------------------

class _Stop(Exception):
    pass


def test_cli_serve_forwards_the_flags_to_engine_load(monkeypatch):
    from mlx_dspark import cli, server

    seen = {}

    def fake_load(**kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(server.Engine, "load", staticmethod(fake_load))
    with pytest.raises(_Stop):
        cli.cmd_serve(["--prefix-cache-eviction", "gds", "--prefix-cache-leaf-last",
                       "--prefix-cache-leaf-idle-seconds", "12.5"])
    assert seen["prefix_cache_eviction"] == "gds"
    assert seen["prefix_cache_leaf_last"] is True
    assert seen["prefix_cache_leaf_idle_seconds"] == 12.5
    seen.clear()
    with pytest.raises(_Stop):
        cli.cmd_serve([])
    assert (seen["prefix_cache_eviction"], seen["prefix_cache_leaf_last"],
            seen["prefix_cache_leaf_idle_seconds"]) == ("lru", False, 60.0)


def test_cli_rejects_unknown_eviction_policy():
    from mlx_dspark import cli

    with pytest.raises(SystemExit):
        cli.cmd_serve(["--prefix-cache-eviction", "fifo"])


def test_engine_builds_its_prefix_cache_with_the_flags():
    from mlx_dspark.server import Engine

    class _T:
        make_cache = staticmethod(op._make_cache)

    e = object.__new__(Engine)
    e.target, e.drafter, e.mode = _T(), None, "baseline"
    e.prefix_cache_slots = 5
    e.prefix_cache_eviction, e.prefix_cache_leaf_last = "gds", True
    e.prefix_cache_leaf_idle_seconds = 9.0
    pc = e._build_prefix_cache(True, None, 0)
    assert (pc.eviction, pc.leaf_last, pc.leaf_idle_seconds) == ("gds", True, 9.0)
    legacy = object.__new__(Engine)
    legacy.target, legacy.drafter, legacy.mode, legacy.prefix_cache_slots = _T(), None, "baseline", 5
    assert legacy._build_prefix_cache(True, None, 0).eviction == "lru"


# -- octave params + harness (no octave needed) --------------------------------------------

def test_params_roundtrip_and_strict_decode():
    p = op.DsparkPrefixParams(eviction="gds", leaf_last=True, max_slots=9)
    assert op.DsparkPrefixParams.decode(p.encode()) == p
    for bad in (b'{"eviction": "fifo"}', b'{"bogus": 1}', b"[]", b'{"max_slots": 0}',
                b'{"leaf_idle_seconds": -1}', b'{"cost_per_token": 0, "cost_per_token_per_100k": 0}',
                b'{"leaf_last": 1}'):
        with pytest.raises(ValueError):
            op.DsparkPrefixParams.decode(bad)


def test_harness_baseline_passes_guards_and_candidates_beat_it():
    base = op.evaluate_dspark_prefix(op.DsparkPrefixParams(), 1)
    assert base["metrics"]["certified"] == 1.0
    assert base["metrics"]["ram_budget_exceeded"] == 0.0
    full = op.evaluate_dspark_prefix(op.DsparkPrefixParams(
        eviction="gds", leaf_last=True, agent_compaction=True), 1)
    assert full["metrics"]["certified"] == 1.0
    assert full["value"] < base["value"] * 0.9
    assert full["metrics"]["compaction_evictions"] > 0
    assert full["metrics"]["session_evictions"] > 0
    assert op.evaluate_dspark_prefix(op.DsparkPrefixParams(eviction="gds"), 1)["value"] \
        < base["value"]


def test_harness_negative_controls_trip_their_guards():
    breach = op.evaluate_dspark_prefix(op.DsparkPrefixParams(unsafe_disable_eviction=True), 1)
    assert breach["metrics"]["ram_budget_exceeded"] > 0 and breach["metrics"]["certified"] == 0.0
    corrupt = op.evaluate_dspark_prefix(op.DsparkPrefixParams(unsafe_corrupt_restore=True), 1)
    assert corrupt["metrics"]["restore_mismatches"] > 0 and corrupt["metrics"]["certified"] == 0.0


def test_harness_is_deterministic():
    p = op.DsparkPrefixParams(eviction="gds", leaf_last=True)
    assert op.evaluate_dspark_prefix(p, 3)["value"] == op.evaluate_dspark_prefix(p, 3)["value"]


# -- real Octave certification -------------------------------------------------------------

_OCTAVE = os.environ.get("OCTAVE_REPO", "")
needs_octave = pytest.mark.skipif(not (_OCTAVE and os.path.isdir(_OCTAVE)),
                                  reason="OCTAVE_REPO not set to a kvnloo/octave checkout")


@needs_octave
def test_octave_certification_keeps_the_improvement_and_rejects_negative_controls(tmp_path):
    out = op.run_dspark_octave_certification(str(tmp_path / "cert"), n_blocks=8, master_seed=7)
    arms = {a["name"]: a for a in out["arms"]}
    assert arms["GDS"]["verdict"] == "KEEP" and arms["GDS"]["promoted"]
    assert out["negative_controls_rejected"] is True
    for name in ("UNSAFE_ram_breach", "UNSAFE_corrupt_restore"):
        assert arms[name]["verdict"] == "REJECT" and not arms[name]["promoted"]
        assert arms[name]["stage"] == "guard"
    champ = out["champion"]
    assert champ["sha256_matches_artifact"] and champ["delta_vs_baseline_pct"] < -10.0
    assert champ["params"]["eviction"] == "gds"
    root = tmp_path / "cert"
    assert (root / "evidence.db").is_file() and (root / "decision.tsv").is_file()
    assert json.loads((root / "summary.json").read_text())["champion"]["sha256"] == champ["sha256"]


@needs_octave
def test_octave_adapter_rejects_malformed_candidates(tmp_path):
    ad = op.DsparkPrefixTargetAdapter()
    assert ad.build(b'{"eviction": "fifo"}').ok is False
    good = ad.build(op.DsparkPrefixParams(eviction="gds").encode())
    assert good.ok is True
    assert ad.eval_tier_s(good.artifact).ok is True
