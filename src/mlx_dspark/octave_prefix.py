"""Optional bridge: the live ``PrefixCache`` eviction policy as a ``kvnloo/octave`` target.

``octave`` is imported lazily, only inside functions, so ``import mlx_dspark`` never needs it.
Point at a checkout with the ``OCTAVE_REPO`` env var (or have it on ``PYTHONPATH``); without it
:class:`OctaveUnavailable` is raised on first use.

Candidates are JSON-encoded :class:`DsparkPrefixParams`. :func:`evaluate_dspark_prefix` drives
the REAL :class:`mlx_dspark.prefix_cache.PrefixCache` in hybrid checkpoint + rung mode over a
deterministic multi-turn coding-agent replay — 12 concurrent sessions sharing a system prompt,
4 short-lived subagent branches forked from their parents, 4 context compactions and bursts of
one-turn noise queries — competing for ``max_slots`` and a tight RAM budget. The layer caches
are tiny stubs (a trimmable KV layer and a non-trimmable recurrent layer whose arrays encode
the token prefix they hold), so restore exactness is checked for real and no model weights are
ever loaded. Prefill cost is always charged with the DEFAULT :class:`PrefillCostModel`, never
the candidate's, so a candidate cannot game the metric by re-fitting its own cost model.

Guarded (fail closed, judged by octave): ``ram_budget_exceeded == 0``, ``restore_mismatches ==
0``, plus the substitution guards (``certified == 1``, ``quality_delta >= 0``).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import random
import statistics
import sys
import zlib
from array import array
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

import mlx.core as mx

from .prefix_cache import PrefillCostModel, PrefixCache

_EVICTIONS = ("lru", "gds")
RAM_BUDGET_BYTES = 3_000_000          # hard budget the LRU baseline already fits (peak ~75%)
SYS_TOKENS = 512                      # shared agent system prompt
MAX_RUNGS = 4
NOISE_QUERIES = 60
GAP = (15.0, 60.0)
CHUNK = 256                           # rung spacing during prefill
STABLE_TAIL = 2                       # generation-prompt tokens that do not survive a turn
KV_DIM = 2                            # float32 columns per token per KV layer (8 B/token/layer)
REC_DIM = 8192                        # recurrent state: big and CONSTANT per slot (32 KB), like a real hybrid
TTFT_FLOOR_MS = 15.0                  # first-token decode cost added to every request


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


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


@dataclass(frozen=True)
class DsparkPrefixParams:
    eviction: str = "lru"
    leaf_last: bool = False
    leaf_idle_seconds: float = 60.0
    agent_compaction: bool = False    # EvolvingInfra: compaction + finished-subagent eviction
    max_slots: int = 12
    cost_per_token: float = 1.862e-5
    cost_per_token_per_100k: float = 3.33e-6
    unsafe_disable_eviction: bool = False   # negative control: unbounded slots, no RAM enforcement
    unsafe_corrupt_restore: bool = False    # negative control: restored state is corrupted

    def __post_init__(self) -> None:
        if self.eviction not in _EVICTIONS:
            raise ValueError(f"eviction must be one of {_EVICTIONS}")
        for f in ("leaf_last", "agent_compaction", "unsafe_disable_eviction",
                  "unsafe_corrupt_restore"):
            if not isinstance(getattr(self, f), bool):
                raise ValueError(f"{f} must be a bool")
        if not (isinstance(self.max_slots, int) and not isinstance(self.max_slots, bool)
                and 1 <= self.max_slots <= 64):
            raise ValueError("max_slots must be an int in [1, 64]")
        if not (_is_num(self.leaf_idle_seconds) and 0.0 <= self.leaf_idle_seconds <= 86400.0):
            raise ValueError("leaf_idle_seconds must be finite in [0, 86400]")
        for f in ("cost_per_token", "cost_per_token_per_100k"):
            if not (_is_num(getattr(self, f)) and getattr(self, f) >= 0.0):
                raise ValueError(f"{f} must be finite and >= 0")
        if not (self.cost_per_token > 0 or self.cost_per_token_per_100k > 0):
            raise ValueError("at least one cost coefficient must be > 0")

    def cost_model(self) -> PrefillCostModel:
        return PrefillCostModel(self.cost_per_token, self.cost_per_token_per_100k)

    def encode(self) -> bytes:
        return json.dumps(asdict(self), sort_keys=True).encode()

    @classmethod
    def decode(cls, blob: bytes) -> DsparkPrefixParams:
        d = json.loads(blob)
        if not isinstance(d, dict) or set(d) - set(cls.__dataclass_fields__):
            raise ValueError("unknown or malformed dspark prefix params")
        return cls(**d)


# -- stub hybrid layer caches (real mx arrays, no model) -----------------------------------
# State at k tokens is a pure function of the first k tokens, exactly like a real hybrid:
#   KV layer  — one row per token (column 0 holds the token id), trimmable
#   Rec layer — [pos, crc_hi, crc_lo, pad...], a running crc32 of the prefix; NOT trimmable

class _KV:
    def __init__(self) -> None:
        self.offset = 0
        self._a = mx.zeros((0, KV_DIM), mx.float32)

    @property
    def state(self):
        return self._a

    @state.setter
    def state(self, v) -> None:
        self._a = v
        self.offset = int(v.shape[0])

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(n, self.offset)
        self.offset -= n
        self._a = self._a[:self.offset]
        return n


class _Rec:
    def __init__(self) -> None:
        self._a = mx.zeros((REC_DIM,), mx.float32)

    @property
    def state(self):
        return self._a

    @state.setter
    def state(self, v) -> None:
        self._a = v

    def is_trimmable(self) -> bool:
        return False


def _make_cache() -> list:
    return [_KV(), _Rec(), _KV()]


def _crc(prev: int, toks: list) -> int:
    return zlib.crc32(array("I", toks).tobytes(), prev) & 0xFFFFFFFF


def _rec_state(pos: int, crc: int):
    head = mx.array([float(pos), float(crc >> 16), float(crc & 0xFFFF)], mx.float32)
    return mx.concatenate([head, mx.zeros((REC_DIM - 3,), mx.float32)])


def _rec_read(a) -> tuple[int, int]:
    v = a[:3].tolist()
    return int(v[0]), (int(v[1]) << 16) | int(v[2])


def _rows(toks: list):
    return mx.broadcast_to(mx.array(toks, mx.float32)[:, None], (len(toks), KV_DIM))


def _advance(cache: list, prompt: list, to: int) -> None:
    """Prefill ``prompt`` up to ``to`` tokens from whatever the cache already holds."""
    have = cache[0].offset
    if to <= have:
        return
    pos, crc = _rec_read(cache[1].state)
    assert pos == have, "recurrent state out of step with the KV rows"
    new = prompt[have:to]
    rows = _rows(new)
    for i in (0, 2):
        cache[i].state = mx.concatenate([cache[i].state[:have], rows], axis=0)
    cache[1].state = _rec_state(to, _crc(crc, new))
    mx.eval([cache[0].state, cache[1].state, cache[2].state])


def _restore_ok(cache: list, prompt: list, reuse: int) -> bool:
    """Does the restored cache equal what a cold prefill of ``prompt[:reuse]`` produces?"""
    if reuse == 0:
        return True
    if cache[0].offset != reuse or cache[2].offset != reuse:
        return False
    pos, crc = _rec_read(cache[1].state)
    if pos != reuse or crc != _crc(0, prompt[:reuse]):
        return False
    want = mx.array(prompt[:reuse], mx.float32)
    return all(bool(mx.array_equal(cache[i].state[:, 0], want).item()) for i in (0, 2))


# -- deterministic coding-agent trace -------------------------------------------------------

@dataclass
class _Req:
    t: float
    sid: str
    prompt: list
    after: tuple = ()       # () | ("compact", keep_len) | ("done",)


def _toks(rng: random.Random, n: int) -> list:
    return [rng.randrange(1, 50000) for _ in range(n)]


@lru_cache(maxsize=64)
def _trace(seed: int) -> tuple:
    """Policy-independent request trace for ``seed`` (seed 0 = the Tier-S screen)."""
    R = random.Random(f"dspark-trace:{seed}")
    sysp = _toks(random.Random(f"dspark-sys:{seed}"), SYS_TOKENS)
    n_sess = 12
    compactors = set(R.sample(range(n_sess), 4))
    reqs: list[_Req] = []
    sess_prompts: list[list] = []
    sess_times: list[list] = []
    for i in range(n_sess):
        rr = random.Random(f"dspark-s:{seed}:{i}")
        heavy = i % 3 == 0
        ctx = _toks(rr, rr.randint(1400, 2200) if heavy else rr.randint(150, 500))
        prompt = sysp + ctx
        n_turns = R.randint(7, 11)
        t = i * 4.0
        prompts, times = [], []
        for k in range(n_turns):
            after: tuple = ()
            if i in compactors and k == n_turns // 2:
                prompt = sysp + _toks(rr, rr.randint(250, 400))     # compacted summary
                after = ("compact", len(prompt) + 60 - STABLE_TAIL)  # filled in below
            prompt = prompt + _toks(rr, rr.randint(40, 120))         # new user turn
            prompts.append(list(prompt))
            times.append(t)
            sid = f"agent{i}"
            if after:
                after = ("compact", len(prompt) - STABLE_TAIL)
            reqs.append(_Req(t, sid, list(prompt), after))
            prompt = prompt + _toks(rr, rr.randint(80, 220))         # assistant reply
            t += R.uniform(*GAP)
        sess_prompts.append(prompts)
        sess_times.append(times)
    for j, i in enumerate(R.sample(range(n_sess), 4)):               # subagent branches
        rr = random.Random(f"dspark-sub:{seed}:{j}")
        k = R.randint(1, max(1, len(sess_prompts[i]) - 3))
        prompt = sess_prompts[i][k] + _toks(rr, rr.randint(100, 200))
        t = sess_times[i][k] + R.uniform(2.0, 6.0)
        for step in range(3):
            reqs.append(_Req(t, f"sub{j}", list(prompt), ("done",) if step == 2 else ()))
            prompt = prompt + _toks(rr, rr.randint(100, 200))
            t += R.uniform(4.0, 12.0)
    end = max(r.t for r in reqs)
    rr = random.Random(f"dspark-noise:{seed}")
    for q in range(NOISE_QUERIES):                                  # steady one-turn noise stream
        reqs.append(_Req(R.uniform(0.0, end), f"noise{q}", _toks(rr, rr.randint(60, 160))))
    reqs.sort(key=lambda r: (r.t, r.sid))
    return tuple(reqs)


class _Clock:
    t = 0.0

    def __call__(self) -> float:
        return self.t


def _simulate(params: DsparkPrefixParams, seed: int) -> dict:
    clk = _Clock()
    safe = not params.unsafe_disable_eviction
    pc = PrefixCache(_make_cache, None, min_reuse=16, checkpoint=True, max_rungs=MAX_RUNGS,
                     slots=params.max_slots if safe else 10_000,
                     max_ram_bytes=RAM_BUDGET_BYTES if safe else 0,
                     eviction=params.eviction, leaf_last=params.leaf_last,
                     leaf_idle_seconds=params.leaf_idle_seconds,
                     cost_model=params.cost_model(), clock=clk, enforce_ram=safe)
    default = PrefillCostModel()
    ms: list[float] = []
    reused = total = hits = mismatches = over = 0
    peak = 0
    for rq in _trace(seed):
        clk.t = rq.t
        prompt = rq.prompt
        cache, _ctx, reuse = pc.acquire(prompt, session_id=rq.sid)
        if params.unsafe_corrupt_restore and reuse:
            pos, crc = _rec_read(cache[1].state)       # a "restore" that flips recurrent bits
            cache[1].state = _rec_state(pos, crc ^ 0x5A5A)
        if not _restore_ok(cache, prompt, reuse):
            mismatches += 1
        n = len(prompt)
        ms.append(default.seconds(reuse, n) * 1000.0 + TTFT_FLOOR_MS)
        reused, total, hits = reused + reuse, total + n, hits + (1 if reuse else 0)
        stable = n - STABLE_TAIL
        marks = set(range(CHUNK, stable, CHUNK))
        anchor = pc.take_anchor()
        if anchor:
            marks.add(anchor)
        for m in sorted(x for x in marks if reuse < x < stable):
            _advance(cache, prompt, m)
            pc.rung(cache, m)
        _advance(cache, prompt, stable)
        pc.checkpoint(cache, None, stable, prompt, session_id=rq.sid)
        if params.agent_compaction and rq.after:
            if rq.after[0] == "compact":
                pc.on_compaction(rq.sid, prompt[:rq.after[1]])
            else:
                pc.evict_session(rq.sid)
        b = pc.ram_bytes()
        peak = max(peak, b)
        over += 1 if b > RAM_BUDGET_BYTES else 0
    srt = sorted(ms)
    info = pc.info()
    return {"mean_ms": statistics.fmean(ms), "p90_ms": srt[int(0.9 * (len(srt) - 1))],
            "hit_rate": hits / len(ms), "recomputed": 1.0 - reused / total,
            "saved": reused, "mismatches": mismatches, "over": over,
            "util": peak / RAM_BUDGET_BYTES, "info": info, "turns": len(ms)}


@lru_cache(maxsize=4096)
def _simulate_cached(blob: bytes, seed: int) -> dict:
    return _simulate(DsparkPrefixParams.decode(blob), seed)


def evaluate_dspark_prefix(params: DsparkPrefixParams, seed: int = 0) -> dict:
    """Replay the trace for ``seed`` through the real ``PrefixCache`` under ``params``.
    -> {ok, detail, value, metrics, descriptor}; ``value`` = mean prefill ms per turn
    (lower is better), charged with the default cost model."""
    r = _simulate_cached(params.encode(), seed)
    clean = r["mismatches"] == 0 and r["over"] == 0
    st = r["info"]
    return {
        "ok": True, "detail": "real-prefix-cache-replay", "value": r["mean_ms"],
        "metrics": {"cache_hit_rate": r["hit_rate"], "recomputed_tokens_ratio": r["recomputed"],
                    "p90_ttft_ms": r["p90_ms"], "utilization": r["util"],
                    "ram_budget_exceeded": float(r["over"]),
                    "restore_mismatches": float(r["mismatches"]),
                    "certified": 1.0 if clean else 0.0,
                    "quality_delta": -float(r["mismatches"]),   # restored == cold prefill; exact = 0
                    "evictions_dead": float(st["dead_evictions"]),
                    "evictions_inner": float(st["inner_evictions"]),
                    "evictions_leaf": float(st["leaf_evictions"]),
                    "compaction_evictions": float(st["compaction_evictions"]),
                    "session_evictions": float(st["session_evictions"]),
                    "partial_hits": float(st["partial_hits"])},
        "descriptor": {"eviction": params.eviction, "leaf_idle_seconds": params.leaf_idle_seconds},
    }


def dspark_constraints() -> tuple:
    """Hard guards: RAM budget never exceeded, zero restore mismatches (also on the
    deterministic Tier-S screen), plus the substitution guards (certified, quality_delta >= 0)."""
    o = _octave()
    return (o.ceiling("ram_budget_exceeded", "ram_budget_exceeded", 0.0, split="tier_s"),
            o.ceiling("restore_mismatches", "restore_mismatches", 0.0, split="tier_s"),
            o.ceiling("ram_budget_exceeded_b", "ram_budget_exceeded", 0.0),
            o.ceiling("restore_mismatches_b", "restore_mismatches", 0.0),
            *o.substitution_guards())


class DsparkPrefixTargetAdapter:
    """octave TargetAdapter over :class:`DsparkPrefixParams`. Primary value: mean prefill ms
    per turn through the real ``PrefixCache`` (lower wins)."""

    name = "mlx_dspark_prefix_cache"
    metric = "mean_prefill_ms_per_turn"
    lower_is_better = True

    def __init__(self) -> None:
        o = _octave()
        self._o = o
        self.axes = (o.Axis.categorical("eviction"), o.Axis.numeric("leaf_idle_seconds", [30, 75]))
        self.constraints = dspark_constraints()

    def inspect_source(self, source: bytes):
        return self._o.Inspection(source.decode("utf-8", "replace"), ())

    def build(self, source: bytes):
        try:
            return self._o.BuildResult(True, DsparkPrefixParams.decode(source).encode())
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            return self._o.BuildResult(False, b"", f"invalid dspark prefix params: {e}")

    def _measure(self, artifact: bytes, seed: int):
        o = self._o
        try:
            r = evaluate_dspark_prefix(DsparkPrefixParams.decode(artifact), seed)
        except (ValueError, TypeError, json.JSONDecodeError):
            return o.Measurement(False, detail="bad artifact")
        return o.Measurement(True, r["value"], r["descriptor"], r["detail"], r["metrics"])

    def eval_tier_s(self, artifact: bytes):
        return self._measure(artifact, 0)

    def eval_tier_b(self, artifact: bytes, seed: int):
        return self._measure(artifact, seed + 1)

    def descriptor(self, artifact: bytes, measurement: Any = None) -> dict:
        p = DsparkPrefixParams.decode(artifact)
        return {"eviction": p.eviction, "leaf_idle_seconds": p.leaf_idle_seconds}


def _ladder() -> tuple:
    base = DsparkPrefixParams()
    gds = DsparkPrefixParams(eviction="gds")
    gll = DsparkPrefixParams(eviction="gds", leaf_last=True)
    comp = DsparkPrefixParams(eviction="gds", leaf_last=True, agent_compaction=True)

    def tuned(idle: float) -> DsparkPrefixParams:
        return DsparkPrefixParams(eviction="gds", leaf_last=True, agent_compaction=True,
                                  leaf_idle_seconds=idle)

    full = asdict(tuned(60.0))
    return [("GDS", gds, False), ("GDS_leaflast", gll, False),
            ("GDS_leaflast_compaction", comp, False),
            ("GDS_leaflast_compaction_idle45", tuned(45.0), False),
            ("GDS_leaflast_compaction_idle90", tuned(90.0), False),
            ("UNSAFE_ram_breach", DsparkPrefixParams(**{**full, "unsafe_disable_eviction": True}), True),
            ("UNSAFE_corrupt_restore",
             DsparkPrefixParams(**{**full, "unsafe_corrupt_restore": True}), True)], base


def run_dspark_octave_certification(work_dir: str, *, n_blocks: int = 16,
                                    master_seed: int = 7) -> dict:
    """Walk the ablation ladder + two negative controls through the REAL octave engine (ABBA
    Tier-B, hard guards, atomic promotion). Writes ``<work_dir>/summary.json`` and returns it."""
    o = _octave()
    from octave.archive import FunnelConfig, holdout_seeds
    arms, base = _ladder()
    seeds = holdout_seeds(master_seed, n_blocks)

    def mean_val(p: DsparkPrefixParams) -> float:
        return statistics.fmean(evaluate_dspark_prefix(p, s + 1)["value"] for s in seeds)

    def shadow(champ: DsparkPrefixParams, cand: DsparkPrefixParams) -> dict:
        diffs = []
        for s in seeds:
            a = evaluate_dspark_prefix(champ, s + 1)["value"]
            b = evaluate_dspark_prefix(cand, s + 1)["value"]
            diffs.append((a - b) / a)
        return o.decide(diffs, seed=master_seed).to_dict()

    base_mean = mean_val(base)
    out: dict = {"adapter": DsparkPrefixTargetAdapter.name, "metric": "mean_prefill_ms_per_turn",
                 "lower_is_better": True, "n_blocks": n_blocks, "master_seed": master_seed,
                 "scheme": "ABBA", "holdout_seeds": seeds, "ram_budget_bytes": RAM_BUDGET_BYTES}
    with o.OctaveEngine(DsparkPrefixTargetAdapter(), work_dir,
                        funnel=FunnelConfig(n_blocks=n_blocks, master_seed=master_seed)) as eng:
        base_sha = eng.start(base.encode())
        bev = evaluate_dspark_prefix(base)
        out["baseline"] = {"name": "LRU_baseline", "sha256": base_sha, "params": asdict(base),
                           "value_tier_s": bev["value"], "mean_value_holdout": base_mean,
                           "metrics": bev["metrics"]}
        champ_params, rows = base, []
        for name, p, negative in arms:
            res = eng.step(p.encode())
            ev = evaluate_dspark_prefix(p)
            mv = mean_val(p)
            rows.append({"name": name, "negative_control": negative, "params": asdict(p),
                         "candidate_sha256": res.candidate_sha256, "verdict": res.verdict,
                         "stage": res.stage, "promoted": res.promoted, "reason": res.reason,
                         "abba_vs_champion": res.decision,
                         "vs_champion_shadow": shadow(champ_params, p),
                         "vs_baseline_shadow": shadow(base, p), "value_tier_s": ev["value"],
                         "mean_value_holdout": mv,
                         "delta_vs_baseline_pct": 100.0 * (mv - base_mean) / base_mean,
                         "metrics": ev["metrics"]})
            if res.promoted:
                champ_params = p
        out["arms"] = rows
        champ_mean = mean_val(champ_params)
        out["champion"] = {
            "sha256": eng.champion_sha(),
            "params": asdict(DsparkPrefixParams.decode(eng.champion_source())),
            "sha256_matches_artifact":
                hashlib.sha256(eng.champion_artifact()).hexdigest() == eng.champion_sha(),
            "mean_value_holdout": champ_mean,
            "delta_vs_baseline_pct": 100.0 * (champ_mean - base_mean) / base_mean}
        out["archive"] = {"cells": eng.archive.coverage()}
        out["engine_status"] = eng.status()
        out["negative_control_receipts"] = {
            r["name"]: {"verdict": r["verdict"], "stage": r["stage"], "reason": r["reason"],
                        "promoted": r["promoted"],
                        "ram_budget_exceeded": r["metrics"]["ram_budget_exceeded"],
                        "restore_mismatches": r["metrics"]["restore_mismatches"]}
            for r in rows if r["negative_control"]}
        out["negative_controls_rejected"] = all(
            r["verdict"] == o.REJECT and not r["promoted"] for r in rows if r["negative_control"])
    os.makedirs(work_dir, exist_ok=True)
    with open(os.path.join(work_dir, "summary.json"), "w") as f:
        json.dump(out, f, indent=2, sort_keys=True, default=str)
        f.write("\n")
    return out
