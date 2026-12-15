"""FlashStates compact speculative state + arbitrary mid-prefill export for hybrid GDN caches.

Two things a Gated-DeltaNet (or Inkling conv) hybrid cache needs that a pure-attention cache never
did, because its recurrent state is ONE tensor that every token overwrites:

**Compact speculative-state layout** (``--mamba-spec-state-layout compact``). The legacy layout
keeps a full recurrent+conv snapshot for every verify column — ``1 + draft_len`` state copies per
request per step — so that whichever prefix the target accepts has its state ready. The compact
layout keeps ONE slot per request: the verify pass only produces logits (the kernel carries the
state in registers), and once the accepted prefix is known ``fold_accepted`` re-folds exactly those
tokens into the slot. State memory drops ``(1 + draft_len)x``; the verify step writes no per-column
state. The slot carries an ``ExactState(num_tokens, step_start, step_len, column)`` invariant
(``num_tokens == step_start + column``, ``0 <= column <= step_len``) and a
``truncate_acceptance_at_stop`` guard: a stop token ends the sequence, so tokens at and after it
must never be folded (a request that continues past it — prefix reuse, a resumed turn — would
inherit a state that consumed tokens the reference decode never saw).

Mirrors ``FutureMLS-Lab/vllm@flashstate`` ``vllm/v1/core/hybrid_checkpoint/speculative.py``.

**Mid-prefill arbitrary state export** (``--mamba-prefill-export``). Exporting a hybrid checkpoint
at position ``p`` used to mean ending a prefill chunk exactly at ``p``, and since checkpoints were
block-aligned, only at multiples of the KV block: the recurrent state at an arbitrary prompt
boundary / anchor LCP was simply unavailable, and the tokens between the last aligned block and
that position were recomputed on every reuse. ``MidPrefillExporter`` snapshots the state at any
requested position INSIDE a chunk while the chunk itself keeps its natural size.

Everything here is model-free: ``ToyGdn`` is a small but real gated-delta recurrence with a causal
conv (same per-step arithmetic shape as ``tree_gdn``'s chain kernel), used to prove bit-exactness.
Nothing runs at import time and no GPU is needed (all ops run on the CPU stream).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import mlx.core as mx

SPEC_STATE_LAYOUTS = ("legacy", "compact")


# ---------------------------------------------------------------------------- CLI-facing config
@dataclass(frozen=True)
class MambaSpecConfig:
    """What ``--mamba-spec-state-layout`` / ``--mamba-prefill-export`` parse to.

    ``prefill_export`` is a comma list of ``prompt`` (the prompt's end), ``anchors`` (caller
    supplied LCP positions) and ``every:N`` (periodic); ``""`` / ``"off"`` disables it.
    """

    spec_state_layout: str = "legacy"
    prefill_export: tuple[str, ...] = ()

    @classmethod
    def parse(cls, layout: str = "legacy", prefill_export: str = "") -> MambaSpecConfig:
        layout = (layout or "legacy").strip().lower()
        if layout not in SPEC_STATE_LAYOUTS:
            raise ValueError(f"--mamba-spec-state-layout must be one of {SPEC_STATE_LAYOUTS}, "
                             f"got {layout!r}")
        raw = (prefill_export or "").strip().lower()
        items = () if raw in ("", "off", "none") else tuple(s.strip() for s in raw.split(",") if s.strip())
        for it in items:
            if it in ("prompt", "anchors"):
                continue
            if it.startswith("every:") and it[6:].isdigit() and int(it[6:]) > 0:
                continue
            raise ValueError(f"--mamba-prefill-export: unknown item {it!r} "
                             "(use prompt, anchors, every:N)")
        return cls(layout, items)

    def positions(self, prompt_len: int, anchors: Iterable[int] = ()) -> list[int]:
        """Export positions in ``(0, prompt_len]`` this config asks for."""
        pos: set[int] = set()
        for it in self.prefill_export:
            if it == "prompt":
                pos.add(prompt_len)
            elif it == "anchors":
                pos.update(int(a) for a in anchors)
            else:
                n = int(it[6:])
                pos.update(range(n, prompt_len + 1, n))
        return sorted(p for p in pos if 0 < p <= prompt_len)


# ------------------------------------------------------------------------------ state container
@dataclass(frozen=True)
class HybridState:
    """One request's recurrent + conv state after ``num_tokens`` tokens (arrays are never mutated
    in place: folding returns a new state)."""

    recurrent: mx.array              # [layers, heads, dv, dk] float32
    conv: mx.array                   # [layers, conv_k - 1, channels] float32
    num_tokens: int = 0

    @property
    def nbytes(self) -> int:
        return int(self.recurrent.nbytes + self.conv.nbytes)

    def copy(self) -> HybridState:
        return HybridState(mx.array(self.recurrent), mx.array(self.conv), self.num_tokens)

    def digest(self) -> str:
        mx.eval(self.recurrent, self.conv)
        h = hashlib.sha256()
        for a in (self.recurrent, self.conv):
            h.update(str(tuple(a.shape)).encode())
            h.update(bytes(memoryview(a)))
        h.update(str(self.num_tokens).encode())
        return h.hexdigest()


# --------------------------------------------------------------------------------- toy GDN model
class ToyGdn:
    """A small gated-delta-rule stack: causal conv -> (q, k, v, g, beta) -> delta-rule update ->
    readout, ``layers`` deep, greedy argmax head. Deterministic from ``seed``."""

    def __init__(self, layers: int = 2, heads: int = 2, dk: int = 8, dv: int = 8, conv_k: int = 4,
                 vocab: int = 61, seed: int = 0):
        self.layers, self.heads, self.dk, self.dv = layers, heads, dk, dv
        self.conv_k, self.vocab = conv_k, vocab
        self.ch = heads * dk
        with mx.stream(mx.cpu):
            key = mx.random.key(seed)
            ks = mx.random.split(key, 8)
            s = 0.5
            self.emb = mx.random.normal((vocab, self.ch), key=ks[0]) * s
            self.wconv = mx.random.normal((layers, conv_k, self.ch), key=ks[1]) * (s / conv_k)
            self.wq = mx.random.normal((layers, self.ch, heads * dk), key=ks[2]) * (s / self.ch ** .5)
            self.wk = mx.random.normal((layers, self.ch, heads * dk), key=ks[3]) * (s / self.ch ** .5)
            self.wv = mx.random.normal((layers, self.ch, heads * dv), key=ks[4]) * (s / self.ch ** .5)
            self.wg = mx.random.normal((layers, self.ch, 2 * heads), key=ks[5]) * (s / self.ch ** .5)
            self.wo = mx.random.normal((layers, heads * dv, self.ch), key=ks[6]) * (s / (heads * dv) ** .5)
            self.head = mx.random.normal((self.ch, vocab), key=ks[7])
            mx.eval(self.emb, self.wconv, self.wq, self.wk, self.wv, self.wg, self.wo, self.head)

    def init_state(self) -> HybridState:
        with mx.stream(mx.cpu):
            r = mx.zeros((self.layers, self.heads, self.dv, self.dk), mx.float32)
            c = mx.zeros((self.layers, self.conv_k - 1, self.ch), mx.float32)
            mx.eval(r, c)
        return HybridState(r, c, 0)

    # one token through every layer; returns (recurrent, conv, logits) — lazy arrays
    def _advance(self, rec: mx.array, conv: mx.array, token: int):
        x = self.emb[token]
        new_rec, new_conv = [], []
        for l in range(self.layers):
            win = mx.concatenate([conv[l], x[None]], axis=0)                    # [conv_k, ch]
            new_conv.append(win[1:])
            h = mx.sum(win * self.wconv[l], axis=0)
            h = h * mx.sigmoid(h)
            q = (h @ self.wq[l]).reshape(self.heads, self.dk)
            k = (h @ self.wk[l]).reshape(self.heads, self.dk)
            q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
            k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)
            v = (h @ self.wv[l]).reshape(self.heads, self.dv)
            gb = h @ self.wg[l]
            g = 0.8 + 0.2 * mx.sigmoid(gb[: self.heads])                         # decay in (0.8, 1)
            beta = mx.sigmoid(gb[self.heads:])
            S = rec[l] * g[:, None, None]                                        # [H, dv, dk]
            kv = mx.sum(S * k[:, None, :], axis=-1)                              # [H, dv]
            delta = (v - kv) * beta[:, None]
            S = S + delta[:, :, None] * k[:, None, :]
            new_rec.append(S)
            o = mx.sum(S * q[:, None, :], axis=-1).reshape(-1)                   # [H*dv]
            x = mx.tanh(o @ self.wo[l]) + x
        return mx.stack(new_rec), mx.stack(new_conv), x @ self.head

    def step(self, state: HybridState, token: int) -> tuple[HybridState, mx.array]:
        with mx.stream(mx.cpu):
            r, c, logits = self._advance(state.recurrent, state.conv, int(token))
            mx.eval(r, c, logits)
        return HybridState(r, c, state.num_tokens + 1), logits

    def fold(self, state: HybridState, tokens: Sequence[int]) -> HybridState:
        """Fold ``tokens`` into ``state`` (one evaluation at the end: the kernel-in-registers path)."""
        with mx.stream(mx.cpu):
            r, c = state.recurrent, state.conv
            for t in tokens:
                r, c, _ = self._advance(r, c, int(t))
            mx.eval(r, c)
        return HybridState(r, c, state.num_tokens + len(tokens))

    def scan(self, state: HybridState, tokens: Sequence[int],
             emit_after: Iterable[int] = ()) -> tuple[HybridState, dict[int, HybridState]]:
        """Fold ``tokens`` and snapshot the state after the ``i``-th token for each ``i`` (1-based
        count within ``tokens``) in ``emit_after``."""
        want = set(emit_after)
        out: dict[int, HybridState] = {}
        with mx.stream(mx.cpu):
            r, c = state.recurrent, state.conv
            for i, t in enumerate(tokens, 1):
                r, c, _ = self._advance(r, c, int(t))
                if i in want:
                    mx.eval(r, c)
                    out[i] = HybridState(r, c, state.num_tokens + i)
            mx.eval(r, c)
        return HybridState(r, c, state.num_tokens + len(tokens)), out

    def greedy_run(self, state: HybridState, tokens: Sequence[int]) -> list[int]:
        """Greedy prediction after each of ``tokens`` (consumed in order); the state is NOT kept."""
        preds = []
        with mx.stream(mx.cpu):
            r, c = state.recurrent, state.conv
            heads = []
            for t in tokens:
                r, c, logits = self._advance(r, c, int(t))
                heads.append(mx.argmax(logits))
            stacked = mx.stack(heads)
            mx.eval(stacked)
            preds = [int(v) for v in stacked.tolist()]
        return preds


# ------------------------------------------------------------------------- speculative layouts
class SpecStateError(RuntimeError):
    """An ``ExactState`` invariant or slot discipline was broken (fail closed)."""


@dataclass
class ExactState:
    """Which exact state a slot holds: ``num_tokens`` tokens consumed, being ``column`` of the
    ``step_len`` columns the current verify step started at ``step_start``."""

    num_tokens: int
    step_start: int
    step_len: int
    column: int

    def check(self) -> None:
        if not (0 <= self.column <= self.step_len and self.num_tokens == self.step_start + self.column):
            raise SpecStateError(f"ExactState invariant broken: {self}")


def truncate_acceptance_at_stop(emitted: Sequence[int], stop_ids: Iterable[int] = (),
                                budget: int | None = None) -> list[int]:
    """The emitted tokens a request actually keeps: cut after the first stop token (inclusive) and
    at ``budget`` tokens. Each kept token corresponds to exactly one folded input."""
    stops = set(stop_ids)
    kept: list[int] = []
    for t in emitted:
        if budget is not None and len(kept) >= budget:
            break
        kept.append(int(t))
        if t in stops:
            break
    return kept


@dataclass
class SpeculativeStateSlot:
    """The ONE state a request owns in the compact layout."""

    base: HybridState
    exact: ExactState
    folds: int = 0

    @classmethod
    def open(cls, state: HybridState) -> SpeculativeStateSlot:
        return cls(state, ExactState(state.num_tokens, state.num_tokens, 0, 0))


@dataclass
class StepOutcome:
    emitted: list[int]
    consumed: int
    state_bytes_written: int


class CompactSpecStateManager:
    """FlashStates compact layout: one ``SpeculativeStateSlot`` per request."""

    layout = "compact"

    def __init__(self, model: ToyGdn, *, truncate_at_stop: bool = True):
        self.model = model
        self.truncate_at_stop = truncate_at_stop
        self.slots: dict[str, SpeculativeStateSlot] = {}

    def open(self, req: str, state: HybridState) -> SpeculativeStateSlot:
        if req in self.slots:
            raise SpecStateError(f"request {req!r} already has a slot")
        self.slots[req] = SpeculativeStateSlot.open(state)
        return self.slots[req]

    def close(self, req: str) -> HybridState:
        return self.slots.pop(req).base

    def state_slots(self, req: str) -> int:
        return 1 if req in self.slots else 0

    def verify(self, req: str, last_token: int, drafts: Sequence[int]) -> list[int]:
        """Greedy prediction per column of ``[last_token, *drafts]`` — logits only, no state kept."""
        slot = self.slots[req]
        slot.exact.step_start, slot.exact.step_len = slot.base.num_tokens, 1 + len(drafts)
        slot.exact.column = 0
        slot.exact.num_tokens = slot.base.num_tokens
        return self.model.greedy_run(slot.base, [last_token, *drafts])

    def fold_accepted(self, req: str, inputs: Sequence[int], emitted: Sequence[int],
                      stop_ids: Iterable[int] = (), budget: int | None = None) -> StepOutcome:
        """Commit a verify step: fold the inputs whose outputs the request keeps (one input per
        kept output). ``emitted[i]`` is the output of ``inputs[i]``."""
        slot = self.slots[req]
        kept = truncate_acceptance_at_stop(emitted, stop_ids, budget)   # what the client sees
        n_fold = len(kept) if self.truncate_at_stop else min(len(inputs), len(emitted))
        if n_fold > slot.exact.step_len:
            raise SpecStateError("folding more tokens than the verify step covered")
        slot.base = self.model.fold(slot.base, inputs[:n_fold])
        slot.exact.column = n_fold
        slot.exact.num_tokens = slot.base.num_tokens
        slot.exact.check()
        slot.folds += 1
        slot.exact.step_start = slot.base.num_tokens
        slot.exact.step_len = slot.exact.column = 0
        return StepOutcome(kept, n_fold, slot.base.nbytes)


class LegacySpecStateManager:
    """The per-draft-column layout: ``1 + draft_len`` full state snapshots per verify step."""

    layout = "legacy"

    def __init__(self, model: ToyGdn, *, truncate_at_stop: bool = True):
        self.model = model
        self.truncate_at_stop = truncate_at_stop
        self.base: dict[str, HybridState] = {}
        self.snaps: dict[str, list[HybridState]] = {}

    def open(self, req: str, state: HybridState) -> None:
        self.base[req], self.snaps[req] = state, []

    def close(self, req: str) -> HybridState:
        self.snaps.pop(req, None)
        return self.base.pop(req)

    def state_slots(self, req: str) -> int:
        return 1 + len(self.snaps.get(req, ()))

    def verify(self, req: str, last_token: int, drafts: Sequence[int]) -> list[int]:
        st, preds, snaps = self.base[req], [], []
        for t in [last_token, *drafts]:
            st, logits = self.model.step(st, t)
            snaps.append(st)
            preds.append(int(mx.argmax(logits).item()))
        self.snaps[req] = snaps
        return preds

    def fold_accepted(self, req: str, inputs: Sequence[int], emitted: Sequence[int],
                      stop_ids: Iterable[int] = (), budget: int | None = None) -> StepOutcome:
        kept = truncate_acceptance_at_stop(emitted, stop_ids, budget)
        n = len(kept) if self.truncate_at_stop else min(len(inputs), len(emitted))
        snaps = self.snaps.pop(req)
        written = sum(s.nbytes for s in snaps)
        if n:
            self.base[req] = snaps[n - 1]
        return StepOutcome(kept, n, written)


# ------------------------------------------------------------------------------------- decoding
def reference_decode(model: ToyGdn, state: HybridState, last_token: int, max_new: int,
                     stop_ids: Iterable[int] = ()) -> tuple[list[int], HybridState]:
    """Plain greedy decode. A token that stops the request (or fills the budget) is emitted but
    never fed back: the final state has consumed ``last_token`` and every emitted token but the last."""
    stops, out, tok = set(stop_ids), [], last_token
    while len(out) < max_new:
        state, logits = model.step(state, tok)
        tok = int(mx.argmax(logits).item())
        out.append(tok)
        if tok in stops:
            break
    return out, state


@dataclass
class SpecRun:
    tokens: list[int]
    state: HybridState
    layout: str
    steps: int = 0
    peak_state_slots: int = 1
    state_bytes_written: int = 0
    fold_tokens: int = 0
    state_bytes: int = 0
    accepted_drafts: int = 0


def noisy_drafter(reference: Sequence[int], error_rate: float, seed: int, vocab: int
                  ) -> Callable[[int, int], list[int]]:
    """Drafts = the true continuation with a seeded chance per token of going wrong (and everything
    after the first wrong one is junk): a controllable acceptance rate with no draft model."""
    import random

    rng = random.Random(f"drafter:{seed}")

    def draft(pos: int, k: int) -> list[int]:
        out, broken = [], False
        for i in range(k):
            j = pos + 1 + i
            t = reference[j] if j < len(reference) else rng.randrange(vocab)
            if broken or rng.random() < error_rate:
                broken, t = True, (t + 1 + rng.randrange(vocab - 1)) % vocab
            out.append(int(t))
        return out

    return draft


def speculative_decode(model: ToyGdn, state: HybridState, last_token: int, max_new: int, *,
                       layout: str, draft_len: int, reference: Sequence[int], error_rate: float = 0.3,
                       seed: int = 0, stop_ids: Iterable[int] = (), truncate_at_stop: bool = True,
                       corrupt_final_state: bool = False) -> SpecRun:
    """Greedy speculative decode under either state layout. Output tokens equal ``reference_decode``
    by construction of verification; the layouts differ in what state they hold and write."""
    if layout not in SPEC_STATE_LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}")
    mgr = (CompactSpecStateManager if layout == "compact" else LegacySpecStateManager)(
        model, truncate_at_stop=truncate_at_stop)
    mgr.open("r", state)
    draft = noisy_drafter(reference, error_rate, seed, model.vocab)
    stops, tokens, tok = set(stop_ids), [], last_token
    run = SpecRun(tokens, state, layout)
    while len(tokens) < max_new:
        drafts = draft(len(tokens) - 1, draft_len)
        preds = mgr.verify("r", tok, drafts)
        run.peak_state_slots = max(run.peak_state_slots, mgr.state_slots("r"))
        n = 0
        while n < len(drafts) and drafts[n] == preds[n]:
            n += 1
        emitted = preds[: n + 1]                         # n accepted drafts + the target's token
        inputs = [tok, *drafts[:n]]
        out = mgr.fold_accepted("r", inputs, emitted, stops, max_new - len(tokens))
        tokens.extend(out.emitted)
        run.steps += 1
        run.accepted_drafts += n
        run.state_bytes_written += out.state_bytes_written
        run.fold_tokens += out.consumed if layout == "compact" else 0
        if out.emitted and out.emitted[-1] in stops:
            break
        tok = tokens[-1]
    final = mgr.close("r")
    if corrupt_final_state:                              # negative control: a silent state bit-flip
        r = final.recurrent
        final = HybridState(r.at[0, 0, 0, 0].add(1e-3), final.conv, final.num_tokens)
    run.state = final
    run.state_bytes = final.nbytes
    return run


# --------------------------------------------------------------------------- mid-prefill export
@dataclass
class PrefillResult:
    state: HybridState
    checkpoints: dict[int, HybridState]
    chunks: int
    forced_splits: int


class MidPrefillExporter:
    """Chunked prefill that exports exact checkpoints at ARBITRARY token positions.

    ``export_positions`` are absolute positions ``p`` (state after the first ``p`` prompt tokens).
    Chunks keep their natural ``chunk_size`` edges: a position inside a chunk is snapshotted in the
    same pass (``forced_splits`` is 0); nothing is rounded to a KV block.
    """

    def __init__(self, model: ToyGdn, chunk_size: int = 16, export_positions: Iterable[int] = ()):
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        self.model, self.chunk_size = model, int(chunk_size)
        self.positions = sorted({int(p) for p in export_positions})

    def run(self, tokens: Sequence[int], init: HybridState | None = None) -> PrefillResult:
        state = init if init is not None else self.model.init_state()
        start = state.num_tokens
        end = start + len(tokens)
        bad = [p for p in self.positions if not (start < p <= end)]
        if bad:
            raise ValueError(f"export positions outside ({start}, {end}]: {bad}")
        ckpts: dict[int, HybridState] = {}
        chunks = 0
        for a in range(0, len(tokens), self.chunk_size):
            chunk = tokens[a: a + self.chunk_size]
            lo = start + a
            local = [p - lo for p in self.positions if lo < p <= lo + len(chunk)]
            state, snaps = self.model.scan(state, chunk, local)
            ckpts.update({lo + i: s for i, s in snaps.items()})
            chunks += 1
        return PrefillResult(state, ckpts, chunks, 0)


def block_aligned_recompute_tokens(positions: Iterable[int], block_size: int) -> int:
    """Tokens a block-aligned-only checkpoint scheme replays to serve ``positions``: each export
    point can only be restored from the block boundary at or below it."""
    return sum(p - (p // block_size) * block_size for p in positions)


def verify_exports(model: ToyGdn, tokens: Sequence[int], result: PrefillResult,
                   init: HybridState | None = None) -> dict:
    """Digest every exported checkpoint against ONE cold token-by-token pass over the prompt."""
    cold = init if init is not None else model.init_state()
    start, mismatches, digests = cold.num_tokens, 0, {}
    for i, t in enumerate(tokens, 1):
        cold, _ = model.step(cold, t)
        p = start + i
        if p in result.checkpoints:
            ok = result.checkpoints[p].digest() == cold.digest()
            digests[p] = ok
            mismatches += 0 if ok else 1
    final_ok = result.state.digest() == cold.digest()
    return {"checked": len(digests), "mismatches": mismatches + (0 if final_ok else 1),
            "final_ok": final_ok, "positions": sorted(digests)}


# ----------------------------------------------------------------- cache-object checkpointing
@dataclass
class CacheCheckpoint:
    """A snapshot of the non-attention (recurrent / conv) part of a model's per-layer caches."""

    parts: list[tuple[int, int, list[mx.array]]] = field(default_factory=list)
    num_tokens: int = 0

    @property
    def nbytes(self) -> int:
        return sum(int(a.nbytes) for _, _, arrs in self.parts for a in arrs if a is not None)


def _recurrent_parts(entry) -> list[tuple[int, object]]:
    subs = getattr(entry, "caches", None)
    items = list(enumerate(subs)) if subs is not None else [(0, entry)]
    return [(j, c) for j, c in items
            if getattr(c, "keys", None) is None and not hasattr(c, "sink_views")
            and hasattr(c, "state")]


def snapshot_recurrent_caches(caches: Sequence, num_tokens: int = 0) -> CacheCheckpoint:
    """Copy every recurrent/conv cache's state (attention KV caches are skipped)."""
    ck = CacheCheckpoint(num_tokens=num_tokens)
    for i, entry in enumerate(caches):
        for j, c in _recurrent_parts(entry):
            st = c.state
            arrs = [mx.array(a) if a is not None else None
                    for a in (st if isinstance(st, (list, tuple)) else [st])]
            ck.parts.append((i, j, arrs))
    mx.eval(*[a for _, _, arrs in ck.parts for a in arrs if a is not None])
    return ck


def restore_recurrent_caches(caches: Sequence, ck: CacheCheckpoint) -> None:
    for i, j, arrs in ck.parts:
        entry = caches[i]
        subs = getattr(entry, "caches", None)
        c = subs[j] if subs is not None else entry
        c.state = [mx.array(a) if a is not None else None for a in arrs]
