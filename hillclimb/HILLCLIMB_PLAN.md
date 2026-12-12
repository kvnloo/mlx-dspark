# mlx-dspark: M5 Max hill-climb plan (v1)

This plan covers the audit of `kvnloo/mlx-dspark` at v0.21.4 (70dd076) on an M5 Max (32-core GPU, g17, Metal 4/NAX, 36 GB) running macOS 27.2.

Two other files go with it:
- `program.md` is the protocol.
- `bench_hillclimb.py` is the harness.

Wave 1 numbers came from `neon-macos-inference-bench`. Cross-repo prior art was mined with `gh api` only, so there are no clones.

## 1. Architecture map (decode hot path)

| Stage | Location | Notes |
|---|---|---|
| CLI / serve entry | `src/mlx_dspark/cli.py` → `server.py:1086-1096` | Builds `dflash_generate(...)` kwargs. **Does not pass `lookup_drafts`.** |
| Round loop | `generate.py:dflash_generate` :682 (`lookup_drafts=False` :694) | One round = draft block, then verify, then accept, then commit. |
| Host sync per round | `generate.py:1068-1078` | `.item()`/`tolist()` on the accept count, which stalls the GPU queue every round. |
| Prefill last-row head | `generate.py:1161-1169` | Computes logits only for the last row (M=1). The verify path is M=16, a source of fp ties. |
| Round clock / cap update | `generate.py:1530`, `:1576`, `:1784` | Wall clock covers the whole round. There is **no per-phase split**. |
| Chain verify | `target.py:819-856` | 16-row verify forward through the hybrid GDN + full-attention stack. |
| Rollback | `target.py:858-951` | Rejected suffix triggers a GDN state restore. Deferred commit uses `_Pending`. |
| Two-phase commit | `target.py:640-681` | Measured 0.66× and left off. It is a candidate for tape replay (H6). |
| Cap controller | `calibrate.py:541-650` | EWMA of a **scalar** acceptance p. It is blind to context depth and workload class. |
| Small-M qmm gate | `calibrate.py:1060-1103` (`_SMALL_M_MAX_GEN=16`) | **OFF on g17 (M5)** because of issue #19. The verify qmm falls back to stock. |
| Multirow attn gate | `calibrate.py:1331` (`_MULTIROW_MAX_GEN=17`) | Allowed on g17. |
| Bandwidth probe | `calibrate.py:878-903` | Feeds the roofline. |
| Kernels | `skinny_qmm.py` (geometry :214-227, separate bias add :273), `small_m_qmm.py`, `multirow_attn.py` (P1 :55-163, P2 :165-181, `min_kv` 1024 :282), `sdpa_split.py` (`SplitConfig` :41-54: q 6–15, kv ≥ 4096) | All of them are 8×8 `simdgroup_matrix` MMA. **None uses NAX / Metal 4 tensor ops.** |
| Roofline | `roofline.py` | ceiling = bw / bytes_per_token(ctx). The M5 Max table value (460 GB/s) is unverified (546 GB/s is the M4 Max figure). Treat the measured `/machine.bandwidth.gb_s` as truth. |
| Telemetry | `telemetry.py` `RoundLog` :38 (ring of 512) | Records drafted, accepted, committed, cap, source, ms and seq. No phase fields. |
| Server introspection | `server.py` `/machine` :2857 (`machine_report` :1319), `/metrics` :2869, `/calibration` :2884, `/rounds` :2901, spec block `spec_info` :1383, final SSE `x_mlx_dspark` :3770-3790 | The bench harness reads all of them. |

## 2. Root causes of the four Wave 1 anomalies

**A. "Acceptance missing" is a harness bug, not a server bug.** `bench_runner.py` never parsed `x_mlx_dspark` or `/rounds`, so accept_len was never recorded. `--no-prefix-cache` only turns off reuse, and with it the TTFT advantage. It has nothing to do with acceptance. *Fixed:* `bench_hillclimb.py` records the spec block and the per-request `/rounds` slice.

**B. The ctx 512→4K collapse (320.7 → 189.8 tok/s, −41%) is mostly a measurement artifact.** `ctx_sweep.json` used `max_tokens=64`, which produced about 30 tokens over 2–3 rounds. TTFT jitter and first-round warmup dominate a decode window that short. Real contributors remain once that is removed:
- Verify attention reads 4K of KV per row × 16 rows.
- `sdpa_split` only engages at kv ≥ 4096 (`sdpa_split.py:41-54`), so 2K–4K falls in a gap.
- The drafter's context window and the cap controller ignore depth (`calibrate.py:541-650`).
- The filler text has lower acceptance.

ctx8192 never ran. *Fixed:* the harness uses 256 tokens and flags any run with n_gen < 128.

**C. Chat (164.7 tok/s, IQR 23.9) runs at about 45% of code and math, for three reasons:**
- Prose has lower acceptance by nature.
- The n-gram lookup rung exists but cannot be reached in dflash mode, because `server.py:1086-1096` never passes `lookup_drafts`.
- A single scalar-p cap is tuned by code-heavy traffic and over-drafts on prose, so it wastes verify width.

**D. The 71.1% greedy match is mostly fp ties plus a strict positional cascade, not a correctness bug.**
- Verify runs at M=16 and the reference at M=1, and the prefill last-row head (`generate.py:1161-1169`) reduces in a different order.
- At a near-tie argmax the token flips, and every later position then counts as a mismatch.
- The JSON oracle passed 100%, which is consistent with this.

*Fixed:* compare against the same server in `--mode baseline`, report the first divergence and prefix fraction, and gate non-exact kernels on PPL/KL (program.md §2).

**Biggest structural gap: verify qmm on M5 runs on stock MLX with no NAX.** The small-M kernel is gated off on g17, and every custom kernel uses 8×8 simdgroup MMA. Prior art in the dflash-mlx fork:
- An M=16 int4 NAX verify qmm (`verify_qmm.py`: `_nax_verify_available` :59, which needs g17 and macOS ≥ 26.2; builder :74; `verify_matmul` :1045).
- It reports 3.4–3.66× end to end at ≤ 4K and 3.02× at 8K on M5 Max. The Wave 1 code score was 368.8, against 182.8 for dflash_mlx on the same box. So mlx-dspark already wins on policy. The NAX gap is the headroom left.

## 3. Ranked hypotheses

Score = (mid speedup − 1) × P(success) / effort-days.

| # | Hypothesis | Change (one variable) | Expected | P | Effort (d) | Score |
|---|---|---|---|---|---|---|
| **H0** | Phase telemetry | Add `draft_ms/verify_ms/commit_ms/python_overhead_ms` to `RoundLog` (`telemetry.py:38`), timing with `mx.eval` boundaries behind an env flag | 0% (enabler) | 0.95 | 0.5 | gate |
| **H1** | Fix the measurement | `bench_hillclimb.py`: ctx 256 tokens, include ctx8192, use the spec block, baseline-mode greedy ref, A/A noise gate | Truthful numbers. The long-context "collapse" probably shrinks to about −15–25% | 0.95 | done | gate |
| **H2** | Prefix cache back on (agentic) | Drop `--no-prefix-cache` on the `agentic_prefix` workload | TTFT −50–90% on shared prefixes, about 0% on decode | 0.9 | 0.1 | 4.5* |
| **H3** | NAX M=16 int4 verify qmm | Port `verify_qmm.py` (NAX path) behind `_nax_verify_available`, as a separate kernel from the small-M gate | +15–40% decode (verify ≈ 50–65% of a round) | 0.55 | 4 | 0.039 |
| **H4** | Root-cause small-M qmm on g17 (#19) | Retune geometry (`skinny_qmm.py:214-227`) and the threadgroup/simdgroup split for 32 cores, re-enable via `MLX_DSPARK_FORCE_SMALL_M=1` + A/B | +8–20% | 0.4 | 2 | 0.028 |
| **H5** | Wire lookup into dflash | Pass `lookup_drafts` from `server.py:1086-1096`/cli into `dflash_generate` :694, with an n-gram rung before the drafter | code +10–30%, chat +5–15% | 0.6 | 1 | 0.12 |
| **H6** | Tape-replay GDN rollback | Replace the snapshot/restore in `target.py:858-951` with replay of the accepted prefix (dflash-mlx `recurrent_rollback_cache.py:14/90/110/142`; regression test as in pmetal) | +3–10% | 0.5 | 2 | 0.016 |
| **H7** | GPU accept scan, no per-round host sync | Compute accept length on the GPU and keep the next draft input on device. Remove `.item()` at `generate.py:1068-1078` (lithos accept_scan) | +3–8% | 0.6 | 1.5 | 0.022 |
| **H8** | Cost-aware adaptive block / cap | Choose L = argmax (1+Σaᵢ)/cost[L] using measured verify cost per width plus per-class/depth acceptance (lithos verify_select, splash VerifyBudget, dflash-mlx `_AdaptiveBlockPolicy` spec_epoch.py:276/340), replacing scalar p in `calibrate.py:541-650` | +5–15% overall, chat +10–20% | 0.55 | 2 | 0.028 |
| **H9** | Depth-aware long context | sdpa-split `min_kv` 4096 → 2048 sweep, multirow `min_kv` (:282) sweep, depth-binned cap | ctx ≥ 4K +10–25% | 0.5 | 1 | 0.088 |
| **H10** | `--max-draft` / `--tree` sweep | Flags only: block 8/12/16, tree on/off per class | +5–15% | 0.6 | 0.3 | 0.20 |
| **H11** | Fuse multirow P2 + bias epilogue | Single pass with P2 (`multirow_attn.py:165-181`) and the qmm bias add (`skinny_qmm.py:273`) folded into the epilogue | +2–5% | 0.6 | 1.5 | 0.014 |
| **H12** | Roofline table correction | Measure M5 Max bandwidth (`calibrate.py:878-903`) and replace the 460 GB/s entry in `roofline.py` | 0% speed; correct MBU verdicts | 0.9 | 0.2 | gate |

\* H2 is scored on TTFT, not decode.

**Execution order:** H0 → H1 (done) → H12 → H10 → H2 → H5 → H9 → H3 → H8 → H7 → H4 → H6 → H11. That order front-loads the cheap flag/policy climbs. It also starts H3 only once H0 shows how much of each round verify takes. If verify is under 40% of a round, H3 drops below H8.

## 4. Top 8 climbs by category

**Flags and modes**
1. H10: `--max-draft` / `--tree` sweep, **+5–15%**
2. H5: lookup drafts wired into dflash, **code +10–30%, chat +5–15%**
3. H2: prefix cache on for agentic prefixes, **TTFT −50–90%**

**Algorithmic**
4. H8: cost-aware adaptive block and per-class cap, **+5–15% (chat +10–20%)**
5. H9: depth-aware long-context gates and cap, **ctx ≥ 4K +10–25%**
6. H7: GPU accept scan with no host sync, **+3–8%**
7. H6: tape-replay GDN rollback, **+3–10%**

**Metal 4 / NAX**
8. H3: NAX M=16 int4 verify qmm, **+15–40%**. Fallback is H4, the small-M g17 root cause, **+8–20%**. H11 (fusion, +2–5%) comes after both.

## 5. Risks

- **NAX fp ordering:** the NAX MMA reduces in a different order, so greedy will not be exact. Hence the PPL/KL gate.
- **Gains do not stack:** H7 and H11 shrink once H3 shortens verify. Re-rank after each KEEP.
- **Thermals:** the Mac Studio sustains clocks well, but run an A/A after every 5 keeps. Wave 1 stock A/A failed at 29.5%, so noise is a real risk.
- **Disk:** at least 22 GiB per block. Receipts are KB-scale, but server logs land in `receipts/logs/` and are git-ignored by convention. Do not commit them.
