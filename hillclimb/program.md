# mlx-dspark hill-climb program (M5 Max, Metal 4)

This is the protocol every climb follows. It uses AutoKernel keep/discard with ABAB interleaving (cairn-engine LEARNINGS.md:78). One variable changes per experiment. Receipts are append-only and the ledger is generated from them.

## 0. Host and invariants

- **Host:** Mac Studio M5 Max with an 18-core CPU, 32-core GPU (applegpu_g17, Metal 4 / NAX) and 36 GB unified memory, on macOS 27.2.
- **Model pair:** the target is `mlx-community/Qwen3.5-4B-4bit` and the drafter is `z-lab/Qwen3.5-4B-DFlash`. Wave 1 already cached both snapshots under `/Users/kvn/workspace/sandbox/wt/neon-macos-inference-bench/hf`. Never download anything else.
- **Disk:** at least 22 GiB must be free before every block. `bench_hillclimb.py` asserts this. The hard floor is 15 GiB. If disk falls below 22 GiB, stop and report; do not clean anything.
- **Processes:** the harness signals only the process group it started (`start_new_session`). Never touch servers it did not launch, and never use `sudo`.
- **Serve flags:** every arm uses the same command apart from the variable under test:
  ```
  mlx-dspark serve --model <target> --mode dflash --drafter <drafter> \
    --host 127.0.0.1 --port 18190 --default-temperature 0 --default-max-tokens 256
  ```
  Wave 1 passed `--no-prefix-cache`. Keep it off for the decode climbs, because each rep already carries a nonce. H2 tests the cache separately.

## 1. Loop

1. **Preflight:** run `python3 hillclimb/bench_hillclimb.py preflight`. It must exit 0.
2. **Baseline, once per session:** run `aa --cmd "<serve A>" --blocks 2`. It must pass `aa_pass`: composite within ±5% and every workload IQR/median ≤ 5%. If it fails, the campaign is not measurable. Fix the noise first (thermals, background load, a longer `--cooldown`, more `--reps`) before any A/B.
3. **Greedy reference:** run `run --serve-cmd "<serve ... --mode baseline>" --save-greedy-ref receipts/greedy_ref.json`. This is the same server and weights with speculation off, which is the correct reference for exactness. It replaces the Wave 1 comparison against stock `mlx_lm`.
4. **Candidate:** make one commit in a worktree (`git worktree add /workspace/wt/mlx-dspark-<hyp>` from this clone; never a second clone). Change one variable, whether a flag, a kernel or a policy.
5. **Decide:**
   ```
   abab --cmd-a "<serve>" --cwd-a <parent wt> --cmd-b "<serve>" --cwd-b <candidate wt> \
        --blocks 2 --hypothesis "H3 nax-verify-qmm" --write-ledger
   ```
6. **Keep** the commit only if every gate in section 2 passes. Then the candidate becomes the new parent. Otherwise reset and record the result, including negative results, in the ledger.
7. **Re-baseline:** every 5 keeps, or after any OS or MLX update, rerun the A/A to recheck drift.

## 2. Gates. All must pass to keep a commit.

| Gate | Rule | Source |
|---|---|---|
| Disk | ≥ 22 GiB free before each block | `assert_disk` |
| Noise | IQR/median ≤ 5% for every workload in both arms | `gates.noise_ok` |
| Oracle | 8/8 JSON tool cases pass, i.e. 100% | `gates.oracle_ok` |
| Greedy | B is exact vs A, or, for a kernel change that alters fp reduction order, the min prefix fraction is ≥ `--greedy-tolerance` **and** the PPL/KL check below passes | `gates.greedy_*` |
| PPL/KL | Required only when the greedy result is not exact. Mean KL(target‖candidate) ≤ 1e-3 nats/token and \|ΔPPL\| ≤ 0.5% on the 3 decode prompts, scored by the *baseline-mode* server. Run it offline with the same receipts. The script records the text SHA. | manual for now (TODO H0b) |
| Win | Composite ≥ 1.01 **and** every A/B block pair is > 1.0 (`pairs_agree`) | `composite`, `gates.pair_composites` |

**Noise statistic (trimmed).** Per workload and arm, tok/s reps are pooled across blocks (default `--reps 5`, so ≥10 per arm over 2 blocks). `trim_outliers` drops Tukey-fence outliers (outside Q1−1.5·IQR … Q3+1.5·IQR, at most 25% of samples, farthest from the median first, only when n ≥ 5). Median and IQR/median are then taken on the kept reps. `n_trimmed` is stored per workload in the receipt so trimming is never silent. Live services share the GPU, so single-rep spikes are expected; the trim handles those, while sustained drift still fails the gate. Measure with `HC_NO_NONCE=1` (identical prompts, so greedy text is comparable A-vs-B) and `--no-prefix-cache` in the serve command. The A/A prints `aa_pass=True|False`. First passing run: `receipts/h3_aa_trim.jsonl` (composite 0.9993, noise_max 0.0192).

A noisy run is `INCONCLUSIVE(noise)`. It is neither kept nor discarded. Rerun it with more reps.

## 3. Composite score

This is the weighted geometric mean of B/A ratios: code 0.20, math 0.20, chat 0.20, ctx4096 0.15, ctx8192 0.15, and TTFT at ctx4096 0.10, inverted so that lower is better. It keeps a climb from buying code tok/s with long-context or chat regressions.

## 4. Workloads

- **code, math, chat:** Wave 1 fixtures (pre-templated, 256 tokens), each prefixed with a nonce.
- **Context sweep:** 512, 2048, 4096 and 8192, with **256** generated tokens (`--ctx-max-tokens`). Wave 1 used 64, which gave about 30 tokens and 2–3 rounds and made the 512→4K collapse mostly quantization. The harness marks a run with `quantized=true` if fewer than 128 tokens come back.
- **json_tool:** 8 oracle cases with 96 max tokens.

Run discipline: 2 warmups, then at least 3 reps per arm per block, 2 s cooldown between requests and 15 s after each server stop. Use ABBA ordering across blocks.

## 5. Telemetry per request (receipts)

The client side records `ttft_ms`, `tok_per_s` (decode, (n−1)/(t_last−ttft)), `n_gen` and `wall_ms`.

The server spec block (`x_mlx_dspark`) supplies `accept_len`, `target_forwards`, `cap`, `lookup_rounds`, `mode` and `server_decode_tps`.

The `/rounds` slice, taken as a seq delta around each request, supplies `rounds_rounds`, `mean_accepted_tokens`, `mean_committed_tokens`, `round_ms_median` and `round_ms_sum`. It also supplies the **phase split**: `draft_ms`, `verify_ms`, `commit_ms` and `python_overhead_ms`. These four stay `null` until H0 lands, and the harness never synthesizes them.

The roofline fields are `roofline_ceiling_tps` (from `/machine` bandwidth and bytes/token at the real context) and `roofline_utilization_pct`, computed as (tok/s ÷ accept_len) ÷ ceiling. It is the target weight-stream utilization per forward, and it is a lower bound.

## 6. Ledger rules

- `receipts/*.jsonl` is append-only, one JSON object per line. Never edit or delete lines. A rerun appends.
- `LEDGER.md` is generated by `bench_hillclimb.py ledger`. Do not hand-edit it.
- Every A/B row records the hypothesis id, both SHAs (`+dirty` if uncommitted, which disqualifies a keep), the composite, the per-workload ratios, the gates and the decision.
- Negative results are kept. A DISCARD with phase telemetry tells you where the time did *not* go.
- Commit the receipts with the change that produced them: `hillclimb: H<n> <KEEP|DISCARD> composite=<x>`.

## 7. Search policy

- Work the plan's ranked list in order: H0 first, because without phase timing every later result is a guess.
- **Flags/modes first:** zero code, minutes per experiment.
- After a KEEP, re-rank the hypotheses whose bottleneck moved. Example: once verify gets faster, commit and draft become a larger share.
- Track a MAP-Elites archive over (context bucket × workload class). If a change wins long context but loses chat, it goes to the archive behind a gate, such as a context threshold, rather than being dropped.
