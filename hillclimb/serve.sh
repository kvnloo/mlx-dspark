#!/bin/bash
# usage: hillclimb/serve.sh <mode> [extra `mlx-dspark serve` args...]   (cwd = worktree to serve)
# Uses the Wave-1 HF snapshots by local path (offline; nothing is downloaded).
B=/Users/kvn/workspace/sandbox/wt/neon-macos-inference-bench/hf/hub
T=$B/models--mlx-community--Qwen3.5-4B-4bit/snapshots/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c
D=$B/models--z-lab--Qwen3.5-4B-DFlash/snapshots/9a1996ccf887b79ab3af4fcbf8c1d1f4b5658bcf
MODE=$1; shift
export HF_HUB_OFFLINE=1
exec uv run --with-editable "$PWD" mlx-dspark serve --model "$T" --mode "$MODE" --drafter "$D" \
  --host 127.0.0.1 --port 18190 --default-temperature 0 --default-max-tokens 256 "$@"
