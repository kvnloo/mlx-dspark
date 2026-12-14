#!/usr/bin/env python3
"""bench_hillclimb.py: self-contained hill-climb harness for mlx-dspark (stdlib only).

One script, five subcommands:

  preflight  disk floor + fixtures + git SHA + host facts. Never touches the GPU.
  run        bench ONE server (attach with --url, or launch with --serve-cmd), append receipts.
  aa         A/A noise gate: same command, ABAB blocks, must be <= --noise-max (default 5%).
  abab       A/B decision: --cmd-a vs --cmd-b in interleaved blocks (ABAB...), keep/discard.
  ledger     regenerate LEDGER.md from receipts/*.jsonl (append-only; never rewritten).

Per request it records the client-side truth (TTFT, decode tok/s from SSE timing), the
server's own spec block (`x_mlx_dspark`: accept_len, target_forwards, cap, lookup_rounds),
the per-round slice of `/rounds` (accepted tokens, round ms, and the H0 phase split
draft_ms / verify_ms / commit_ms / python_overhead_ms when the server emits it), and a
roofline utilization from `/machine` (bandwidth / bytes-per-token at the real context).

Safety: asserts >= --disk-floor GiB free before every block; only signals processes it
started itself (own session); never uses sudo; downloads nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import platform
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECEIPTS = HERE / "receipts"
LEDGER = HERE / "LEDGER.md"
DEFAULT_FIXTURES = Path("/Users/kvn/workspace/wt/neon-macos-inference-bench/fixtures")
DISK_FLOOR_GIB = 22.0
NOISE_MAX = 0.05            # IQR / median
KEEP_MIN_GAIN = 0.01        # composite must improve >= 1%
CTX_SIZES = (512, 2048, 4096, 8192)
# composite weights (geomean of ratios vs baseline; TTFT enters inverted)
WEIGHTS = {"code": 0.20, "math": 0.20, "chat": 0.20, "ctx4096": 0.15, "ctx8192": 0.15,
           "ttft_ctx4096": 0.10}
PHASES = ("draft_ms", "verify_build_ms", "gpu_wait_ms", "host_sync_ms", "commit_ms",
          "verify_ms")  # verify_ms only under MLX_DSPARK_PHASE_PROFILE=1


# ------------------------------------------------------------------ utilities

def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def disk_free_gib(path: str = "/") -> float:
    return shutil.disk_usage(path).free / 2**30


def assert_disk(floor: float) -> float:
    free = disk_free_gib()
    if free < floor:
        raise SystemExit(f"DISK GATE: {free:.1f} GiB free < floor {floor} GiB; refusing to run")
    return free


def git_sha(cwd: str | None) -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=cwd or HERE,
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=cwd or HERE, capture_output=True, text=True, timeout=10)
        sha = out.stdout.strip() or None
        return f"{sha}+dirty" if sha and dirty.stdout.strip() else sha
    except Exception:  # noqa: BLE001
        return None


def host_facts() -> dict:
    def sysctl(k):
        try:
            return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True,
                                  timeout=5).stdout.strip() or None
        except Exception:  # noqa: BLE001
            return None
    return {"chip": sysctl("machdep.cpu.brand_string"), "mem_bytes": sysctl("hw.memsize"),
            "os": platform.mac_ver()[0] or platform.platform(), "python": platform.python_version()}


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def iqr_over_median(xs) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    if len(xs) < 3:
        return None
    q = statistics.quantiles(xs, n=4, method="inclusive")
    m = statistics.median(xs)
    return (q[2] - q[0]) / m if m else None


def trim_outliers(xs, k: float = 1.5, max_frac: float = 0.25):
    """Tukey-fence trim (needs >=5 samples). Drops at most max_frac of samples, farthest from median first.
    Live services share the GPU, so single-rep spikes are expected; the trim count is reported, never silent."""
    xs = [x for x in xs if x is not None]
    if len(xs) < 5:
        return xs
    q = statistics.quantiles(sorted(xs), n=4, method="inclusive")
    lo, hi = q[0] - k * (q[2] - q[0]), q[2] + k * (q[2] - q[0])
    m = statistics.median(xs)
    bad = sorted((x for x in xs if x < lo or x > hi), key=lambda x: -abs(x - m))
    out = list(xs)
    for d in bad[: int(len(xs) * max_frac)]:
        out.remove(d)
    return out


def geomean_weighted(ratios: dict, weights: dict) -> float | None:
    num, den = 0.0, 0.0
    for k, w in weights.items():
        r = ratios.get(k)
        if r and r > 0:
            num += w * math.log(r)
            den += w
    return math.exp(num / den) if den else None


# ------------------------------------------------------------------ HTTP

def _conn(url: str, timeout: float):
    u = urllib.parse.urlparse(url)
    return http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)


def get_json(url: str, path: str, timeout: float = 30) -> dict | None:
    try:
        c = _conn(url, timeout)
        c.request("GET", path)
        r = c.getresponse()
        body = r.read()
        c.close()
        return json.loads(body) if r.status == 200 else None
    except Exception:  # noqa: BLE001
        return None


def stream_completion(url: str, model: str, prompt: str, max_tokens: int, seed: int = 0,
                      timeout: float = 900) -> dict:
    """Greedy streaming /v1/completions. Client clock is the source of truth for timing."""
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
            "top_k": 1, "seed": seed, "stream": True,
            "stream_options": {"include_usage": True}}
    c = _conn(url, timeout)
    t0 = time.perf_counter()
    c.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:300]!r}")
    ttft = t_last = None
    pieces, n_chunks, usage, spec = [], 0, None, None
    buf = b""
    while True:
        line = r.readline()
        if not line:
            break
        buf = line.strip()
        if not buf.startswith(b"data:"):
            continue
        data = buf[5:].strip()
        if data == b"[DONE]":
            break
        try:
            j = json.loads(data)
        except ValueError:
            continue
        if j.get("usage"):
            usage = j["usage"]
        if j.get("x_mlx_dspark"):
            spec = j["x_mlx_dspark"]
        for ch in j.get("choices") or []:
            t = ch.get("text") or (ch.get("delta") or {}).get("content") or ""
            if t:
                now = time.perf_counter()
                ttft = ttft if ttft is not None else now - t0
                t_last = now
                pieces.append(t)
                n_chunks += 1
    c.close()
    t_end = time.perf_counter()
    n_gen = (usage or {}).get("completion_tokens") or n_chunks
    decode_s = (t_last - (t0 + ttft)) if (ttft is not None and t_last) else None
    return {"text": "".join(pieces), "ttft_ms": ttft * 1e3 if ttft is not None else None,
            "decode_tps": (n_gen - 1) / decode_s if decode_s and n_gen > 1 else None,
            "n_gen": n_gen, "n_chunks": n_chunks, "wall_ms": (t_end - t0) * 1e3,
            "usage": usage, "spec": spec}


def rounds_seq(url: str) -> int:
    snap = get_json(url, "/rounds?limit=1") or {}
    rs = snap.get("rounds") or []
    return max((r.get("seq", 0) for r in rs), default=0)


def rounds_since(url: str, seq0: int) -> list[dict]:
    snap = get_json(url, "/rounds?limit=512") or {}
    return [r for r in snap.get("rounds") or [] if r.get("seq", 0) > seq0]


def summarize_rounds(rounds: list[dict]) -> dict:
    if not rounds:
        return {"rounds": 0}
    acc = [r.get("accepted") for r in rounds if r.get("accepted") is not None]
    com = [r.get("committed") for r in rounds if r.get("committed") is not None]
    ms = [r.get("ms") for r in rounds if r.get("ms") is not None]
    out = {"rounds": len(rounds),
           "mean_accepted_tokens": statistics.fmean(acc) if acc else None,
           "mean_committed_tokens": statistics.fmean(com) if com else None,
           "round_ms_median": median(ms), "round_ms_sum": sum(ms) if ms else None,
           "sources": sorted({str(r.get("source")) for r in rounds}),
           "caps": sorted({r.get("cap") for r in rounds if r.get("cap") is not None})}
    for p in PHASES:  # present once H0 lands; absent fields stay None (never invented)
        vals = [r.get(p) for r in rounds if r.get(p) is not None]
        out[p] = statistics.fmean(vals) if vals else None
    return out


def roofline_ceiling(machine: dict | None, context: int) -> float | None:
    """Ceiling tok/s at `context`: bandwidth / (active weight bytes + kv_bytes * context)."""
    if not machine:
        return None
    bw = (machine.get("bandwidth") or {}).get("gb_s")
    model = machine.get("model") or {}
    tw = model.get("target_weights")
    if isinstance(tw, dict):
        tw = tw.get("active_bytes") or tw.get("bytes")
    kv = model.get("kv_bytes_per_token") or 0
    if bw and tw:
        return bw * 1e9 / (float(tw) + float(kv) * context)
    roof = (machine.get("roofline") or {}).get("at_zero") or {}
    return roof.get("ceiling_tps")


# ------------------------------------------------------------------ workloads

def json_tool_check(text: str, expected: dict) -> bool:
    s = text.find("{")
    obj = None
    while s != -1 and obj is None:
        d = 0
        for i in range(s, len(text)):
            d += text[i] == "{"
            d -= text[i] == "}"
            if d == 0:
                try:
                    obj = json.loads(text[s:i + 1])
                except ValueError:
                    pass
                break
        s = text.find("{", s + 1) if obj is None else s
    if obj is None:
        return False
    if expected.get("name") is None:
        return obj.get("name") is None
    return obj.get("name") == expected["name"] and obj.get("arguments") == expected["arguments"]


_TPL = "<|im_start|>system\nYou are a precise assistant.<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
BUILTIN = {
    "code": _TPL.format(q="Implement a Python LRU cache class with get/put in O(1), type hints, docstrings and 6 pytest tests."),
    "math": _TPL.format(q="Solve step by step: three marbles drawn without replacement from 5 red, 4 blue, 3 green. Derive the distribution of the number of red marbles and its expectation."),
    "chat": _TPL.format(q="Explain to a backend engineer how an OS scheduler balances threads across cores, covering runqueues, priorities, cache affinity and context-switch cost."),
}


def _ctx_prompt(tokens: int) -> str:
    """~tokens-long code filler (~11 tok/helper) with a question that needs a long answer."""
    body = "".join(f"def helper_{i}(x):\n    # utility {i}\n    return (x * {i} + 17) % 1009\n\n"
                   for i in range(max(1, tokens // 22)))
    return _TPL.format(q="Read the module below, then rewrite helper_0..helper_7 as one vectorised "
                         "function with a docstring, then write a long, detailed prose review of "
                         "the whole module (at least 800 words) covering correctness, style and "
                         "performance of every helper.\n\n" + body)


def load_workloads(fixtures: Path | None, ctx_sizes, ctx_max_tokens: int, decode_max_tokens: int):
    wl, src = {}, "builtin"
    fx = fixtures if fixtures and fixtures.is_dir() else None
    for k in ("code", "math", "chat"):
        if fx and (fx / f"{k}.json").exists():
            d = json.loads((fx / f"{k}.json").read_text())
            wl[k] = {"prompt": d["prompt"], "max_tokens": max(d.get("max_tokens", 256), decode_max_tokens)}
            src = str(fx)
        else:
            wl[k] = {"prompt": BUILTIN[k], "max_tokens": decode_max_tokens}
    # Context sweep: NEVER the 64-token Wave-1 fixture (2-3 rounds => quantized timing).
    ctx_fx = json.loads((fx / "ctx_sweep.json").read_text())["sizes"] if fx and (fx / "ctx_sweep.json").exists() else {}
    for n in ctx_sizes:
        # Wave-1 ctx prompts end the answer after ~30 tokens (quantized timing); the built-in
        # prompt asks for an 800-word review so 256 tokens are actually generated.
        p = _ctx_prompt(n)
        wl[f"ctx{n}"] = {"prompt": p, "max_tokens": ctx_max_tokens, "ctx": n}
    oracle = None
    if fx and (fx / "json_tool.json").exists():
        oracle = json.loads((fx / "json_tool.json").read_text())
    return wl, oracle, src


def nonce(name: str, rep: int, salt: str) -> str:
    # Unique leading bytes defeat prefix-cache reuse so every rep measures prefill + decode.
    # HC_NO_NONCE=1 (use with serve --no-prefix-cache): identical prompt every rep, so greedy
    # output and accept lengths are identical and the only variance left is the hardware.
    if os.environ.get("HC_NO_NONCE") == "1":
        return ""
    return f"<!-- hc {name} r{rep} {salt} -->\n"


# ------------------------------------------------------------------ server lifecycle

class Server:
    def __init__(self, cmd: str, port: int, cwd: str | None, log: Path, ready_timeout: float = 900):
        self.cmd, self.port, self.cwd, self.log, self.ready_timeout = cmd, port, cwd, log, ready_timeout
        self.p = None
        self.url = f"http://127.0.0.1:{port}"

    def start(self) -> float:
        if get_json(self.url, "/v1/models", timeout=2) is not None:
            raise SystemExit(f"port {self.port} already serving; refusing to bench a server we did not start")
        self.log.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.log, "ab")
        fh.write(f"\n=== {now_iso()} cwd={self.cwd} {self.cmd}\n".encode())
        fh.flush()
        t0 = time.perf_counter()
        # own session => we can signal exactly our process group and nothing else
        self.p = subprocess.Popen(self.cmd, shell=True, cwd=self.cwd, stdout=fh, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        while time.perf_counter() - t0 < self.ready_timeout:
            if self.p.poll() is not None:
                raise RuntimeError(f"server exited rc={self.p.returncode}; see {self.log}")
            if get_json(self.url, "/v1/models", timeout=2) is not None:
                return time.perf_counter() - t0
            time.sleep(1.0)
        self.stop()
        raise RuntimeError("server not ready before timeout")

    def stop(self):
        if not self.p or self.p.poll() is not None:
            return
        for sig, wait in ((signal.SIGINT, 20), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
            try:
                os.killpg(self.p.pid, sig)
            except ProcessLookupError:
                return
            try:
                self.p.wait(timeout=wait)
                return
            except subprocess.TimeoutExpired:
                continue


def model_id(url: str) -> str:
    j = get_json(url, "/v1/models") or {}
    data = j.get("data") or [{}]
    return data[0].get("id") or "default"


# ------------------------------------------------------------------ core bench

class Receipts:
    def __init__(self, exp: str):
        RECEIPTS.mkdir(parents=True, exist_ok=True)
        self.path = RECEIPTS / f"{exp}.jsonl"
        self.exp = exp

    def emit(self, **rec):
        rec = {"ts": now_iso(), "exp": self.exp, **rec}
        with open(self.path, "a") as f:  # append-only, one JSON object per line
            f.write(json.dumps(rec, default=str) + "\n")
        return rec


def bench_server(url: str, args, rc: Receipts, arm: str, block: int, sha: str | None) -> dict:
    """Warmup, then args.reps reps of every workload. Returns {workload: [per-rep dicts]}."""
    wl, oracle, src = load_workloads(Path(args.fixtures) if args.fixtures else None,
                                     args.ctx_sizes, args.ctx_max_tokens, args.max_tokens)
    only = set(args.workloads) if args.workloads else None
    model = args.model or model_id(url)
    machine = get_json(url, "/machine")
    calib = get_json(url, "/calibration")
    rc.emit(kind="block_start", arm=arm, block=block, sha=sha, url=url, fixtures=src,
            disk_free_gib=round(disk_free_gib(), 2), machine=machine,
            calibration_available=(calib or {}).get("available"))
    for w in range(args.warmup):  # warmup: compile kernels, settle the cap controller
        stream_completion(url, model, nonce("warmup", w, arm) + wl["code"]["prompt"], 64)
    salt = f"{arm}{block}"
    results: dict[str, list] = {}
    order = [k for k in wl if not only or k in only]
    for rep in range(args.reps):
        for name in order:
            spec_w = wl[name]
            seq0 = rounds_seq(url)
            r = stream_completion(url, model, nonce(name, rep, salt) + spec_w["prompt"],
                                  spec_w["max_tokens"], seed=args.seed)
            rs = summarize_rounds(rounds_since(url, seq0))
            ctx = spec_w.get("ctx") or (r["usage"] or {}).get("prompt_tokens") or 0
            ceil = roofline_ceiling(machine, ctx)
            spec = r["spec"] or {}
            acc_len = spec.get("accept_len") or (rs.get("mean_committed_tokens"))
            fwd_per_s = (r["decode_tps"] / acc_len) if (r["decode_tps"] and acc_len) else None
            rec = {
                "workload": name, "rep": rep, "ttft_ms": r["ttft_ms"], "tok_per_s": r["decode_tps"],
                "n_gen": r["n_gen"], "quantized": (r["n_gen"] or 0) < 128,
                "wall_ms": r["wall_ms"], "prompt_tokens": (r["usage"] or {}).get("prompt_tokens"),
                "cached_tokens": (((r["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens")),
                "accept_len": spec.get("accept_len"), "target_forwards": spec.get("target_forwards"),
                "server_decode_tps": spec.get("decode_tokens_per_sec"), "cap": spec.get("cap"),
                "lookup_rounds": spec.get("lookup_rounds"), "mode": spec.get("mode"),
                "roofline_ceiling_tps": ceil,
                # forwards/s vs single-token ceiling: target weight-stream utilisation (lower bound;
                # ignores drafter bytes and verify-width activation traffic)
                "roofline_utilization_pct": (100 * fwd_per_s / ceil) if (fwd_per_s and ceil) else None,
                "text_sha": hashlib.sha256(r["text"].encode()).hexdigest()[:16],
                **{f"rounds_{k}" if k in ("rounds", "sources", "caps") else k: v for k, v in rs.items()},
            }
            if args.keep_text or rep == 0:
                rec["text"] = r["text"]
            rc.emit(kind="req", arm=arm, block=block, sha=sha, **rec)
            results.setdefault(name, []).append(rec)
            if args.cooldown:
                time.sleep(args.cooldown)
    if oracle and (not only or "json_tool" in only):
        ok = 0
        for i, case in enumerate(oracle["cases"]):
            r = stream_completion(url, model, case["prompt"], oracle.get("max_tokens", 96), seed=args.seed)
            passed = json_tool_check(r["text"], case["expected"])
            ok += passed
            rc.emit(kind="oracle", arm=arm, block=block, sha=sha, case=i, passed=passed, text=r["text"])
        results["json_tool"] = [{"pass_rate": ok / len(oracle["cases"])}]
    return results


def aggregate(results_list: list[dict]) -> dict:
    """Pool reps across blocks for one arm -> per-workload medians + noise."""
    pooled: dict[str, list] = {}
    for res in results_list:
        for k, v in res.items():
            pooled.setdefault(k, []).extend(v)
    agg = {}
    for k, recs in pooled.items():
        if k == "json_tool":
            agg[k] = {"pass_rate": min(r["pass_rate"] for r in recs)}
            continue
        raw = [r["tok_per_s"] for r in recs]
        tps = trim_outliers(raw)
        agg[k] = {"tok_per_s": median(tps), "noise": iqr_over_median(tps), "n": len(tps), "n_trimmed": len(raw) - len(tps),
                  "ttft_ms": median([r["ttft_ms"] for r in recs]),
                  "accept_len": median([r["accept_len"] for r in recs]),
                  "mean_accepted_tokens": median([r.get("mean_accepted_tokens") for r in recs]),
                  "roofline_utilization_pct": median([r["roofline_utilization_pct"] for r in recs]),
                  "n_gen": median([r["n_gen"] for r in recs]),
                  "quantized": any(r["quantized"] for r in recs),
                  **{p: median([r.get(p) for r in recs]) for p in PHASES}}
    return agg


def composite_ratio(a: dict, b: dict) -> tuple[float | None, dict]:
    ratios = {}
    for k in WEIGHTS:
        if k.startswith("ttft_"):
            w = k[5:]
            if a.get(w, {}).get("ttft_ms") and b.get(w, {}).get("ttft_ms"):
                ratios[k] = a[w]["ttft_ms"] / b[w]["ttft_ms"]  # lower TTFT is better
        elif a.get(k, {}).get("tok_per_s") and b.get(k, {}).get("tok_per_s"):
            ratios[k] = b[k]["tok_per_s"] / a[k]["tok_per_s"]
    return geomean_weighted(ratios, WEIGHTS), ratios


def greedy_compare(ref_texts: dict, texts: dict) -> dict:
    """Per-workload exact match + first-divergence char offset (cascades stop counting there)."""
    out = {}
    for k, ref in ref_texts.items():
        t = texts.get(k)
        if t is None:
            continue
        n = next((i for i, (x, y) in enumerate(zip(ref, t)) if x != y), min(len(ref), len(t)))
        out[k] = {"exact": ref == t, "first_div_char": None if ref == t else n,
                  "prefix_frac": n / max(1, len(ref))}
    return out


def first_texts(results: dict) -> dict:
    return {k: v[0].get("text") for k, v in results.items() if k != "json_tool" and v and v[0].get("text") is not None}


# ------------------------------------------------------------------ subcommands

def cmd_preflight(args) -> int:
    free = disk_free_gib()
    fx = Path(args.fixtures) if args.fixtures else None
    wl, oracle, src = load_workloads(fx, args.ctx_sizes, args.ctx_max_tokens, args.max_tokens)
    info = {"disk_free_gib": round(free, 2), "disk_floor_gib": args.disk_floor,
            "disk_ok": free >= args.disk_floor, "sha": git_sha(str(HERE.parent)), "host": host_facts(),
            "fixtures": src, "workloads": {k: {"chars": len(v["prompt"]), "max_tokens": v["max_tokens"]} for k, v in wl.items()},
            "oracle_cases": len(oracle["cases"]) if oracle else 0, "receipts": str(RECEIPTS)}
    print(json.dumps(info, indent=2))
    return 0 if info["disk_ok"] else 2


def _run_arm(cmd, cwd, port, args, rc, arm, block):
    assert_disk(args.disk_floor)
    sha = git_sha(cwd)
    srv = Server(cmd, port, cwd, RECEIPTS / "logs" / f"{rc.exp}.{arm}.log")
    load_s = srv.start()
    try:
        rc.emit(kind="server", arm=arm, block=block, event="ready", load_s=load_s, cmd=cmd, cwd=cwd, sha=sha)
        return bench_server(srv.url, args, rc, arm, block, sha), sha
    finally:
        srv.stop()
        time.sleep(args.block_cooldown)


def cmd_run(args) -> int:
    assert_disk(args.disk_floor)
    rc = Receipts(args.exp)
    if args.url:
        res = bench_server(args.url, args, rc, "A", 0, git_sha(args.cwd))
    elif args.serve_cmd:
        res, _ = _run_arm(args.serve_cmd, args.cwd, args.port, args, rc, "A", 0)
    else:
        raise SystemExit("run needs --url or --serve-cmd")
    agg = aggregate([res])
    gate = {"noise_ok": all((v.get("noise") or 0) <= args.noise_max for k, v in agg.items() if k != "json_tool"),
            "oracle_ok": agg.get("json_tool", {}).get("pass_rate", 1.0) == 1.0}
    if args.greedy_ref:
        ref = json.loads(Path(args.greedy_ref).read_text())
        gate["greedy"] = greedy_compare(ref, first_texts(res))
    if args.save_greedy_ref:
        Path(args.save_greedy_ref).write_text(json.dumps(first_texts(res), indent=1))
    rc.emit(kind="summary", arm="A", agg=agg, gates=gate)
    print(json.dumps({"agg": agg, "gates": gate}, indent=2, default=str))
    return 0


def _interleaved(args, cmd_a, cwd_a, cmd_b, cwd_b, exp_kind):
    rc = Receipts(args.exp)
    arms = {"A": [], "B": []}
    shas = {}
    for blk in range(args.blocks):
        for arm in ("A", "B") if blk % 2 == 0 else ("B", "A"):  # ABBA... balances drift
            cmd, cwd = (cmd_a, cwd_a) if arm == "A" else (cmd_b, cwd_b)
            res, shas[arm] = _run_arm(cmd, cwd, args.port, args, rc, arm, blk)
            arms[arm].append(res)
    agg_a, agg_b = aggregate(arms["A"]), aggregate(arms["B"])
    comp, ratios = composite_ratio(agg_a, agg_b)
    # per-block-pair composites: a real win must hold in every pair, not just the pool
    pair = [composite_ratio(aggregate([a]), aggregate([b]))[0] for a, b in zip(arms["A"], arms["B"])]
    noise = max((v.get("noise") or 0) for agg in (agg_a, agg_b) for k, v in agg.items() if k != "json_tool")
    greedy = greedy_compare(first_texts(arms["A"][0]), first_texts(arms["B"][0]))
    gates = {
        "noise_max": round(noise, 4), "noise_ok": noise <= args.noise_max,
        "oracle_ok": agg_b.get("json_tool", {}).get("pass_rate", 1.0) == 1.0,
        "greedy_exact": all(g["exact"] for g in greedy.values()),
        "greedy_min_prefix_frac": min((g["prefix_frac"] for g in greedy.values()), default=1.0),
        "pair_composites": pair, "pairs_agree": all(p and p > 1.0 for p in pair) if pair else False,
    }
    rec = {"kind": exp_kind, "sha_a": shas.get("A"), "sha_b": shas.get("B"), "composite": comp,
           "ratios": ratios, "agg_a": agg_a, "agg_b": agg_b, "greedy": greedy, "gates": gates}
    return rc, rec


def cmd_aa(args) -> int:
    rc, rec = _interleaved(args, args.cmd, args.cwd, args.cmd, args.cwd, "aa")
    comp = rec["composite"] or 1.0
    rec["aa_pass"] = rec["gates"]["noise_ok"] and abs(comp - 1.0) <= args.noise_max
    rc.emit(**rec)
    print(json.dumps({k: rec[k] for k in ("composite", "ratios", "gates", "aa_pass")}, indent=2, default=str))
    print(f"aa_pass={rec['aa_pass']}")
    return 0 if rec["aa_pass"] else 3


def cmd_abab(args) -> int:
    rc, rec = _interleaved(args, args.cmd_a, args.cwd_a, args.cmd_b, args.cwd_b, "abab")
    g = rec["gates"]
    correct = g["oracle_ok"] and (g["greedy_exact"] or g["greedy_min_prefix_frac"] >= args.greedy_tolerance)
    improved = (rec["composite"] or 0) >= 1.0 + args.keep_min_gain and g["pairs_agree"]
    rec["decision"] = "KEEP" if (correct and improved and g["noise_ok"]) else (
        "DISCARD" if g["noise_ok"] else "INCONCLUSIVE(noise)")
    rec["hypothesis"] = args.hypothesis
    rc.emit(**rec)
    print(json.dumps({k: rec[k] for k in ("hypothesis", "decision", "composite", "ratios", "gates")}, indent=2, default=str))
    if args.write_ledger:
        cmd_ledger(args)
    return 0


def cmd_ledger(args) -> int:
    rows = []
    for f in sorted(RECEIPTS.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            try:
                j = json.loads(line)
            except ValueError:
                continue
            if j.get("kind") in ("abab", "aa", "summary"):
                rows.append(j)
    out = ["# mlx-dspark hill-climb ledger", "",
           "Generated by `bench_hillclimb.py ledger` from append-only `receipts/*.jsonl`. Do not hand-edit.", "",
           "| ts | exp | kind | hypothesis | sha A → B | composite | code | math | chat | ctx4096 | ctx8192 | noise | oracle | greedy | decision |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def f2(x, d=3):
        return "—" if x is None else f"{x:.{d}f}"
    for j in rows:
        if j["kind"] == "summary":
            a = j.get("agg", {})
            out.append(f"| {j['ts']} | {j['exp']} | run | | | | {f2(a.get('code', {}).get('tok_per_s'), 1)} | "
                       f"{f2(a.get('math', {}).get('tok_per_s'), 1)} | {f2(a.get('chat', {}).get('tok_per_s'), 1)} | "
                       f"{f2(a.get('ctx4096', {}).get('tok_per_s'), 1)} | {f2(a.get('ctx8192', {}).get('tok_per_s'), 1)} | | "
                       f"{a.get('json_tool', {}).get('pass_rate', '—')} | | |")
            continue
        r, g = j.get("ratios", {}), j.get("gates", {})
        out.append(f"| {j['ts']} | {j['exp']} | {j['kind']} | {j.get('hypothesis') or ''} | "
                   f"{j.get('sha_a')} → {j.get('sha_b')} | {f2(j.get('composite'))} | "
                   + " | ".join(f2(r.get(k)) for k in ("code", "math", "chat", "ctx4096", "ctx8192"))
                   + f" | {f2(g.get('noise_max'))} | {g.get('oracle_ok')} | "
                   f"{'exact' if g.get('greedy_exact') else f2(g.get('greedy_min_prefix_frac'), 2)} | "
                   f"{j.get('decision') or ('PASS' if j.get('aa_pass') else 'FAIL')} |")
    LEDGER.write_text("\n".join(out) + "\n")
    print(f"wrote {LEDGER} ({len(rows)} rows)")
    return 0


# ------------------------------------------------------------------ CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bench_hillclimb.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="sub", required=True)

    def common(sp):
        sp.add_argument("--exp", default=time.strftime("exp-%Y%m%d-%H%M%S"), help="experiment id (receipt file name)")
        sp.add_argument("--fixtures", default=str(DEFAULT_FIXTURES) if DEFAULT_FIXTURES.is_dir() else None,
                        help="dir with code/math/chat/ctx_sweep/json_tool.json (falls back to built-ins)")
        sp.add_argument("--model", default=None, help="model id for requests (default: first /v1/models)")
        sp.add_argument("--workloads", nargs="*", help="subset, e.g. code chat ctx4096 json_tool")
        sp.add_argument("--ctx-sizes", type=int, nargs="*", default=list(CTX_SIZES))
        sp.add_argument("--ctx-max-tokens", type=int, default=256, help=">=256 so each ctx point spans >=10 rounds")
        sp.add_argument("--max-tokens", type=int, default=256)
        sp.add_argument("--reps", type=int, default=5)
        sp.add_argument("--warmup", type=int, default=2)
        sp.add_argument("--cooldown", type=float, default=2.0, help="seconds between requests (thermal)")
        sp.add_argument("--block-cooldown", type=float, default=15.0, help="seconds after each server stop")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--keep-text", action="store_true", help="store generated text for every rep")
        sp.add_argument("--disk-floor", type=float, default=DISK_FLOOR_GIB)
        sp.add_argument("--noise-max", type=float, default=NOISE_MAX)
        sp.add_argument("--port", type=int, default=18190)

    sp = sub.add_parser("preflight", help="disk/fixtures/host check; no GPU")
    common(sp)
    sp.set_defaults(fn=cmd_preflight)

    sp = sub.add_parser("run", help="bench one server")
    common(sp)
    sp.add_argument("--url", help="attach to a running server (e.g. http://127.0.0.1:18105)")
    sp.add_argument("--serve-cmd", help="shell command that starts the server on --port")
    sp.add_argument("--cwd", default=None, help="cwd for --serve-cmd and for the git SHA")
    sp.add_argument("--greedy-ref", help="JSON of reference texts (from --save-greedy-ref on --mode baseline)")
    sp.add_argument("--save-greedy-ref", help="write this run's rep-0 texts as a greedy reference")
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("aa", help="A/A noise gate (same command, interleaved blocks)")
    common(sp)
    sp.add_argument("--cmd", required=True)
    sp.add_argument("--cwd", default=None)
    sp.add_argument("--blocks", type=int, default=2)
    sp.set_defaults(fn=cmd_aa)

    sp = sub.add_parser("abab", help="A/B keep/discard decision on two commits")
    common(sp)
    sp.add_argument("--cmd-a", required=True)
    sp.add_argument("--cwd-a", default=None, help="worktree of the parent commit")
    sp.add_argument("--cmd-b", required=True)
    sp.add_argument("--cwd-b", default=None, help="worktree of the candidate commit")
    sp.add_argument("--blocks", type=int, default=2, help="2 => A B B A (balanced)")
    sp.add_argument("--hypothesis", default="", help="e.g. H3 nax-verify-qmm")
    sp.add_argument("--keep-min-gain", type=float, default=KEEP_MIN_GAIN)
    sp.add_argument("--greedy-tolerance", type=float, default=1.0,
                    help="min prefix fraction when not exact (1.0 = exact required)")
    sp.add_argument("--write-ledger", action="store_true")
    sp.set_defaults(fn=cmd_abab)

    sp = sub.add_parser("ledger", help="regenerate LEDGER.md from receipts")
    sp.set_defaults(fn=cmd_ledger)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
