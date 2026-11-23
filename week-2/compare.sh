#!/usr/bin/env bash
# =============================================================================
# Week 2, task 6: cross-check my harness against vLLM's own benchmark.
#
# WHY
#   Don't trust a measuring tool you wrote yourself until it agrees with an
#   independent one. This script sends the SAME kind of load with:
#     A) my harness   : loadgen.py + metrics.py
#     B) vLLM's tool  : vllm bench serve
#   and prints their numbers side by side with the difference in %.
#   Small differences are expected (see EXPECTED DIFFERENCES below); a big
#   difference I can't explain probably means a bug in one of the two.
#
# WHAT "THE SAME LOAD" MEANS HERE
#   chat shape (~500 tokens in, exactly 300 out, EOS ignored), 16 simultaneous
#   users, 16 warmup + 64 measured requests, same sampling settings, same
#   endpoint (/v1/chat/completions), same running server.
#
# EXPECTED DIFFERENCES (the things to explain, not bugs)
#   1. Prompt content: vLLM's random dataset sends random tokens as ONE user
#      message and no system message, so Qwen's chat template adds its default
#      system prompt ("You are Qwen, created by Alibaba Cloud...") to every
#      request -> ~2 shared 16-token cache blocks -> some prefix cache hits for
#      vLLM, ~0% for mine. The script measures this.
#   2. Prompt length: vLLM counts --random-input-len WITHOUT the chat template,
#      mine counts the full prompt. 465 + ~35 template tokens ~= my 500.
#   3. Definitions: vLLM's TPOT per request = (e2e - ttft) / (tokens - 1),
#      which is 1 / my decode rate. ITL: both are pooled gaps between chunks.
#   4. Order: B always runs after A here (the brief wants randomized A/B
#      order); with a small sample, the second run may be slightly "warmer".
#   5. Small sample: 64 requests -> p95 is noisy for BOTH tools.
#
# PRACTICE SIZE: one level (c=16), one repeat, ~1-2 minutes of GPU time.
#
# HOW TO RUN (server must be running: week-2/server/serve.sh)
#   ./week-2/compare.sh
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"    # .../week-2
REPO="$(dirname "$HERE")"                # repo root (where the client env lives)
URL="http://127.0.0.1:8000"

# ---- frozen comparison settings --------------------------------------------
CONC=16             # simultaneous users
WARMUP=16           # warmup requests (1 round per user)
NUM=64              # measured requests (4 rounds per user)
OUT_TOKENS=300      # chat workload output length
VLLM_INPUT_LEN=465  # + ~35 chat-template tokens ~= 500, like my harness
# Same sampling as loadgen.py's SAMPLING dict
TEMP=0.7; TOP_P=0.8; TOP_K=20; REP_PEN=1.1

OUT="$HERE/compare/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"

# ---- 0. server up? ---------------------------------------------------------
curl -sf "$URL/version" >/dev/null || { echo "Server not reachable at $URL. Start week-2/server/serve.sh first."; exit 1; }

# Helper: total prefix-cache queries and hits so far (summed over labels),
# read from the server's /metrics page. Taking it before and after a run tells
# us how many prompt tokens came from cache DURING that run.
prefix_counters() {
  curl -s "$URL/metrics" | awk '
    /^vllm:prefix_cache_queries_total/ {q += $NF}
    /^vllm:prefix_cache_hits_total/    {h += $NF}
    END {printf "%d %d\n", q, h}'
}

# ---- A. my harness ---------------------------------------------------------
echo "== A) my harness: loadgen.py + metrics.py  (c=$CONC, $WARMUP warmup + $NUM measured)"
cd "$REPO"
uv run python week-2/loadgen.py --workload chat --concurrency "$CONC" \
  --warmup-requests "$WARMUP" --num-requests "$NUM" \
  --out-dir "$OUT/mine" --label "task 6 cross-check" | tail -2
MY_RUN="$(ls -d "$OUT"/mine/*/ | head -1)"
uv run python week-2/metrics.py "$MY_RUN" > /dev/null

# ---- B. vLLM's benchmark ---------------------------------------------------
# Runs from the server's environment, because that's where vLLM is installed.
echo
echo "== B) vllm bench serve  (same load)"
read -r Q0 H0 < <(prefix_counters)
cd "$HERE/server"
uv run vllm bench serve \
  --backend openai-chat --endpoint /v1/chat/completions --base-url "$URL" \
  --model Qwen/Qwen2.5-1.5B-Instruct --served-model-name qwen2.5-1.5b \
  --dataset-name random --random-input-len "$VLLM_INPUT_LEN" \
  --random-output-len "$OUT_TOKENS" --random-range-ratio 0 --ignore-eos \
  --max-concurrency "$CONC" --request-rate inf \
  --num-prompts "$NUM" --num-warmups "$WARMUP" --seed 0 \
  --temperature "$TEMP" --top-p "$TOP_P" --top-k "$TOP_K" --repetition-penalty "$REP_PEN" \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
  --save-result --result-dir "$OUT" --result-filename vllm_bench.json \
  --disable-tqdm > "$OUT/vllm_bench.log" 2>&1 \
  || { echo "vllm bench serve failed, see $OUT/vllm_bench.log"; tail -20 "$OUT/vllm_bench.log"; exit 1; }
read -r Q1 H1 < <(prefix_counters)
echo "   done (full output: $OUT/vllm_bench.log)"

# ---- C. side-by-side comparison --------------------------------------------
# A small Python program, fed in via a "heredoc" (everything up to PYEOF).
echo
cd "$REPO"
uv run python - "$MY_RUN" "$OUT/vllm_bench.json" "$((Q1 - Q0))" "$((H1 - H0))" "$OUT/comparison.json" <<'PYEOF'
import json, sys
import numpy as np

my_run, vllm_file, q, h, out_file = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
m = json.load(open(f"{my_run}/metrics.json"))["summary"]
man = json.load(open(f"{my_run}/manifest.json"))["result_summary"]
v = json.load(open(vllm_file))

# TPOT for my harness = 1 / decode rate per request (in ms), then percentiles.
# That is exactly vLLM's per-request TPOT definition.
per_req = [json.loads(l) for l in open(f"{my_run}/per_request.jsonl")]
tpot = [1000 / r["decode_rate_tok_s"] for r in per_req if r["phase"] == "measure" and r["decode_rate_tok_s"]]

rows = [
    # (name, mine, vllm, unit)
    ("TTFT p50",   m["ttft_s"]["p50"] * 1000, v["median_ttft_ms"], "ms"),
    ("TTFT p95",   m["ttft_s"]["p95"] * 1000, v["p95_ttft_ms"],    "ms"),
    ("ITL p50",    m["itl_s"]["p50"] * 1000,  v["median_itl_ms"],  "ms"),
    ("ITL p95",    m["itl_s"]["p95"] * 1000,  v["p95_itl_ms"],     "ms"),
    ("TPOT p50",   float(np.percentile(tpot, 50)), v["median_tpot_ms"], "ms"),
    ("E2E p50",    m["completion_s"]["p50"] * 1000, v["median_e2el_ms"], "ms"),
    ("output tok/s", m["throughput"]["output_tok_s"], v["output_throughput"], "tok/s"),
]

print(f"{'metric':<14}{'mine':>11}{'vLLM':>11}{'diff':>9}")
print("-" * 45)
result = {}
for name, mine, theirs, unit in rows:
    diff = (mine - theirs) / theirs * 100
    flag = "" if abs(diff) <= 10 else "   <- > 10%: explain or investigate"
    print(f"{name:<14}{mine:>9.1f} {unit:<1}{theirs:>9.1f}{diff:>+8.1f}%{flag}")
    result[name] = {"mine": mine, "vllm": theirs, "diff_pct": diff, "unit": unit}

# Context: are the two loads really the same?
my_in = man.get("prefix_cache_queries_during_run")
print()
print("Load check:")
print(f"  requests completed  mine {m['ok']}/{m['offered']}   vLLM {v['completed']}/{v.get('num_prompts', v['completed'])}")
print(f"  avg input tokens    mine {my_in / (m['offered'] + 16):.0f} (incl. warmup)   "
      f"vLLM {v['total_input_tokens'] / v['completed']:.0f}")
print(f"  output tokens/req   mine {300}   vLLM {v['total_output_tokens'] / v['completed']:.0f}")
print(f"  prefix cache hits   mine {man['prefix_cache_hit_rate_during_run']:.1%}   "
      f"vLLM {h / q:.1%} (incl. its warmup)" if q else "")
result["prefix_cache_hit_rate"] = {"mine": man["prefix_cache_hit_rate_during_run"], "vllm": h / q if q else None}
json.dump(result, open(out_file, "w"), indent=2)
print(f"\nSaved: {out_file}")
PYEOF
