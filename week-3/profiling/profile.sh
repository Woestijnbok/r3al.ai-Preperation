#!/usr/bin/env bash
# =============================================================================
# Week 3, task 4: record what vLLM does on the GPU (PyTorch profiler).
#
# WHY
#   Until now we measured vLLM from the OUTSIDE (TTFT, ITL, tokens/s from
#   loadgen.py). A profiler records the INSIDE: every GPU kernel, every CUDA
#   call from the CPU, and every gap where the GPU waits. The brief wants
#   "the first bottleneck trace" in trial week 2 and starts phase 3 with
#   profiling: find out WHERE the time goes before optimizing anything.
#
# WHY THE PYTORCH PROFILER AND NOT NSIGHT SYSTEMS
#   The plan was Nsight Systems (nsys 2026.5). On this machine (WSL2, driver
#   621.24) nsys records all CPU-side CUDA calls but ZERO GPU kernels, even
#   for a 10-line PyTorch script (tested: `nsys stats` says "does not contain
#   CUDA kernel data"; --cuda-flush-interval did not help). The PyTorch
#   profiler uses the same NVIDIA tracing library (CUPTI) and DOES see the
#   kernels, and vLLM has it built in. On a real Linux GPU server (the trial)
#   nsys should work; re-test it there.
#
# WHAT IT DOES (one server run, two captures)
#   1. Starts the week-2 vLLM server (week-2/server/serve.sh, unchanged flags)
#      plus --profiler-config, which adds two endpoints: POST /start_profile
#      and POST /stop_profile. Nothing is recorded until /start_profile.
#   2. Waits until the server answers.
#   3. For each capture (1 user, then 16 users = week-2 chat Cmax):
#        a. warmup: a short loadgen run, NOT recorded
#        b. POST /start_profile  -> recording on
#        c. the measured loadgen run (chat: ~500 in / 300 out tokens)
#        d. POST /stop_profile   -> vLLM writes the trace (can take a while)
#        e. moves vLLM's files into captures/<timestamp>/<c01|c16>/
#   4. Stops the server, then runs summarize.py on both captures.
#
# PROFILER SETTINGS (--profiler-config)
#   profiler=torch                 the PyTorch profiler, inside vLLM's model process
#   torch_profiler_with_stack=false  no Python call stacks: much smaller trace, less overhead
#   torch_profiler_use_gzip=true   compress the trace (still tens of MB)
#
# WARNING: profiling slows vLLM down (the profiler records every op on the
# CPU too). Use these captures to see WHERE time goes, not for speed numbers;
# those come from the harness without profiling.
#
# OUTPUT  week-3/profiling/captures/<timestamp>/
#   c01/, c16/   *.pt.trace.json.gz  the timeline: open it at https://ui.perfetto.dev
#                                    (drag the file in; it stays in your browser)
#                *.profiler_out.txt  vLLM's own table of the top ops/kernels
#   summary.md   text summary from summarize.py
#   server.log, loadgen/   server output and the raw loadgen records
#
# HOW TO RUN (no other vLLM server may be running on port 8000)
#   week-3/profiling/profile.sh
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."  # repo root

# ---- FROZEN SETTINGS ---------------------------------------------------------
WORKLOAD=chat
CAPTURES=("c01 1 4" "c16 16 32")  # name, concurrency, measured requests (~10-15 s each)
URL=http://127.0.0.1:8000
READY_TIMEOUT_S=600
TRACE_TIMEOUT_S=300  # writing a trace of ~1M events can take a minute or two

ID=$(date +%Y%m%d-%H%M%S)
OUT=$(pwd)/week-3/profiling/captures/$ID
RAW=$OUT/raw  # vLLM writes here; we sort the files per capture afterwards
mkdir -p "$OUT/loadgen" "$RAW"
echo "output: $OUT"

PROFILER_CONFIG=$(printf '{"profiler":"torch","torch_profiler_dir":"%s","torch_profiler_with_stack":false,"torch_profiler_use_gzip":true}' "$RAW")

# ---- 1. start the server with the profiler endpoints (recording OFF) ---------
bash week-2/server/serve.sh --profiler-config "$PROFILER_CONFIG" >"$OUT/server.log" 2>&1 &
SERVER_PID=$!

cleanup() {  # always stop the server, also on Ctrl+C or an error
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

# ---- 2. wait until it answers --------------------------------------------------
echo -n "waiting for the server"
for ((t = 0; t < READY_TIMEOUT_S; t += 5)); do
    if curl -s -m 2 "$URL/v1/models" >/dev/null; then echo " ready after ${t}s"; break; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo; echo "server died, see $OUT/server.log"; exit 1; fi
    echo -n "."; sleep 5
done
curl -s -m 2 "$URL/v1/models" >/dev/null || { echo "server not ready after ${READY_TIMEOUT_S}s"; exit 1; }

loadgen() {  # concurrency, requests, label
    uv run python week-2/loadgen.py --url "$URL" --workload "$WORKLOAD" \
        --concurrency "$1" --num-requests "$2" --out-dir "$OUT/loadgen" --label "$3" | tail -2
}

# ---- 3. the captures ------------------------------------------------------------
for spec in "${CAPTURES[@]}"; do
    read -r name conc n <<<"$spec"
    echo "== $name: $conc user(s), warmup (not recorded)"
    loadgen "$conc" "$conc" "warmup before $name"

    echo "== $name: recording $n requests"
    curl -sf -X POST "$URL/start_profile" >/dev/null
    loadgen "$conc" "$n" "captured $name"
    curl -sf -m "$TRACE_TIMEOUT_S" -X POST "$URL/stop_profile" >/dev/null

    # vLLM may still be writing after /stop_profile returns (there can be more
    # than one file: the API server's CPU trace and the model process's trace).
    # Done = at least one trace, every .gz is complete, and nothing changed in 6 s.
    echo -n "waiting for the trace files"
    last="" stable=0
    for ((t = 0; t < TRACE_TIMEOUT_S; t += 2)); do
        now=$(find "$RAW" -type f -printf '%s %p\n' 2>/dev/null | sort)
        ok=1
        compgen -G "$RAW/*.pt.trace.json.gz" >/dev/null || ok=0
        for gz in "$RAW"/*.pt.trace.json.gz; do [[ -e "$gz" ]] && { gzip -t "$gz" 2>/dev/null || ok=0; }; done
        if ((ok)) && [[ "$now" == "$last" ]]; then ((++stable)); else stable=0; fi
        ((stable >= 3)) && { echo " done"; break; }
        last=$now
        echo -n "."; sleep 2
    done
    mkdir -p "$OUT/$name"
    find "$RAW" -mindepth 1 -maxdepth 1 -exec mv {} "$OUT/$name/" \;
done

# ---- 4. stop the server, summarize ---------------------------------------------
cleanup
trap - EXIT
rmdir "$RAW" 2>/dev/null || true
echo "== summarizing"
uv run python week-3/profiling/summarize.py "$OUT"
