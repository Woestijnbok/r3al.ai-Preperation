#!/usr/bin/env bash
# Start the vLLM OpenAI-compatible server for week 2.
# Every flag is explicit so the run is reproducible. loadgen.py stores this
# whole file (and its sha256) in every run's manifest.json.
set -euo pipefail
cd "$(dirname "$0")"

# Model and pinned HF snapshot. Defaults = the week-2 baseline (BF16 Qwen2.5-1.5B).
# Week 4's profile runner can override them through environment variables,
# e.g. MODEL=Qwen/Qwen2.5-1.5B-Instruct-AWQ REVISION=<commit> for the AWQ test.
# Without those variables this script starts exactly the same server as before.
MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
REVISION="${REVISION:-989aa7980e4cf806f80c7fef2b1adb7bc71aa306}"   # pinned HF snapshot

# No CUDA toolkit (nvcc) in WSL: FlashInfer sampler JIT-compiles and fails, so use the PyTorch sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0

# FROZEN:
#  --kv-cache-memory-bytes fixed KV cache size in bytes (6.06 GiB, the value vLLM suggested).
#                         Without it the KV cache = whatever VRAM happens to be free at
#                         startup, so Cmax could change between runs with an identical config
#                         (seen: 6.21 GiB vs 6.41 GiB). If free VRAM is too low, startup now
#                         FAILS loudly instead of silently giving a smaller cache.
#  --generation-config vllm  ignore the model's generation_config.json defaults
#                         (temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.1),
#                         so nothing is applied that the client did not send explicitly.
#  --gpu-memory-utilization 0.85  still needed: vLLM checks at startup that this share of
#                         VRAM is free. Without it the default is 0.92 (11.04 GiB), and
#                         Windows already uses ~1 GiB, so startup failed. The KV cache size
#                         itself comes from --kv-cache-memory-bytes, not from this.
#  --seed 0               fixed engine seed.
exec uv run vllm serve "$MODEL" \
  --revision "$REVISION" \
  --served-model-name qwen2.5-1.5b \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-memory-bytes 6509378560 \
  --generation-config vllm \
  --seed 0 \
  "$@"
