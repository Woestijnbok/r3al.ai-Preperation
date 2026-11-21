## Week 1: How LLM inference works

### Plan

* \[ ] Primer ch. 1–2 (tokens, attention, GQA, prefill vs decode, KV cache, roofline). Slides Part II/IV only where the primer is thin.
* \[ ] Karpathy "Let's build GPT": type it myself in `train.py`. No AI-written code; Claude only explains errors or quizzes me afterwards.
* \[ ] Extension: add a KV cache to `generate()`.

  * \[ ] Time with vs without cache at a few context lengths (synchronize, warmup, 3 repeats).
  * \[ ] Time prefill (first forward pass) and decode (per-token steps) separately.
* \[ ] KV-cache calculations (below).
* \[ ] vLLM/PagedAttention paper: sections 1–4 + figures.
* \[ ] Speculative decoding paper: the algorithm and why acceptance keeps the output distribution exact.

### KV-cache calculations

Formula: KV bytes/token = 2 × layers × KV heads × head dim × bytes/element. Leave ≥ 10% VRAM headroom.

|Model|Layers|KV heads|Head dim|dtype|KiB/token|Weights (GB)|
|-|-|-|-|-|-|-|
|Llama-3-8B|32|8|128|FP16|||
|Qwen2.5-1.5B|28|2|128|BF16|||

Long-document users (\~6,500 tokens) that fit:

|GPU|Llama-3-8B|Qwen2.5-1.5B|
|-|-|-|
|RTX 3060, 12 GB|||
|24 GB|||
|80 GB|||

Prediction for week 2: Qwen2.5-1.5B batch-1 decode ceiling on the 3060 ≈ 360 GB/s ÷ weight bytes = \_\_\_ tokens/s.

### Measurements (KV-cache extension)

Setup: `uv run python kv_bench.py [--device=cpu]`, nanoGPT char model (10.65M params) trained on Shakespeare, float32, no torch.compile, greedy decoding, 64 new tokens per run, warmup 3, median of 5 repeats (min–max in brackets). torch 2.15.0+cu132, WSL2.
Verify passed on both: identical generated text, max logits difference 3.1e-06.

"No cache" and "KV cache" are whole-run time ÷ 64 (prefill averaged in). "Decode ms/token" is the decode steps alone (closest to ITL, single user, in-process).

**GPU: RTX 3060 12 GB**

|Prompt|No cache ms/token|KV cache ms/token|Speedup|Prefill ms|Decode ms/token|
|-|-|-|-|-|-|
|8|3.83 (3.60–5.02)|5.27 (4.38–5.51)|0.73x|2.99|4.93 (3.84–5.83)|
|32|6.23 (4.14–9.73)|5.24 (3.82–8.13)|1.19x|3.10|4.90 (4.06–5.10)|
|64|4.05 (3.77–5.10)|5.55 (4.49–7.53)|0.73x|6.54|4.62 (4.10–5.28)|
|128|4.57 (4.10–4.95)|4.68 (4.32–5.46)|0.97x|3.45|3.86 (3.79–4.95)|
|192|5.81 (4.98–6.64)|3.79 (3.77–4.74)|1.53x|3.41|4.10 (3.74–4.67)|

**CPU**

|Prompt|No cache ms/token|KV cache ms/token|Speedup|Prefill ms|Decode ms/token|
|-|-|-|-|-|-|
|8|4.57 (4.52–5.45)|3.35 (3.16–4.65)|1.36x|3.11|3.55 (3.08–6.33)|
|32|5.44 (5.23–5.81)|3.33 (3.24–3.60)|1.63x|3.67|3.69 (3.36–4.66)|
|64|6.62 (6.38–10.88)|3.52 (3.36–4.24)|1.88x|4.90|3.70 (3.36–4.42)|
|128|12.02 (10.53–13.18)|4.36 (3.96–4.71)|2.76x|9.03|4.33 (3.78–5.16)|
|192|13.01 (12.94–15.70)|3.97 (3.87–5.57)|3.27x|12.31|3.92 (3.85–4.45)|

## Week 1 Reflection

### Done

* 

### What I learned

* KV cache only really helped if we ran this small model on the CPU since there it was compute bound and thus the bigger the prompt the larger the compute become and the more rewarding the KV cache become
* GPU was never compute or memory bound here using the small model that's why there is almost no difference between having a kv chache or not it was always overhead/ call bound aka python sending instructions to the gpu
* KV cache helps storing the key and value of the previous token's that were generated and of the prompt instead of doing it everytime for all tokens per new output token.

### Open questions / next

* Why is int8 slow? (carried over from week 0, park until week 4 quantization)
* How does CUDA graphs fix the GPU part of call bound

### AI tool use

* 

### What went wrong

* 

