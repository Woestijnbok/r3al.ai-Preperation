## Week 1: How LLM inference works

### Plan

* Primer chapter 1 and 2.
* Karpathy "Let's build GPT" watched full video and cloned repository.
* Used Claude Code to add the KV Cahce extension.
* Time with vs without cache at a few context lengths & GPU vs CPU
* KV-cache calculations (below).
* Parameter weight calculations.
* Read Efficient Memory Management for Large Language Model Serving with PagedAttention paper.
* Read Fast Inference from Transformers via Speculative Decoding paper.

### KV-cache calculations

Formula: KV bytes/token = 2 × layers × KV heads × head dim × bytes/element.

|Model|Layers|KV heads|Head dim|dtype|KiB/token|Weights (GB)|
|-|-|-|-|-|-|-|
|Llama-3-8B|32|8|128|FP16|128|16|
|Qwen2.5-1.5B|28|2|128|BF16|28|3|

Long-document users (\~6,500 tokens) that fit, leave ≥ 10% VRAM headroom.

|GPU|Llama-3-8B|Qwen2.5-1.5B|
|-|-|-|
|RTX 3060, 12 GB|0|41|
|24 GB|6|99|
|80 GB|65|370|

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

RTX 3060 has about 360GB/s bandwith so would handle about 120tokens/s on Qwen (360/3).

## Week 1 Reflection

### What I learned

* KV cache only really helped if we ran this small model on the CPU since there it was compute bound and thus the bigger the prompt the larger the compute become and the more rewarding the KV cache become
* GPU was never compute or memory bound here using the small model that's why there is almost no difference between having a kv chache or not it was always overhead/ call bound aka python sending instructions to the gpu
* KV cache helps storing the key and value of the previous token's that were generated and of the prompt instead of doing it everytime for all tokens per new output token. It would also run the whole model again per token if not using KV cache.
* KV Cache in KiB/Token calculation parameter weight calculation.
* The KV Cache and parameter weight is not the only thing that uses the VRAM so can't just conclude Cmax based on those values.
* Before PagedAttention huge KV-Cache blocks per user would be stored even tho mostly it was never fully used sometimes user prompt would be to small since we couldn't guess of long the answer would be and never used or would be half empty for a long time until used. Also there would be gaps between those block to small to fit another in so that memory couldn't be used overall a lot of unused memory
* PagedAttention split those huge KV-Cache blocks into smaller ones that didn't need to be placed after each other but could be looked up using a virtual table. If the user needed more memory a new block was created way more memory efficient. Also possible for different users to share to smaller blocks when they share the same info / context/ prefix
* Increased user in memory since more users could fit their KV-Cache at the same time
* Speculative decoding during decoding we are memory bound not compute bound since we generate token per token, but we can use a small model to guess the next x tokens and make the big model check those guesses if it agrees we keep going if it doesn't the big model picks the next token and removes the remaining guesses -> repeat cycle. This works since we are not compute bound and can do some calculations while we wait for the data.
* The big model checks all guesses in one pass checking 4 tokens is cheaper or about the same as generating 1 for the big model.
* The quality of the tokens is exactly the same.
* This is only works if we are not compute bound and also increases the VRAM usage and thus could reduce the CMax by hindering KV_Cache
* Cmax can also be limited by latency before being memory bound


### Open questions / next

* Why is int8 slow? (carried over from week 0, park until week 4 quantization)
* How does CUDA graphs fix the GPU part of call bound
* Why is the quality of the speculative decoding of tokens the same

### AI tool use

* Claude code again for most of the code generation and measurements, KV Calculations were done by me.
* Used claude to summarize what was usefull for me in the 2 papers.

### What went wrong

* Understanding the full video about making a GPT but starting to understand some of the recurring terms like KV-Cache and why it's useful.

