## Week 1 Reflection

### Plan
- Read Primer chapter 1 and 2.
- Watch Karpathy "Let's build GPT" and follow along.
- Use Claude Code to add the KV Cache extension.
- Time with vs without a KV-Cache at a few context lengths & GPU vs CPU.
- Calculate the KV-Cache for different models and check if it can be run on different GPU's.
- Calculate the Parameter weight of different models.
- Read Efficient Memory Management for Large Language Model Serving with PagedAttention paper.
- Read Fast Inference from Transformers via Speculative Decoding paper.

### What I learned
- To calculate the KV-Cache in bytes per token 2 × layers × KV heads × head dim × bytes of parameter numeric type.
- When trying to figure out if the KV-Cache for certain chats / context lenghts will fit on a GPU always leave headroom spare space i.e. 10% of VRAM should be free.
- KV cache only really helped if we ran this small model on the CPU since there it was compute bound and thus the bigger the prompt the larger the compute become and the more rewarding the KV cache become.
- GPU was never compute or memory bound here using the small model that's why there is almost no difference between having a kv chache or not it was always CPU call overhead bound aka python sending instructions to the gpu.
- KV cache helps storing the key and value of the previous token's that were generated and of the prompt instead of doing it everytime for all tokens per new output token. It would also run the whole model again per token if not using KV cache.
- KiB is not the same as KB and same goes for GiB and GB it's a difference of 1.024.
- The KV Cache and parameter weight is not the only thing that uses the VRAM so can't just conclude Cmax based on those values.
- Normal Attention huge KV-Cache blocks per user would be stored even tho most of it was never fully used sometimes user prompt would be to small since we couldn't guess how long the answer would be and the whole KV-Cache block would never be used or be half empty for a long time until used. Also there would be gaps between those block to small to fit another in so that memory couldn't be used, overall it causeed a lot of unused memory.
- PagedAttention split those huge KV-Cache blocks into smaller ones that didn't need to be placed after each other but could be looked up using a virtual table. If the user needed more memory a new block was created way more memory efficient. Also  possible for different users to share those smaller blocks when they share the same info/context/prefix.
- Speculative decoding during decoding we are memory bound not compute bound since we generate token per token, but we can use a small model to guess the next x tokens and make the big model check those guesses if it agrees we keep going if it      doesn't the big model picks the next token and removes the remaining guesses -> repeat cycle. This works since we are not compute bound and can do some calculations while we wait for the data.
- The big model checks all guesses in one pass checking 4 tokens is cheaper or about the same as generating 1 for the big model since we are decoding and are memory bound. Important to note here is that the quality of the generated tokens is exactly the same.
- This is only works if we are not compute bound and also increases the VRAM usage and thus could reduce the CMax by hindering the KV-Cache.
- Cmax can be limited by many factors if it fails any of the SLO Targets (The pass fail targets) i.e. TTFT or ITL or quality of generated tokens. So CMax could be reached before the KV-Cache become to big for the VRAM.

### What went wrong
- Fully Understanding the full video about making a GPT but starting, the first 20 ish minutes i could follow but after that it was really hard to do so.

### AI tool use
- Claude code again for most of the code generation and script runs.
- Used claude to summarize what was usefull for me in the 2 papers.

### Open questions / next
- How does CUDA graphs fix CPU call bound problem?
- Why is the quality of the speculative decoding of tokens the same?