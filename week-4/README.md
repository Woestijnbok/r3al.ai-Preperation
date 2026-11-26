## Week 4: Engine tuning, quantization and the brief

### Plan

* Read primer chapter 4
* Make a profile runner that starts the server with a profile's flags, runs the sweep and stops the server again
* Re-measure baseline A today with the unchanged config
* Tune scheduler and memory levers one at a time: max-num-batched-tokens, max-num-seqs, prefix caching, KV cache size
* Compare BF16 vs AWQ (and FP8 if it runs) and check quality with a mini eval + paired bootstrap
* Try speculative decoding (n-gram depth 2/4/8 and off, optionally a 0.5B draft model) at low and high concurrency
* Compare CUDA graphs vs eager and do a small torch.fx rewrite with my Triton RMSNorm kernel
* Combine the winners into baseline B / profile v1 with an ablation table
* Read references [1]-[3] and write a one-page "my understanding of the brief + questions" document

### What I learned

### Open Questions

### What went wrong

### AI Use
