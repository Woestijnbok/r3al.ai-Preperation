## Week 4: Engine tuning, quantization and the brief

### Plan
- Read Chapter 4 of the primer.

### What I learned
- Quantinazing the weight whil most likely only speed up decode since we are memory bound here and thus smaller numeric values help. During preffil which is compute bound we can this can change the tensor and or kernel usage to it could very well be slower or faster, it could also implicitly cast the numeric values so than it would even be slower.
- The lower precision we go for the KV-Cache the bigger the impact will be on long chats/large prompts regarding quality.
- Speculative decoding increases arithmic intensity and pushes the decode closer to the ridge point. Especially when the small model's guesses are almost never accepted by the big, most of the compute is never actually being used. Having the small model also decreases the VRAM since it loads its own weights and kv cache and more. Basically it doesn't guarentee incrase of CMax, best to measure at higher user count/load.

### Open Questions

### What went wrong

### AI Use
