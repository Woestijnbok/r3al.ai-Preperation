## Week 2: Mini version of the Phase 1 harness

### Plan

* Read primer chapters 3 and 6
* Make a server that loads a model on my PC
* Make a script that sends requests to this server using API HTTP calls

### What I learned
* The server startup (how long before ready to receive first request) can be cold when no previous compiled version where found or warm when it does
* A server which has handled many requests may be faster / hotter than one who has done none due to memory allocation and more
* KV-Cache can be different when Free VRAM is different aka different apps running so pin this make sure to freeze kv cache size and ping free vram
* Prefix cache hit's make the it seem faster than is actually happen make sure every prompt has a unique prefix to avoid this mainly increases TTFT due to prefill.
* The shared prefix here is hidden and comes from the Qwen model on the server.
* Server must use a separate config file so all requests are handled with the same setup
* I made a Python script that simulates N users sending M requests in total in a closed loop (each user sends its next request as soon as the previous one finishes). For every request it saves raw timestamps (send, each token's arrival, end) and token counts, including failed requests. Each run also saves a manifest with the frozen settings, versions, git commit and GPU state, so the run can be repeated.

### Open Questions

### What went wrong

### AI Use
