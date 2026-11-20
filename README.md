# R3AL.AI Inference Performance Trial — Context & Preparation

This README holds the full context for the 8-week R3AL.AI trial (Inference Performance Engineer): the original trial brief, the optimization-loop flowchart, and my preparation plan as a DAE (Howest) game development student.

**For Claude Code / AI assistants:** treat this file as the source of truth for what the trial asks. The brief (Part 1) defines the goals, SLOs, guards and deliverables; when code or decisions conflict with it, the brief wins. The plan (Part 3) is how I prepare before the trial starts. Key rules from the brief to respect in all code in this repo: measure everything (warm up, repeat, pin versions, keep losing experiments), never multiply isolated speedups into an end-to-end claim, keep failed requests in the denominator, and never put confidential prompts or client data in external logs.

## Contents

1. [Trial brief](#part-1--trial-brief)
2. [Optimization-loop flowchart](#part-2--optimization-loop-flowchart)
3. [Preparation plan](#part-3--preparation-plan)
4. [Appendix: 6-day primer outline](#appendix--6-day-inference-primer-outline)

---

# Part 1 — Trial brief

**R3AL.AI · 2-month trial brief — Inference Performance Engineer**

Artuur Demeyer · 8 weeks · start [date]

## Why this matters

We sell clients their own fine-tuned language model, running on a dedicated GPU, at a fixed monthly price. Two things decide whether that works: how many users one GPU can serve at the same time, and how fast each of them gets an answer. More concurrent users per GPU means lower cost and better margins. Lower latency means a product people actually want to use.

Your mission for these 8 weeks: build the system that finds a better way to run a given model on a given GPU, automatically, from engine settings down to kernels and bounded graph rewrites. Combine Hoid’s measured, agentic optimization loop with the model, GPU, decoding and serving levers Isoquant describes. The output is a reproducible serving profile and evidence that it works under load.

## The goal of three numbers

Maximize concurrent users within the speed, latency and quality guards. Use SLO-compliant output throughput as the tie-breaker. These are proposed starting SLOs; confirm and freeze them separately for each workload in week 1, before tuning. The current offer of 30–50 users is context, not a measured baseline or promised result.

| Metric | What we measure | Starting target |
| --- | --- | --- |
| Concurrent users | Cmax is the largest tested number of simultaneous requests that passes every serving guard in every repeat. | As high as possible per GPU; report each workload and the mixed workload. |
| Speed | Per-request decode rate = (output tokens − 1) / time from first to last token. Also report inter-token latency (ITL). | p05 decode rate ≥ 20 tokens/s; p95 ITL ≤ 100 ms. |
| Latency | Client-observed TTFT includes queueing. Record p50/p95/p99 and end-to-end latency. | p95 TTFT ≤ 1 s; p95 completion ≤ 17 s chat / 28 s long documents. |

- **Serving guard:** at least 95% of offered requests jointly meet TTFT, decode-rate and completion targets. Errors and timeouts ≤ 0.1%; no OOM, crash, invalid output or silent truncation. Keep failed requests in the denominator.

- **Quality guard:** on a frozen held-out task set, the lower bound of a paired 95% confidence interval for candidate minus approved reference score must be ≥ −1 absolute point on a 0–100 scale. No new critical failure on the fixed critical-case suite; freeze slice-specific floors in week 1. Inconclusive evidence does not pass.

- **Two workload profiles:** chat ~500 input / ~300 output tokens; long documents ~6,000 / ~500. Test both and a mixed trace, initially 80% chat / 20% documents by request count. Freeze the actual mix and length distributions in week 1.

## Disclosed methods and our engineering proposals

Hoid publicly describes a serialized tensor graph, agent-proposed local rewrites, independent numerical checks and measured whole-graph acceptance [1]. Its published examples export CUDA, Triton and CuTe kernels as PyTorch custom operations; the reported LLM tests use batch 1 on a B200 [2]. Those results do not establish multi-user serving gains on our GPU.

Isoquant publicly lists architecture-aware execution and mixed precision; kernel and memory optimization; speculative decoding; and KV cache and load balancing. It also describes workload evaluation, model tuning and specialist models [3]. These are disclosed categories, not a public recipe for its precision maps, kernels, draft models or scheduling algorithms.

Everything below is our proposed implementation and must earn its place through measurement. Use existing serving engines and a small rewrite adapter. A persistent megakernel that fuses a large decode region is an optional experiment, not a required compiler rebuild or a claim about either company’s undisclosed implementation.

## Ground rules

- **AI tools are expected:** Claude Code, Cursor, ChatGPT—use whatever makes you faster. Tell us how you used them. The agent proposes experiments; the fixed verifier decides what passes.

- **70% end to end beats 100% of one part:** one model, one GPU and one primary engine first. Build adapters for a second engine only if the baseline suggests a useful comparison. Full compiler infrastructure and new training pipelines are outside the core trial.

- **Stack:** most of the inference ecosystem is Python. Use C++/CUDA where it fits, including llama.cpp, custom kernels and profiling tools. Prefer supported backends over maintaining an engine fork.

- **Measure everything:** no result without a benchmark run. Warm up, repeat, pin versions and retain losing experiments. Do not multiply isolated speedups into an end-to-end claim.

- **Confidentiality:** use the base models and evaluation sets we provide. Use R3AL.AI accounts for client data or confidential material; keep private prompts out of external agent logs.

- **Rhythm:** a short Friday demo—what you measured, what improved, what is next. Daily 30-minute check-ins in weeks 1–2, then as needed. Go/no-go at the end of week 4.

## Phase 1 (weeks 1–2): the benchmark harness

One command starts a setup, drives its OpenAI-compatible endpoint and outputs comparable numbers. Week 1 freezes the model/GPU, budgets, SLOs, task scores, critical slices and workload definitions. Week 2 delivers repeatable baselines and the first bottleneck trace.

```bash
bench --profile baseline.yaml --workload chat,long,mixed
      --concurrency 1,2,4,8,16,32,64 --repeats 3
```

Baseline A is the current production setup or pinned engine default. Baseline B is the strongest supported stock configuration found in phase 2. Kernel and rewrite claims must beat B, not just eager PyTorch or an intentionally weak default.

## Phase 1: benchmark methodology and deliverables

- **Fix the experiment:** hash weights, tokenizer, adapters, prompts and evaluation set; pin engine/compiler commits, driver, CUDA, kernel backend and all flags. Record GPU SKU/VRAM, power cap, clocks, CPU/RAM and co-tenancy. Keep hardware and request semantics identical across comparisons.

- **Separate speed and quality:** capacity tests use fixed token lengths with EOS handling recorded; representative task tests retain normal stopping and score completeness. Fix sampling settings and seeds. Report actual generated tokens, reasoning tokens if present and any early stops; shorter or truncated answers are not a speedup.

- **Warm and repeat:** load/JIT/capture first, then warm for ≥ 2 minutes and until timings stabilize. For finalists at the capacity boundary, run 3 independent trials, each ≥ 10 minutes and ≥ 1,000 offered requests. Randomize A/B order; report every repeat, dispersion and confidence intervals. Shorter search runs only screen candidates.

- **Find the boundary:** closed-loop concurrency sweeps 1,2,4,8,16,32,64, then refine near failure. Cmax passes all repeats; do not extrapolate beyond the tested ceiling. Also replay open-loop arrivals at the passing request rate and at +20% for 5 minutes, with bounded admission, no unbounded queue and no client-generator bottleneck.

- **Avoid cache shortcuts:** use unique prefixes for the primary capacity result. Separately test a declared shared-prefix hit rate, with cold and warm caches. Test both individual workloads and the mixed trace so long prefills cannot hide decode starvation. Measure cold start separately from steady state.

- **Record the whole service:** request timestamps, TTFT, ITL, per-user rate, completion latency, offered/completed/SLO-compliant requests per second, output tokens/s, queue depth, errors, peak VRAM and cache occupancy. At overload, report rejections and recovery; rejections count as failed offered requests.

- **Economics:** cost per 1,000 SLO-compliant completions = GPU hourly rate × elapsed hours × 1,000 / compliant completions. Include every draft GPU, replica and idle reservation; state the rate assumption. Report optimization GPU hours separately.

Quality uses disjoint calibration, search-validation and sealed final-test sets. Size the final set in week 1 to resolve the 1-point margin; use paired bootstrap intervals on task units. Score required languages, long-context retrieval, structured output and client-critical tasks separately. Fix evaluators and rubrics; perplexity and token parity are diagnostics, not substitutes for task quality.

Output: versioned run manifests, raw request JSON, a one-page comparison report, baseline A profiles for both workloads and the mix, a quality report and a short profiler trace. Another engineer must reproduce Cmax within one refined concurrency step and median latency/throughput within 5%; otherwise investigate before claiming a gain.

**Done when:** *we have reproducible numbers on our main base model and current GPU, a frozen measurement contract and a ranked list of bottlenecks. If no setup meets an SLO, report Cmax = 0 and the limiting metric; agree any target change before the search, never after seeing a winner.*

## Phase 2 (weeks 3–4): configuration tuning

Find the best supported settings before changing kernels. Week 3 screens a small compatibility matrix. Week 4 re-tests the best few combinations under load and freezes stock baseline B and serving profile v1. Change one lever at a time, then test interactions among the winners.

- **Engine and architecture:** start with vLLM or SGLang on the main GPU; compare the other only if compatible. Use llama.cpp/GGUF for a relevant hardware path. Record dense versus MoE, GQA/MQA, head dimensions, context limit and adapter support; these constrain kernels, KV size and batching. Do not treat quantization formats and engines as interchangeable.

- **Architecture-aware mixed precision:** compare the approved BF16/FP16 reference with supported FP8 or INT8 paths and one 4-bit AWQ/GPTQ path. GGUF is a separate llama.cpp path. Use representative calibration data and record weight/activation/cache precision, group size, scales and accumulation precision. Retain higher precision for sensitive layers or operations where supported and validated; reject combinations without an efficient kernel on this GPU.

- **KV cache and memory:** use the engine’s paged cache [5]; tune cache dtype, block size where exposed, memory share and prefix retention. For conventional attention, estimate KV bytes/token as 2 × layers × KV heads × head dimension × bytes/element; add allocator, workspace, graph and draft-model overhead. Validate architecture-specific layouts separately. Leave ≥ 10% VRAM headroom at peak admitted load, or a larger measured safety margin.

- **Workload-aware serving:** tune continuous batching, max sequences, batched-token budget, chunked prefill and prefill/decode scheduling. Bound queue length and token admission using live KV demand. Compare prefix caching at the declared hit rate. On one GPU this means scheduling and admission; load balancing across replicas is optional. Test cancellation, cache eviction and long-request fairness.

- **Speculative decoding:** try one supported draft model or n-gram method at depths 2/4/8, including off. Measure accepted tokens per draft step, verifier cost, draft VRAM and end-to-end gains at low and target concurrency. Use exact target verification and correction for the configured sampling scheme [4]; do not accept unchecked draft tokens. A low-load win may lose capacity when the draft competes for memory or compute.

- **Model selection with a quality constraint:** keep same-model results as the primary track. If R3AL.AI permits, evaluate at most one smaller or already fine-tuned alternative on the identical task set and quality floor. Report it separately with its own tokenizer and task-level latency/cost; token/s alone is not comparable across tokenizers. No new distillation or specialist training campaign is required.

Output: profile v1 per model/GPU/workload, the supported compatibility matrix, a precision/quality report and ablations for the winning settings. Include engine launch flags, cache policy, admission limits, sampling contract, fallback and measured operating envelope.

**Done when:** *v1 improves repeatable Cmax over A while all guards pass, or documents a smaller latency/cost improvement at unchanged Cmax. At the week-4 review, keep the best feasible profile and select one profiler-backed kernel or graph opportunity. If tuning is saturated, narrow the next phase; do not promise a gain that the evidence cannot support.*

## Phase 3 (weeks 5–6): kernel and graph tuning

Go one layer deeper. Week 5 profiles the real serving path and tests existing kernels. Week 6 integrates one bounded graph rewrite or fusion candidate and validates it end to end. The core deliverable is a working measurement-and-rewrite path, even if the candidate is correctly rejected.

- **Profile prefill and decode separately:** use PyTorch profiler and Nsight Systems for host gaps, launch count, synchronization and transfers. Use Nsight Compute on the dominant kernels for HBM bandwidth, arithmetic intensity, tensor-core use, occupancy, registers, spills and shared memory. Capture low load and Cmax; a batch-1 bottleneck may disappear under batching.

- **Choose existing variants first:** supported FlashAttention/FlashInfer/Triton attention backends and compatible quantized GEMM kernels such as Marlin. Tune block sizes, warps and stages only where exposed. Compare CUDA graph capture and torch.compile modes with compilation time, graph-pool VRAM and dynamic-shape fallbacks recorded. CUDA graphs reduce launch overhead; they do not themselves fuse kernels.

- **Expose a bounded rewrite interface:** serialize one hot tensor subgraph or an FX/export region with named inputs/outputs, shapes, strides, dtype, device, masking and mutation/aliasing rules. Let the agent propose a versioned diff or custom-op replacement. Keep the surrounding engine intact; if it lacks a safe extension point, use a separate model adapter and label that result until serving integration passes.

- **Reduce memory traffic where it matters:** try an existing or small Triton fusion for residual add plus RMSNorm, or a compatible RoPE/cache-write path. Validate attention masks, positions, GQA mapping, quantization scales and KV layout. Reuse buffers and avoid redundant copies; retain a generic fallback for unsupported shapes. Your shader and Vulkan experience is useful here.

- **Check the replacement independently:** before timing, compare against the reference on random and representative tensors, supported shape boundaries, strides, long positions and adversarial values. Freeze per-dtype absolute/relative tolerances before search; check NaN/Inf, memory safety, logits and multi-step cache updates. Exercise concurrency, cancellation and fallback. Numerical agreement on samples is evidence, not a proof for every input.

- **Keep only service wins:** microbenchmark with synchronized GPU timing, then repeat the complete serving and task-quality tests against B and v1. Capture a before/after trace and an ablation. A faster kernel that reduces occupancy, increases memory pressure or breaks concurrency does not qualify.

### Bounded megakernel experiment

If traces show launch or intermediate-memory overhead dominates, time-box a persistent decode-region prototype to two engineering days after the core path works. Fuse a small supported region first; a whole-layer or whole-model megakernel is stretch only. Check register pressure, spills, global synchronization, KV writes and batch-size limits. Stop if integration or correctness consumes the time box; single-user gains alone do not justify replacing the serving engine.

Output: profile v2, the graph/rewrite artifact, numerical and task checks, a fallback switch and a short bottleneck report. Keep rejected candidates with their failure reasons.

**Done when:** *one candidate has passed through the complete rewrite/verifier path. Promote v2 only for a reproducible Cmax gain or a ≥ 5% latency or cost gain at unchanged Cmax, with the confidence interval excluding zero and every guard passing on both workloads and the mix. Otherwise retain v1 and explain the measured limit.*

## Phase 4 (weeks 7–8): the optimization loop

Turn phases 1 to 3 into one bounded loop: profile → identify bottleneck → propose a change → verify correctness → benchmark → keep if better and quality passes. Week 7 joins the pieces and tests failures. Week 8 freezes the code, re-runs finalists and hands over the results.

- **Search space:** a typed allowlist of supported precision, engine, cache, scheduling, speculation, kernel and bounded rewrite choices. Filter invalid architecture/GPU combinations before launching. Start from the best stock profile and keep an incumbent plus a Pareto log for concurrency, latency and cost.

- **Agent role:** read sanitized profiler summaries and past runs; state the hypothesis, expected mechanism and next experiment. Begin with a simple staged or random search as a control. The agent cannot edit SLOs, evaluators, sealed tests or acceptance code, and cannot promote a profile itself.

- **Budget and recovery:** freeze run/GPU-hour and spend caps in week 1; reserve at least 20% for final verification. Cache duplicate experiments. Bound compilation time, subprocess runtime and memory; stop on repeated failures or no progress. Run generated code in a disposable, restricted worker with no client credentials. Resume from a checkpoint and retain the last known good profile after a crash.

- **Safe acceptance:** reject unsupported shapes, quality failures, memory-safety errors and unstable results before ranking speed. Re-test finalists from a fresh process with independent seeds. Never promote a result outside its measured context, batch, dtype and GPU envelope; route unsupported cases to the reference path. Under overload, reject excess work predictably and recover without restart or cache corruption.

- **Unseen-model test:** hold back a second R3AL.AI-provided model from tuning. With a fixed budget and no manual edits during the run, produce its baseline, candidate profile and complete acceptance report. Improvement is the target. If nothing passes, returning the baseline with honest evidence is the required safe behavior, not a fabricated win.

Output per model/GPU: the best accepted config, kernel/rewrite hashes, pinned environment, workload/SLO contract, numerical and quality reports, raw benchmark records, experiment ledger and a one-command replay. Re-run when weights, adapters, GPU, engine or compiler changes; invalidate stale profiles by hash.

**Done when:** *another engineer can run the loop, replay the held-back-model result and recover from an injected failure. Demonstrate one accepted improvement where available; otherwise show a complete no-gain result and the bottleneck. Handover includes a canary and rollback runbook. Production promotion remains an R3AL.AI decision after the trial.*

## Optional if there is time

Take these in order, only after the harness, v1 and loop work. Stretch work must not consume the final verification reserve.

- **1. One further model or workload:** test transfer of the profile and bounded rewrite; or test the permitted smaller model against the fixed task-quality floor.

- **2. One deeper kernel experiment:** the time-boxed megakernel above, only with a measured bottleneck and a supported fallback. Avoid a compiler rewrite.

- **3. Hardware or scaling:** compare one rented alternative GPU, or a two-replica routing policy if hardware is already available. Multi-GPU tensor parallelism and prefill/decode disaggregation require separate budgets and are not core deliverables. Broader AMD/Intel and llama.cpp Vulkan/CPU comparisons remain follow-on work.

## What we provide

- **Hardware and budget:** a dedicated or bare-metal GPU with profiler access, plus a GPU budget of [€...] for the 8 weeks. Confirm hardware SKU, spending cap and usable profiling permissions on day 1.

- **Models and evaluation:** our base models, adapters and task evaluation sets, plus one held-back model by week 7. R3AL.AI identifies the approved quality reference and critical failure cases, and authorizes any model substitution.

- **Targets and decisions:** confirmed SLOs, workload mix, quality margins, critical-slice floors and experiment caps in week 1. Artuur Demeyer owns implementation, Friday demos and handover; R3AL.AI confirms constraints, the week-4 scope decision and any production rollout.

- **Support and access:** a mentor for daily 30-minute check-ins in weeks 1–2, then as needed and at the start of phase 3; repository access and R3AL.AI accounts from day 1.

## How we evaluate the trial

| What | How we judge it |
| --- | --- |
| Results | Measured Cmax, latency and cost against A and stock B, with quality and reliability guards intact. Report per workload and at a matched operating point. |
| Ships end to end | Harness and optimization loop run with one command; profiles replay, reject unsafe candidates and fall back safely. |
| Rigor | Pinned artifacts, raw results, repeated capacity tests, sealed quality checks and honest uncertainty. We can trust the numbers in front of a client. |
| Learning speed | How fast you become productive in Python, inference engines, graph tooling and GPU profiling; whether you choose useful experiments. |
| Communication | Friday demos and reports explain mechanisms, trade-offs, rejected ideas and remaining limits. A documented plateau is better than an unsupported speedup. |

At the end of week 8 we decide together on the next step. Welcome on board.

## Technical references

Public company descriptions establish attribution; papers explain general techniques. The detailed trial designs above are engineering proposals. Sources checked 17 November 2026. Published vendor results are not trial targets.

[1] Hoid — agentic compiler and verified graph rewrites. [https://runhoid.com/posts/rethinking-the-ai-compiler](https://runhoid.com/posts/rethinking-the-ai-compiler)

[2] Hoid — published model kernels and benchmark scope. [https://github.com/hoid-ai/hoid-optimized-models](https://github.com/hoid-ai/hoid-optimized-models)

[3] Isoquant — disclosed optimization categories and workload/model approach. [https://isoquant.ai/](https://isoquant.ai/)

[4] Leviathan et al. — exact speculative decoding. [https://arxiv.org/abs/2211.17192](https://arxiv.org/abs/2211.17192)

[5] Kwon et al. — paged KV cache management for serving. [https://arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)
---

# Part 2 — Optimization-loop flowchart

![Optimization loop: AI model → computational graph → AI optimization agent → propose rewrite → compile and benchmark → correct and faster?](flowchart.png)

The same loop as text (renders as a diagram on GitHub):

```mermaid
flowchart TD
    M[AI model] --> G[Computational graph]
    G --> A[AI optimization agent]
    A --> P[Propose graph or kernel rewrite]
    P --> B[Compile and benchmark]
    B --> Q{Correct and faster?}
    Q -- Yes --> K[Keep optimization]
    K --> A
    Q -- No --> A
```

This is the Hoid-style loop that Phase 4 of the brief turns into a bounded system: profile → identify bottleneck → propose a change → verify correctness → benchmark → keep only if it is better **and** passes the quality guard. In the trial, the agent only proposes; the fixed verifier and acceptance code decide what passes.

---

# Part 3 — Preparation plan

**Starting point:** game development student at DAE (Howest). Strong in C++, real-time graphics, shaders/Vulkan and GPU profiling. Gaps to close before the trial: the Python/ML ecosystem, LLM inference internals, serving engines, and benchmark statistics.

**Time budget:** about 4 weeks at 15–20 hours per week. Compress or stretch as needed, but keep the order.

## How game-dev skills translate

| Game dev concept | Equivalent in the trial |
|---|---|
| Frame-time budget, frame spikes (1% lows) | Latency SLOs, p95/p99 TTFT and inter-token latency |
| Draw-call batching, CPU-bound submission | Continuous batching, kernel launch overhead |
| Prerecorded command buffers | CUDA graphs (less launch overhead, no fusion) |
| Texture streaming, VRAM budgets | Paged KV cache, admission control, 10% VRAM headroom |
| Shader occupancy, register pressure, spills | Same metrics in Nsight Compute for CUDA/Triton kernels |
| Uber-shaders, persistent compute threads | The persistent megakernel experiment |
| Bandwidth-bound post-processing passes | Decode is memory-bandwidth bound; fusing RMSNorm + residual saves HBM traffic |
| RenderDoc / PIX / Nsight Graphics | Nsight Systems, Nsight Compute, PyTorch profiler |

## Gaps, in priority order

1. **Python tooling:** asyncio, numpy, pandas, uv, YAML configs, Linux over SSH.
2. **Transformer inference:** prefill vs. decode, attention, KV cache, GQA, sampling.
3. **Serving engines:** vLLM and SGLang launch flags, the OpenAI-compatible endpoint, batching settings.
4. **Benchmark statistics:** percentiles, repeats, bootstrap confidence intervals.
5. **GPU compute:** CUDA basics, then Triton, then Nsight tools for compute.
6. **Quantization and speculative decoding:** concepts first; depth comes during the trial.

## Week 0 (a few days): environment

- [ ] Get access to an NVIDIA GPU: own RTX card for small models, or rent by the hour (RunPod, Lambda, Vast.ai).
- [ ] Set up Linux or WSL2, git, uv, and PyTorch with CUDA.
- [ ] Sanity check: `torch.cuda.is_available()` and `nvidia-smi` under load.
- [ ] Start a learning log, including how AI tools (Claude Code, Cursor) helped and where they were wrong. The brief asks for this.

## Week 1: how LLM inference works

- [ ] Read the "From Neuron to LLM" slide deck selectively:
  - Part II (tokens, attention, transformer, generation): read fully.
  - Part IV (inference metrics, KV cache, bandwidth, quantization, batching, speculative decoding, engines): read fully.
  - Part I (training basics): skim. Part III (fine-tuning): skip, except the LoRA slide, because adapter support matters for serving.
  - Caveat: the deck's KV formula (2 × layers × d_model × bytes) assumes no GQA. Use the brief's formula below.
- [ ] Optional: Karpathy's "Let's build GPT", coding along.
- [ ] Understand why prefill is compute-bound and decode is memory-bandwidth-bound.
- [ ] Read the vLLM/PagedAttention paper (ref [5]) and the speculative decoding paper (ref [4]); focus on mechanisms and figures.
- [ ] Work out the KV cache by hand for a Llama-3-8B-style model (32 layers, 8 KV heads, head dim 128, FP16):
  - 2 × 32 × 8 × 128 × 2 bytes = **128 KiB per token**
  - A ~6,500-token long-document request needs ≈ 830 MB of KV cache.
  - Calculate how many such users fit on a 24 GB and an 80 GB GPU after the weights.

## Week 2: mini version of the Phase 1 harness (highest value)

1. [ ] Run vLLM with a small model (Qwen 2.5 1.5B or Llama 3.2 3B).
2. [ ] Write an async Python load generator against the OpenAI-compatible endpoint with streaming.
3. [ ] Record per request: TTFT, inter-token latencies, decode rate = (output tokens − 1) / (time first → last token).
4. [ ] Concurrency sweep 1, 2, 4 … 64 with repeats; report p50/p95/p99.
5. [ ] Paired bootstrap confidence interval in numpy (to understand the quality guard).
6. [ ] Compare against vLLM's built-in benchmark scripts as a sanity check.
7. [ ] Reproduce the traps on purpose: with vs. without warmup, shared vs. unique prompt prefixes (prefix caching inflates results).

## Week 3: GPU profiling and kernels

- [ ] CUDA basics: first chapters of *Programming Massively Parallel Processors* (Hwu, Kirk, El Hajj).
- [ ] Triton official tutorials: vector add, fused softmax, matmul, layer norm.
- [ ] Exercise: fused RMSNorm (+ residual) in Triton, verified against PyTorch with tolerances, timed with synchronized GPU timing.
- [ ] Profile a vLLM serving run with Nsight Systems (launch gaps, timelines).
- [ ] Open one attention or GEMM kernel in Nsight Compute: occupancy, memory throughput, registers.
- [ ] Follow GPU MODE lectures (YouTube) and Discord.

## Week 4: engine tuning, quantization, the brief itself

- [ ] Phase 2 rehearsal on the small model: BF16 vs. AWQ or FP8 in vLLM.
- [ ] Try `--max-num-seqs`, `--gpu-memory-utilization`, chunked prefill and prefix caching; measure the effect on capacity in your own harness.
- [ ] Try speculative decoding once; check at both low and high concurrency.
- [ ] Basics: CUDA graphs, `torch.compile` modes, a short torch.fx tutorial.
- [ ] Read references [1]–[3] (Hoid blog + repo, Isoquant) and summarize each in a few sentences.
- [ ] Write a one-page "my understanding of the brief + questions" document.

## Questions to bring on day 1

- Which GPU (SKU and VRAM), which base model, and what is the current production setup (baseline A)?
- What is the GPU budget, and are Nsight Compute permissions available?
- Which evaluation sets exist, what is the quality reference, which critical cases matter most?
- Which languages must be scored (Dutch, French, English)?
- Is there real traffic data for the 80/20 workload mix?

## If time is short

Priority order: Python + mini-harness (week 2) → inference fundamentals (week 1) → vLLM hands-on → profiling → Triton. Skip megakernel prep; it is optional in the brief. The evaluation rewards reliable, reproducible measurement and clear communication more than clever kernels: *a documented plateau is better than an unsupported speedup.*

---

# Appendix — 6-day inference primer outline

*Outline of the 24-page A4 PDF "Inference-Performance-6-Day-Primer.pdf" (delivered 18 Nov 2026), one chapter per workday before the trial.*


1. How an LLM produces text: tokens, layers, attention variants (GQA/MQA/MoE), prefill vs decode, KV cache formula + Llama-3.1-8B worked example (128 KiB/token), sampling. Hands-on: llama.cpp.
2. The GPU from the compute side: graphics-to-CUDA mapping, arithmetic intensity, roofline, why decode is memory-bound, bandwidth ÷ weight-bytes bound, RTX 3060 vs H100.
3. Serving metrics and engines: TTFT/ITL/decode rate/Cmax/goodput, how the SLO targets fit together, Little's law, closed vs open loop, continuous batching, PagedAttention, chunked prefill, prefix caching, vLLM/SGLang/llama.cpp. Hands-on: vLLM in WSL2 + vllm bench serve sweep.
4. Phase 2 levers: number formats, quantization (AWQ/GPTQ/FP8, scales, calibration), KV-cache dtype, speculative decoding, VRAM budget.
5. Kernels/graphs/profiling: Nsight Systems/Compute, FlashAttention, fused add+RMSNorm Triton sketch, CUDA graphs vs torch.compile vs FX export, numerical verification.
6. Measuring honestly: benchmark hygiene, CIs, paired bootstrap for the quality guard, cost formula, Phase 4 loop, 40-line async mini-harness.

Appendix: week-1 questions to ask, glossary, prioritised reading list.
