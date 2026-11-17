## 2026-11-17 — Week 0: environment + first GPU measurements

### Done
- Installed WSL2 (Ubuntu 24.04), git, build-essential, uv.
- Created project `~/r3al-prep` with torch, numpy, pandas, pyyaml.
- hello_gpu.py: confirmed CUDA works on my RTX 3060 (12 GB).
- precision_test.py: matmul 8192² at different number formats.

### Results (RTX 3060, single run, with warm-up)
| Format   | Matrix size | Measured      | Official peak |
|----------|-------------|---------------|---------------|
| float32  | 268 MB      | 9.6 TFLOPS    | ~12.7         |
| tf32     | 268 MB      | 13.4 TFLOPS   | ~12.7         |
| bfloat16 | 134 MB      | 26.3 TFLOPS   | ~25           |
| float16  | 134 MB      | 26.8 TFLOPS   | ~25           |
| int8     | 67 MB       | 22.3 TOPS     | ~100          |

### What I learned
- GPU work is asynchronous: without torch.cuda.synchronize() you only
  time the CPU queueing work (like submitting a command buffer).
- First call includes one-time setup -> always warm up before timing.
- FP16 above spec: GPU boost clock runs higher than advertised.
  Clocks must be recorded with every benchmark.
- Smaller formats always save VRAM, but are only faster to *compute*
  if the hardware AND the kernel support them (TF32 vs FP32, int8 result).
- Compute-bound vs memory-bound: speed = slowest of math or data loading.
  RTX 3060 tipping point ≈ 75 ops/byte (27 TFLOPS / 360 GB/s).
  Big matmul = compute-bound; LLM decode = memory-bound -> that's why
  quantization and batching increase users per GPU.
- nvidia-smi = monitoring (Task Manager), not profiling (Nsight).

### Open questions / next
- Why is int8 so slow? Hypothesis: torch._int_mm doesn't use the fast
  tensor-core kernel on Ampere. To check with torch.profiler kernel names.
- Repeat runs 3x to see the spread before trusting small differences.

### AI tool use
- Used Claude to plan prep and debug setup: apt in Windows cmd instead of
  WSL, uv not on PATH, running the script outside the project folder.
- Where it was wrong or unverified: it first reconstructed a "week 0"
  plan that didn't match the original one (I had to enable chat search).
  The int8 explanation is still a hypothesis, not checked.