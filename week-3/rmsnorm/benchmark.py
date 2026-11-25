"""
Week 3, task 3: time the fused add + RMSNorm kernel against the alternatives.

WHY THIS EXISTS
---------------
verify.py says the kernel is CORRECT. This script asks whether it is FASTER,
and against what. The brief: kernel claims must beat the strongest existing
option (baseline B), not just plain PyTorch. So we compare four versions:

  eager torch     plain PyTorch (Hugging Face style): ~8 small kernels, fp32
                  temporaries. The "weak default": easy to beat.
  triton unfused  OUR kernels, but add and norm as 2 launches (5 passes).
                  Compared with the fused one, this isolates the gain of
                  FUSING ALONE.
  triton fused    the candidate: 1 launch, 4 passes.
  vLLM fused      vLLM's own CUDA kernel (vllm._custom_ops.fused_add_rms_norm),
                  what the serving engine already uses = the real bar.
                  Only available when vLLM is installed (see HOW TO RUN).

PREDICTION FIRST, THEN MEASURE
------------------------------
Memory-bound -> time ~ bytes moved. Unfused = 5 passes over the data, fused
= 4, so for BIG inputs we predict unfused / fused ~ 5/4 = 1.25x.
For TINY inputs (decode: 1-32 tokens) the data is a few KB and the time is
mostly launch overhead: 2 launches vs 1 -> up to ~2x. The table prints the
measured ratio next to the prediction.

WHAT IT MEASURES
----------------
  * shapes: hidden 1536 (Qwen2.5-1.5B) and 4096 (Llama-3-8B), tokens from 1
    (decode, batch 1) to 16384 (a big prefill chunk). BF16, like a served model.
  * before timing: every version's max error vs the reference is printed,
    a quick sanity check (verify.py is the real check, for our kernel).
  * time: median of triton.testing.do_bench (warmup + repeats, L2 flushed),
    in microseconds; p20-p80 spread printed for the fused kernel.
  * GB/s for the fused kernel = 4 passes x tokens x hidden x 2 bytes / time.
  * outputs are PRE-ALLOCATED for our kernels and vLLM works in place, so we
    time the kernels, not memory allocation. (vLLM overwrites its inputs on
    every call; the values drift but stay finite, and timing does not depend
    on the values.)

HOW TO RUN
----------
  Without vLLM (main project env: torch 2.15, triton 3.9):
      uv run python week-3/rmsnorm/benchmark.py
  With vLLM (the week-2 server env: vLLM 0.33, torch 2.14, triton 3.8):
      uv run --project week-2/server python week-3/rmsnorm/benchmark.py
  The two envs have different torch/triton versions: compare rows WITHIN one
  run, not across runs.
"""

import torch
import triton
from fused_add_rmsnorm import EPS, eager_torch, fused_add_rmsnorm, reference, unfused_triton

try:
    from vllm import _custom_ops as vllm_ops

    HAVE_VLLM = True
except Exception:  # not installed in this env
    HAVE_VLLM = False

# ============================================================================
# FROZEN SETTINGS
# ============================================================================
SEED = 0
DTYPE = torch.bfloat16
HIDDEN = [1536, 4096]
TOKENS = [1, 32, 256, 4096, 16384]
PEAK_GBPS = 360.0
PREDICTED_BIG = 5 / 4  # unfused / fused when memory-bound


def make_impls(x, r, w):
    """Each entry: name -> zero-argument function that does one full call.
    Buffers are allocated here, outside the timed region."""
    y_buf, r_buf = torch.empty_like(x), torch.empty_like(x)
    impls = {
        "eager torch": lambda: eager_torch(x, r, w),
        "triton unfused": lambda: unfused_triton(x, r, w, out=y_buf, residual_out=r_buf),
        "triton fused": lambda: fused_add_rmsnorm(x, r, w, out=y_buf, residual_out=r_buf),
    }
    if HAVE_VLLM:
        xv, rv = x.clone(), r.clone()  # vLLM is in-place: give it its own copies

        def vllm_call():
            vllm_ops.fused_add_rms_norm(xv, rv, w, EPS)  # xv <- y, rv <- x + r
            return xv, rv

        impls["vLLM fused"] = vllm_call
    return impls


def sanity_errors(x, r, w):
    """Max |y error| vs the reference for every version, on fresh copies (vLLM overwrites)."""
    y_ref, _ = reference(x, r, w)
    errs = {}
    for name, fn in make_impls(x.clone(), r.clone(), w).items():
        y, _ = fn()
        errs[name] = (y.double() - y_ref.double()).abs().max().item()
    return errs


def main() -> None:
    torch.manual_seed(SEED)
    print(f"GPU: {torch.cuda.get_device_name()}, torch {torch.__version__}, triton {triton.__version__}")
    print(f"vLLM: {'available' if HAVE_VLLM else 'NOT installed in this env (run with --project week-2/server)'}")
    print(f"dtype {str(DTYPE).split('.')[1]}, times are medians in microseconds\n")

    for hidden in HIDDEN:
        w = (torch.rand(hidden, device="cuda") + 0.5).to(DTYPE)

        # ---- sanity check once per hidden size --------------------------------
        x = torch.randn(256, hidden, device="cuda").to(DTYPE)
        r = torch.randn(256, hidden, device="cuda").to(DTYPE)
        errs = sanity_errors(x, r, w)
        print(f"hidden {hidden}: max |y err| vs reference: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))

        names = list(make_impls(x, r, w).keys())
        header = f"{'tokens':>7} " + " ".join(f"{n:>15}" for n in names)
        print(header + f" {'fused GB/s':>11} {'% peak':>7} {'unfused/fused':>14} {'predicted':>10}")

        for tokens in TOKENS:
            x = torch.randn(tokens, hidden, device="cuda").to(DTYPE)
            r = torch.randn(tokens, hidden, device="cuda").to(DTYPE)
            times = {}
            for name, fn in make_impls(x, r, w).items():
                times[name] = triton.testing.do_bench(fn, quantiles=[0.5, 0.2, 0.8])  # ms: median, p20, p80
            us = {k: v[0] * 1e3 for k, v in times.items()}

            bytes_fused = 4 * tokens * hidden * 2 + hidden * 2  # x, r in; y, r out; + weight
            gbps = bytes_fused / (us["triton fused"] * 1e-6) / 1e9
            ratio = us["triton unfused"] / us["triton fused"]
            pred = f"{PREDICTED_BIG:.2f}x" if tokens >= 4096 else "launch-bound"
            row = f"{tokens:>7} " + " ".join(f"{us[n]:>15.1f}" for n in names)
            print(row + f" {gbps:>11.1f} {100 * gbps / PEAK_GBPS:>6.1f}% {ratio:>13.2f}x {pred:>10}")
            lo, hi = times["triton fused"][1] * 1e3, times["triton fused"][2] * 1e3
            if tokens == TOKENS[-1]:
                print(f"{'':>7} (fused p20-p80 at {tokens} tokens: {lo:.1f}-{hi:.1f} us)")
        print()


if __name__ == "__main__":
    main()
