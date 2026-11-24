"""
Week 3, task 2, tutorial 05: layer norm (forward only) in Triton.

WHY THIS EXISTS
---------------
Every transformer layer normalizes each token's hidden vector (one row of
length "hidden size") before attention and before the MLP:

    LayerNorm: y = (x - mean(x)) / sqrt(var(x) + eps) * w + b
    RMSNorm:   y =  x            / sqrt(mean(x^2) + eps) * w        (Llama, Qwen)

RMSNorm is LayerNorm without the mean and without b. So this script is the
template for step 3 (fused residual-add + RMSNorm).

Like softmax, it is a row-wise, MEMORY-BOUND kernel: one program per row,
load the row once, do the reductions (mean, variance) in registers, write once.
The official tutorial also has a backward pass (for training); we skip it,
the trial is inference only.

TWO THINGS THAT ARE NEW COMPARED TO SOFTMAX
-------------------------------------------
  * FP16 in, FP32 math, FP16 out. Inputs are half precision (like a real
    model), but the mean and variance are accumulated in float32. Summing
    thousands of FP16 values in FP16 would lose precision (see the
    2^24 lesson of the CUDA reduction, which happens even earlier in FP16).
  * Real hidden sizes: 1536 (Qwen2.5-1.5B), 4096 (Llama-3-8B) ... several
    are not powers of two, so the mask matters.

WHAT THIS SCRIPT DOES
---------------------
  1. Checks the Triton kernel against torch.nn.functional.layer_norm.
  2. For 4096 rows (= 4096 tokens) and real hidden sizes, times three versions:
       triton : our fused kernel
       torch  : F.layer_norm (PyTorch's own fused kernel)
       naive  : LayerNorm written as separate PyTorch ops (unfused)
     GB/s counts useful bytes only: read x + write y (w and b are tiny).

HOW TO RUN
----------
    uv run python week-3/triton/05_layer_norm.py
"""

import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # pin, see 01_vector_add.py

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

# ============================================================================
# FROZEN SETTINGS
# ============================================================================
PEAK_GBPS = 360.0
ROWS = 4096
HIDDEN = [896, 1536, 2048, 3584, 4096, 5120, 8192]  # Qwen2.5 0.5B / 1.5B, ..., Qwen 7B, Llama 8B, ...
EPS = 1e-5
# FP16 output. Normalized values are ~N(0,1), where one FP16 step is ~0.001-0.002.
# A different summation order may change a value by one or two FP16 steps.
# Frozen before the first run.
RTOL, ATOL = 1e-2, 1e-2


# ============================================================================
# 1. THE KERNEL: one program = one row (one token)
# ============================================================================
@triton.jit
def layer_norm_kernel(x_ptr, y_ptr, w_ptr, b_ptr, row_stride, n_cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols

    # load the row, convert to float32 for the math
    x = tl.load(x_ptr + row * row_stride + cols, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / n_cols  # masked lanes are 0 -> do not change the sum
    xc = tl.where(mask, x - mean, 0.0)  # keep masked lanes at 0 for the variance too
    var = tl.sum(xc * xc, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)  # "reciprocal standard deviation"

    w = tl.load(w_ptr + cols, mask=mask)
    b = tl.load(b_ptr + cols, mask=mask)
    y = xc * rstd * w + b
    tl.store(y_ptr + row * row_stride + cols, y.to(tl.float16), mask=mask)  # back to FP16, one write


def triton_layer_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    block = triton.next_power_of_2(cols)
    num_warps = min(max(block // 256, 1), 8)  # tutorial's rule of thumb: longer row -> more warps
    y = torch.empty_like(x)
    layer_norm_kernel[(rows,)](x, y, w, b, x.stride(0), cols, EPS, BLOCK=block, num_warps=num_warps)
    return y


def naive_layer_norm(x, w, b):
    """Separate PyTorch ops: each line is one or more kernels and a VRAM round trip."""
    xf = x.float()
    mean = xf.mean(dim=1, keepdim=True)
    xc = xf - mean
    var = (xc * xc).mean(dim=1, keepdim=True)
    return (xc * torch.rsqrt(var + EPS) * w.float() + b.float()).half()


# ============================================================================
# 2. MAIN
# ============================================================================
def gbps(rows: int, cols: int, ms: float) -> float:
    return 2 * rows * cols * 2 / (ms * 1e-3) / 1e9  # read x + write y, 2 bytes each (FP16)


def make(cols: int):
    x = torch.randn(ROWS, cols, device="cuda", dtype=torch.float16) * 3 + 1  # nonzero mean on purpose
    w = torch.rand(cols, device="cuda", dtype=torch.float16) + 0.5
    b = torch.randn(cols, device="cuda", dtype=torch.float16) * 0.1
    return x, w, b


def main() -> None:
    torch.manual_seed(0)
    print(f"GPU: {torch.cuda.get_device_name()}, triton {triton.__version__}, torch {torch.__version__}\n")

    # ---- correctness first --------------------------------------------------
    worst = 0.0
    for cols in HIDDEN + [1, 1000, 3000]:
        x, w, b = make(cols)
        tri = triton_layer_norm(x, w, b)
        ref = F.layer_norm(x, (cols,), w, b, EPS)
        torch.testing.assert_close(tri, ref, rtol=RTOL, atol=ATOL)
        worst = max(worst, (tri.float() - ref.float()).abs().max().item())
    print(f"correctness: OK for hidden sizes {HIDDEN + [1, 1000, 3000]}, worst |err| = {worst:.4f}\n")

    # ---- speed ------------------------------------------------------------------
    print(f"{ROWS} rows (tokens), FP16; GB/s counts read x + write y")
    print(f"{'hidden':>6} {'triton':>8} {'torch':>8} {'naive':>8} {'triton/naive':>13} {'triton % peak':>14}")
    for cols in HIDDEN:
        x, w, b = make(cols)
        t_tri = triton.testing.do_bench(lambda: triton_layer_norm(x, w, b), quantiles=[0.5])
        t_tor = triton.testing.do_bench(lambda: F.layer_norm(x, (cols,), w, b, EPS), quantiles=[0.5])
        t_nai = triton.testing.do_bench(lambda: naive_layer_norm(x, w, b), quantiles=[0.5])
        g = [gbps(ROWS, cols, t) for t in (t_tri, t_tor, t_nai)]
        print(f"{cols:>6} {g[0]:>8.1f} {g[1]:>8.1f} {g[2]:>8.1f} {t_nai / t_tri:>12.2f}x {100 * g[0] / PEAK_GBPS:>13.1f}%")


if __name__ == "__main__":
    main()
