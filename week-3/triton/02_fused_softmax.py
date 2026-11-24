"""
Week 3, task 2, tutorial 02: fused softmax in Triton.

WHY THIS EXISTS
---------------
Softmax turns a row of scores into probabilities:
    y = exp(x - max(x)) / sum(exp(x - max(x)))
(subtracting the max keeps exp() from overflowing; the result is the same).

Written in plain PyTorch it is 5 separate kernels (max, subtract, exp, sum,
divide). Each one reads its input from VRAM and writes its output to VRAM.
A FUSED kernel loads each row ONCE, does all 5 steps in registers, and writes
ONCE. Same math, far fewer bytes -> faster. This is the "bandwidth win, not a
FLOP win" from primer chapter 5, and exactly the shape of RMSNorm (step 3):
one row, one reduction, one write.

WHAT THIS SCRIPT DOES
---------------------
  1. Checks the Triton kernel against torch.softmax, including row lengths
     that are not a power of two (tests the mask).
  2. For 4096 rows and row lengths 256 ... 16384, times three versions:
       triton  : our fused kernel
       torch   : torch.softmax (PyTorch's own, already fused, kernel)
       naive   : the 5-step PyTorch version (unfused)
     and prints GB/s counting only USEFUL bytes (read x once, write y once).
     The naive version moves more bytes than that, so its GB/s comes out low:
     that gap IS the cost of not fusing.

HOW TO RUN
----------
    uv run python week-3/triton/02_fused_softmax.py
"""

import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # pin, see 01_vector_add.py

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

# ============================================================================
# FROZEN SETTINGS
# ============================================================================
PEAK_GBPS = 360.0
ROWS = 4096
COLS = [256, 1000, 1024, 2048, 3000, 4096, 8192, 16384]
# Tolerance for float32 output, frozen before the first run. Softmax values
# are in [0, 1]; our sum runs in a different order than PyTorch's, so allow a
# few float32 rounding steps but nothing more.
RTOL, ATOL = 1e-5, 1e-6


# ============================================================================
# 1. THE KERNEL: one program = one row
# ============================================================================
@triton.jit
def softmax_kernel(x_ptr, y_ptr, row_stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)  # BLOCK = next power of 2 >= n_cols
    mask = cols < n_cols
    # Load the whole row into registers. Masked (missing) positions get -inf,
    # so they do not change the max and exp(-inf) = 0 does not change the sum.
    x = tl.load(x_ptr + row * row_stride + cols, mask=mask, other=-float("inf"))

    x = x - tl.max(x, axis=0)  # reduction 1: the compiler builds the warp/shared-memory tree
    num = tl.exp(x)
    den = tl.sum(num, axis=0)  # reduction 2
    tl.store(y_ptr + row * row_stride + cols, num / den, mask=mask)  # ONE write


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    block = triton.next_power_of_2(cols)
    # More warps for longer rows: a 16384-float row held by 4 warps (128
    # threads) would be 128 values per thread -> too many registers -> spills.
    num_warps = 4 if block <= 2048 else 8 if block <= 4096 else 16
    y = torch.empty_like(x)
    softmax_kernel[(rows,)](x, y, x.stride(0), cols, BLOCK=block, num_warps=num_warps)
    return y


def naive_softmax(x: torch.Tensor) -> torch.Tensor:
    """5 separate kernels, each a full trip through VRAM."""
    m = x.max(dim=1, keepdim=True).values  # read x
    z = x - m  # read x, write z
    num = torch.exp(z)  # read z, write num
    den = num.sum(dim=1, keepdim=True)  # read num
    return num / den  # read num, write y


# ============================================================================
# 2. MAIN
# ============================================================================
def gbps(rows: int, cols: int, ms: float) -> float:
    return 2 * rows * cols * 4 / (ms * 1e-3) / 1e9  # useful bytes: read x + write y


def main() -> None:
    torch.manual_seed(0)
    print(f"GPU: {torch.cuda.get_device_name()}, triton {triton.__version__}, torch {torch.__version__}\n")

    # ---- correctness first --------------------------------------------------
    for cols in COLS:
        x = torch.randn(ROWS, cols, device="cuda") * 5  # *5: bigger spread, exp() works harder
        torch.testing.assert_close(triton_softmax(x), torch.softmax(x, dim=1), rtol=RTOL, atol=ATOL)
    print(f"correctness: OK for {ROWS} rows x {COLS} cols (rtol={RTOL}, atol={ATOL})\n")

    # ---- speed ------------------------------------------------------------------
    print(f"{ROWS} rows; GB/s counts useful bytes only (read x + write y)")
    print(f"{'cols':>6} {'triton':>8} {'torch':>8} {'naive':>8} {'triton/naive':>13} {'triton % peak':>14}")
    for cols in COLS:
        x = torch.randn(ROWS, cols, device="cuda")
        t_tri = triton.testing.do_bench(lambda: triton_softmax(x), quantiles=[0.5])
        t_tor = triton.testing.do_bench(lambda: torch.softmax(x, dim=1), quantiles=[0.5])
        t_nai = triton.testing.do_bench(lambda: naive_softmax(x), quantiles=[0.5])
        g = [gbps(ROWS, cols, t) for t in (t_tri, t_tor, t_nai)]
        print(f"{cols:>6} {g[0]:>8.1f} {g[1]:>8.1f} {g[2]:>8.1f} {t_nai / t_tri:>12.2f}x {100 * g[0] / PEAK_GBPS:>13.1f}%")


if __name__ == "__main__":
    main()
