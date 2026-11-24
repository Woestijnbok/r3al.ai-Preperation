"""
Week 3, task 2, tutorial 01: vector add in Triton.

WHY THIS EXISTS
---------------
Same job as week-3/cuda/01_vector_add.cu (c = a + b), now in Triton, so you
can compare the two languages side by side. It is purely memory-bound, so the
only number that matters is GB/s: how close do we get to the 360 GB/s of the
RTX 3060?

THE BIG DIFFERENCE WITH CUDA
----------------------------
In CUDA one THREAD handled one element. In Triton one PROGRAM (= one CUDA
block) handles BLOCK elements at once, written as vector operations:
    offs = pid * BLOCK + tl.arange(0, BLOCK)   # BLOCK indices at once
The Triton compiler decides how those BLOCK elements are spread over threads.

WHAT THIS SCRIPT DOES
---------------------
  1. Checks the Triton kernel against PyTorch (a + b) for several sizes,
     including sizes that are NOT a multiple of BLOCK (tests the mask).
  2. Times Triton and PyTorch for sizes from 4 K to 64 M elements and prints
     GB/s. Small sizes fit in the 2.25 MB L2 cache or are dominated by launch
     overhead; only the big sizes measure VRAM bandwidth.
  3. At the largest size, tries BLOCK = 128 ... 8192 to show the effect of
     the one knob this kernel has.

HOW TO RUN
----------
    uv run python week-3/triton/01_vector_add.py
"""

import os

# Pin Triton's FP-fusion flag BEFORE importing triton. "Fusion" here means the
# compiler may turn a*b + c into one FMA instruction (one rounding instead of
# two). That changes the last bits of results, and Triton 3.10 flips the
# default. Pinning it keeps results identical across upgrades (brief: pin all flags).
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

# ============================================================================
# FROZEN SETTINGS
# ============================================================================
PEAK_GBPS = 360.0  # RTX 3060 spec sheet
DEFAULT_BLOCK = 1024
SIZES = [2**12, 2**16, 2**20, 2**24, 2**26]
BLOCK_SWEEP = [128, 256, 512, 1024, 2048, 4096, 8192]
CHECK_SIZES = [1, 1000, 98_765, 2**20 + 3]  # odd sizes -> the last program is partial


# ============================================================================
# 1. THE KERNEL
# ============================================================================
@triton.jit
def add_kernel(a_ptr, b_ptr, c_ptr, n, BLOCK: tl.constexpr):
    # tl.constexpr = known at compile time -> Triton compiles one version per BLOCK value
    pid = tl.program_id(axis=0)  # which program am I?          (= blockIdx.x)
    offs = pid * BLOCK + tl.arange(0, BLOCK)  # my BLOCK element indices
    mask = offs < n  # False for indices past the end (= `if (i < n)`)
    a = tl.load(a_ptr + offs, mask=mask)  # masked lanes are not read
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(c_ptr + offs, a + b, mask=mask)  # masked lanes are not written


def triton_add(a: torch.Tensor, b: torch.Tensor, block: int = DEFAULT_BLOCK) -> torch.Tensor:
    c = torch.empty_like(a)
    n = a.numel()
    grid = (triton.cdiv(n, block),)  # number of programs = ceil(n / BLOCK)
    add_kernel[grid](a, b, c, n, BLOCK=block)  # the [grid] is like <<<blocks, ...>>>
    return c


# ============================================================================
# 2. HELPERS
# ============================================================================
def bench_ms(fn) -> float:
    """Median time in ms. do_bench warms up, repeats, and flushes the L2 cache
    between runs so we measure VRAM, not cache."""
    return triton.testing.do_bench(fn, quantiles=[0.5])


def gbps(n: int, ms: float) -> float:
    return 3 * n * 4 / (ms * 1e-3) / 1e9  # read a, read b, write c; 4 bytes per float


# ============================================================================
# 3. MAIN
# ============================================================================
def main() -> None:
    torch.manual_seed(0)
    print(f"GPU: {torch.cuda.get_device_name()}, triton {triton.__version__}, torch {torch.__version__}\n")

    # ---- correctness first --------------------------------------------------
    for n in CHECK_SIZES:
        a = torch.randn(n, device="cuda")
        b = torch.randn(n, device="cuda")
        # exact: one float add rounds the same way everywhere
        torch.testing.assert_close(triton_add(a, b), a + b, rtol=0, atol=0)
    print(f"correctness: OK for sizes {CHECK_SIZES}\n")

    # ---- speed vs size --------------------------------------------------------
    print(f"{'n':>10} {'triton GB/s':>12} {'torch GB/s':>11} {'triton % peak':>14}")
    for n in SIZES:
        a = torch.randn(n, device="cuda")
        b = torch.randn(n, device="cuda")
        t_tri = bench_ms(lambda: triton_add(a, b))
        t_tor = bench_ms(lambda: a + b)
        print(f"{n:>10} {gbps(n, t_tri):>12.1f} {gbps(n, t_tor):>11.1f} {100 * gbps(n, t_tri) / PEAK_GBPS:>13.1f}%")

    # ---- the one knob: BLOCK ------------------------------------------------
    n = SIZES[-1]
    a = torch.randn(n, device="cuda")
    b = torch.randn(n, device="cuda")
    print(f"\nBLOCK sweep at n = {n}:")
    print(f"{'BLOCK':>6} {'GB/s':>8}")
    for block in BLOCK_SWEEP:
        print(f"{block:>6} {gbps(n, bench_ms(lambda: triton_add(a, b, block))):>8.1f}")


if __name__ == "__main__":
    main()
