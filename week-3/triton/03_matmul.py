"""
Week 3, task 2, tutorial 03: matrix multiplication (C = A @ B) in Triton.

WHY THIS EXISTS
---------------
Exercises 01 and 02 were MEMORY-bound (measured in GB/s). A big matmul is
COMPUTE-bound: every loaded number is reused many times, so the limit is how
fast the tensor cores can multiply. We measure it in TFLOPS
(1 TFLOPS = 10^12 floating-point operations per second; a matmul of
M x K times K x N does 2*M*N*K of them).

In an LLM, prefill is mostly big matmuls like this one. (Decode at small batch
is a matrix-VECTOR product: memory-bound again.)

HOW THE KERNEL WORKS: TILING
----------------------------
C is cut into tiles of BLOCK_M x BLOCK_N. One program computes one tile:
it walks along K in steps of BLOCK_K, each step loading a BLOCK_M x BLOCK_K
piece of A and a BLOCK_K x BLOCK_N piece of B, and multiplies them with
tl.dot (which uses the TENSOR CORES). A tile of A is reused for BLOCK_N
columns and a tile of B for BLOCK_M rows: bigger tiles = more reuse = fewer
bytes per FLOP. But bigger tiles also need more registers / shared memory,
and the 3060 has only 100 KB shared memory per SM. That trade-off is what
the tuning knobs are about:
    BLOCK_M, BLOCK_N, BLOCK_K : tile sizes
    num_warps                 : threads per program (x 32)
    num_stages                : how many K-steps are loaded ahead
                                (pipelining: load the next tile while
                                computing on this one)
    GROUP_M                   : program order, so neighbouring programs
                                reuse the same tiles while they are still
                                in the L2 cache

@triton.autotune tries every config in CONFIGS the first time it sees a new
(M, N, K), keeps the fastest, and reuses it afterwards. That first call is
slow (compiling + timing ~8 configs): another reason to warm up.

WHAT THIS SCRIPT DOES
---------------------
  1. Checks Triton AND cuBLAS (torch.matmul) against a float32 reference.
  2. For square FP16 matrices 512 ... 4096, prints TFLOPS for Triton and
     cuBLAS and the config autotune chose.
  3. At 4096, times EVERY config by hand so you can see how much the choice
     of tile sizes matters.

HOW TO RUN
----------
    uv run python week-3/triton/03_matmul.py
"""

import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # pin, see 01_vector_add.py

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

# ============================================================================
# FROZEN SETTINGS
# ============================================================================
SIZES = [512, 1024, 2048, 4096]
# FP16 output vs a float32 reference. FP16 has ~3 decimal digits and both
# Triton and cuBLAS round the result to FP16 once, plus a different
# summation order over K. Frozen before the first run.
RTOL, ATOL = 1e-2, 1e-2


def cfg(bm, bn, bk, stages, warps):
    return triton.Config(
        {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8},
        num_stages=stages,
        num_warps=warps,
    )


# A small, hand-picked search space that fits the 3060's 100 KB shared memory.
# (Configs that do not fit are skipped by autotune: they fail to compile.)
CONFIGS = [
    cfg(128, 128, 32, 4, 4),
    cfg(128, 128, 64, 3, 8),
    cfg(128, 64, 32, 4, 4),
    cfg(64, 128, 32, 4, 4),
    cfg(64, 64, 32, 5, 4),
    cfg(64, 64, 64, 3, 4),
    cfg(32, 64, 32, 5, 2),
    cfg(32, 32, 32, 4, 2),
]


# ============================================================================
# 1. THE KERNEL
# ============================================================================
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
):
    # ---- which output tile am I? (grouped order for L2 reuse) ---------------
    # Plain order would go along a row of tiles: tile (0,0), (0,1), (0,2) ...
    # each needing a different column-block of B. Grouped order walks down
    # GROUP_M tile-rows first, so programs running at the same time share
    # tiles of B that are still in L2.
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    group_size = GROUP_M * num_n
    first_m = (pid // group_size) * GROUP_M
    group_m = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group_size) % group_m
    pid_n = (pid % group_size) // group_m

    # ---- pointers to the first A and B tiles --------------------------------
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # rows of C (and A) I own
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # cols of C (and B) I own
    rk = tl.arange(0, BLOCK_K)
    # [:, None] and [None, :] turn two vectors into a 2-D grid of addresses.
    # Strides make this work for any memory layout (row-major, transposed...).
    a_ptrs = a_ptr + rm[:, None] * stride_am + rk[None, :] * stride_ak  # BLOCK_M x BLOCK_K
    b_ptrs = b_ptr + rk[:, None] * stride_bk + rn[None, :] * stride_bn  # BLOCK_K x BLOCK_N

    # ---- walk along K, accumulate in FLOAT32 --------------------------------
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_left = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=(rm[:, None] < M) & (rk[None, :] < k_left), other=0.0)
        b = tl.load(b_ptrs, mask=(rk[:, None] < k_left) & (rn[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)  # tensor cores: FP16 in, FP32 accumulate
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # ---- write my tile of C once, as FP16 ------------------------------------
    c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.float16), mask=(rm[:, None] < M) & (rn[None, :] < N))


# The autotuned version: same kernel, picks the best config per (M, N, K).
matmul_autotuned = triton.autotune(configs=CONFIGS, key=["M", "N", "K"])(matmul_kernel)


def _launch(kernel, a, b, c, **meta):
    M, K = a.shape
    _, N = b.shape
    grid = lambda m: (triton.cdiv(M, m["BLOCK_M"]) * triton.cdiv(N, m["BLOCK_N"]),)  # noqa: E731
    kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        **meta,
    )


def triton_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    c = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=torch.float16)
    _launch(matmul_autotuned, a, b, c)
    return c


def triton_matmul_fixed(a, b, config: triton.Config) -> torch.Tensor:
    """Same kernel with ONE config forced (no autotune), for the config sweep."""
    c = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=torch.float16)
    _launch(matmul_kernel, a, b, c, **config.kwargs, num_warps=config.num_warps, num_stages=config.num_stages)
    return c


def describe(c: triton.Config) -> str:
    k = c.kwargs
    return f"{k['BLOCK_M']}x{k['BLOCK_N']}x{k['BLOCK_K']} w{c.num_warps} s{c.num_stages}"


def tflops(n: int, ms: float) -> float:
    return 2 * n**3 / (ms * 1e-3) / 1e12


# ============================================================================
# 2. MAIN
# ============================================================================
def main() -> None:
    torch.manual_seed(0)
    print(f"GPU: {torch.cuda.get_device_name()}, triton {triton.__version__}, torch {torch.__version__}\n")

    # ---- correctness first: both against a float32 reference ----------------
    for m, n, k in [(512, 512, 512), (1000, 777, 1234), (2048, 2048, 4096)]:  # odd shapes test masks
        a = torch.randn(m, k, device="cuda", dtype=torch.float16)
        b = torch.randn(k, n, device="cuda", dtype=torch.float16)
        ref = (a.float() @ b.float()).half()
        tri, cub = triton_matmul(a, b), a @ b
        torch.testing.assert_close(tri, ref, rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(cub, ref, rtol=RTOL, atol=ATOL)
        print(
            f"correct {m}x{k} @ {k}x{n}: max |err| triton {(tri.float() - ref.float()).abs().max():.4f}, "
            f"cuBLAS {(cub.float() - ref.float()).abs().max():.4f}"
        )

    # ---- speed vs size ----------------------------------------------------------
    print(f"\nFP16 square matmul, TFLOPS = 2*n^3 / time")
    print(f"{'n':>5} {'triton':>8} {'cuBLAS':>8} {'triton/cuBLAS':>14}  autotune picked")
    for n in SIZES:
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        b = torch.randn(n, n, device="cuda", dtype=torch.float16)
        triton_matmul(a, b)  # first call runs the autotuner (slow, not timed)
        t_tri = triton.testing.do_bench(lambda: triton_matmul(a, b), quantiles=[0.5])
        t_cub = triton.testing.do_bench(lambda: a @ b, quantiles=[0.5])
        print(
            f"{n:>5} {tflops(n, t_tri):>8.1f} {tflops(n, t_cub):>8.1f} {t_cub / t_tri:>13.0%}  "
            f"{describe(matmul_autotuned.best_config)}"
        )

    # ---- every config by hand at the largest size -----------------------------
    n = SIZES[-1]
    a = torch.randn(n, n, device="cuda", dtype=torch.float16)
    b = torch.randn(n, n, device="cuda", dtype=torch.float16)
    print(f"\nevery config at n = {n} (tile MxNxK, warps, stages):")
    for c in CONFIGS:
        try:
            ms = triton.testing.do_bench(lambda: triton_matmul_fixed(a, b, c), quantiles=[0.5])
            print(f"  {describe(c):<22} {tflops(n, ms):>6.1f} TFLOPS")
        except Exception as e:  # e.g. needs more shared memory than the SM has
            print(f"  {describe(c):<22} FAILED: {type(e).__name__}")


if __name__ == "__main__":
    main()
