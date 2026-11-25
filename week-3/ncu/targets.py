"""
Week 3, task 5: small programs that each run ONE kind of kernel, for Nsight Compute.

WHY THIS EXISTS
---------------
Nsight Compute (ncu) looks at one kernel launch in detail, by replaying it
many times while reading hardware counters. It needs a program that launches
the kernel. This file is that program for the Python/Triton/PyTorch kernels.
(The CUDA kernels from task 1 are profiled straight from their binaries.)

Each target:
  1. builds its inputs,
  2. calls the kernel WARMUP times (Triton compiles on the first call; GPU
     clocks and caches settle),
  3. calls it once more: that is the launch ncu profiles. profile_kernels.py
     tells ncu to skip the first WARMUP matching launches.

TARGETS
-------
  rmsnorm      task 3's fused add + RMSNorm (Triton), 4096 tokens x 4096 hidden, BF16
  matmul       task 2's Triton matmul, 4096 x 4096 x 4096 FP16, ONE fixed config
               (128x128x32, 4 warps, 4 stages): autotune would launch every
               config and ncu would profile the wrong one
  qwen_gemm_1  the matmul that dominated the vLLM trace (step 4): Qwen2.5-1.5B's
               MLP gate_up projection, x[T, 1536] @ W[1536, 17920], BF16,
               with T = 1 token (decode, 1 user)   -> cuBLAS picks a GEMV kernel
  qwen_gemm_16 the same weight with T = 16 tokens (decode, 16 users = Cmax)
               -> cuBLAS picks a tensor-core GEMM kernel
               (vLLM stores the weight as [out, in] and computes x @ W^T, so do we)

HOW TO RUN
----------
Not meant to be run by hand (it does almost nothing visible). profile_kernels.py
runs it under ncu:
    .venv/bin/python week-3/ncu/targets.py rmsnorm
"""

import importlib
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE.parent / "rmsnorm"), str(HERE.parent / "triton")]

WARMUP = 3  # profile_kernels.py skips this many matching launches
QWEN_HIDDEN, QWEN_GATE_UP = 1536, 2 * 8960  # Qwen2.5-1.5B: hidden 1536, intermediate 8960 (gate + up merged)


def target_rmsnorm():
    from fused_add_rmsnorm import fused_add_rmsnorm

    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    r = torch.randn_like(x)
    w = torch.rand(4096, device="cuda", dtype=torch.bfloat16) + 0.5
    y, r_out = torch.empty_like(x), torch.empty_like(x)
    return lambda: fused_add_rmsnorm(x, r, w, out=y, residual_out=r_out)


def target_matmul():
    mm = importlib.import_module("03_matmul")  # file name starts with a digit, so no plain `import`
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    cfg = mm.cfg(128, 128, 32, 4, 4)
    return lambda: mm.triton_matmul_fixed(a, b, cfg)


def make_qwen_gemm(tokens: int):
    def target():
        x = torch.randn(tokens, QWEN_HIDDEN, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(QWEN_GATE_UP, QWEN_HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.02
        return lambda: torch.nn.functional.linear(x, w)  # = x @ w.T

    return target


TARGETS = {
    "rmsnorm": target_rmsnorm,
    "matmul": target_matmul,
    "qwen_gemm_1": make_qwen_gemm(1),
    "qwen_gemm_16": make_qwen_gemm(16),
}


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in TARGETS:
        sys.exit(f"usage: targets.py {{{','.join(TARGETS)}}}")
    torch.manual_seed(0)
    run = TARGETS[sys.argv[1]]()
    for _ in range(WARMUP + 1):  # the last call is the profiled one
        run()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
