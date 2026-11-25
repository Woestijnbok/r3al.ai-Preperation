"""
Week 3, task 3: fused residual-add + RMSNorm in Triton (the kernels).

WHY THIS EXISTS
---------------
Every transformer layer does this (twice: before attention and before the MLP):

    s        = x + residual                              # residual add
    residual = s                                         # kept for the next layer
    y        = s / sqrt(mean(s^2) + eps) * weight        # RMSNorm

Done as two kernels, `s` is written to VRAM by the add and read straight back
by the norm. One FUSED kernel keeps `s` in registers:

                       reads          writes           passes over a row
    unfused (2 kernels) x, residual, s  s, y            5
    fused   (1 kernel)  x, residual     residual, y     4

Same math, 20% fewer bytes and one launch less. Decode is memory-bound, so
bytes are time (primer ch. 5).

This file only DEFINES things. verify.py checks them, benchmark.py times them.

WHAT IS IN HERE
---------------
  fused_add_rmsnorm(x, residual, weight)  THE CANDIDATE: one Triton kernel
  unfused_triton(x, residual, weight)     two Triton kernels (add, then norm)
                                          -> isolates the gain of fusing alone
  eager_torch(x, residual, weight)        plain PyTorch, like Hugging Face's
                                          LlamaRMSNorm (many small kernels)
  reference(x, residual, weight)          the "correct answer" for verify.py

THE CONTRACT (what "correct" means, decided before writing the kernel)
---------------------------------------------------------------------
  * inputs x, residual: 2-D [tokens, hidden], same dtype (fp32 / fp16 / bf16);
    rows may be padded (row stride > hidden), but each row must be contiguous.
  * s is computed in FLOAT32, then:
      residual_out = s rounded to the input dtype   (must match the reference EXACTLY)
      y            = s * rsqrt(mean(s^2) + eps) * weight, math in float32,
                     rounded to the input dtype once at the end
  * outputs may alias inputs (out=x, residual_out=residual: in-place, like vLLM).
    Safe because each program reads its whole row before writing it.
  * hidden > MAX_FUSED_HIDDEN -> not supported by the kernel (a whole row must
    fit in registers): falls back to eager_torch (the brief: "retain a generic
    fallback for unsupported shapes").
"""

import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # pin, see week-3/triton/01_vector_add.py

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

EPS = 1e-6  # Qwen2.5 / Llama-3 use 1e-6 / 1e-5; fixed here for all scripts
MAX_FUSED_HIDDEN = 16384  # larger rows -> fallback (register pressure / spills)


# ============================================================================
# 1. THE CANDIDATE: fused add + RMSNorm, one program = one row (one token)
# ============================================================================
@triton.jit
def _fused_add_rmsnorm_kernel(
    x_ptr, r_ptr, w_ptr, y_ptr, r_out_ptr,
    stride_x, stride_r, stride_y, stride_r_out,
    n_cols, eps,
    BLOCK: tl.constexpr,
):
    # int64: row * stride overflows int32 for big tensors (2^31 elements = 4 GB bf16)
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)  # BLOCK = next power of 2 >= hidden
    mask = cols < n_cols

    # ---- read x and residual ONCE, go to float32 ----------------------------
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
    s = x + r  # the residual add: stays in registers, never goes to VRAM in between

    # ---- write the new residual (rounded to the input dtype) ----------------
    tl.store(r_out_ptr + row * stride_r_out + cols, s.to(r_out_ptr.dtype.element_ty), mask=mask)

    # ---- RMSNorm on s, all in float32 --------------------------------------
    # masked lanes are 0, so they add nothing to the sum; divide by the REAL length
    mean_sq = tl.sum(s * s, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(mean_sq + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = s * rstd * w

    # ---- write y ONCE, rounded to the input dtype -----------------------------
    tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


def _num_warps(block: int) -> int:
    """Longer rows -> more warps, so each thread holds fewer values (tutorial 05's rule)."""
    return min(max(block // 256, 1), 8)


def _check_inputs(x, residual, weight):
    assert x.dim() == 2 and x.shape == residual.shape, "x and residual must be [tokens, hidden]"
    assert x.dtype == residual.dtype == weight.dtype, "all inputs must have the same dtype"
    assert weight.shape == (x.shape[1],) and weight.is_contiguous()
    assert x.stride(1) == 1 and residual.stride(1) == 1, "each row must be contiguous"


def fused_add_rmsnorm(x, residual, weight, eps=EPS, out=None, residual_out=None):
    """Returns (y, residual_out). Pass out=x / residual_out=residual for in-place."""
    _check_inputs(x, residual, weight)
    tokens, hidden = x.shape
    if hidden > MAX_FUSED_HIDDEN:  # unsupported shape -> generic fallback, never a wrong answer
        y, r_new = eager_torch(x, residual, weight, eps)
        if out is not None:
            out.copy_(y)
            y = out
        if residual_out is not None:
            residual_out.copy_(r_new)
            r_new = residual_out
        return y, r_new

    out = torch.empty((tokens, hidden), device=x.device, dtype=x.dtype) if out is None else out
    residual_out = torch.empty_like(out) if residual_out is None else residual_out
    block = triton.next_power_of_2(hidden)
    _fused_add_rmsnorm_kernel[(tokens,)](
        x, residual, weight, out, residual_out,
        x.stride(0), residual.stride(0), out.stride(0), residual_out.stride(0),
        hidden, eps,
        BLOCK=block, num_warps=_num_warps(block),
    )
    return out, residual_out


# ============================================================================
# 2. FOR COMPARISON: the same work as TWO Triton kernels
# ============================================================================
@triton.jit
def _add_kernel(a_ptr, b_ptr, c_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask).to(tl.float32)
    tl.store(c_ptr + offs, (a + b).to(c_ptr.dtype.element_ty), mask=mask)  # s goes to VRAM...


@triton.jit
def _rmsnorm_kernel(s_ptr, w_ptr, y_ptr, n_cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    s = tl.load(s_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)  # ...and back
    rstd = 1.0 / tl.sqrt(tl.sum(s * s, axis=0) / n_cols + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * n_cols + cols, (s * rstd * w).to(y_ptr.dtype.element_ty), mask=mask)


def unfused_triton(x, residual, weight, eps=EPS, out=None, residual_out=None):
    """Same contract as fused_add_rmsnorm, but 2 launches and 5 passes over the data.
    Note: the norm reads s back ROUNDED to the input dtype (that is what was stored),
    so y can differ from the fused kernel by a rounding step. Contiguous inputs only."""
    _check_inputs(x, residual, weight)
    assert x.is_contiguous() and residual.is_contiguous()
    tokens, hidden = x.shape
    out = torch.empty_like(x) if out is None else out
    residual_out = torch.empty_like(x) if residual_out is None else residual_out
    n = x.numel()
    _add_kernel[(triton.cdiv(n, 1024),)](x, residual, residual_out, n, BLOCK=1024)
    block = triton.next_power_of_2(hidden)
    _rmsnorm_kernel[(tokens,)](residual_out, weight, out, hidden, eps, BLOCK=block, num_warps=_num_warps(block))
    return out, residual_out


# ============================================================================
# 3. PLAIN PYTORCH and THE REFERENCE
# ============================================================================
def eager_torch(x, residual, weight, eps=EPS):
    """What a model written in plain PyTorch does (Hugging Face style). Every
    line is one or more separate kernels, each a round trip through VRAM."""
    s = x.float() + residual.float()
    y = s * torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()
    return y.to(x.dtype), s.to(x.dtype)


def reference(x, residual, weight, eps=EPS):
    """The 'correct answer' used by verify.py.
    residual_out: float32 add, rounded to the dtype (the contract, so it must match exactly).
    y: computed in float64 from that float32 sum, rounded once at the end, so the
       reference's own rounding error is negligible next to the tolerance."""
    s32 = x.float() + residual.float()
    s = s32.double()
    y = s * torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.double()
    return y.to(x.dtype), s32.to(x.dtype)
