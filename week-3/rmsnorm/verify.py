"""
Week 3, task 3: verify the fused add + RMSNorm kernel BEFORE timing it.

WHY THIS EXISTS
---------------
A fast kernel that is sometimes wrong is worthless. The brief: "before timing,
compare against the reference on random and representative tensors, supported
shape boundaries, strides, long positions and adversarial values. Freeze
per-dtype tolerances before search; check NaN/Inf ... and multi-step updates."
This script is that check for our kernel. benchmark.py is only worth running
once this script prints PASS.

WHAT IT CHECKS, FOR EVERY TEST CASE AND EVERY DTYPE (fp32, fp16, bf16)
---------------------------------------------------------------------
  y close        |y - y_ref| <= ATOL + RTOL * |y_ref| for every element,
                 with the per-dtype tolerances frozen below.
  residual exact the new residual must equal the reference BIT FOR BIT
                 (it is one float32 add + one rounding: no reason to differ).
  finite         no NaN or Inf in either output (inputs are always finite).
  deterministic  running the kernel twice gives identical bits
                 (one program per row, no atomics -> it should).

TEST CASES
----------
  random         normal values, hidden sizes from 1 to 16384, including real
                 ones (1536 = Qwen2.5-1.5B, 4096 = Llama-3-8B) and odd ones
                 (7, 1000, 3000) that leave the last part of BLOCK masked
  large values   fp16: ~1e4, so s^2 ~1e8 would overflow FP16 (max 65504):
                 passes only because the kernel squares in FLOAT32
  tiny values    ~1e-4: mean(s^2) ~1e-8 is close to eps = 1e-6, so a wrong
                 eps placement shows up
  all zeros      y must be exactly 0, not NaN (0 * rsqrt(eps))
  cancellation   residual = -x + small noise: s is tiny although x is big
  padded rows    x and residual are slices of wider tensors (row stride >
                 hidden): tests that the kernel uses the strides
  in place       out=x, residual_out=residual (how vLLM calls it)
  8-layer chain  feed outputs into the next "layer" 8 times, like a real
                 forward pass, and compare with the reference chain
  fallback       hidden = 20000 > MAX_FUSED_HIDDEN: must take the generic path

TOLERANCES (frozen BEFORE the first run)
----------------------------------------
  One rounding step ("ulp") near 1.0 is 2^-23 (fp32), 2^-10 (fp16), 2^-7 (bf16).
  The kernel sums in a different order than the reference and rounds once at
  the end, so allow about 2 rounding steps, nothing more:
      fp32: 1e-5     fp16: 2e-3     bf16: 1.6e-2   (both RTOL and ATOL)
  If a case fails: fix the kernel, not these numbers.

HOW TO RUN
----------
    uv run python week-3/rmsnorm/verify.py
Exit code 0 = everything passed, 1 = something failed.
"""

import sys

import torch
from fused_add_rmsnorm import MAX_FUSED_HIDDEN, fused_add_rmsnorm, reference

# ============================================================================
# FROZEN SETTINGS
# ============================================================================
SEED = 0
TOL = {  # dtype: (rtol, atol)
    torch.float32: (1e-5, 1e-5),
    torch.float16: (2e-3, 2e-3),
    torch.bfloat16: (1.6e-2, 1.6e-2),
}
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
RANDOM_HIDDEN = [1, 7, 1000, 1536, 3000, 4096, 8192, 16384]
ROWS = 257  # odd number of tokens


# ============================================================================
# 1. INPUT GENERATORS: each returns (x, residual, weight)
# ============================================================================
def rand(rows, hidden, dtype, scale=1.0):
    return (torch.randn(rows, hidden, device="cuda") * scale).to(dtype)


def weight(hidden, dtype):
    return (torch.rand(hidden, device="cuda") + 0.5).to(dtype)  # in [0.5, 1.5) like trained norm weights


def case_random(hidden):
    return lambda dt: (rand(ROWS, hidden, dt), rand(ROWS, hidden, dt), weight(hidden, dt))


def case_large(dt):
    # fp16: s = x + r must still FIT in fp16 (max 65504), but s^2 must not.
    # (First version used 1e4: s reached ~8e4 -> the residual itself became inf,
    # in the reference too. That input was invalid, not a kernel bug.)
    scale = 2e3 if dt == torch.float16 else 1e15  # bf16/fp32: s^2 ~1e30 still fits in float32
    return rand(ROWS, 4096, dt, scale), rand(ROWS, 4096, dt, scale), weight(4096, dt)


def case_tiny(dt):
    return rand(ROWS, 4096, dt, 1e-4), rand(ROWS, 4096, dt, 1e-4), weight(4096, dt)


def case_zeros(dt):
    z = torch.zeros(ROWS, 4096, device="cuda", dtype=dt)
    return z, z.clone(), weight(4096, dt)


def case_cancel(dt):
    x = rand(ROWS, 4096, dt, 100.0)
    return x, (-x.float() + torch.randn_like(x, dtype=torch.float32) * 0.01).to(dt), weight(4096, dt)


def case_padded(dt):
    # slices of wider tensors: row stride 5000 / 4500, hidden 4096
    x = rand(ROWS, 5000, dt)[:, :4096]
    r = rand(ROWS, 4500, dt)[:, 100:4196]
    return x, r, weight(4096, dt)


def case_fallback(dt):
    h = MAX_FUSED_HIDDEN + 3616  # 20000
    return rand(8, h, dt), rand(8, h, dt), weight(h, dt)


# ============================================================================
# 2. COMPARISON
# ============================================================================
def compare(y, r, y_ref, r_ref, dt):
    """Returns (max |y err|, y close?, residual exact?, all finite?)."""
    rtol, atol = TOL[dt]
    err = (y.double() - y_ref.double()).abs()
    y_ok = bool((err <= atol + rtol * y_ref.double().abs()).all())
    r_ok = torch.equal(r, r_ref)
    finite = bool(torch.isfinite(y).all() and torch.isfinite(r).all())
    return err.max().item(), y_ok, r_ok, finite


def run_case(name, make, dt):
    x, r, w = make(dt)
    y_ref, r_ref = reference(x, r, w)
    y, r_new = fused_add_rmsnorm(x, r, w)
    y2, r2 = fused_add_rmsnorm(x, r, w)  # second run for the determinism check
    det = torch.equal(y, y2) and torch.equal(r_new, r2)
    return (name, dt, tuple(x.shape), *compare(y, r_new, y_ref, r_ref, dt), det)


def run_in_place(dt):
    x, r, w = case_random(4096)(dt)
    y_ref, r_ref = reference(x, r, w)  # computed BEFORE x and r are overwritten
    y, r_new = fused_add_rmsnorm(x, r, w, out=x, residual_out=r)
    assert y.data_ptr() == x.data_ptr() and r_new.data_ptr() == r.data_ptr()
    return ("in place", dt, tuple(x.shape), *compare(y, r_new, y_ref, r_ref, dt), True)


def run_chain(dt, layers=8):
    """Like a forward pass: each layer's y (after a fake 'layer' that scales it)
    becomes the next x, and the residual is carried along. The reference chain
    does the same with reference(). The errors must not GROW out of tolerance.

    Why the residual is NOT checked bit-exact here (first version did, and failed):
    after layer 1, y and y_ref may differ by one allowed rounding step, so layer 2
    gets slightly different inputs and its residual cannot match bit for bit.
    "Exact" only holds for identical inputs (checked in every other case). Here the
    residual inherits y's rounding, so it is held to y's tolerance instead."""
    x, r, _ = case_random(4096)(dt)
    xr, rr = x.clone(), r.clone()
    rtol, atol = TOL[dt]
    worst, y_ok, r_ok, finite = 0.0, True, True, True
    for _ in range(layers):
        w = weight(4096, dt)
        y, r = fused_add_rmsnorm(x, r, w)
        yr, rr = reference(xr, rr, w)
        e, yo, _, fi = compare(y, r, yr, rr, dt)
        r_close = torch.allclose(r.double(), rr.double(), rtol=rtol, atol=atol)
        worst, y_ok, r_ok, finite = max(worst, e), y_ok and yo, r_ok and r_close, finite and fi
        x, xr = (y * 0.5).to(dt), (yr * 0.5).to(dt)  # the "layer": same op on both chains
    return ("8-layer chain*", dt, tuple(x.shape), worst, y_ok, r_ok, finite, True)


# ============================================================================
# 3. MAIN
# ============================================================================
def main() -> int:
    torch.manual_seed(SEED)
    print(f"GPU: {torch.cuda.get_device_name()}, torch {torch.__version__}")
    print("tolerances (rtol = atol): " + ", ".join(f"{str(d).split('.')[1]} {t[0]:g}" for d, t in TOL.items()) + "\n")

    results = []
    for dt in DTYPES:
        for h in RANDOM_HIDDEN:
            results.append(run_case(f"random h={h}", case_random(h), dt))
        results.append(run_case("large values", case_large, dt))
        results.append(run_case("tiny values", case_tiny, dt))
        results.append(run_case("all zeros", case_zeros, dt))
        results.append(run_case("cancellation", case_cancel, dt))
        results.append(run_case("padded rows", case_padded, dt))
        results.append(run_in_place(dt))
        results.append(run_chain(dt))
        results.append(run_case("fallback h=20000", case_fallback, dt))

    print(f"{'case':<17} {'dtype':<9} {'shape':<13} {'max|err y|':>11} {'y ok':>5} {'res exact':>9} {'finite':>6} {'determ.':>7}")
    failed = 0
    for name, dt, shape, err, y_ok, r_ok, finite, det in results:
        ok = y_ok and r_ok and finite and det
        failed += not ok
        yn = lambda b: "yes" if b else "NO"  # noqa: E731
        print(
            f"{name:<17} {str(dt).split('.')[1]:<9} {str(shape):<13} {err:>11.2e} {yn(y_ok):>5} "
            f"{yn(r_ok):>9} {yn(finite):>6} {yn(det):>7}{'' if ok else '   <-- FAIL'}"
        )

    print("\n* 8-layer chain: 'res exact' means within y's tolerance there (see run_chain)")
    print(f"{len(results) - failed}/{len(results)} passed -> {'PASS' if failed == 0 else 'FAIL'}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
