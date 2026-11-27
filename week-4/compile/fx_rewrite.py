"""
Week 4, task 7 (part B): a bounded graph rewrite with torch.fx.

WHY THIS EXISTS
---------------
Phase 3 of the brief asks for a "bounded rewrite interface": take one hot
subgraph of the model, let a rewrite (proposed by an agent) replace it with a
faster custom op, CHECK the replacement independently, and only then time it
against the strongest existing option. This script does that whole loop once,
in miniature, with your week-3 kernel:

    model -> computational graph -> find pattern -> rewrite -> verify -> time

  (the same boxes as the flowchart in the README)

THE STEPS (numbers match the code)
----------------------------------
  1. A MINI DECODER BLOCK in plain PyTorch, written like Hugging Face does:
         s1 = x + residual ; y1 = RMSNorm(s1) ; h = Linear(y1)
         s2 = h + s1       ; y2 = RMSNorm(s2)          -> returns (y2, s2)
     So the pattern "add -> RMSNorm" appears TWICE, exactly like a real layer
     (before attention and before the MLP).
  2. TRACE it with torch.fx.symbolic_trace into a GRAPH: every operation is a
     node with named inputs. RMSNorm is kept as ONE node (a "leaf module"), so
     the pattern is easy to see. The graph is printed before and after.
  3. The REWRITE PASS: find every   add(a, b) -> RMSNorm(add)   and replace the
     pair with ONE call to the week-3 Triton kernel fused_add_rmsnorm, wrapped
     as a real PyTorch CUSTOM OP (torch.library.custom_op "prep::fused_add_rmsnorm").
     Hoid's published kernels are exported the same way (brief, ref [2]).
     The pass is BOUNDED: it only touches nodes that match exactly, checks the
     eps matches the kernel's, and leaves everything else in the graph alone.
  4. VERIFY before any timing (brief: "check the replacement independently"):
     rewritten vs original on several shapes (1 token = decode ... 2048 =
     prefill chunk), plus large values and an all-zero row, BF16.
     Tolerances are FROZEN here, copied from week-3/rmsnorm/verify.py.
     NaN/Inf anywhere = fail. If verification fails, timing is skipped.
  5. TIME four versions with synchronized GPU timing (triton.testing.do_bench):
         eager original        plain PyTorch, many small kernels (weak default)
         fx rewrite            our fused custom op inside the eager graph
         compile original      torch.compile of the ORIGINAL: Inductor already
                               fuses add+RMSNorm itself = the REAL bar (vLLM
                               does exactly this, see baseline A's server.log)
         compile rewrite       torch.compile with our op kept as-is
         compile+graphs orig.  torch.compile(mode="reduce-overhead") = compile
                               PLUS CUDA graphs: launch overhead gone. This is
                               what vLLM really runs (baseline A's server.log:
                               VLLM_COMPILE + cudagraph FULL_AND_PIECEWISE),
                               so THIS is the bar that counts.
         compile+graphs rewr.  the same, with our op inside

WHY THE CUDA-GRAPH ROWS MATTER
------------------------------
At 1 token the GPU work is tiny (a few microseconds), so the plain timings
mostly measure CPU time: Python, the compiled wrapper, and one launch per
kernel. A version with fewer launches then wins on CPU overhead, not on
better kernels. CUDA graphs replay all launches as one unit, which removes
that overhead, so only the GPU work is left to compare.

PREDICTION (write it down before you run)
-----------------------------------------
fx rewrite beats eager original clearly (2 fused launches instead of ~16
small ones). It does NOT beat compile+graphs original: Inductor generates
the same fusion, and with CUDA graphs launch overhead is gone too. A correct, honest rejection is a valid
Phase 3 result ("keep rejected candidates with their failure reasons").

HOW TO RUN (main project env; needs the GPU, ~1 minute, no server)
------------------------------------------------------------------
    uv run python week-4/compile/fx_rewrite.py
writes the results table to week-4/compile/fx_results.md
"""

import operator
import sys
from pathlib import Path

import torch
import torch.fx as fx
import triton

HERE = Path(__file__).resolve().parent          # week-4/compile
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "week-3" / "rmsnorm"))
from fused_add_rmsnorm import EPS, fused_add_rmsnorm  # noqa: E402  (the week-3 kernel)

DEVICE = "cuda"
DTYPE = torch.bfloat16
HIDDEN = 1536                   # Qwen2.5-1.5B
TOKENS = [1, 7, 32, 512, 2048]  # decode batch 1 ... a 2048-token prefill chunk
TIME_TOKENS = [1, 32, 2048]     # shapes we time (decode b=1, decode b=32, prefill)
RTOL = ATOL = 1.6e-2            # bf16, frozen in week-3/rmsnorm/verify.py


# ============================================================================
# 1. THE MINI DECODER BLOCK (plain PyTorch, Hugging Face style)
# ============================================================================
class RMSNorm(torch.nn.Module):
    """Same math as Hugging Face's Qwen2RMSNorm: compute in float32, then
    multiply by the weight in the model dtype. Several small kernels."""

    def __init__(self, hidden: int, eps: float = EPS):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(dtype)


class MiniBlock(torch.nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.norm1 = RMSNorm(hidden)
        self.proj = torch.nn.Linear(hidden, hidden, bias=False)  # stands in for attention/MLP
        self.norm2 = RMSNorm(hidden)

    def forward(self, x, residual):
        s1 = x + residual          # pattern 1: add ...
        y1 = self.norm1(s1)        # ... -> RMSNorm
        h = self.proj(y1)
        s2 = h + s1                # pattern 2: add ...
        y2 = self.norm2(s2)        # ... -> RMSNorm
        return y2, s2              # s2 = the residual stream for the next layer


# ============================================================================
# 2. TRACING (RMSNorm stays one node)
# ============================================================================
class LeafRMSNormTracer(fx.Tracer):
    """By default fx traces INTO every custom module, so RMSNorm would become
    ~7 small nodes (float, pow, mean, add, rsqrt, mul, to, mul). Marking it as
    a leaf keeps it as one call_module node: the pattern add -> RMSNorm is then
    two nodes, easy to find and easy to read in the printed graph."""

    def is_leaf_module(self, m, qualname):
        return isinstance(m, RMSNorm) or super().is_leaf_module(m, qualname)


def trace(model: torch.nn.Module) -> fx.GraphModule:
    graph = LeafRMSNormTracer().trace(model)
    return fx.GraphModule(model, graph)


# ============================================================================
# 3. THE CUSTOM OP AND THE REWRITE PASS
# ============================================================================
@torch.library.custom_op("prep::fused_add_rmsnorm", mutates_args=())
def fused_add_rmsnorm_op(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
                         eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The week-3 Triton kernel as a real PyTorch operator. Named inputs and
    outputs, no mutation (it writes NEW tensors), so the graph stays pure.
    The kernel wants [tokens, hidden] with contiguous rows; anything else is
    reshaped here, and very wide rows fall back to plain PyTorch inside the
    kernel's wrapper (week 3: "never a wrong answer")."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous()
    r2 = residual.reshape(-1, shape[-1]).contiguous()
    y, r_new = fused_add_rmsnorm(x2, r2, weight.contiguous(), eps)
    return y.reshape(shape), r_new.reshape(shape)


@fused_add_rmsnorm_op.register_fake
def _(x, residual, weight, eps):
    """Shape/dtype-only version, needed so torch.compile can trace through the op
    without running it."""
    return torch.empty_like(x), torch.empty_like(x)


def rewrite_add_rmsnorm(gm: fx.GraphModule) -> list[str]:
    """Replace every  add(a, b) -> RMSNorm  pair with one fused op call.

    For each match:
        before:  s = add(a, b)          y = norm(s)          (s also used later)
        after:   out = fused(a, b, norm.weight, eps)
                 y   = out[0]           s = out[1]
    Every later user of s gets out[1] (the new residual), every user of y gets
    out[0]. Returns a description of each rewrite, so you can see what it did.
    """
    modules = dict(gm.named_modules())
    done = []
    for node in list(gm.graph.nodes):
        # --- does this node match the pattern? -----------------------------
        if node.op != "call_module" or not isinstance(modules.get(node.target), RMSNorm):
            continue
        add = node.args[0]
        if not (isinstance(add, fx.Node) and add.op == "call_function" and add.target is operator.add):
            continue
        a, b = add.args
        if not (isinstance(a, fx.Node) and isinstance(b, fx.Node)):
            continue   # e.g. x + 1.0: not a residual add, leave it alone
        norm = modules[node.target]
        if abs(norm.eps - EPS) > 0:
            continue   # the kernel was verified for this eps only (bounded!)

        # --- rewrite -----------------------------------------------------------
        with gm.graph.inserting_before(node):
            weight = gm.graph.get_attr(f"{node.target}.weight")
            fused = gm.graph.call_function(torch.ops.prep.fused_add_rmsnorm.default, (a, b, weight, norm.eps))
            y = gm.graph.call_function(operator.getitem, (fused, 0))
            s = gm.graph.call_function(operator.getitem, (fused, 1))
        node.replace_all_uses_with(y)
        add.replace_all_uses_with(s)
        gm.graph.erase_node(node)
        gm.graph.erase_node(add)
        done.append(f"{add.name} + {node.name}  ->  {fused.name}")

    gm.graph.lint()       # structural sanity check of the new graph
    gm.recompile()        # regenerate the Python code from the graph
    return done


# ============================================================================
# 4. VERIFICATION
# ============================================================================
def close(out: torch.Tensor, ref: torch.Tensor) -> tuple[bool, float]:
    """Element-wise |out - ref| <= ATOL + RTOL * |ref|, as in week-3 verify.py."""
    err = (out.double() - ref.double()).abs()
    ok = bool((err <= ATOL + RTOL * ref.double().abs()).all()) and bool(torch.isfinite(out).all())
    return ok, float(err.max())


def verify(original, rewritten) -> bool:
    """Run both graphs on the same inputs and compare BOTH outputs (y2 and the
    residual s2). Random inputs at every shape, plus two harder cases."""
    print("\n4. VERIFY (rewritten vs original, bf16, rtol = atol = 1.6e-2)")
    torch.manual_seed(0)
    cases = [(f"random t={t}", t, 1.0, False) for t in TOKENS]
    cases += [("large values t=32", 32, 100.0, False), ("all-zero row t=32", 32, 1.0, True)]
    all_ok = True
    for label, t, scale, zero_row in cases:
        x = torch.randn(t, HIDDEN, device=DEVICE, dtype=DTYPE) * scale
        r = torch.randn(t, HIDDEN, device=DEVICE, dtype=DTYPE) * scale
        if zero_row:
            x[0].zero_()
            r[0].zero_()     # mean(s^2) = 0 -> the eps must keep it finite
        with torch.no_grad():
            y_ref, s_ref = original(x, r)
            y_new, s_new = rewritten(x, r)
        ok_y, err_y = close(y_new, y_ref)
        ok_s, err_s = close(s_new, s_ref)
        ok = ok_y and ok_s
        all_ok &= ok
        print(f"   {label:<20} y max err {err_y:.2e}  residual max err {err_s:.2e}  -> {'OK' if ok else 'FAIL'}")
    return all_ok


# ============================================================================
# 5. TIMING
# ============================================================================
def time_us(fn, x, r) -> float:
    """Median time in microseconds; do_bench warms up, repeats and synchronizes."""
    with torch.no_grad():
        return triton.testing.do_bench(lambda: fn(x, r), return_mode="median") * 1000


def main() -> None:
    torch.manual_seed(0)
    model = MiniBlock(HIDDEN).to(DEVICE, DTYPE).eval()
    with torch.no_grad():   # non-trivial norm weights, so a wrong weight would show
        model.norm1.weight.uniform_(0.5, 1.5)
        model.norm2.weight.uniform_(0.5, 1.5)

    # ---- 2. trace -------------------------------------------------------------
    original = trace(model)
    print("2. GRAPH BEFORE (generated code of the traced graph):")
    print(original.code)

    # ---- 3. rewrite (on a separate copy of the graph, same weights) -------------
    rewritten = trace(model)
    changes = rewrite_add_rmsnorm(rewritten)
    print(f"3. REWRITE: {len(changes)} match(es)")
    for c in changes:
        print(f"   {c}")
    print("\n   GRAPH AFTER:")
    print(rewritten.code)

    # ---- 4. verify --------------------------------------------------------------
    if not verify(original, rewritten):
        print("\nVERIFICATION FAILED: candidate rejected, no timing (a fast wrong answer is worthless).")
        sys.exit(1)

    # ---- 5. time ----------------------------------------------------------------
    print("\n5. TIME (median us, lower is better)  -- compiling first, this takes a moment")
    variants = {
        "eager original": original,
        "fx rewrite": rewritten,
        "compile original": torch.compile(original),
        "compile rewrite": torch.compile(rewritten),
        "compile+graphs orig.": torch.compile(original, mode="reduce-overhead"),
        "compile+graphs rewr.": torch.compile(rewritten, mode="reduce-overhead"),
    }
    rows = []
    for t in TIME_TOKENS:
        x = torch.randn(t, HIDDEN, device=DEVICE, dtype=DTYPE)
        r = torch.randn(t, HIDDEN, device=DEVICE, dtype=DTYPE)
        times = {name: time_us(fn, x, r) for name, fn in variants.items()}
        rows.append((t, times))

    names = list(variants)
    header = ("| tokens | " + " | ".join(f"{n} us" for n in names)
              + " | rewrite vs eager | rewrite vs compile | with graphs: rewr. vs orig. |")
    lines = [header, "|" + "---|" * (len(names) + 4)]
    for t, times in rows:
        vs_eager = times["eager original"] / times["fx rewrite"]
        vs_compile = times["compile original"] / times["fx rewrite"]
        vs_graphs = times["compile+graphs orig."] / times["compile+graphs rewr."]
        lines.append(f"| {t} | " + " | ".join(f"{times[n]:.1f}" for n in names)
                     + f" | {vs_eager:.2f}x | {vs_compile:.2f}x | {vs_graphs:.2f}x |")
    notes = [
        "",
        "Speed-up columns: > 1.00x means the rewrite is FASTER than that version.",
        "'with graphs' compares like with like under CUDA graphs (no launch overhead):",
        "that column decides whether the rewrite beats what vLLM already runs.",
        "The block also contains a Linear (matmul), the same in every version, so the",
        "differences come from the add + RMSNorm parts and from launch overhead.",
        f"Verified first: {len(TOKENS) + 2} cases, bf16, rtol = atol = {RTOL}. GPU: {torch.cuda.get_device_name()}, "
        f"torch {torch.__version__}, triton {triton.__version__}.",
    ]
    table = "\n".join(lines + notes)
    print(table)
    (HERE / "fx_results.md").write_text("# Week 4, task 7: torch.fx rewrite (add + RMSNorm -> fused op)\n\n"
                                        + "Rewrites: " + "; ".join(changes) + "\n\n" + table + "\n")
    print(f"\nWritten: {(HERE / 'fx_results.md').relative_to(REPO)}")


if __name__ == "__main__":
    main()
