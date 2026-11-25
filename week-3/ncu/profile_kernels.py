"""
Week 3, task 5: profile six kernels with Nsight Compute and summarize them.

WHY THIS EXISTS
---------------
Step 4 (the timeline) showed WHERE time goes. Nsight Compute (ncu) explains
WHY one kernel takes as long as it does, from hardware counters instead of
guesses. The brief, phase 3: "Use Nsight Compute on the dominant kernels for
HBM bandwidth, arithmetic intensity, tensor-core use, occupancy, registers,
spills and shared memory." We do that on kernels whose answer we already
know (to learn to read the counters) and then on the one that matters.

THE SIX KERNELS
---------------
  vector_add_b32    task 1, block size 32   -> measured 71 % of peak. Why?
  vector_add_b256   task 1, block size 256  -> measured 93 %
  copy_stride1      task 1, coalesced copy
  copy_stride8      task 1, stride-8 copy   -> measured 4.5x slower. Why?
  rmsnorm           task 3, fused add + RMSNorm (Triton)
  matmul            task 2, Triton FP16 matmul 4096^3 (compute-bound)
  qwen_gemm_1       Qwen2.5-1.5B MLP matmul at 1 token  (vLLM's top kernel at 1 user)
  qwen_gemm_16      the same at 16 tokens               (vLLM's top kernel at 16 users)

HOW IT WORKS
------------
For each kernel:
  ncu --set full                  collect (almost) every section: speed of light,
                                  memory, occupancy, launch stats, warp stalls,
                                  roofline. Slow (the kernel is replayed ~40x),
                                  fine for one launch.
      --kernel-name regex:...     only kernels whose name matches
      --kernel-name-base demangled   match against the FULL name. The default
                                  ("function") is the short name: for
                                  cutlass::Kernel2<...> that is just "Kernel2",
                                  so "cutlass" never matched (first-run bug)
      --launch-skip N             skip the first N matching launches (warmup,
                                  or the other block sizes / strides)
      --launch-count 1            profile exactly one launch
      -o reports/<name>           save reports/<name>.ncu-repz (this ncu version
                                  writes compressed .ncu-repz; open it in the
                                  Nsight Compute app on Windows for the full view)
then `ncu --import ... --page raw --csv` dumps every counter, and we pick the
ones below.

IMPORTANT: ncu LOCKS THE GPU CLOCKS to base clock while profiling (so results
are repeatable). Durations are therefore LONGER than in our benchmarks. Read
the "% of peak" numbers, not the absolute times.

WHAT THE SUMMARY TABLE MEANS
---------------------------
  time us       kernel duration under ncu (base clocks!)
  DRAM %        VRAM bandwidth used, % of peak     -> high = memory-bound
  SM %          compute units busy, % of peak      -> high = compute-bound
  tensor %      tensor-core pipe busy, % of peak   (matmuls only)
  DRAM MB       bytes really moved to/from VRAM
  ideal MB      the minimum the kernel HAS to move (each input read once,
                each output written once). DRAM MB >> ideal = wasted traffic
  FLOP/B        arithmetic intensity = FLOPs / DRAM bytes. The 3060's ridge
                point is ~75 FLOP/byte (27 TFLOPS / 360 GB/s): below it a
                kernel cannot be compute-bound
  occ ach/th    achieved / theoretical occupancy (% of the 48 warps per SM)
  regs          registers per thread
  spill B       bytes spilled to local memory (should be 0)
  sect/req      32-byte sectors per global load request: 4 = perfectly
                coalesced 4-byte loads (128 B per warp), 32 = every thread
                in its own sector

HOW TO RUN
----------
    uv run python week-3/ncu/profile_kernels.py            # profile all, then summarize
    uv run python week-3/ncu/profile_kernels.py --summary  # only re-summarize saved reports
Output: week-3/ncu/reports/*.ncu-repz (git-ignored) and week-3/ncu/summary.md.
"""

import csv
import io
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
REPORTS = HERE / "reports"
NCU = "/usr/local/cuda/bin/ncu"
PYTHON = str(ROOT / ".venv/bin/python")
CUDA_BUILD = HERE.parent / "cuda/build"

# ============================================================================
# FROZEN SETTINGS: the kernels
# ============================================================================
# CUDA binaries: every configuration does 1 correctness launch + 5 warmup + 20
# timed launches = 26 launches. Block sizes run 32, 64, 128, 256 ... and strides
# 1, 2, 4, 8 ..., so the 4th configuration starts at launch 3 * 26 = 78.
N = 1 << 26
T_GEMM = {"qwen_gemm_1": 1, "qwen_gemm_16": 16}
TARGETS = [
    # name, command, kernel-name regex, launch-skip, FLOPs, ideal bytes
    ("vector_add_b32", [str(CUDA_BUILD / "01_vector_add")], "vector_add", 0, N, 3 * N * 4),
    ("vector_add_b256", [str(CUDA_BUILD / "01_vector_add")], "vector_add", 78, N, 3 * N * 4),
    ("copy_stride1", [str(CUDA_BUILD / "02_coalescing")], "strided_copy", 0, 0, 2 * N * 4),
    ("copy_stride8", [str(CUDA_BUILD / "02_coalescing")], "strided_copy", 78, 0, 2 * N * 4),
    # ~5 FLOPs per element: add, square, sum, * rstd, * weight
    ("rmsnorm", [PYTHON, str(HERE / "targets.py"), "rmsnorm"], "_fused_add_rmsnorm_kernel", 3,
     5 * 4096 * 4096, 4 * 4096 * 4096 * 2),
    ("matmul", [PYTHON, str(HERE / "targets.py"), "matmul"], "matmul_kernel", 3,
     2 * 4096**3, 3 * 4096 * 4096 * 2),
] + [
    (name, [PYTHON, str(HERE / "targets.py"), name], "gemv|gemm|cutlass", 3,
     2 * t * 1536 * 17920, 1536 * 17920 * 2 + t * (1536 + 17920) * 2)
    for name, t in T_GEMM.items()
]

# Counters we read from each report. --set full already collects most; the
# explicit list makes sure the coalescing / spill / tensor counters are there.
METRICS = {
    "time_ns": "gpu__time_duration.sum",
    "dram_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "tensor_pct": "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
    "dram_read": "dram__bytes_read.sum",
    "dram_write": "dram__bytes_write.sum",
    "occ_achieved": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "occ_theory": "sm__maximum_warps_per_active_cycle_pct",
    "regs": "launch__registers_per_thread",
    "block": "launch__block_size",
    "grid": "launch__grid_size",
    "spill_ld": "l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum",
    "spill_st": "l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum",
    "ld_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "ld_requests": "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
}


def report_path(name: str) -> Path | None:
    for ext in (".ncu-repz", ".ncu-rep"):  # newer ncu writes the compressed .ncu-repz
        if (REPORTS / f"{name}{ext}").exists():
            return REPORTS / f"{name}{ext}"
    return None


# ============================================================================
# 1. PROFILING
# ============================================================================
def profile(name, cmd, regex, skip) -> None:
    REPORTS.mkdir(exist_ok=True)
    args = [
        NCU, "--set", "full", "--metrics", ",".join(METRICS.values()),
        "--kernel-name", f"regex:{regex}", "--kernel-name-base", "demangled", "--launch-skip", str(skip), "--launch-count", "1",
        "--target-processes", "all", "--force-overwrite", "--export", str(REPORTS / name),
        *cmd,
    ]
    print(f"== {name}: ncu on {' '.join(Path(c).name for c in cmd)} (kernel ~ '{regex}', skip {skip})", flush=True)
    res = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    errors = [ln for ln in (res.stdout + res.stderr).splitlines() if "==ERROR==" in ln or "==WARNING==" in ln]
    for ln in errors:
        print("   " + ln)
    if report_path(name) is None:
        print(f"   no report written (exit code {res.returncode})")


# ============================================================================
# 2. READING A REPORT
# ============================================================================
def read_metrics(name: str) -> dict:
    """ncu --page raw --csv gives: a header row with metric names, a row of units,
    then one row per profiled kernel. Returns {metric: (value, unit)} for our metrics."""
    rep = report_path(name)
    if rep is None:
        return {}
    res = subprocess.run([NCU, "--import", str(rep), "--page", "raw", "--csv"], capture_output=True, text=True)
    rows = list(csv.reader(io.StringIO(res.stdout)))
    head = next(i for i, r in enumerate(rows) if "Kernel Name" in r)
    header, units, values = rows[head], rows[head + 1], rows[head + 2]
    raw = {h: (v, u) for h, u, v in zip(header, units, values)}
    out = {"kernel": raw.get("Kernel Name", ("?", ""))[0]}
    for key, metric in METRICS.items():
        out[key] = raw.get(metric)
    return out


def num(m: dict, key: str, scale: dict | None = None) -> float | None:
    """Value as a float in base units (bytes, ns, %), or None if missing."""
    if not m.get(key):
        return None
    v, unit = m[key]
    try:
        x = float(v.replace(",", ""))
    except ValueError:
        return None
    factors = {"Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "byte": 1, "usecond": 1e3, "msecond": 1e6,
               "nsecond": 1, "ns": 1, "us": 1e3, "ms": 1e6, "s": 1e9, "sector": 1, "request": 1}
    return x * factors.get(unit, 1)


def fmt(x, spec="{:.1f}"):
    return "n/a" if x is None else spec.format(x)


# ============================================================================
# 3. SUMMARY
# ============================================================================
def summarize() -> str:
    lines = [
        "# Nsight Compute summary", "",
        "RTX 3060 (WSL2), ncu with --set full, clocks locked to base by ncu: read % of peak, not times. "
        "Ridge point ~75 FLOP/byte.", "",
        "| kernel | time us | DRAM % | SM % | tensor % | DRAM MB | ideal MB | FLOP/B | occ ach/th | regs | spill B | sect/req |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    names = []
    for name, _, _, _, flops, ideal in TARGETS:
        m = read_metrics(name)
        if not m:
            lines.append(f"| {name} | (no report) |||||||||||")
            continue
        dram = (num(m, "dram_read") or 0) + (num(m, "dram_write") or 0)
        spill = (num(m, "spill_ld") or 0) + (num(m, "spill_st") or 0)
        sectors, reqs = num(m, "ld_sectors"), num(m, "ld_requests")
        lines.append(
            f"| {name} | {fmt(num(m, 'time_ns') / 1e3 if num(m, 'time_ns') else None)} "
            f"| {fmt(num(m, 'dram_pct'))} | {fmt(num(m, 'sm_pct'))} | {fmt(num(m, 'tensor_pct'))} "
            f"| {dram / 1e6:.1f} | {ideal / 1e6:.1f} | {fmt(flops / dram if dram and flops else None, '{:.2f}')} "
            f"| {fmt(num(m, 'occ_achieved'), '{:.0f}')}/{fmt(num(m, 'occ_theory'), '{:.0f}')} "
            f"| {fmt(num(m, 'regs'), '{:.0f}')} | {spill:.0f} "
            f"| {fmt(sectors / reqs if sectors and reqs else None)} |"
        )
        names.append(f"- `{name}`: `{m['kernel'][:110]}` (grid {fmt(num(m, 'grid'), '{:.0f}')}, block {fmt(num(m, 'block'), '{:.0f}')})")
    lines += ["", "Kernels profiled:", *names, ""]
    return "\n".join(lines)


def main() -> None:
    if "--summary" not in sys.argv:
        if not (CUDA_BUILD / "01_vector_add").exists():
            subprocess.run([str(HERE.parent / "cuda/build.sh")], check=True)
        for name, cmd, regex, skip, _, _ in TARGETS:
            profile(name, cmd, regex, skip)
    text = summarize()
    print("\n" + text)
    (HERE / "summary.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
