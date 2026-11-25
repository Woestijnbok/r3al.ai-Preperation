"""
Week 3, task 4: turn the vLLM profiler captures into a short text summary.

WHY THIS EXISTS
---------------
A trace is a timeline with hundreds of thousands of events. Perfetto
(https://ui.perfetto.dev) is great for LOOKING at it, but the questions we ask
are always the same, so this script answers them in numbers:

  1. How busy was the GPU?   busy % = time with any kernel/copy running,
                             idle % = the GAPS (GPU waiting for the CPU:
                             scheduler, sampling, Python, launches)
  2. How long are the gaps?  tiny gaps (< 10 us) are normal spacing between
                             kernels; long gaps (> 100 us) mean the CPU had
                             work to do between steps
  3. Where does GPU time go? kernels grouped into categories (GEMM =
                             matmuls reading the weights, attention, norm,
                             activation, ...), plus the top 10 kernels
  4. How were kernels launched?  one by one (cudaLaunchKernel) or as
                             replayed CUDA graphs (cudaGraphLaunch)
  5. What did the client see?  median ITL and decode rate from the loadgen
                             run that was recorded (slowed down by profiling)

THE INPUT FORMAT
----------------
vLLM's PyTorch profiler writes a "Chrome trace": gzipped JSON with a list
"traceEvents". Every event has a name, a category ("cat"), a start time "ts"
and a duration "dur" (both in MICROseconds). The categories we use:
    kernel                  a GPU kernel (runs on the GPU)
    gpu_memcpy, gpu_memset  GPU copies / fills
    cuda_runtime, cuda_driver   CUDA API calls on the CPU (cudaLaunchKernel ...)
There can be several trace files per capture (the API server process only
records CPU work); we use every file that contains GPU kernels.

OUTPUT
------
Prints the summary and writes it to <capture dir>/summary.md.

HOW TO RUN
----------
    uv run python week-3/profiling/summarize.py week-3/profiling/captures/<timestamp>
(profile.sh calls this automatically at the end.)
"""

import gzip
import json
import re
import statistics
import sys
from pathlib import Path

# ============================================================================
# FROZEN SETTINGS
# ============================================================================
TOP_N = 10
GAP_BUCKETS_US = [(0, 10), (10, 100), (100, 1000), (1000, float("inf"))]  # gap length bins
GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}

# Kernel name -> category. First match wins, checked on the lowercase name.
# These are name PATTERNS, so treat the categories as a good first guess and
# check the top-10 list for anything put in the wrong bin.
CATEGORIES = [
    ("attention", r"flash|fmha|attn|attention|paged|reshape_and_cache|kv_cache"),
    ("GEMM (matmul)", r"gemm|cutlass|cublas|xmma|matmul|_mm_|splitk|s16816|sm80_|ampere_|gemv"),
    ("norm", r"rms|norm"),
    ("activation", r"silu|gelu|act_and_mul|swiglu"),
    ("rotary (RoPE)", r"rotary|rope"),
    ("sampling / logits", r"sample|topk|top_k|topp|top_p|softmax|argmax|sort|penalt|gumbel|exponential|logit|radix"),
    ("copy / fill / cast", r"copy|fill|cast|index|gather|scatter|elementwise|vectorized|unrolled|memcpy|memset"),
]


def categorize(name: str) -> str:
    low = name.lower()
    for cat, pattern in CATEGORIES:
        if re.search(pattern, low):
            return cat
    return "other (often torch.compile-generated fused Triton kernels)" if "triton" in low else "other"


# ============================================================================
# 1. READING THE TRACE
# ============================================================================
def load_events(capture: Path) -> list[dict]:
    """All complete ('X') events from every trace file that has GPU kernels."""
    events = []
    for f in sorted(capture.glob("*.pt.trace.json.gz")):
        with gzip.open(f, "rt") as fh:
            evs = [e for e in json.load(fh).get("traceEvents", []) if e.get("ph") == "X" and "dur" in e]
        if any(e.get("cat") == "kernel" for e in evs):
            events += evs
    return events


def merge(intervals):
    """Merge overlapping (start, end) intervals: work on several streams at once counts once."""
    merged = []
    for s, e in sorted(intervals):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


# ============================================================================
# 2. ONE CAPTURE -> LINES OF TEXT
# ============================================================================
def summarize_capture(capture: Path, loadgen_dir: Path) -> list[str]:
    out = [f"## {capture.name}", ""]
    events = load_events(capture)
    gpu = [e for e in events if e.get("cat") in GPU_CATS]
    if not gpu:
        return out + ["**No GPU kernels found in this capture.**", ""]

    # ---- 1 + 2: busy time and gaps (all times in microseconds) --------------
    merged = merge((e["ts"], e["ts"] + e["dur"]) for e in gpu)
    window = merged[-1][1] - merged[0][0]
    busy = sum(e - s for s, e in merged)
    gaps = [merged[i + 1][0] - merged[i][1] for i in range(len(merged) - 1)]
    out += [
        f"GPU window (first to last GPU activity): {window / 1e6:.2f} s",
        f"GPU busy: **{100 * busy / window:.1f} %**, idle (gaps): **{100 * (window - busy) / window:.1f} %**",
        "",
        "| gap length | count | total gap time | share of window |",
        "|---|---|---|---|",
    ]
    for lo, hi in GAP_BUCKETS_US:
        sel = [g for g in gaps if lo <= g < hi]
        label = f"{lo}-{hi} us" if hi != float("inf") else f"> {lo} us"
        out.append(f"| {label} | {len(sel):,} | {sum(sel) / 1e3:.1f} ms | {100 * sum(sel) / window:.1f} % |")
    out.append("")

    # ---- 3: where GPU time goes --------------------------------------------
    kernels = [e for e in gpu if e["cat"] == "kernel"]
    per_name: dict[str, list[float]] = {}
    for e in kernels:
        per_name.setdefault(e["name"], []).append(e["dur"])
    total_k = sum(sum(v) for v in per_name.values())
    per_cat: dict[str, float] = {}
    for name, durs in per_name.items():
        per_cat[categorize(name)] = per_cat.get(categorize(name), 0) + sum(durs)

    out += [
        f"Kernels: {len(kernels):,} launches ({len(kernels) / (window / 1e6):,.0f} per second), "
        f"{len(per_name)} different kernels, {total_k / 1e6:.2f} s of kernel time",
        "",
        "| category | share of kernel time |",
        "|---|---|",
    ]
    for cat, t in sorted(per_cat.items(), key=lambda kv: -kv[1]):
        out.append(f"| {cat} | {100 * t / total_k:.1f} % |")
    out += ["", f"Top {TOP_N} kernels by total time:", "",
            "| # | kernel (shortened) | category | calls | total ms | share | avg us |",
            "|---|---|---|---|---|---|---|"]
    for i, (name, durs) in enumerate(sorted(per_name.items(), key=lambda kv: -sum(kv[1]))[:TOP_N], 1):
        short = re.sub(r"\(.*", "", name)[:70]  # drop the argument list, keep it readable
        out.append(
            f"| {i} | `{short}` | {categorize(name)} | {len(durs):,} | {sum(durs) / 1e3:.1f} | "
            f"{100 * sum(durs) / total_k:.1f} % | {statistics.mean(durs):.1f} |"
        )
    out.append("")

    # ---- 4: how kernels were launched (CPU side) ------------------------------
    launches: dict[str, int] = {}
    for e in events:
        if e.get("cat") in ("cuda_runtime", "cuda_driver") and "aunch" in e["name"]:
            launches[e["name"]] = launches.get(e["name"], 0) + 1
    if launches:
        out.append("CPU-side launch calls: " + ", ".join(
            f"`{k}` {v:,}" for k, v in sorted(launches.items(), key=lambda kv: -kv[1])))
        out.append("")

    # ---- 5: what the client saw during this capture ----------------------------
    out += client_view(loadgen_dir, capture.name)
    return out


def client_view(loadgen_dir: Path, name: str) -> list[str]:
    """Median ITL and per-request decode rate from the recorded loadgen run."""
    for manifest in sorted(loadgen_dir.glob("*/manifest.json")):
        m = json.loads(manifest.read_text())
        if m.get("label") != f"captured {name}":
            continue
        itls, rates, ok, total = [], [], 0, 0
        for line in (manifest.parent / "requests.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("phase") != "measure":
                continue
            total += 1
            if not r.get("ok"):
                continue
            ok += 1
            tt = r["token_times"]
            itls += [b - a for a, b in zip(tt, tt[1:])]
            if len(tt) > 1:
                rates.append((len(tt) - 1) / (tt[-1] - tt[0]))
        if not itls:
            return [f"Client view: no successful requests in {manifest.parent.name}", ""]
        return [
            f"Client view (loadgen, slowed by profiling): {ok}/{total} requests ok, "
            f"median ITL {1e3 * statistics.median(itls):.1f} ms, "
            f"median decode rate {statistics.median(rates):.0f} tok/s per user",
            "",
        ]
    return ["Client view: loadgen run not found", ""]


# ============================================================================
# 3. MAIN
# ============================================================================
def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cap_dir = Path(sys.argv[1])
    captures = sorted(d for d in cap_dir.iterdir() if d.is_dir() and any(d.glob("*.pt.trace.json.gz")))
    if not captures:
        sys.exit(f"no capture folders with *.pt.trace.json.gz in {cap_dir}")

    lines = [f"# Profiler summary: {cap_dir.name}", "",
             "vLLM 0.33 (week-2/server/serve.sh), Qwen2.5-1.5B BF16, RTX 3060, chat workload, "
             "PyTorch profiler via --profiler-config. Profiling adds overhead: "
             "use for WHERE time goes, not for speed numbers.", ""]
    for cap in captures:
        lines += summarize_capture(cap, cap_dir / "loadgen")
    text = "\n".join(lines)
    print(text)
    (cap_dir / "summary.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
