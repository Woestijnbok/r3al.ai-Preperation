"""
Week 4, task 4: compare every profile run side by side.

WHY THIS EXISTS
---------------
Each run of week-4/runner/run_profile.py leaves a folder in week-4/results/
with a run.json (Cmax, startup time, peak VRAM) and the raw sweep. Opening
them one by one makes comparing hard, so this script puts them in ONE table.

WHY NOT ONLY CMAX
-----------------
Baseline A showed that chat c=32 sits right at the 1 s TTFT edge: in week 2
it failed one repeat by 1 ms (Cmax 16), today all repeats passed (Cmax 32).
Pass/fail at the boundary is close to a coin toss with practice-size runs.
So next to Cmax, the table shows numbers at FIXED operating points that move
smoothly when a lever really does something:

    chat c=32 : TTFT p95, ITL p95, output tok/s   (the busy chat point)
    chat c=64 : TTFT p95, compliant share          (overload: how does it fail?)
    long c=1  : TTFT p95                           (the long-document limit)

At each point a level may have run 1 to 3 times (the sweep repeats only the
boundary). The table shows the MEDIAN of those repeats and, when there are
several, the range in brackets, e.g. "958 (735-989)". A wide range means:
don't trust a small difference.

The "vs base" columns compare against the newest baseline_a run: a change
smaller than the noise you see in its own repeat range is not a result.

WHAT IT READS / WRITES
----------------------
reads : week-4/results/*/run.json and the sweep.json each one points to
prints: a Markdown table (also readable in the terminal)
writes: week-4/tuning/comparison.md (the same table, overwritten every time)

HOW TO RUN (no server or GPU needed)
------------------------------------
    uv run python week-4/tuning/compare.py
    uv run python week-4/tuning/compare.py --baseline baseline_a   # (default)
"""

import argparse
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent     # week-4/tuning
WEEK4 = HERE.parent
REPO = WEEK4.parent
RESULTS = WEEK4 / "results"

# The fixed operating points: (workload, concurrency, metric key in sweep.json's
# "key_numbers", column title, number format). Edit this list to look at other
# points; every metric here is already stored per run by week-2/sweep.py.
POINTS = [
    ("chat", 32, "ttft_p95_ms", "chat c32 TTFT p95 ms", "{:.0f}"),
    ("chat", 32, "itl_p95_ms", "chat c32 ITL p95 ms", "{:.1f}"),
    ("chat", 32, "output_tok_s", "chat c32 out tok/s", "{:.0f}"),
    ("chat", 64, "ttft_p95_ms", "chat c64 TTFT p95 ms", "{:.0f}"),
    ("chat", 64, "compliant_share", "chat c64 SLO ok", "{:.0%}"),
    ("long", 1, "ttft_p95_ms", "long c1 TTFT p95 ms", "{:.0f}"),
]

# Speculative decoding (task 6): accepted draft tokens per verify step at
# these points, from the vLLM counters loadgen saves before/after each run.
SPEC_POINTS = [("chat", 1), ("chat", 32)]
SPEC_PREFIX = "vllm:spec_decode_num_"

# For these points, also show the % change against the baseline.
DELTA_POINTS = {("chat", 32, "ttft_p95_ms"), ("chat", 32, "itl_p95_ms"),
                ("chat", 32, "output_tok_s"), ("long", 1, "ttft_p95_ms")}


# ============================================================================
# READING ONE RUN
# ============================================================================


def load_run(run_json: Path) -> dict | None:
    """One profile run -> a flat dict with everything the table needs.
    Runs that never produced a sweep (startup failed, Ctrl+C) still get a row,
    so a failed profile is visible instead of silently missing."""
    run = json.loads(run_json.read_text())
    if run.get("mode") == "eval":
        return None   # quality-only run (task 5): no speed numbers, see quant/quality_compare.py
    row = {
        "folder": run_json.parent.name,
        "profile": run.get("profile_name", "?"),
        "status": run.get("status", "?"),
        "startup_s": run.get("startup_s"),
        "peak_vram_mib": run.get("peak_vram_used_mib_during_sweep"),
        "cmax": run.get("cmax") or {},
        "points": {},
        "spec": {},
    }
    sweep_path = run.get("sweep_json")
    if not sweep_path or not (REPO / sweep_path).exists():
        return row
    sweep = json.loads((REPO / sweep_path).read_text())

    # Collect the values of every repeat at every fixed point.
    for wl, conc, key, *_ in POINTS:
        values = [
            r["key_numbers"][key]
            for r in sweep.get("runs", [])
            if r["workload"] == wl and r["concurrency"] == conc
            and r.get("key_numbers") and r["key_numbers"].get(key) is not None
        ]
        row["points"][(wl, conc, key)] = values

    # Acceptance: sum the counter increases over all repeats at the level.
    for wl, conc in SPEC_POINTS:
        drafts = accepted = 0.0
        found = False
        for r in sweep.get("runs", []):
            if r["workload"] != wl or r["concurrency"] != conc or not r.get("run_dir"):
                continue
            manifest = REPO / r["run_dir"] / "manifest.json"
            if not manifest.exists():
                continue
            m = json.loads(manifest.read_text())
            before, after = m.get("vllm_metrics_before", {}), m.get("vllm_metrics_after", {})
            if not any(k.startswith(SPEC_PREFIX) for k in after):
                continue   # no speculative decoding in this run
            found = True
            drafts += metric_delta(before, after, SPEC_PREFIX + "drafts_total")
            accepted += metric_delta(before, after, SPEC_PREFIX + "accepted_tokens_total")
        row["spec"][(wl, conc)] = (accepted / drafts) if (found and drafts) else None
    return row


def metric_delta(before: dict, after: dict, name: str) -> float:
    """Increase of one counter during a run, summed over its label sets."""
    def total(m):
        return sum(v for k, v in m.items() if k.split("{")[0] == name)
    return total(after) - total(before)


# ============================================================================
# FORMATTING
# ============================================================================


def fmt_point(values: list[float], fmt: str) -> str:
    """Median of the repeats, plus the range when there is more than one.
    'not run' = the sweep never reached this level (it stops at the first
    failure, so e.g. chat c=64 is skipped when c=32 already failed)."""
    if not values:
        return "not run"
    med = statistics.median(values)
    text = fmt.format(med)
    if len(values) > 1:
        text += f" ({fmt.format(min(values))}-{fmt.format(max(values))})"
    return text


def fmt_delta(values: list[float], base_values: list[float]) -> str:
    """% change of the median against the baseline's median."""
    if not values or not base_values:
        return ""
    base = statistics.median(base_values)
    if base == 0:
        return ""
    return f"{(statistics.median(values) - base) / base:+.0%}"


def fmt_cmax(cmax: dict, wl: str) -> str:
    """'32' or '1 (c2: ttft_p95<=1s)': Cmax plus WHAT failed at the next level."""
    r = cmax.get(wl)
    if not r:
        return "-"
    text = str(r["cmax"])
    lim = r.get("limiting")
    if lim:
        checks = [c for c in lim["failed_checks"] if not c.startswith("compliant_share")] or lim["failed_checks"]
        text += f" (c{lim['at_concurrency']}: {', '.join(checks)})"
    return text


# ============================================================================
# MAIN
# ============================================================================


def main() -> None:
    p = argparse.ArgumentParser(description="Compare all week-4 profile runs in one table.")
    p.add_argument("--baseline", default="baseline_a", help="profile name the %% changes are measured against")
    args = p.parse_args()

    rows = [r for r in (load_run(f) for f in sorted(RESULTS.glob("*/run.json"))) if r]
    if not rows:
        raise SystemExit(f"No runs found in {RESULTS}. Run a profile first.")

    # Newest run of the baseline profile (folders start with a timestamp, so
    # sorted order = time order).
    base_rows = [r for r in rows if r["profile"] == args.baseline and r["points"]]
    base = base_rows[-1] if base_rows else None

    header = ["run (time_profile)", "status", "Cmax chat", "Cmax long"]
    for wl, conc, key, title, _ in POINTS:
        header.append(title)
        if (wl, conc, key) in DELTA_POINTS:
            header.append("vs base")
    header += [f"spec acc/draft {wl} c{c}" for wl, c in SPEC_POINTS]
    header += ["startup s", "peak VRAM MiB"]

    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        cells = [r["folder"], r["status"], fmt_cmax(r["cmax"], "chat"), fmt_cmax(r["cmax"], "long")]
        for wl, conc, key, _, fmt in POINTS:
            values = r["points"].get((wl, conc, key), [])
            cells.append(fmt_point(values, fmt))
            if (wl, conc, key) in DELTA_POINTS:
                is_base = base is not None and r is base
                cells.append("(base)" if is_base else
                             fmt_delta(values, base["points"].get((wl, conc, key), []) if base else []))
        for wl, c in SPEC_POINTS:
            v = r["spec"].get((wl, c))
            cells.append("-" if v is None else f"{v:.2f}")
        cells.append("-" if r["startup_s"] is None else f"{r['startup_s']:.0f}")
        cells.append("-" if r["peak_vram_mib"] is None else str(r["peak_vram_mib"]))
        lines.append("| " + " | ".join(cells) + " |")

    notes = [
        "",
        "Values: median over the repeats at that level, range in brackets when it ran more than once.",
        "'not run': the sweep stopped earlier (first failure at a lower level).",
        f"'vs base': change of the median against the newest '{args.baseline}' run"
        + ("" if base else " (none found: no deltas)") + ".",
        "For TTFT and ITL lower is better; for out tok/s higher is better.",
        "spec acc/draft: accepted draft tokens per verify step ('-' = no speculative decoding).",
        "Peak VRAM includes what Windows uses (~1.2 GiB); 12,288 MiB total, >= 10% headroom = <= 11,059 MiB.",
        "Practice-size sweeps: a difference inside the baseline's own repeat range is noise, not a result.",
    ]
    table = "\n".join(lines + notes)
    print(table)
    (HERE / "comparison.md").write_text("# Week 4, task 4: profile comparison\n\n" + table + "\n")
    print(f"\nWritten: {(HERE / 'comparison.md').relative_to(REPO)}")


if __name__ == "__main__":
    main()
