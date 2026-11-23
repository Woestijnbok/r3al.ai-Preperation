"""
Week 2, task 3: turn raw load-generator timestamps into serving metrics.

WHAT THIS PROGRAM DOES
----------------------
loadgen.py only wrote down WHEN things happened (send time, the arrival time
of every token, end time). This script reads one or more run folders and
computes the numbers the brief's SLOs are written in:

    per request : TTFT, completion latency, ITL gaps, decode rate,
                  and "did this request meet ALL targets at once?"
    per run     : p50/p95/p99 percentiles, error rate, share of
                  SLO-compliant requests (the serving guard), throughput

Keeping this separate from the load generator means we can change how a
metric is computed and re-run it on OLD results without benchmarking again.

WHAT IT WRITES (inside each run folder, next to manifest.json)
--------------------------------------------------------------
    metrics.json        run summary + every choice we made (see METHOD)
    per_request.jsonl   one line per request with its computed metrics

HOW TO RUN
----------
    uv run python week-2/metrics.py week-2/results/<run_folder>
    uv run python week-2/metrics.py week-2/results/*        # several runs -> one table

With several folders you get one row per run: that is the table task 4
(the concurrency sweep -> Cmax) will be built from.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

# ============================================================================
# FROZEN TARGETS (from the brief: "proposed starting SLOs")
# ============================================================================
# The brief says to confirm and freeze these per workload in week 1 of the
# trial, BEFORE tuning. Changing them after seeing results is not allowed, so
# they live here as constants and are copied into every metrics.json.
SLO = {
    "ttft_p95_s": 1.0,  # p95 time to first token <= 1 s
    "itl_p95_s": 0.100,  # p95 inter-token latency <= 100 ms
    "decode_rate_p05_tok_s": 20.0,  # p05 per-request decode rate >= 20 tokens/s
    "completion_p95_s": {"chat": 17.0, "long": 28.0},  # p95 end-to-end latency
    "min_compliant_share": 0.95,  # >= 95% of OFFERED requests meet targets jointly
    "max_error_rate": 0.001,  # errors + timeouts <= 0.1%
}

# How we compute things. Benchmarks quietly differ on exactly these points,
# so they are stated explicitly and written into metrics.json.
METHOD = {
    "warmup": "requests with phase='warmup' are excluded from all statistics (still kept in requests.jsonl)",
    "failed_requests": (
        "stay in the denominator: a failed request is never SLO-compliant and counts toward the error rate. "
        "Latency percentiles are computed over successful requests only; failures show up in "
        "compliant_share and error_rate instead."
    ),
    "ttft": "t_first_token - t_send; first token = first streamed chunk carrying token_ids; includes queueing",
    "completion_latency": "t_end - t_send",
    "decode_rate": "(completion_tokens - 1) / (time of last token chunk - time of first token chunk)",
    "itl": "pooled: gaps between consecutive token chunks of ALL successful requests in one list, then percentiles",
    "multi_token_chunks": "a gap before a chunk carrying k>1 tokens covers k tokens; counted and reported, not split",
    "per_request_compliance": "ok AND ttft <= ttft target AND decode_rate >= decode target AND completion <= completion target",
    "window": "from first measured t_send to last measured t_end; used for throughput",
    "percentile": "numpy.percentile, method='linear'",
}


# ============================================================================
# READING A RUN
# ============================================================================


def load_run(run_dir: Path) -> tuple[dict, list[dict]]:
    """Read manifest.json and requests.jsonl from one run folder."""
    manifest = json.loads((run_dir / "manifest.json").read_text())
    with open(run_dir / "requests.jsonl") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return manifest, records


# ============================================================================
# STEP 1: METRICS FOR ONE REQUEST
# ============================================================================


def request_metrics(rec: dict, targets: dict) -> dict:
    """Compute everything we can say about a single request.

    `targets` holds this workload's per-request limits (ttft, decode, completion).
    For a failed request most values stay None, and it is NOT compliant.
    """
    out = {
        "index": rec["index"],
        "phase": rec["phase"],
        "worker_id": rec["worker_id"],
        "ok": rec["ok"],
        "error": rec["error"],
        "completion_tokens": rec["completion_tokens"],
        "ttft_s": None,
        "completion_s": None,
        "decode_rate_tok_s": None,
        "itl_gaps_s": [],
        "multi_token_chunks": 0,
        "compliant": False,
    }

    # Completion latency exists even for many failures (e.g. timeout after 120 s),
    # which is useful to see, so we compute it whenever we have both times.
    if rec["t_send"] is not None and rec["t_end"] is not None:
        out["completion_s"] = rec["t_end"] - rec["t_send"]

    times = rec["token_times"]
    counts = rec["token_counts"]
    if not rec["ok"] or not times:
        return out  # failed: not compliant, no timing metrics

    # TTFT: from the moment we SENT to the first chunk that carried tokens.
    # This includes waiting in the server's queue (client-observed TTFT).
    out["ttft_s"] = times[0] - rec["t_send"]

    # ITL: the gap between each pair of consecutive token chunks.
    # np.diff([a, b, c]) = [b-a, c-b]
    out["itl_gaps_s"] = np.diff(times).tolist()

    # Normally every chunk carries exactly 1 token. If one carries more, the gap
    # before it covered several tokens. We count how often that happens.
    out["multi_token_chunks"] = sum(1 for c in counts if c > 1)

    # Decode rate (the brief's definition): tokens after the first one, divided
    # by the time between first and last token. With 300 tokens that is
    # 299 / (t_last - t_first). Needs at least 2 tokens and a non-zero span.
    span = times[-1] - times[0]
    n_tokens = rec["completion_tokens"]
    if n_tokens and n_tokens > 1 and span > 0:
        out["decode_rate_tok_s"] = (n_tokens - 1) / span

    # Per-request SLO check: ALL targets must hold JOINTLY. A request with a
    # great TTFT but a slow completion is not a good experience for that user.
    out["compliant"] = (
        out["ttft_s"] <= targets["ttft_s"]
        and out["decode_rate_tok_s"] is not None
        and out["decode_rate_tok_s"] >= targets["decode_rate_tok_s"]
        and out["completion_s"] <= targets["completion_s"]
    )
    return out


# ============================================================================
# STEP 2: SUMMARY FOR THE WHOLE RUN
# ============================================================================


def pct(values: list[float], q: float) -> float | None:
    """Percentile q (0-100) of a list, or None if the list is empty.
    p95 = the value 95% of samples are at or below. Like '1% lows' in games,
    but here the bad tail is the HIGH end for latency."""
    if not values:
        return None
    return float(np.percentile(values, q, method="linear"))


def summarize(manifest: dict, records: list[dict]) -> tuple[dict, list[dict]]:
    workload = manifest["args"]["workload"]
    targets = {
        "ttft_s": SLO["ttft_p95_s"],
        "decode_rate_tok_s": SLO["decode_rate_p05_tok_s"],
        "completion_s": SLO["completion_p95_s"][workload],
    }

    per_req = [request_metrics(r, targets) for r in records]

    # Only measured requests count. Warmup is excluded, but failures are NOT.
    measured = [m for m in per_req if m["phase"] == "measure"]
    measured_raw = [r for r in records if r["phase"] == "measure"]
    good = [m for m in measured if m["ok"]]  # completed correctly

    offered = len(measured)
    n_ok = len(good)
    n_failed = offered - n_ok
    n_compliant = sum(1 for m in measured if m["compliant"])

    # Lists of values over successful requests, for percentiles.
    ttft = [m["ttft_s"] for m in good]
    completion = [m["completion_s"] for m in good]
    decode = [m["decode_rate_tok_s"] for m in good if m["decode_rate_tok_s"] is not None]
    itl = [g for m in good for g in m["itl_gaps_s"]]  # pooled over all requests

    # Time window for throughput: first measured send -> last measured end.
    sends = [r["t_send"] for r in measured_raw if r["t_send"] is not None]
    ends = [r["t_end"] for r in measured_raw if r["t_end"] is not None]
    window = (max(ends) - min(sends)) if sends and ends else None
    out_tokens = sum(m["completion_tokens"] or 0 for m in good)

    def per_s(x):
        return x / window if window else None

    compliant_share = n_compliant / offered if offered else None
    error_rate = n_failed / offered if offered else None

    s = {
        "offered": offered,
        "ok": n_ok,
        "failed": n_failed,
        "compliant": n_compliant,
        "compliant_share": compliant_share,
        "error_rate": error_rate,
        "ttft_s": {"p50": pct(ttft, 50), "p95": pct(ttft, 95), "p99": pct(ttft, 99), "max": max(ttft, default=None)},
        "completion_s": {"p50": pct(completion, 50), "p95": pct(completion, 95), "p99": pct(completion, 99)},
        "itl_s": {"p50": pct(itl, 50), "p95": pct(itl, 95), "p99": pct(itl, 99), "max": max(itl, default=None), "n_gaps": len(itl)},
        # For decode rate the BAD tail is the LOW end, so we report p05:
        # "95% of users got at least this speed".
        "decode_rate_tok_s": {"p05": pct(decode, 5), "p50": pct(decode, 50), "p95": pct(decode, 95)},
        "multi_token_chunks": sum(m["multi_token_chunks"] for m in good),
        "window_s": window,
        "throughput": {
            "output_tok_s": per_s(out_tokens),
            "completed_req_s": per_s(n_ok),
            "compliant_req_s": per_s(n_compliant),  # "goodput"
            "offered_req_s": per_s(offered),
        },
    }

    # ---- Pass / fail against the frozen targets ----------------------------
    # Each check is True/False, or None when there is no data to judge.
    def le(v, limit):
        return None if v is None else v <= limit

    def ge(v, limit):
        return None if v is None else v >= limit

    checks = {
        "compliant_share>=95%": ge(compliant_share, SLO["min_compliant_share"]),
        "error_rate<=0.1%": le(error_rate, SLO["max_error_rate"]),
        "ttft_p95<=1s": le(s["ttft_s"]["p95"], SLO["ttft_p95_s"]),
        "itl_p95<=100ms": le(s["itl_s"]["p95"], SLO["itl_p95_s"]),
        "decode_p05>=20tok/s": ge(s["decode_rate_tok_s"]["p05"], SLO["decode_rate_p05_tok_s"]),
        f"completion_p95<={targets['completion_s']:g}s": le(s["completion_s"]["p95"], targets["completion_s"]),
    }
    s["checks"] = checks
    # The run passes only if EVERY check is True. Missing data (None) is a fail:
    # "inconclusive evidence does not pass".
    s["pass"] = all(v is True for v in checks.values())

    # ---- Warnings: things that make the numbers less trustworthy ----------
    warnings = []
    if offered < 100:
        warnings.append(f"only {offered} measured requests: p99 is basically the single worst request")
    if offered < 20:
        warnings.append("fewer than 20 measured requests: p95 is not meaningful either")
    if s["multi_token_chunks"]:
        warnings.append(f"{s['multi_token_chunks']} chunks carried >1 token (ITL gaps cover several tokens)")
    if not any(r["phase"] == "warmup" for r in records):
        warnings.append("no warmup requests: first requests include server warmup effects")
    hit = manifest.get("result_summary", {}).get("prefix_cache_hit_rate_during_run")
    if hit:  # None or 0.0 are both fine
        warnings.append(f"prefix cache hit rate during run was {hit:.1%}: prompts were not fully unique")
    s["warnings"] = warnings

    return s, per_req


# ============================================================================
# OUTPUT
# ============================================================================


def fmt(v, scale=1.0, digits=0):
    """Format a number for the table; '-' when missing."""
    return "-" if v is None else f"{v * scale:.{digits}f}"


def print_table(rows: list[tuple[str, dict, dict]]) -> None:
    """One row per run. Times in ms (TTFT, ITL) or s (completion)."""
    header = (
        f"{'run':<34} {'wl':<5} {'conc':>4} {'n':>5} {'fail%':>6} "
        f"{'TTFT p50/p95/p99 ms':>21} {'ITL p95':>7} {'dec p05':>7} {'e2e p95':>7} "
        f"{'SLO ok%':>7} {'good r/s':>8} {'out tok/s':>9}  result"
    )
    print(header)
    print("-" * len(header))
    for name, manifest, s in rows:
        t = s["ttft_s"]
        ttft = f"{fmt(t['p50'], 1000)}/{fmt(t['p95'], 1000)}/{fmt(t['p99'], 1000)}"
        print(
            f"{name[:34]:<34} {manifest['args']['workload']:<5} {manifest['args']['concurrency']:>4} "
            f"{s['offered']:>5} {fmt(s['error_rate'], 100, 1):>6} {ttft:>21} "
            f"{fmt(s['itl_s']['p95'], 1000, 1):>7} {fmt(s['decode_rate_tok_s']['p05'], 1, 1):>7} "
            f"{fmt(s['completion_s']['p95'], 1, 2):>7} {fmt(s['compliant_share'], 100, 1):>7} "
            f"{fmt(s['throughput']['compliant_req_s'], 1, 2):>8} {fmt(s['throughput']['output_tok_s'], 1, 0):>9}  "
            f"{'PASS' if s['pass'] else 'FAIL'}"
        )
    # Details below the table: which checks failed, and warnings.
    for name, _, s in rows:
        failed = [k for k, v in s["checks"].items() if v is not True]
        if failed or s["warnings"]:
            print(f"\n{name}")
            for k in failed:
                print(f"  FAILED CHECK: {k}")
            for w in s["warnings"]:
                print(f"  warning: {w}")


def analyze_run(run_dir: Path) -> tuple[dict, dict]:
    """Compute metrics for ONE run folder and write metrics.json and
    per_request.jsonl into it. Returns (manifest, summary).
    sweep.py imports and calls this function directly."""
    manifest, records = load_run(run_dir)
    summary, per_req = summarize(manifest, records)

    # metrics.json: the summary plus exactly HOW it was computed, so a
    # number can always be traced back to its definition and code version.
    (run_dir / "metrics.json").write_text(json.dumps({
        "run_id": manifest["run_id"],
        "workload": manifest["args"]["workload"],
        "concurrency": manifest["args"]["concurrency"],
        "slo": SLO,
        "method": METHOD,
        "metrics_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "summary": summary,
    }, indent=2))
    with open(run_dir / "per_request.jsonl", "w") as f:
        for m in per_req:
            f.write(json.dumps(m) + "\n")
    return manifest, summary


def main() -> None:
    p = argparse.ArgumentParser(description="Compute serving metrics from loadgen.py run folders (week 2, task 3).")
    p.add_argument("runs", nargs="+", help="one or more run folders (week-2/results/...)")
    args = p.parse_args()

    rows = []
    for run in args.runs:
        run_dir = Path(run)
        if not (run_dir / "manifest.json").exists():
            print(f"skipping {run_dir}: no manifest.json (unfinished run?)", file=sys.stderr)
            continue
        manifest, summary = analyze_run(run_dir)
        rows.append((run_dir.name, manifest, summary))

    if rows:
        # Sort so a sweep reads naturally: by workload, then concurrency.
        rows.sort(key=lambda r: (r[1]["args"]["workload"], r[1]["args"]["concurrency"]))
        print_table(rows)


if __name__ == "__main__":
    main()
