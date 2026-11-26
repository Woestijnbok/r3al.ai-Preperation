"""
Week 2, task 4: concurrency sweep -> Cmax.

WHAT THIS PROGRAM DOES
----------------------
It runs the load generator (loadgen.py) many times at increasing numbers of
simultaneous users, computes the metrics of every run (metrics.py), and finds
Cmax per workload:

    Cmax = the largest TESTED concurrency that passes every serving guard
           in EVERY repeat. (Brief: "do not extrapolate beyond the tested ceiling".)

It works in two phases, like the brief's "search runs screen candidates,
finalists get repeated":

  1. SCREENING (1 repeat per level)
     chat: 1, 2, 4, 8, 16, 32, 64      long: 1, 2, 4, 8, 16
     Early stop: as soon as a level FAILS, higher levels of that workload are
     skipped. More users only adds load, so beyond the first failure there is
     nothing to learn, and it saves a lot of GPU time.

  2. BOUNDARY CHECK (2 extra repeats -> 3 in total)
     Only for the highest level that passed screening. If it passes all 3
     repeats, that level is Cmax. If one repeat fails, we step down to the
     next lower passing level and repeat it too, and so on.
     The first FAILING level is not repeated: one failure already rules it
     out ("passes in every repeat"), so repeating it can't change Cmax.

  If no level passes at all, Cmax = 0 and the report names the limiting
  metric (brief: "report Cmax = 0 and the limiting metric").

!!! PRACTICE-SIZE SAMPLE !!!
----------------------------
This is sized to finish in about 5 minutes on an RTX 3060, NOT to produce
trustworthy numbers:
  * per level only 1 warmup round + 2 measured rounds per user
    (concurrency 8 -> 8 warmup + 16 measured requests)
  * so p95/p99 are decided by the one or two slowest requests
  * the brief requires, for finalist runs at the boundary: >= 2 min warmup,
    3 independent trials, each >= 10 minutes and >= 1,000 offered requests,
    plus refining between the last pass and the first fail (e.g. 32 -> 40/48/56)
  * "independent trials" ideally means a fresh server per repeat; here one
    server keeps running and only the prompts are new (unique per run)
Every sweep.json repeats this disclaimer so nobody mistakes it for a result.

WHAT IT WRITES
--------------
week-2/sweeps/<sweep_id>/
    runs/<run_id>/...   every loadgen run (manifest, requests, metrics)
    sweep.json          plan, every run with PASS/FAIL + failed checks, Cmax

HOW TO RUN (server must be running: week-2/server/serve.sh)
-----------------------------------------------------------
    uv run python week-2/sweep.py                       # both workloads
    uv run python week-2/sweep.py --workloads chat      # only chat
    uv run python week-2/sweep.py --out-dir some/folder # write <sweep_id>/ there
                                                        # (used by week-4's profile runner)
"""

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

# metrics.py lives in the same folder. Running "python week-2/sweep.py" puts
# that folder on Python's import path, so we can reuse its functions directly.
import metrics

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def rel_path(path: Path) -> str:
    """Path as text, relative to week-2/ when it lives there (same as before),
    otherwise relative to the repo root (e.g. week-4/results/...)."""
    for base in (HERE, REPO):
        try:
            return str(path.relative_to(base))
        except ValueError:
            pass
    return str(path)

# ============================================================================
# FROZEN SWEEP PLAN (copied into sweep.json)
# ============================================================================
LEVELS = {
    "chat": [1, 2, 4, 8, 16, 32, 64],  # the brief's sweep
    "long": [1, 2, 4, 8, 16],  # long docs are much heavier; 64 x 6,500 tokens would not even fit the KV cache
}
WARMUP_ROUNDS = 1  # each user first does this many unmeasured requests
MEASURED_ROUNDS = 2  # ...then this many measured ones (requests = concurrency x rounds)
TOTAL_REPEATS = 3  # repeats needed at the boundary for a level to count as Cmax

PRACTICE_DISCLAIMER = (
    "PRACTICE-SIZE SAMPLE: 1 warmup + 2 measured rounds per user per level, 1 screening repeat, "
    "3 repeats only at the boundary, one long-running server. p95/p99 are not trustworthy. "
    "The brief requires >=2 min warmup and 3 independent trials of >=10 min and >=1,000 requests "
    "for finalists, plus refinement between the last pass and first fail."
)


# ============================================================================
# RUNNING ONE LEVEL
# ============================================================================


def run_level(workload: str, concurrency: int, repeat: int, runs_dir: Path, request_timeout: float) -> dict:
    """Run loadgen.py once at this level, then metrics on the result.

    loadgen.py runs as a separate process (subprocess), exactly as if you typed
    the command yourself. That keeps each run isolated: a crash in one run
    can't corrupt the next, and the command is recorded in its manifest.
    """
    cmd = [
        sys.executable, str(HERE / "loadgen.py"),
        "--workload", workload,
        "--concurrency", str(concurrency),
        "--warmup-requests", str(concurrency * WARMUP_ROUNDS),
        "--num-requests", str(concurrency * MEASURED_ROUNDS),
        # A different seed per repeat -> different prompt text per repeat.
        # (Each run also gets a random nonce, so prompts never repeat anyway.)
        "--seed", str(repeat),
        "--request-timeout", str(request_timeout),
        "--out-dir", str(runs_dir),
        "--label", f"sweep {workload} c={concurrency} repeat={repeat}",
    ]
    t = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t

    # loadgen prints "Results: <folder>" as its last line; that's how we find
    # the run folder it just created.
    run_dir = None
    for line in proc.stdout.splitlines():
        if line.startswith("Results: "):
            run_dir = Path(line.removeprefix("Results: ").strip())

    entry = {
        "workload": workload,
        "concurrency": concurrency,
        "repeat": repeat,
        "elapsed_s": round(elapsed, 1),
        "run_dir": rel_path(run_dir) if run_dir else None,
        "pass": False,
        "failed_checks": [],
    }
    if proc.returncode != 0 or run_dir is None:
        # The load generator itself crashed: that's a FAIL for this level,
        # and we keep its error output so it can be investigated.
        entry["failed_checks"] = ["loadgen crashed"]
        entry["loadgen_stderr_tail"] = proc.stderr[-2000:]
        print(f"  {workload:<5} c={concurrency:<3} repeat {repeat}: LOADGEN CRASHED ({elapsed:.0f}s)")
        return entry

    _, s = metrics.analyze_run(run_dir)
    entry["pass"] = s["pass"]
    entry["failed_checks"] = [k for k, v in s["checks"].items() if v is not True]
    entry["key_numbers"] = {
        "ttft_p95_ms": None if s["ttft_s"]["p95"] is None else round(s["ttft_s"]["p95"] * 1000),
        "itl_p95_ms": None if s["itl_s"]["p95"] is None else round(s["itl_s"]["p95"] * 1000, 1),
        "decode_p05_tok_s": None if s["decode_rate_tok_s"]["p05"] is None else round(s["decode_rate_tok_s"]["p05"], 1),
        "compliant_share": s["compliant_share"],
        "output_tok_s": None if s["throughput"]["output_tok_s"] is None else round(s["throughput"]["output_tok_s"]),
    }
    k = entry["key_numbers"]
    verdict = "PASS" if entry["pass"] else "FAIL (" + ", ".join(entry["failed_checks"]) + ")"
    print(
        f"  {workload:<5} c={concurrency:<3} repeat {repeat}: TTFT p95 {k['ttft_p95_ms']} ms, "
        f"decode p05 {k['decode_p05_tok_s']} tok/s, {k['output_tok_s']} tok/s total "
        f"-> {verdict}  ({elapsed:.0f}s)"
    )
    return entry


# ============================================================================
# THE SWEEP FOR ONE WORKLOAD
# ============================================================================


def sweep_workload(workload: str, runs_dir: Path, args, deadline: float, log: list[dict]) -> dict:
    """Screening, then boundary check. Returns the Cmax result for this workload."""

    def out_of_time() -> bool:
        return time.perf_counter() > deadline

    # ---- Phase 1: screening ------------------------------------------------
    print(f"\n[{workload}] screening: levels {LEVELS[workload]}")
    passed_levels = []
    first_fail = None
    for c in LEVELS[workload]:
        if out_of_time():
            print(f"  time budget reached, stopping before c={c}")
            break
        entry = run_level(workload, c, repeat=1, runs_dir=runs_dir, request_timeout=args.request_timeout)
        log.append(entry)
        if entry["pass"]:
            passed_levels.append(c)
        else:
            first_fail = entry
            break  # early stop: higher levels only add load

    # ---- Phase 2: boundary check ------------------------------------------
    # Walk down from the highest screening pass until one level passes ALL repeats.
    cmax = 0
    for c in reversed(passed_levels):
        print(f"[{workload}] boundary check: c={c}, repeats 2..{TOTAL_REPEATS}")
        all_pass = True
        for rep in range(2, TOTAL_REPEATS + 1):
            if out_of_time():
                print("  time budget reached: boundary check incomplete")
                all_pass = False
                break
            entry = run_level(workload, c, repeat=rep, runs_dir=runs_dir, request_timeout=args.request_timeout)
            log.append(entry)
            if not entry["pass"]:
                all_pass = False
                break  # one failed repeat rules this level out
        if all_pass:
            cmax = c
            break
        if out_of_time():
            break

    # Which metric limits capacity? Look at the first level that failed.
    limiting = None
    failing = [e for e in log if e["workload"] == workload and not e["pass"]]
    if failing:
        worst = min(failing, key=lambda e: e["concurrency"])
        limiting = {"at_concurrency": worst["concurrency"], "failed_checks": worst["failed_checks"]}

    highest_tested = max((e["concurrency"] for e in log if e["workload"] == workload), default=None)
    note = None
    if first_fail is None and passed_levels and passed_levels[-1] == LEVELS[workload][-1]:
        note = "every screened level passed: Cmax is at least the highest tested level; true limit is higher (not tested)"

    return {
        "cmax": cmax,
        "repeats_at_cmax": TOTAL_REPEATS if cmax else 0,
        "highest_tested": highest_tested,
        "limiting": limiting,
        "note": note,
    }


# ============================================================================
# MAIN
# ============================================================================


def main() -> None:
    p = argparse.ArgumentParser(description="Concurrency sweep -> Cmax (week 2, task 4). Practice-size by default.")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--workloads", default="chat,long", help="comma-separated: chat,long")
    p.add_argument("--max-minutes", type=float, default=5.0,
                   help="time budget: no NEW run starts after this (a running one finishes)")
    p.add_argument("--request-timeout", type=float, default=60.0,
                   help="seconds before a request counts as failed (> the 28 s long-doc completion target)")
    p.add_argument("--out-dir", default=str(HERE / "sweeps"),
                   help="folder in which the <sweep_id>/ folder is created (default: week-2/sweeps)")
    args = p.parse_args()

    # Is the server up? Fail fast instead of producing 30 crashed runs.
    try:
        httpx.get(f"{args.url}/version", timeout=5).raise_for_status()
    except httpx.HTTPError as e:
        sys.exit(f"Server not reachable at {args.url} ({e}). Start week-2/server/serve.sh first.")

    started = datetime.datetime.now().astimezone()
    sweep_id = f"{started:%Y%m%d-%H%M%S}_sweep"
    sweep_dir = Path(args.out_dir).resolve() / sweep_id
    runs_dir = sweep_dir / "runs"
    runs_dir.mkdir(parents=True)

    t0 = time.perf_counter()
    deadline = t0 + args.max_minutes * 60
    print(f"Sweep {sweep_id}  (time budget {args.max_minutes:g} min)")
    print(PRACTICE_DISCLAIMER)

    log: list[dict] = []
    results = {}
    for wl in [w.strip() for w in args.workloads.split(",") if w.strip()]:
        results[wl] = sweep_workload(wl, runs_dir, args, deadline, log)

    total = time.perf_counter() - t0
    (sweep_dir / "sweep.json").write_text(json.dumps({
        "sweep_id": sweep_id,
        "started_at": started.isoformat(),
        "command": " ".join(sys.argv),
        "disclaimer": PRACTICE_DISCLAIMER,
        "plan": {
            "levels": LEVELS,
            "warmup_rounds_per_user": WARMUP_ROUNDS,
            "measured_rounds_per_user": MEASURED_ROUNDS,
            "total_repeats_at_boundary": TOTAL_REPEATS,
            "early_stop_on_first_fail": True,
            "max_minutes": args.max_minutes,
            "request_timeout_s": args.request_timeout,
        },
        "slo": metrics.SLO,
        "total_elapsed_s": round(total, 1),
        "cmax": results,
        "runs": log,
    }, indent=2))

    # ---- Final report --------------------------------------------------------
    print(f"\nDone in {total / 60:.1f} min.  Details: {sweep_dir / 'sweep.json'}\n")
    for wl, r in results.items():
        line = f"  {wl:<5} Cmax = {r['cmax']}"
        if r["limiting"]:
            line += (f"   (first failure at c={r['limiting']['at_concurrency']}: "
                     f"{', '.join(r['limiting']['failed_checks'])})")
        print(line)
        if r["note"]:
            print(f"        note: {r['note']}")
    print("\n  Reminder: practice-size sample, see disclaimer above.")


if __name__ == "__main__":
    main()
