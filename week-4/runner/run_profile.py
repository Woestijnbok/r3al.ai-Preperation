"""
Week 4, task 2: the profile runner.

WHY THIS EXISTS
---------------
This week you test many server configurations ("profiles"): baseline A, a
smaller token budget, AWQ, speculative decoding, ... Every one of them needs
the same routine:

    start the vLLM server with certain flags -> wait until it is ready
    -> run the concurrency sweep -> stop the server -> record what ran

Doing that by hand goes wrong in boring ways: a forgotten flag, an old server
still holding VRAM, results you can no longer match to the flags that made
them. This script does the routine with ONE command, the same way every time.
It is a small version of the brief's Phase 1 command:

    bench --profile baseline.yaml --workload chat,long

THE RECORDING GAP IT CLOSES
---------------------------
week-2/loadgen.py stores the hash and text of serve.sh in every manifest. But
extra flags passed to serve.sh on the command line ("$@") are NOT in that file,
so two runs with different flags would have identical manifests. This runner
writes the exact launch command, the model, the environment overrides and the
profile itself into run.json, next to the results.

WHAT ONE RUN DOES (step numbers match the code below)
------------------------------------------------------
  1. read and check the profile YAML (unknown keys or forbidden flags -> stop)
  2. pre-flight: no server may already be running on port 8000, and record
     how much VRAM is in use before we start (Windows itself uses ~1 GiB)
  3. start week-2/server/serve.sh with the profile's model + flags,
     server output goes to server.log
  4. wait until GET /health answers 200, and record the STARTUP TIME
     (load weights + compile + CUDA-graph capture; task 6 needs this number)
  5. run week-2/sweep.py against it (output shown live AND saved to sweep.log),
     while a background thread samples nvidia-smi once per second for PEAK VRAM
     -- and/or, with --mode eval / both, the GSM8K quality eval
     (week-4/quant/eval_quality.py, output in eval.log); added in task 5
  6. ALWAYS stop the server again, also after a crash or Ctrl+C
  7. write run.json: profile, launch command, versions, git commit, GPU state,
     startup time, peak VRAM and the Cmax result copied from sweep.json

WHAT IT WRITES
--------------
week-4/results/<YYYYmmdd-HHMMSS>_<profile name>/
    profile.yaml     exact copy of the profile that ran
    server.log       everything vLLM printed (which kernels it chose, warnings, errors)
    sweep.log        everything the sweep printed
    sweep/<sweep_id>/sweep.json + runs/...   the raw sweep results (same format as week 2)
    eval.log + eval/<eval_id>/results.jsonl, summary.json   (only with --mode eval/both)
    run.json         the manifest for this whole profile run (start here)

With --mode eval the folder name ends in "_eval" (e.g. ..._awq_eval), so speed
runs and quality runs are easy to tell apart.

HOW TO RUN (from the repo root, with NO server running)
-------------------------------------------------------
    uv run python week-4/runner/run_profile.py week-4/profiles/baseline_a.yaml
    uv run python week-4/runner/run_profile.py week-4/profiles/baseline_a.yaml --dry-run

    uv run python week-4/runner/run_profile.py week-4/profiles/awq.yaml --mode eval

--dry-run only checks the profile and prints the launch command; it starts nothing.
--mode    sweep (default): speed only | eval: quality only | both: sweep, then eval

STILL PRACTICE-SIZE
-------------------
The sweep is the week-2 one: short runs, one server for all repeats. Good for
screening configurations against each other on the same day, NOT for the
brief's finalist runs (>= 10 min, >= 1,000 requests, fresh process per trial).
"""

import argparse
import datetime
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import yaml

# ----------------------------------------------------------------------------
# Paths. Everything is found relative to this file, so the script works no
# matter which folder you start it from.
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent          # week-4/runner
WEEK4 = HERE.parent                             # week-4
REPO = WEEK4.parent                             # repo root
WEEK2 = REPO / "week-2"
SERVE_SH = WEEK2 / "server" / "serve.sh"
SWEEP_PY = WEEK2 / "sweep.py"
EVAL_PY = WEEK4 / "quant" / "eval_quality.py"
RESULTS = WEEK4 / "results"

# Reuse the small helpers from week 2 instead of copying them:
# sha256_of_file, gpu_snapshot (nvidia-smi) and git_info.
sys.path.insert(0, str(WEEK2))
from loadgen import git_info, gpu_snapshot, sha256_of_file  # noqa: E402

URL = "http://127.0.0.1:8000"   # serve.sh always listens here

# ----------------------------------------------------------------------------
# The profile format. Only these keys are allowed: a typo like "extra_flag"
# would otherwise be silently ignored and you'd benchmark the wrong thing.
# ----------------------------------------------------------------------------
ALLOWED_KEYS = {
    "name",          # short id, used in the results folder name (required)
    "description",   # what this profile changes, in words (required)
    "hypothesis",    # your prediction BEFORE running (required: Phase 4 habit)
    "model",         # HF model id; default = the one in serve.sh
    "revision",      # pinned HF commit; required when "model" is given
    "extra_flags",   # list of extra `vllm serve` flags, e.g. ["--max-num-seqs", "32"]
    "env",           # extra environment variables for the server, e.g. {VLLM_ATTENTION_BACKEND: FLASH_ATTN}
    "sweep",         # sweep settings: workloads, max_minutes, request_timeout
}

# Flags a profile may NOT set. loadgen.py talks to 127.0.0.1:8000 and asks for
# the model by the name "qwen2.5-1.5b"; changing these would break every
# request. The model and revision go through the "model"/"revision" keys
# instead, so they are recorded properly.
FORBIDDEN_FLAGS = {"--host", "--port", "--served-model-name", "--revision", "--model"}

SWEEP_DEFAULTS = {
    "workloads": "chat,long",
    # Week 2 used 5 min and finished in 4.8: too tight. A budget that cuts the
    # boundary check short makes Cmax "incomplete", so allow more room.
    "max_minutes": 10.0,
    "request_timeout": 60.0,   # > the 28 s long-document completion target
}

STARTUP_TIMEOUT_S = 900   # first start of a NEW model also downloads it
STOP_GRACE_S = 30         # how long the server gets to shut down cleanly


def show(path: Path) -> str:
    """Path relative to the repo root when possible (shorter to read)."""
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


# ============================================================================
# 1. READ AND CHECK THE PROFILE
# ============================================================================


def load_profile(path: Path) -> dict:
    """Read the YAML file and refuse anything suspicious BEFORE the GPU is
    touched. Every check here is a mistake that would otherwise cost a whole
    sweep and give a result for the wrong configuration."""
    profile = yaml.safe_load(path.read_text()) or {}

    unknown = set(profile) - ALLOWED_KEYS
    if unknown:
        sys.exit(f"Profile {path}: unknown key(s) {sorted(unknown)}. Allowed: {sorted(ALLOWED_KEYS)}")

    for key in ("name", "description", "hypothesis"):
        if not str(profile.get(key, "")).strip():
            sys.exit(f"Profile {path}: '{key}' is required (write the hypothesis BEFORE you run).")

    if "model" in profile and "revision" not in profile:
        sys.exit(f"Profile {path}: 'model' needs a pinned 'revision' (HF commit), "
                 "otherwise the weights can change under you between runs.")

    flags = profile.get("extra_flags") or []
    if not isinstance(flags, list):
        sys.exit(f"Profile {path}: 'extra_flags' must be a list, e.g. ['--max-num-seqs', '32'].")
    # YAML may read 32 as a number; the command line needs text.
    flags = [str(f) for f in flags]
    for f in flags:
        if f.split("=")[0] in FORBIDDEN_FLAGS:
            sys.exit(f"Profile {path}: flag {f} is not allowed in extra_flags "
                     "(use the 'model'/'revision' keys, host/port/name are fixed).")
    profile["extra_flags"] = flags

    env = profile.get("env") or {}
    if not isinstance(env, dict):
        sys.exit(f"Profile {path}: 'env' must be a mapping, e.g. {{VLLM_ATTENTION_BACKEND: FLASH_ATTN}}.")
    profile["env"] = {str(k): str(v) for k, v in env.items()}

    sweep = {**SWEEP_DEFAULTS, **(profile.get("sweep") or {})}
    unknown = set(sweep) - set(SWEEP_DEFAULTS)
    if unknown:
        sys.exit(f"Profile {path}: unknown sweep key(s) {sorted(unknown)}. Allowed: {sorted(SWEEP_DEFAULTS)}")
    profile["sweep"] = sweep
    return profile


def build_launch(profile: dict) -> tuple[list[str], dict]:
    """The exact command and the environment overrides for the server.

    The model and revision go in as environment variables: serve.sh reads
    MODEL and REVISION and falls back to its own defaults when they're absent.
    Extra flags are appended after serve.sh's own flags. vLLM's argument
    parser keeps the LAST value of a repeated flag, so a profile can also
    override a serve.sh default, e.g. ["--kv-cache-memory-bytes", "3000000000"].
    """
    cmd = ["bash", str(SERVE_SH), *profile["extra_flags"]]
    env_overrides = dict(profile["env"])
    if "model" in profile:
        env_overrides["MODEL"] = str(profile["model"])
        env_overrides["REVISION"] = str(profile["revision"])
    return cmd, env_overrides


# ============================================================================
# 2. PRE-FLIGHT
# ============================================================================


def server_is_up() -> bool:
    """True if something already answers on port 8000."""
    try:
        return httpx.get(f"{URL}/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def vram_used_mib() -> int | None:
    snap = gpu_snapshot()
    try:
        return int(snap["memory.used"]) if snap else None
    except (KeyError, ValueError):
        return None


# ============================================================================
# 5. PEAK-VRAM SAMPLER (runs next to the sweep)
# ============================================================================


class VramSampler(threading.Thread):
    """Samples nvidia-smi's 'memory.used' once per second in the background.

    vLLM reserves its KV cache up front, so VRAM barely moves during a run:
    the interesting part is whether the peak gets close to the 12 GiB total
    (brief: keep >= 10% headroom at peak admitted load) and whether it differs
    between profiles (a draft model, CUDA graphs and fp8 KV all change it).
    Note: on WSL this number includes what Windows itself uses.
    """

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak_mib: int | None = None
        self.samples = 0
        self._stop_event = threading.Event()  # not '_stop': Thread uses that name internally

    def run(self) -> None:
        while not self._stop_event.is_set():
            used = vram_used_mib()
            if used is not None:
                self.samples += 1
                self.peak_mib = used if self.peak_mib is None else max(self.peak_mib, used)
            self._stop_event.wait(1.0)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=5)


# ============================================================================
# 3, 4, 6. START, WAIT, STOP THE SERVER
# ============================================================================


def start_server(cmd: list[str], env_overrides: dict, log_path: Path) -> subprocess.Popen:
    """Start serve.sh in its OWN process group.

    serve.sh runs `uv run vllm serve ...`, and vLLM starts more processes
    (the API server and a separate EngineCore that owns the GPU). Killing
    only the top process could leave the EngineCore alive, still holding
    ~10 GiB of VRAM, and the next profile would fail to start. With
    start_new_session=True all of them share one process group, so
    stop_server() can signal the whole group at once.
    """
    log_file = open(log_path, "w")
    return subprocess.Popen(
        cmd,
        cwd=REPO,
        env={**os.environ, **env_overrides},
        stdout=log_file,
        stderr=subprocess.STDOUT,     # warnings and errors in the same log, in order
        start_new_session=True,
    )


def wait_until_ready(proc: subprocess.Popen, log_path: Path) -> float:
    """Poll /health until it answers 200. Returns the startup time in seconds.

    Stops early if the server process dies (bad flag, out of VRAM,
    unsupported quantization...) and prints the end of server.log, because
    that is where vLLM explains WHY.
    """
    t0 = time.perf_counter()
    last_note = t0
    while True:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace").splitlines()[-40:]
            raise RuntimeError(
                f"server exited during startup (exit code {proc.returncode}). "
                f"Last lines of {log_path}:\n" + "\n".join(tail)
            )
        if server_is_up():
            return time.perf_counter() - t0
        elapsed = time.perf_counter() - t0
        if elapsed > STARTUP_TIMEOUT_S:
            raise RuntimeError(f"server not ready after {STARTUP_TIMEOUT_S} s; see {log_path}")
        if time.perf_counter() - last_note > 15:
            print(f"  ...still starting ({elapsed:.0f} s)", flush=True)
            last_note = time.perf_counter()
        time.sleep(1.0)


def group_alive(pgid: int) -> bool:
    """Is ANY process of this process group still running?
    Signal 0 sends nothing; it only asks the OS whether the group exists."""
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_server(proc: subprocess.Popen) -> str:
    """Stop the whole process group, politely first.

    SIGINT is what Ctrl+C sends: vLLM shuts down cleanly and frees the GPU.
    If anything is still alive after STOP_GRACE_S, SIGTERM, and finally SIGKILL.
    Returns which signal was needed, for run.json.

    We wait for the whole GROUP to disappear, not only the top process: when
    serve.sh exits, a child (like vLLM's EngineCore) can still be alive and
    still hold the VRAM. Tested: a bash leader can exit on SIGINT while its
    background children ignore it, so "leader gone" is not "GPU free".
    """
    pgid = proc.pid   # start_new_session=True: the group id is the leader's pid
    if not group_alive(pgid):
        proc.poll()
        return "already exited"
    for sig, wait_s in ((signal.SIGINT, STOP_GRACE_S), (signal.SIGTERM, 10), (signal.SIGKILL, 10)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            break
        deadline = time.perf_counter() + wait_s
        while time.perf_counter() < deadline:
            proc.poll()              # reap the leader so it doesn't linger as a zombie
            if not group_alive(pgid):
                return sig.name
            time.sleep(0.5)
    proc.poll()
    return "already exited" if not group_alive(pgid) else "did not exit (check nvidia-smi!)"


# ============================================================================
# 5. THE SWEEP
# ============================================================================


def run_logged(cmd: list[str], log_path: Path) -> int:
    """Run a script as a separate process. Each output line is printed live
    AND written to the log file, so you can watch progress and still keep it."""
    with open(log_path, "w") as log:
        log.write("$ " + shlex.join(cmd) + "\n")
        proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return proc.wait()


def run_sweep(sweep_cfg: dict, out_dir: Path, log_path: Path) -> int:
    """Run week-2/sweep.py with --out-dir pointing into this profile's results folder."""
    cmd = [
        sys.executable, str(SWEEP_PY),
        "--url", URL,
        "--workloads", str(sweep_cfg["workloads"]),
        "--max-minutes", str(sweep_cfg["max_minutes"]),
        "--request-timeout", str(sweep_cfg["request_timeout"]),
        "--out-dir", str(out_dir),
    ]
    return run_logged(cmd, log_path)


def run_eval(out_dir: Path, log_path: Path) -> int:
    """Run the GSM8K quality eval (task 5) against the server, results into
    this profile's results folder. Same frozen contract for every profile."""
    cmd = [sys.executable, str(EVAL_PY), "--url", URL, "--out-dir", str(out_dir)]
    return run_logged(cmd, log_path)


def find_eval_summary(out_dir: Path) -> Path | None:
    """eval_quality.py creates exactly one <eval_id>/ folder inside out_dir."""
    found = sorted(out_dir.glob("*/summary.json"))
    return found[-1] if found else None


def find_sweep_json(out_dir: Path) -> Path | None:
    """sweep.py creates exactly one <sweep_id>/ folder inside out_dir."""
    found = sorted(out_dir.glob("*/sweep.json"))
    return found[-1] if found else None


def server_log_highlights(log_path: Path) -> list[str]:
    """A few server.log lines worth having in run.json directly: the args vLLM
    says differ from its defaults, the chosen attention backend, the KV cache
    size and any quantization/kernel choice. Matching is loose on purpose;
    the full server.log is always kept next to run.json."""
    keys = ("non-default args", "backend", "kv cache", "quantization", "marlin", "speculative",
            "cuda graph", "compil", "error", "warning")
    lines = []
    for line in log_path.read_text(errors="replace").splitlines():
        low = line.lower()
        if any(k in low for k in keys):
            lines.append(line.strip()[:400])
    return lines[:80]


# ============================================================================
# MAIN
# ============================================================================


def main() -> None:
    p = argparse.ArgumentParser(description="Run one serving profile end to end (week 4, task 2; eval mode added in task 5).")
    p.add_argument("profile", type=Path, help="path to a profile YAML, e.g. week-4/profiles/baseline_a.yaml")
    p.add_argument("--dry-run", action="store_true", help="check the profile and print the launch command only")
    p.add_argument("--mode", choices=["sweep", "eval", "both"], default="sweep",
                   help="sweep = speed (default), eval = GSM8K quality, both = sweep then eval")
    args = p.parse_args()
    do_sweep = args.mode in ("sweep", "both")
    do_eval = args.mode in ("eval", "both")

    # ---- 1. Profile ----------------------------------------------------------
    profile_path = args.profile.resolve()
    profile = load_profile(profile_path)
    cmd, env_overrides = build_launch(profile)
    launch_text = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_overrides.items())
    launch_text = (launch_text + " " if launch_text else "") + shlex.join(cmd)

    print(f"Profile    : {profile['name']}  ({show(profile_path)})")
    print(f"Changes    : {profile['description'].strip()}")
    print(f"Hypothesis : {profile['hypothesis'].strip()}")
    print(f"Launch     : {launch_text}")
    print(f"Mode       : {args.mode}")
    if do_sweep:
        print(f"Sweep      : {profile['sweep']}")
    if args.dry_run:
        print("\n--dry-run: nothing started.")
        return

    # ---- 2. Pre-flight -------------------------------------------------------
    if server_is_up():
        sys.exit(f"\nA server is already answering on {URL}. Stop it first (Ctrl+C in its terminal); "
                 "otherwise you'd benchmark THAT server, not this profile.")
    gpu_before = gpu_snapshot()
    print(f"\nVRAM in use before start: {gpu_before and gpu_before.get('memory.used')} MiB "
          "(Windows itself takes ~1 GiB; much more means something else holds the GPU)")

    started = datetime.datetime.now().astimezone()
    suffix = "_eval" if args.mode == "eval" else ""
    out_dir = RESULTS / f"{started:%Y%m%d-%H%M%S}_{profile['name']}{suffix}"
    out_dir.mkdir(parents=True)
    (out_dir / "profile.yaml").write_text(profile_path.read_text())
    server_log = out_dir / "server.log"

    record = {
        "profile_name": profile["name"],
        "profile_file": str(show(profile_path)),
        "profile_sha256": sha256_of_file(profile_path),
        "profile": profile,
        "started_at": started.isoformat(),
        "mode": args.mode,
        "launch": {
            "command": cmd,
            "env_overrides": env_overrides,
            "as_text": launch_text,
            "serve_script_sha256": sha256_of_file(SERVE_SH),
            "server_lockfile_sha256": sha256_of_file(SERVE_SH.parent / "uv.lock"),
        },
        "runner_sha256": sha256_of_file(Path(__file__).resolve()),
        "sweep_sha256": sha256_of_file(SWEEP_PY),
        "git": git_info(REPO),
        "gpu_before_start": gpu_before,
        "status": "started",
    }

    # Steps 3-5 run inside try/finally: whatever goes wrong (startup failure,
    # sweep crash, Ctrl+C), step 6 stops the server and run.json is written.
    proc = None
    sampler = VramSampler()
    try:
        # ---- 3. Start ---------------------------------------------------------
        print(f"Starting server, log: {show(server_log)}")
        proc = start_server(cmd, env_overrides, server_log)

        # ---- 4. Wait for /health -----------------------------------------------
        startup_s = wait_until_ready(proc, server_log)
        record["startup_s"] = round(startup_s, 1)
        record["server_version"] = httpx.get(f"{URL}/version", timeout=5).json()
        record["server_models"] = httpx.get(f"{URL}/v1/models", timeout=5).json()
        record["gpu_after_ready"] = gpu_snapshot()   # weights + KV cache + CUDA graphs now allocated
        print(f"Server ready after {startup_s:.0f} s. "
              f"VRAM in use now: {record['gpu_after_ready'] and record['gpu_after_ready'].get('memory.used')} MiB\n")

        # ---- 5. Sweep (+ peak VRAM) and/or quality eval ---------------------------
        failures = []
        if do_sweep:
            sampler.start()
            sweep_rc = run_sweep(profile["sweep"], out_dir / "sweep", out_dir / "sweep.log")
            sampler.stop()
            record["sweep_exit_code"] = sweep_rc
            if sweep_rc != 0:
                failures.append("sweep failed")
        if do_eval:
            print("\nQuality eval (GSM8K)...")
            eval_rc = run_eval(out_dir / "eval", out_dir / "eval.log")
            record["eval_exit_code"] = eval_rc
            if eval_rc != 0:
                failures.append("eval failed")
        record["status"] = "done" if not failures else ", ".join(failures)
    except KeyboardInterrupt:
        record["status"] = "interrupted (Ctrl+C)"
        print("\nInterrupted: stopping the server...")
    except Exception as e:  # startup failure etc.: keep the reason in run.json
        record["status"] = "error"
        record["error"] = str(e)
        print(f"\nERROR: {e}")
    finally:
        if sampler.is_alive():
            sampler.stop()
        # ---- 6. Always stop the server -----------------------------------------
        if proc is not None:
            print("Stopping server...")
            record["server_stopped_with"] = stop_server(proc)
        record["peak_vram_used_mib_during_sweep"] = sampler.peak_mib
        record["vram_samples"] = sampler.samples
        record["gpu_after_stop"] = gpu_snapshot()

        # ---- 7. run.json ---------------------------------------------------------
        sweep_json = find_sweep_json(out_dir / "sweep")
        if sweep_json:
            sweep = json.loads(sweep_json.read_text())
            record["sweep_json"] = str(show(sweep_json))
            record["cmax"] = sweep.get("cmax")
            record["sweep_total_elapsed_s"] = sweep.get("total_elapsed_s")
        eval_summary = find_eval_summary(out_dir / "eval")
        if eval_summary:
            ev = json.loads(eval_summary.read_text())
            record["eval"] = {
                "summary_json": str(show(eval_summary)),
                "results_jsonl": str(show(eval_summary.parent / "results.jsonl")),
                "accuracy_pct": ev.get("accuracy_pct"),
                "n": ev.get("n"),
                "failed_requests": ev.get("failed_requests"),
                "truncated_at_max_tokens": ev.get("truncated_at_max_tokens"),
                "elapsed_s": ev.get("elapsed_s"),
                "spec_decode": ev.get("spec_decode"),   # None without speculative decoding
            }
        if server_log.exists():
            record["server_log_highlights"] = server_log_highlights(server_log)
        record["finished_at"] = datetime.datetime.now().astimezone().isoformat()
        (out_dir / "run.json").write_text(json.dumps(record, indent=2))

    # ---- Short report ------------------------------------------------------------
    print(f"\n=== {profile['name']}: {record['status']} ===")
    print(f"Results    : {show(out_dir)}/run.json")
    if "startup_s" in record:
        print(f"Startup    : {record['startup_s']} s")
    if record.get("peak_vram_used_mib_during_sweep") is not None:
        print(f"Peak VRAM  : {record['peak_vram_used_mib_during_sweep']} MiB (incl. Windows)")
    for wl, r in (record.get("cmax") or {}).items():
        lim = r.get("limiting")
        extra = f"  (first failure at c={lim['at_concurrency']}: {', '.join(lim['failed_checks'])})" if lim else ""
        print(f"Cmax {wl:<5} : {r['cmax']}{extra}")
    if record.get("eval"):
        e = record["eval"]
        print(f"GSM8K      : {e['accuracy_pct']}% of {e['n']}  "
              f"(failed {e['failed_requests']}, truncated {e['truncated_at_max_tokens']})")
    print(f"Hypothesis : {profile['hypothesis'].strip()}")
    print("            -> held or not? Write it down before running the next profile.")
    if record["status"] != "done":
        sys.exit(1)


if __name__ == "__main__":
    main()
