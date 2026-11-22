"""
Week 2, task 2: closed-loop async load generator for an OpenAI-compatible server.

WHAT THIS PROGRAM DOES
----------------------
It pretends to be N users talking to the vLLM server at the same time.
Every "user" (we call them workers) does this in a loop:

    take the next prepared prompt -> send it -> read the streamed answer
    token by token, writing down WHEN each token arrived -> save -> repeat

That is a *closed loop*: a worker only sends its next request after the
previous one is finished, so there are always about N requests in flight.
N is the --concurrency.

It does NOT compute TTFT/ITL/percentiles. It only records raw timestamps.
Task 3 computes the metrics from these raw records afterwards, so we can
always recompute them differently later without re-running the benchmark.

WHAT IT WRITES
--------------
One folder per run:  week-2/results/<run_id>/
    manifest.json   everything needed to understand / repeat the run:
                    settings, frozen workload + sampling, versions, git
                    commit, GPU state, server info, prefix-cache counters
    requests.jsonl  one JSON object per line, one line per request,
                    INCLUDING failed and warmup requests (they are labelled)

HOW TO RUN (server must already be running: week-2/server/serve.sh)
-------------------------------------------------------------------
    uv run python week-2/loadgen.py --workload chat --concurrency 8 --num-requests 64

Everything that has to stay the same between runs to make results comparable
is "frozen" in the constants below. If you change one, that is a different
experiment: the manifest records the values so you can always tell.
"""

# ----------------------------------------------------------------------------
# Imports. Everything except httpx is part of the Python standard library.
# ----------------------------------------------------------------------------
import argparse  # reads command-line options like --concurrency 8
import asyncio  # runs many requests "at the same time" in one thread
import datetime  # human-readable date/time for the manifest
import hashlib  # sha256 hashes, to fingerprint files (which version of the code ran?)
import json  # read/write JSON
import platform  # OS / Python version for the manifest
import random  # seeded random numbers to build reproducible prompts
import subprocess  # call git and nvidia-smi
import sys
import time  # time.perf_counter(): our stopwatch
import uuid  # random run nonce
from pathlib import Path

import httpx  # async HTTP client that can read a streamed response line by line

# ============================================================================
# FROZEN EXPERIMENT SETTINGS
# ============================================================================
# These define WHAT we measure. Keep them identical across runs you want to
# compare. They are all copied into manifest.json.

# Two workload shapes from the brief. Token counts are exact targets:
#   input_tokens  = full prompt length INCLUDING the chat template tokens
#                   (that is what the server actually has to prefill)
#   output_tokens = exactly this many generated tokens (EOS is ignored, see below)
WORKLOADS = {
    "chat": {"input_tokens": 500, "output_tokens": 300},
    "long": {"input_tokens": 6000, "output_tokens": 500},
}

# Sampling settings, sent explicitly in EVERY request.
# Why explicit: any setting we leave out is silently taken from the model's
# generation_config.json (that was the warning in the server log). Values here
# are the ones Qwen2.5 ships with, so the run is realistic, but now they are
# visible and frozen instead of hidden.
SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "repetition_penalty": 1.1,
}

# Capacity tests use FIXED output length (brief: "capacity tests use fixed
# token lengths with EOS handling recorded"). Otherwise a model that happens
# to answer shortly would look like a fast server.
#   ignore_eos : keep generating even if the model wants to stop
#   min_tokens : vLLM may not stop before this many tokens
#   max_tokens : and must stop exactly here
# (min_tokens / max_tokens are filled in per workload below.)
EOS_POLICY = {"ignore_eos": True}

# Filler vocabulary for prompts. Common English words that are (almost always)
# a single token each when preceded by a space. The ORDER is random per
# request (seeded), so every prompt is different text of the same length.
FILLER_WORDS = (
    "the of and to in is was for that on with as by at from his her they this "
    "had not are but were which one their all there been has when who more out "
    "would about time into than them some could other then only its over new "
    "also after year first two like may most made people work world back between "
    "city water house music river light night street market garden table window "
    "paper story money power family school market season village forest summer "
    "winter ocean bridge engine signal pattern number system memory energy"
).split()


# ============================================================================
# SMALL HELPERS
# ============================================================================


def sha256_of_file(path: Path) -> str | None:
    """Fingerprint a file. If the code or server script changes, the hash
    changes, so a manifest always tells you exactly which version ran."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def run_cmd(cmd: list[str]) -> str | None:
    """Run a shell command and return its output, or None if it fails.
    Used for git and nvidia-smi; a missing tool should not crash the benchmark."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except Exception:
        return None


def gpu_snapshot() -> dict | None:
    """Ask nvidia-smi about the GPU right now: model, driver, VRAM in use,
    clocks, power limit, temperature. Taken before and after the run, because
    the brief says to record GPU SKU/VRAM, power cap, clocks and co-tenancy
    (other programs using the GPU change free VRAM and therefore the KV cache)."""
    fields = [
        "name", "driver_version", "memory.total", "memory.used", "memory.free",
        "clocks.sm", "clocks.mem", "power.limit", "temperature.gpu", "utilization.gpu",
    ]
    out = run_cmd(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"])
    if out is None:
        return None
    values = [v.strip() for v in out.splitlines()[0].split(",")]
    return dict(zip(fields, values))


def git_info(repo_dir: Path) -> dict:
    """Which commit of this repo ran, and were there uncommitted changes?
    'dirty: true' means the code that ran is NOT exactly the commit."""
    commit = run_cmd(["git", "-C", str(repo_dir), "rev-parse", "HEAD"])
    status = run_cmd(["git", "-C", str(repo_dir), "status", "--porcelain"])
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def parse_prometheus(text: str) -> dict:
    """The server's /metrics page is in 'Prometheus' text format, lines like:
        vllm:prefix_cache_hits_total{engine="0",model_name="..."} 16.0
    We keep only the vllm: lines and turn them into {name{labels}: value}."""
    result = {}
    for line in text.splitlines():
        if line.startswith("vllm:"):
            name, _, value = line.rpartition(" ")
            try:
                result[name] = float(value)
            except ValueError:
                pass
    return result


def sum_metric(metrics: dict, prefix: str) -> float:
    """Add up one metric over all its label combinations."""
    return sum(v for k, v in metrics.items() if k.split("{")[0] == prefix)


async def fetch_metrics(client: httpx.AsyncClient, base_url: str) -> dict:
    try:
        r = await client.get(f"{base_url}/metrics", timeout=10)
        return parse_prometheus(r.text)
    except httpx.HTTPError:
        return {}


# ============================================================================
# PROMPT PREPARATION (done BEFORE the timed run, so it costs no benchmark time)
# ============================================================================


def make_messages(tag: str, words: list[str]) -> list[dict]:
    """Build the chat messages for one request.

    The UNIQUE tag goes in our own system message, at the very START of the
    prompt. That matters: the prefix cache matches from the beginning of the
    prompt in blocks of 16 tokens. If we did not send a system message, Qwen's
    chat template would insert its own identical one ("You are Qwen, created by
    Alibaba Cloud...") in front of every request and those blocks would be
    cache hits. With the tag inside the first block, no block is ever shared.

    Lesson learned in testing: Qwen splits numbers into ONE TOKEN PER DIGIT.
    A first version used "Request 23287628-000003": the shared part
    "<|im_start|>system\\nRequest 23287628-00" already filled the whole first
    16-token block, so every request shared it (2.9% hit rate). Now the tag is
    a short hash placed directly after the 3 template tokens.
    """
    return [
        {"role": "system", "content": f"{tag} Continue the text."},
        {"role": "user", "content": " ".join(words)},
    ]


async def count_prompt_tokens(client: httpx.AsyncClient, base_url: str, model: str, messages: list[dict]) -> int:
    """Ask the SERVER how many tokens these messages become, including the chat
    template (<|im_start|>system ... <|im_start|>assistant). Using the server's
    own tokenizer means the count is exactly what it will prefill."""
    r = await client.post(
        f"{base_url}/tokenize",
        json={"model": model, "messages": messages, "add_generation_prompt": True},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["count"]


async def build_prompt(client, base_url, model, tag, seed_key, target_tokens) -> dict:
    """Make one prompt that is exactly `target_tokens` long.

    1. A random generator seeded with `seed_key` picks a word order. Same seed
       key -> exact same text, so a run can be reproduced byte for byte.
    2. Guess a word count, ask the server for the token count, then add or
       remove words by the difference. Repeat until exact (usually 1-3 tries).
    """
    rng = random.Random(seed_key)  # a private generator: other code can't disturb it
    pool = [rng.choice(FILLER_WORDS) for _ in range(target_tokens + 200)]

    n_words = max(1, target_tokens - 30)  # ~30 tokens go to the template + tag
    best = None
    for _ in range(10):
        messages = make_messages(tag, pool[:n_words])
        count = await count_prompt_tokens(client, base_url, model, messages)
        if best is None or abs(count - target_tokens) < abs(best[1] - target_tokens):
            best = (messages, count)
        if count == target_tokens:
            break
        n_words = max(1, n_words + (target_tokens - count))
    messages, count = best
    return {"tag": tag, "messages": messages, "prompt_tokens_expected": count}


async def prepare_prompts(client, args, workload, nonce) -> list[dict]:
    """Prepare warmup + measured prompts up front.

    Each prompt's text depends on (seed, index), so runs are reproducible.
    The tag also contains a run `nonce`: a random value per run. Without it,
    repeat 2 would send exactly the same prompts as repeat 1 to the same
    still-running server and they would ALL be prefix cache hits. To reproduce
    an earlier run exactly, pass its nonce with --nonce.
    """
    total = args.warmup_requests + args.num_requests
    sem = asyncio.Semaphore(16)  # at most 16 tokenize calls at once

    async def one(i: int) -> dict:
        # 8 hex characters derived from (nonce, index): different for every
        # request AND every run, but short enough to sit in the first cache block.
        tag = hashlib.sha256(f"{nonce}-{i}".encode()).hexdigest()[:8]
        async with sem:
            item = await build_prompt(
                client, args.url, args.model,
                tag=tag,
                seed_key=f"{args.seed}-{args.workload}-{i}",
                target_tokens=workload["input_tokens"],
            )
        item["index"] = i
        item["phase"] = "warmup" if i < args.warmup_requests else "measure"
        item["seed"] = args.seed * 1_000_000 + i  # per-request sampling seed
        return item

    return await asyncio.gather(*(one(i) for i in range(total)))


# ============================================================================
# ONE REQUEST: send it, stream the answer, timestamp every token
# ============================================================================


async def run_one(client: httpx.AsyncClient, args, workload: dict, item: dict, worker_id: int, t0: float) -> dict:
    """Send one chat request and record raw timing.

    All times are seconds since the run started (t0), from time.perf_counter():
    a monotonic high-resolution clock, like a game's frame timer. It never jumps
    when the system clock is adjusted, unlike time.time().
    """
    body = {
        "model": args.model,
        "messages": item["messages"],
        "stream": True,
        # include_usage: the server sends the true token counts at the end
        "stream_options": {"include_usage": True},
        # return_token_ids: every chunk lists the token ids it contains, so we
        # count tokens exactly. Counting text chunks is wrong: one chunk can hold
        # several tokens, and some tokens (special/partial UTF-8) have empty text.
        "return_token_ids": True,
        "max_tokens": workload["output_tokens"],
        "min_tokens": workload["output_tokens"],
        "seed": item["seed"],
        **SAMPLING,
        **EOS_POLICY,
    }

    record = {
        "index": item["index"],
        "tag": item["tag"],
        "phase": item["phase"],  # "warmup" requests are kept, but labelled
        "worker_id": worker_id,
        "concurrency": args.concurrency,
        "workload": args.workload,
        "prompt_tokens_expected": item["prompt_tokens_expected"],
        "max_tokens": workload["output_tokens"],
        "ok": False,  # becomes True only if everything below goes right
        "error": None,
        "http_status": None,
        "finish_reason": None,
        "prompt_tokens": None,  # from the server's final usage line
        "completion_tokens": None,
        "t_send": None,
        "t_first_token": None,
        "t_end": None,
        "token_times": [],  # arrival time of every chunk that carried tokens
        "token_counts": [],  # how many tokens each of those chunks carried
    }
    token_times = record["token_times"]
    token_counts = record["token_counts"]

    # Stopwatch starts JUST before sending. Everything after this, including
    # time spent waiting in the server's queue, counts. That is what the brief
    # means by "client-observed TTFT includes queueing".
    t_send = time.perf_counter()
    record["t_send"] = t_send - t0

    try:
        # Hard cap per request. If the server hangs, this request becomes a
        # recorded failure ("timeout") instead of freezing the whole benchmark.
        async with asyncio.timeout(args.request_timeout):
            async with client.stream("POST", f"{args.url}/v1/chat/completions", json=body) as resp:
                record["http_status"] = resp.status_code
                if resp.status_code != 200:
                    # e.g. 400 (bad request) or 503 (overloaded / rejected).
                    # Rejections count as FAILED offered requests, so we record them.
                    text = (await resp.aread()).decode(errors="replace")
                    record["error"] = f"http {resp.status_code}: {text[:300]}"
                else:
                    # The answer arrives as Server-Sent Events: lines of the form
                    #   data: {...json chunk...}
                    # with blank lines in between and "data: [DONE]" at the end.
                    async for line in resp.aiter_lines():
                        now = time.perf_counter()  # timestamp FIRST, then do work
                        if not line.startswith("data: "):
                            continue  # blank separator lines
                        payload = line[6:]
                        if payload == "[DONE]":
                            break
                        event = json.loads(payload)
                        if "error" in event:  # server reported an error mid-stream
                            record["error"] = f"stream error: {str(event['error'])[:300]}"
                            break
                        if event.get("usage"):  # last chunk: true token counts
                            record["prompt_tokens"] = event["usage"]["prompt_tokens"]
                            record["completion_tokens"] = event["usage"]["completion_tokens"]
                        for choice in event.get("choices", []):
                            ids = choice.get("token_ids") or []
                            if ids:  # only chunks that actually carry tokens count
                                token_times.append(now - t0)
                                token_counts.append(len(ids))
                            if choice.get("finish_reason"):
                                record["finish_reason"] = choice["finish_reason"]
    except TimeoutError:
        record["error"] = f"timeout after {args.request_timeout}s"
    except (httpx.HTTPError, json.JSONDecodeError) as e:
        # connection refused/reset, broken stream, garbage data, ...
        record["error"] = f"{type(e).__name__}: {e}"

    record["t_end"] = time.perf_counter() - t0
    if token_times:
        record["t_first_token"] = token_times[0]

    # A request is only "ok" if it completed AND produced exactly the requested
    # number of tokens. A shorter answer is not a speed-up (silent truncation).
    if record["error"] is None:
        if record["completion_tokens"] != workload["output_tokens"]:
            record["error"] = (
                f"wrong output length: got {record['completion_tokens']}, "
                f"expected {workload['output_tokens']}"
            )
        elif sum(token_counts) != record["completion_tokens"]:
            record["error"] = f"streamed {sum(token_counts)} tokens but usage says {record['completion_tokens']}"
        else:
            record["ok"] = True
    return record


# ============================================================================
# THE CLOSED LOOP: N workers pulling prompts from a shared queue
# ============================================================================


async def run_benchmark(client, args, workload, prompts, out_file) -> dict:
    """Start N workers. Each one takes the next prompt from the queue, runs it,
    writes the result, and immediately takes the next. When the queue is empty
    the workers stop. Warmup prompts are at the front of the queue, so they go
    first; their records are labelled phase="warmup" and are still saved."""
    queue: asyncio.Queue = asyncio.Queue()
    for p in prompts:
        queue.put_nowait(p)

    t0 = time.perf_counter()
    done = {"ok": 0, "failed": 0}

    async def worker(worker_id: int):
        while True:
            try:
                item = queue.get_nowait()
            except asyncio.QueueEmpty:
                return  # nothing left: this "user" goes home
            rec = await run_one(client, args, workload, item, worker_id, t0)
            # Write right away, one line per request. If the program crashes
            # halfway, everything finished so far is already on disk.
            out_file.write(json.dumps(rec) + "\n")
            out_file.flush()
            done["ok" if rec["ok"] else "failed"] += 1
            total = done["ok"] + done["failed"]
            if total % max(1, len(prompts) // 10) == 0 or total == len(prompts):
                print(f"  {total}/{len(prompts)} done  (failed: {done['failed']})", flush=True)

    # asyncio.gather starts all N workers and waits until every one returns.
    await asyncio.gather(*(worker(w) for w in range(args.concurrency)))
    return {"elapsed_s": time.perf_counter() - t0, **done}


# ============================================================================
# MAIN: read options, prepare, run, write manifest
# ============================================================================


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Closed-loop streaming load generator (week 2, task 2).")
    p.add_argument("--url", default="http://127.0.0.1:8000", help="server base URL")
    p.add_argument("--model", default="qwen2.5-1.5b", help="served model name")
    p.add_argument("--workload", choices=WORKLOADS, default="chat")
    p.add_argument("--concurrency", type=int, default=1, help="number of simultaneous users")
    p.add_argument("--num-requests", type=int, default=32, help="measured requests")
    p.add_argument("--warmup-requests", type=int, default=0, help="extra requests first, labelled warmup")
    p.add_argument("--seed", type=int, default=0, help="seeds prompt text and per-request sampling")
    p.add_argument("--nonce", default=None, help="reuse a previous run's nonce to repeat its exact prompts")
    p.add_argument("--request-timeout", type=float, default=120.0, help="seconds before a request counts as failed")
    p.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    p.add_argument("--label", default="", help="free text note stored in the manifest")
    return p.parse_args()


async def main() -> None:
    args = parse_args()
    workload = WORKLOADS[args.workload]
    nonce = args.nonce or uuid.uuid4().hex[:8]

    started = datetime.datetime.now().astimezone()
    run_id = f"{started:%Y%m%d-%H%M%S}_{args.workload}_c{args.concurrency}_{nonce}"
    run_dir = Path(args.out_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    here = Path(__file__).resolve().parent
    repo = here.parent
    server_script = here / "server" / "serve.sh"

    # One shared HTTP client for all requests. It keeps connections open and
    # reuses them (keep-alive), like a real client would. Allow one connection
    # per worker so no request waits on the CLIENT side for a free connection.
    limits = httpx.Limits(max_connections=args.concurrency + 4, max_keepalive_connections=args.concurrency + 4)
    async with httpx.AsyncClient(limits=limits, timeout=httpx.Timeout(args.request_timeout)) as client:
        # --- 1. Is the server there, and what is it? --------------------------
        try:
            version = (await client.get(f"{args.url}/version")).json()
            models = (await client.get(f"{args.url}/v1/models")).json()
        except httpx.HTTPError as e:
            sys.exit(f"Server not reachable at {args.url} ({e}). Start week-2/server/serve.sh first.")

        # --- 2. Prepare all prompts (not timed) ---------------------------------
        print(f"Run {run_id}")
        print(f"Preparing {args.warmup_requests + args.num_requests} prompts of {workload['input_tokens']} tokens...")
        prompts = await prepare_prompts(client, args, workload, nonce)
        off = [p for p in prompts if p["prompt_tokens_expected"] != workload["input_tokens"]]
        if off:
            print(f"  note: {len(off)} prompts could not hit the exact length (kept; recorded per request)")

        # --- 3. Snapshot state BEFORE the run -----------------------------------
        gpu_before = gpu_snapshot()
        metrics_before = await fetch_metrics(client, args.url)

        # --- 4. The actual benchmark ---------------------------------------------
        print(f"Running: concurrency={args.concurrency}, warmup={args.warmup_requests}, measured={args.num_requests}")
        with open(run_dir / "requests.jsonl", "w") as out_file:
            summary = await run_benchmark(client, args, workload, prompts, out_file)

        # --- 5. Snapshot state AFTER the run ------------------------------------
        gpu_after = gpu_snapshot()
        metrics_after = await fetch_metrics(client, args.url)

    # Prefix-cache check: how many prompt tokens did the server find in its
    # cache during OUR run? With unique prefixes this should be ~0%. If it is
    # high, the prompts were not unique (or another client was using the server).
    q = sum_metric(metrics_after, "vllm:prefix_cache_queries_total") - sum_metric(metrics_before, "vllm:prefix_cache_queries_total")
    h = sum_metric(metrics_after, "vllm:prefix_cache_hits_total") - sum_metric(metrics_before, "vllm:prefix_cache_hits_total")
    prefix_hit_rate = (h / q) if q > 0 else None

    # --- 6. The manifest: everything needed to interpret or repeat this run --
    manifest = {
        "run_id": run_id,
        "started_at": started.isoformat(),
        "label": args.label,
        "command": " ".join(sys.argv),
        "args": vars(args),
        "nonce": nonce,
        "frozen": {
            "workload": workload,
            "sampling": SAMPLING,
            "eos_policy": EOS_POLICY,
            "min_tokens_equals_max_tokens": True,
            "prompt_format": "system message '<sha256(nonce-index)[:8]> Continue the text.' + seeded random filler words",
        },
        "result_summary": {
            **summary,
            "offered": len(prompts),
            "prefix_cache_queries_during_run": q,
            "prefix_cache_hits_during_run": h,
            "prefix_cache_hit_rate_during_run": prefix_hit_rate,
        },
        "server": {
            "url": args.url,
            "version": version,
            "models": models,
            "serve_script": str(server_script),
            "serve_script_sha256": sha256_of_file(server_script),
            "serve_script_text": server_script.read_text() if server_script.exists() else None,
            "server_lockfile_sha256": sha256_of_file(here / "server" / "uv.lock"),
        },
        "client": {
            "loadgen_sha256": sha256_of_file(Path(__file__).resolve()),
            "python": platform.python_version(),
            "httpx": httpx.__version__,
            "platform": platform.platform(),
            "lockfile_sha256": sha256_of_file(repo / "uv.lock"),
        },
        "git": git_info(repo),
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "vllm_metrics_before": metrics_before,
        "vllm_metrics_after": metrics_after,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(
        f"Done in {summary['elapsed_s']:.1f}s: {summary['ok']} ok, {summary['failed']} failed "
        f"of {len(prompts)} offered. Prefix cache hit rate during run: "
        f"{'n/a' if prefix_hit_rate is None else f'{prefix_hit_rate:.1%}'}"
    )
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    asyncio.run(main())
