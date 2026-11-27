"""
Week 4, task 5: a mini quality evaluation (GSM8K) against a running server.

WHY THIS EXISTS
---------------
The sweep only measures SPEED. A 4-bit or FP8 model can be faster and still
give worse answers, and the brief only accepts a faster profile if it passes
the QUALITY GUARD:

    lower bound of a paired 95% CI for (candidate - reference) >= -1 point

To compute that interval we need a score PER TASK for every profile, on the
exact same tasks. This script produces those scores; quality_compare.py
then runs the paired bootstrap.

THE TASK SET
------------
GSM8K test split: 1,319 grade-school math word problems, each with one
numeric answer (after "####" in the reference solution). Public, MIT
license, pinned to a fixed GitHub commit; its sha256 goes into the summary
so a changed file can never be compared by accident.
    week-4/quant/data/gsm8k_test.jsonl   (openai/grade-school-math @ 3101c7d)

Why GSM8K: the answer is right or wrong (no judge model needed), and a 1.5B
model gets a fair share right, so a quality drop can show. It is NOT the
trial's task set (R3AL.AI provides that), just practice with the method.

FROZEN EVALUATION CONTRACT (stored in summary.json)
---------------------------------------------------
  * prompt  : the question + Qwen's recommended math instruction
              "Please reason step by step, and put your final answer within \\boxed{}."
  * sampling: GREEDY (temperature 0), seed 0, max 512 new tokens, normal stopping
              (unlike the capacity tests: here the model must be allowed to stop)
  * scoring : take the LAST \\boxed{...} in the answer; if there is none, the
              last number in the text. Strip "$", "," and spaces, compare as
              numbers. 1 = correct, 0 = wrong.
  * a failed request (error, timeout) scores 0 and is COUNTED, never dropped
    (brief: failed requests stay in the denominator)
  * an answer cut off at 512 tokens (finish_reason "length") scores normally
    but is counted as truncated: shorter or cut answers are not a speedup

A NOTE ON "GREEDY = DETERMINISTIC"
----------------------------------
Even at temperature 0, a server that batches requests can give slightly
different answers between runs: the order of floating-point additions
depends on what else is in the batch. So two runs of the SAME profile can
differ on a few questions. Running baseline A's eval twice shows how big
that noise is (quality_compare.py reports it when two baseline runs exist).

WHAT IT WRITES
--------------
<out-dir>/<eval_id>/
    results.jsonl   one line per question: index, gold, prediction, correct,
                    finish_reason, tokens, the full response text
    summary.json    accuracy, counts, the frozen contract, server info, hashes

HOW TO RUN
----------
Normally through the profile runner (starts and stops the server for you):
    uv run python week-4/runner/run_profile.py week-4/profiles/awq.yaml --mode eval

Directly, against a server that is already running:
    uv run python week-4/quant/eval_quality.py
    uv run python week-4/quant/eval_quality.py --limit 50     # quick try
"""

import argparse
import asyncio
import datetime
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent          # week-4/quant
REPO = HERE.parents[1]

# Reuse week-2's parser for the server's /metrics page (Prometheus text).
sys.path.insert(0, str(REPO / "week-2"))
from loadgen import parse_prometheus, sum_metric  # noqa: E402
DATA = HERE / "data" / "gsm8k_test.jsonl"
DATA_SOURCE = ("https://raw.githubusercontent.com/openai/grade-school-math/"
               "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl")

# ----------------------------------------------------------------------------
# The frozen contract. Change anything here and old results are no longer
# comparable: quality_compare.py refuses to pair runs whose contract differs.
# ----------------------------------------------------------------------------
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
SAMPLING = {
    "temperature": 0.0,    # greedy: always the most likely token
    "top_p": 1.0,
    "seed": 0,
    "max_tokens": 512,     # GSM8K solutions are short; 512 leaves plenty of room
}
CONTRACT_VERSION = 1


# ============================================================================
# DATA AND SCORING
# ============================================================================


def sha256_of_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_tasks(limit: int | None) -> list[dict]:
    """GSM8K lines look like {"question": "...", "answer": "...#### 18"}.
    The gold answer is the number after '####'. The index (line number) is the
    task id that pairs a candidate's score with the reference's score."""
    tasks = []
    with open(DATA) as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            gold = row["answer"].split("####")[-1].strip()
            tasks.append({"index": i, "question": row["question"], "gold": gold})
    return tasks[:limit] if limit else tasks


def to_number(text: str) -> float | None:
    """'$1,250.00' -> 1250.0. Returns None if it isn't a plain number."""
    cleaned = text.replace(",", "").replace("$", "").replace(" ", "").rstrip(".")
    try:
        return float(cleaned)
    except ValueError:
        return None


BOXED = re.compile(r"\\boxed\{([^{}]*)\}")       # \boxed{42}  (no nested braces)
NUMBER = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")  # 42, -3, 1,250, $7.50


def extract_answer(response: str) -> tuple[str | None, str]:
    """The model's final answer and HOW it was found ('boxed', 'last_number',
    or 'none'). The method is stored so you can check how often the model
    ignored the instruction (many 'last_number' = fragile scoring)."""
    boxed = BOXED.findall(response)
    if boxed:
        return boxed[-1], "boxed"
    numbers = NUMBER.findall(response)
    if numbers:
        return numbers[-1], "last_number"
    return None, "none"


def is_correct(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    p, g = to_number(pred), to_number(gold)
    if p is None or g is None:
        return False
    return abs(p - g) < 1e-6


# ============================================================================
# SPECULATIVE-DECODING COUNTERS (added in task 6)
# ============================================================================


def get_metrics(url: str) -> dict:
    try:
        return parse_prometheus(httpx.get(f"{url}/metrics", timeout=10).text)
    except httpx.HTTPError:
        return {}


def spec_decode_stats(before: dict, after: dict) -> dict | None:
    """How well the drafter guessed DURING this eval, from vLLM's counters.

      drafts        draft steps (one per request per verify pass)
      draft_tokens  tokens proposed (drafts x depth, when a draft was made)
      accepted      proposed tokens the target model agreed with

    accepted_per_draft = accepted / drafts : free tokens per verify pass (0..depth)
    acceptance_rate    = accepted / draft_tokens

    None when the server has no speculative decoding (counters absent)."""
    def delta(name: str) -> float:
        return sum_metric(after, name) - sum_metric(before, name)

    drafts = delta("vllm:spec_decode_num_drafts_total")
    proposed = delta("vllm:spec_decode_num_draft_tokens_total")
    accepted = delta("vllm:spec_decode_num_accepted_tokens_total")
    if not any(k.startswith("vllm:spec_decode") for k in after):
        return None
    return {
        "drafts": drafts,
        "draft_tokens": proposed,
        "accepted_tokens": accepted,
        "accepted_per_draft": round(accepted / drafts, 3) if drafts else None,
        "acceptance_rate": round(accepted / proposed, 3) if proposed else None,
    }


# ============================================================================
# ASKING THE SERVER
# ============================================================================


async def ask(client: httpx.AsyncClient, args, task: dict) -> dict:
    """One question -> one scored result. Never raises: an error becomes a
    result with correct=0 and the error text, so it stays in the denominator."""
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": f"{task['question']}\n{INSTRUCTION}"}],
        **SAMPLING,
    }
    result = {"index": task["index"], "gold": task["gold"], "ok": False, "error": None,
              "prediction": None, "extraction": "none", "correct": 0,
              "finish_reason": None, "completion_tokens": None, "response": None}
    t0 = time.perf_counter()
    try:
        r = await client.post(f"{args.url}/v1/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
        choice = data["choices"][0]
        text = choice["message"]["content"] or ""
        pred, how = extract_answer(text)
        result.update(ok=True, response=text, prediction=pred, extraction=how,
                      correct=int(is_correct(pred, task["gold"])),
                      finish_reason=choice.get("finish_reason"),
                      completion_tokens=(data.get("usage") or {}).get("completion_tokens"))
    except Exception as e:  # timeout, HTTP error, bad JSON: all count as a failed task
        result["error"] = f"{type(e).__name__}: {e}"[:500]
    result["latency_s"] = round(time.perf_counter() - t0, 3)
    return result


async def run_all(args, tasks: list[dict]) -> list[dict]:
    """Send all questions with at most --concurrency in flight. Speed doesn't
    matter here (this is not a benchmark); concurrency only makes it finish in
    minutes instead of an hour."""
    sem = asyncio.Semaphore(args.concurrency)
    done = 0
    limits = httpx.Limits(max_connections=args.concurrency + 4)
    async with httpx.AsyncClient(limits=limits, timeout=httpx.Timeout(args.request_timeout)) as client:

        async def one(task):
            nonlocal done
            async with sem:
                res = await ask(client, args, task)
            done += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} answered", flush=True)
            return res

        results = await asyncio.gather(*(one(t) for t in tasks))
    return sorted(results, key=lambda r: r["index"])


# ============================================================================
# MAIN
# ============================================================================


def main() -> None:
    p = argparse.ArgumentParser(description="GSM8K quality eval against a running server (week 4, task 5).")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="qwen2.5-1.5b", help="served model name (serve.sh always uses this)")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--request-timeout", type=float, default=180.0)
    p.add_argument("--limit", type=int, default=None, help="only the first N questions (quick test; not comparable)")
    p.add_argument("--out-dir", default=str(HERE / "evals"))
    p.add_argument("--label", default="")
    args = p.parse_args()

    try:
        version = httpx.get(f"{args.url}/version", timeout=5).json()
        models = httpx.get(f"{args.url}/v1/models", timeout=5).json()
    except httpx.HTTPError as e:
        sys.exit(f"Server not reachable at {args.url} ({e}).")

    tasks = load_tasks(args.limit)
    started = datetime.datetime.now().astimezone()
    eval_id = f"{started:%Y%m%d-%H%M%S}_gsm8k_n{len(tasks)}"
    out = Path(args.out_dir).resolve() / eval_id
    out.mkdir(parents=True)

    print(f"Eval {eval_id}: {len(tasks)} GSM8K questions, greedy, concurrency {args.concurrency}")
    metrics_before = get_metrics(args.url)
    t0 = time.perf_counter()
    results = asyncio.run(run_all(args, tasks))
    elapsed = time.perf_counter() - t0
    spec = spec_decode_stats(metrics_before, get_metrics(args.url))

    with open(out / "results.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    n = len(results)
    correct = sum(r["correct"] for r in results)
    failed = sum(not r["ok"] for r in results)
    truncated = sum(r["finish_reason"] == "length" for r in results)
    methods = {m: sum(r["extraction"] == m for r in results) for m in ("boxed", "last_number", "none")}
    summary = {
        "eval_id": eval_id,
        "started_at": started.isoformat(),
        "label": args.label,
        "command": " ".join(sys.argv),
        "contract": {
            "version": CONTRACT_VERSION,
            "task_set": "gsm8k test",
            "data_file": str(DATA.relative_to(REPO)),
            "data_source": DATA_SOURCE,
            "data_sha256": sha256_of_file(DATA),
            "limit": args.limit,
            "instruction": INSTRUCTION,
            "sampling": SAMPLING,
            "scoring": "last \\boxed{} else last number; numeric equality; failed request = 0",
        },
        "n": n,
        "correct": correct,
        "accuracy_pct": round(100 * correct / n, 2) if n else None,
        "failed_requests": failed,
        "truncated_at_max_tokens": truncated,
        "extraction_methods": methods,
        "mean_completion_tokens": round(
            sum(r["completion_tokens"] or 0 for r in results if r["ok"]) / max(1, n - failed), 1),
        "elapsed_s": round(elapsed, 1),
        "spec_decode": spec,
        "server": {"url": args.url, "version": version, "models": models},
        "eval_script_sha256": sha256_of_file(Path(__file__).resolve()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nAccuracy: {correct}/{n} = {summary['accuracy_pct']}%   "
          f"(failed requests {failed}, truncated {truncated}, extraction {methods})")
    print(f"Took {elapsed:.0f} s.")
    if spec:
        print(f"Speculative decoding: {spec['accepted_per_draft']} accepted per draft, "
              f"acceptance rate {spec['acceptance_rate']}")
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
