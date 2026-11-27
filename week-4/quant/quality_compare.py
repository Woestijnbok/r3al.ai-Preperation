"""
Week 4, task 5: the QUALITY GUARD on real scores (paired bootstrap).

WHAT IT DOES
------------
Takes the newest GSM8K eval of baseline A (the reference) and the newest eval
of every other profile (the candidates), pairs their scores QUESTION BY
QUESTION, and applies the brief's rule:

    lower bound of the paired 95% CI for (candidate - reference) >= -1 point
    -> PASS; otherwise FAIL. Inconclusive (interval too wide) is a FAIL too.

This is week-2/bootstrap.py's paired_bootstrap() and verdict(), imported
unchanged; the only difference is that the scores are now real: 100 for a
correct answer, 0 for a wrong one (the brief's 0-100 scale).

READING THE OUTPUT
------------------
  acc ref / acc cand   accuracy of each, in %
  diff                 candidate - reference, in points (negative = worse)
  95% CI               the paired percentile bootstrap interval of that diff
  ref only / cand only how many questions ONLY the reference (or only the
                       candidate) got right. Questions both got right or both
                       got wrong cancel out in a paired comparison; these two
                       numbers are all the information the interval is built from.

NOISE FLOOR
-----------
If baseline A has been evaluated TWICE, the newest is also compared with the
older one ("baseline_a (repeat)"). Same weights, same settings: any
difference there is pure run-to-run noise (batching changes the order of
floating-point sums, which can flip a greedy answer). A candidate difference
of the same size is not evidence of anything.

SAFETY CHECKS
-------------
Two evals are only paired if they used the SAME frozen contract: same data
file hash, same instruction, same sampling, same number of questions.
Otherwise the comparison is refused instead of silently comparing apples
with pears.

HOW TO RUN (no server or GPU needed)
------------------------------------
    uv run python week-4/quant/quality_compare.py
writes the same table to week-4/quant/quality.md
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # week-4/quant
WEEK4 = HERE.parent
REPO = WEEK4.parent
RESULTS = WEEK4 / "results"

# Reuse the exact week-2 implementation (and its frozen settings:
# SEED 0, 10,000 resamples, 95%, margin -1 point).
sys.path.insert(0, str(REPO / "week-2"))
from bootstrap import MARGIN, N_BOOT, SEED, paired_bootstrap, verdict  # noqa: E402


def load_evals() -> list[dict]:
    """Every run.json that has an 'eval' section, oldest first."""
    evals = []
    for run_json in sorted(RESULTS.glob("*/run.json")):
        run = json.loads(run_json.read_text())
        ev = run.get("eval")
        if not ev:
            continue
        summary = json.loads((REPO / ev["summary_json"]).read_text())
        rows = [json.loads(line) for line in open(REPO / ev["results_jsonl"])]
        evals.append({
            "folder": run_json.parent.name,
            "profile": run["profile_name"],
            "summary": summary,
            "scores": {r["index"]: 100 * r["correct"] for r in rows},
            "predictions": {r["index"]: r["prediction"] for r in rows},
        })
    return evals


def contract_key(summary: dict) -> str:
    """Everything that must be identical for two evals to be comparable."""
    c = summary["contract"]
    return json.dumps({k: c[k] for k in ("version", "data_sha256", "limit", "instruction", "sampling")},
                      sort_keys=True)


def compare(ref: dict, cand: dict, label: str, rng: np.random.Generator) -> list[str]:
    """One table row: reference vs candidate, paired by question index."""
    if contract_key(ref["summary"]) != contract_key(cand["summary"]):
        return [label] + ["-"] * 9 + ["REFUSED: different eval contract", cand["folder"]]
    ids = sorted(set(ref["scores"]) & set(cand["scores"]))
    if len(ids) != len(ref["scores"]) or len(ids) != len(cand["scores"]):
        return [label] + ["-"] * 9 + ["REFUSED: different question sets", cand["folder"]]

    r = np.array([ref["scores"][i] for i in ids], dtype=float)
    c = np.array([cand["scores"][i] for i in ids], dtype=float)
    mean_diff, (lo, hi) = paired_bootstrap(r, c, rng)
    ref_only = int(((r == 100) & (c == 0)).sum())
    cand_only = int(((r == 0) & (c == 100)).sum())
    # Exactness check (task 6): on how many questions did the final answer
    # differ at all? Speculative decoding should give (almost) none.
    differ = sum(ref["predictions"][i] != cand["predictions"][i] for i in ids)
    spec = cand["summary"].get("spec_decode") or {}
    return [
        label,
        str(len(ids)),
        f"{r.mean():.1f}",
        f"{c.mean():.1f}",
        f"{mean_diff:+.2f}",
        f"[{lo:+.2f}, {hi:+.2f}]",
        f"{ref_only} / {cand_only}",
        str(differ),
        f"{ref['summary']['elapsed_s']:.0f} / {cand['summary']['elapsed_s']:.0f}",
        "-" if spec.get("accepted_per_draft") is None else f"{spec['accepted_per_draft']:.2f}",
        verdict(lo, hi),
        cand["folder"],
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="Paired-bootstrap quality guard for the week-4 evals.")
    p.add_argument("--reference", default="baseline_a", help="profile used as the approved reference")
    args = p.parse_args()

    evals = load_evals()
    refs = [e for e in evals if e["profile"] == args.reference]
    if not refs:
        sys.exit(f"No eval of '{args.reference}' found in {RESULTS}. "
                 f"Run: uv run python week-4/runner/run_profile.py week-4/profiles/{args.reference}.yaml --mode eval")
    ref = refs[-1]

    # Newest eval per candidate profile.
    newest = {}
    for e in evals:
        if e["profile"] != args.reference:
            newest[e["profile"]] = e

    rng = np.random.default_rng(SEED)
    header = ["candidate", "n", "acc ref %", "acc cand %", "diff (pts)", "95% CI",
              "ref only / cand only", "answers differ", "eval s ref / cand", "spec acc/draft",
              "verdict", "candidate run"]
    rows = []
    if len(refs) >= 2:
        rows.append(compare(refs[-2], ref, f"{args.reference} (repeat: noise floor)", rng))
    for name, e in newest.items():
        rows.append(compare(ref, e, name, rng))

    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    s = ref["summary"]
    notes = [
        "",
        f"Reference: {ref['folder']} ({s['accuracy_pct']}% of {s['n']}; "
        f"failed {s['failed_requests']}, truncated {s['truncated_at_max_tokens']}).",
        f"Rule: PASS if the CI lower bound >= {MARGIN:+.0f} point; inconclusive counts as FAIL.",
        f"Paired percentile bootstrap, {N_BOOT:,} resamples, seed {SEED} (week-2/bootstrap.py).",
        "Scores: 100 = correct, 0 = wrong; failed requests score 0 and stay in.",
        "answers differ: questions where the extracted final answer is not the same (exactness check).",
        "eval s: wall time of the whole eval (not a benchmark, but a fair same-day comparison).",
        "spec acc/draft: accepted draft tokens per verify step during the eval ('-' = no speculation).",
    ]
    if not rows:
        notes.insert(0, "(no candidate evals yet: run a profile with --mode eval)")
    table = "\n".join(lines + notes)
    print(table)
    (HERE / "quality.md").write_text("# Week 4, task 5: quality guard (GSM8K)\n\n" + table + "\n")
    print(f"\nWritten: {(HERE / 'quality.md').relative_to(REPO)}")


if __name__ == "__main__":
    main()
