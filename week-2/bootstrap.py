"""
Week 2, task 5: paired bootstrap confidence interval (the brief's quality guard).

WHY THIS EXISTS
---------------
A faster setup (4-bit, FP8, ...) may give slightly worse answers. The brief
only accepts it if:

    the LOWER BOUND of a paired 95% confidence interval for
    (candidate score - reference score) is >= -1 point (0-100 scale).
    Inconclusive evidence does not pass.

In plain words: "we are 95% sure the candidate is at most 1 point worse".

WHAT THIS SCRIPT DOES (no GPU, no server: pure numpy on FAKE scores)
--------------------------------------------------------------------
  1. Makes fake per-task scores for a reference model and a candidate that is
     truly 0.5 points worse on average. Tasks differ a lot in difficulty,
     like a real evaluation set.
  2. Computes the 95% confidence interval (CI) of the average difference
     with a PAIRED bootstrap and with an UNPAIRED bootstrap, to show why
     pairing matters.
  3. Repeats the paired version for 50 / 200 / 500 / 2,000 tasks to show
     how many tasks you need before the answer becomes conclusive.

HOW TO RUN
----------
    uv run python week-2/bootstrap.py
"""

import numpy as np

# ============================================================================
# FROZEN SETTINGS
# ============================================================================
SEED = 0  # same seed -> exact same fake data and same intervals
N_BOOT = 10_000  # how many resampled "fake test sets" we build
CONFIDENCE = 0.95  # 95% interval -> cut off 2.5% on each side
MARGIN = -1.0  # quality guard: lower bound must be >= -1 point
TRUE_DIFF = -0.5  # in our FAKE data the candidate is truly 0.5 points worse


# ============================================================================
# 1. FAKE SCORES
# ============================================================================


def make_fake_scores(n_tasks: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Per-task scores (0-100) for a reference and a candidate model.

    Every task has a DIFFICULTY that both models share: an easy task gets a
    high score from both, a hard one a low score from both. On top of that each
    model has a bit of its own random noise per task. The candidate is on
    average TRUE_DIFF points lower.

    In a real evaluation these would come from scoring both models' answers
    to the same frozen task set.
    """
    difficulty = rng.uniform(20, 95, size=n_tasks)  # big spread between tasks
    reference = difficulty + rng.normal(0, 5, size=n_tasks)  # model-specific noise
    candidate = difficulty + TRUE_DIFF + rng.normal(0, 5, size=n_tasks)
    # Scores can't go below 0 or above 100.
    return np.clip(reference, 0, 100), np.clip(candidate, 0, 100)


# ============================================================================
# 2. THE TWO BOOTSTRAPS
# ============================================================================


def percentile_interval(samples: np.ndarray) -> tuple[float, float]:
    """The middle 95% of the bootstrap results: cut 2.5% off each end."""
    tail = (1 - CONFIDENCE) / 2 * 100  # 2.5
    lo, hi = np.percentile(samples, [tail, 100 - tail])
    return float(lo), float(hi)


def paired_bootstrap(reference: np.ndarray, candidate: np.ndarray, rng: np.random.Generator):
    """PAIRED: resample TASKS, and keep each task's two scores together.

    Step by step:
      1. per task, the difference d = candidate - reference
         (task difficulty cancels out here: easy or hard, both models got it)
      2. build a "fake test set": pick n task indices at random WITH
         replacement (some tasks twice, some not at all)
      3. average the differences of the picked tasks
      4. do that N_BOOT times -> N_BOOT plausible averages
      5. the middle 95% of those averages is the confidence interval
    """
    diffs = candidate - reference
    n = len(diffs)
    means = np.empty(N_BOOT)
    # Done in chunks of 1,000 to keep memory small (10,000 x 2,000 numbers at
    # once would be ~160 MB).
    for start in range(0, N_BOOT, 1000):
        idx = rng.integers(0, n, size=(1000, n))  # 1000 fake test sets of n task indices
        means[start:start + 1000] = diffs[idx].mean(axis=1)
    return float(diffs.mean()), percentile_interval(means)


def unpaired_bootstrap(reference: np.ndarray, candidate: np.ndarray, rng: np.random.Generator):
    """UNPAIRED (the wrong way here): resample each model's scores SEPARATELY.

    The reference average comes from one random pick of tasks and the
    candidate average from a DIFFERENT random pick. So one fake test set may
    give the reference mostly easy tasks and the candidate mostly hard ones.
    Task difficulty no longer cancels out, it becomes noise, and the interval
    gets much wider even though the data is exactly the same.
    """
    n = len(reference)
    means = np.empty(N_BOOT)
    for start in range(0, N_BOOT, 1000):
        idx_ref = rng.integers(0, n, size=(1000, n))
        idx_cand = rng.integers(0, n, size=(1000, n))  # independent pick!
        means[start:start + 1000] = candidate[idx_cand].mean(axis=1) - reference[idx_ref].mean(axis=1)
    return float(candidate.mean() - reference.mean()), percentile_interval(means)


def verdict(lo: float, hi: float) -> str:
    """The brief's rule: only the LOWER bound decides a pass.
    lower >= -1           -> PASS: we're 95% sure it's at most 1 point worse
    upper <  -1           -> FAIL: the whole interval is below -1, so it IS worse
    lower < -1 <= upper   -> FAIL (inconclusive): -1 lies inside the interval;
                             we can't tell, and inconclusive does not pass.
    (Fixed in week 4: this used to call every interval wider than 2 points
    "inconclusive", even one lying entirely below -1, which is a clear fail.)"""
    if lo >= MARGIN:
        return "PASS"
    if hi < MARGIN:
        return "FAIL (worse: whole interval below -1)"
    return "FAIL (inconclusive: -1 is inside the interval)"


def show(label: str, mean: float, lo: float, hi: float) -> None:
    print(f"  {label:<10} mean diff {mean:+.2f}   95% CI [{lo:+.2f}, {hi:+.2f}]   "
          f"width {hi - lo:.2f}   -> {verdict(lo, hi)}")


# ============================================================================
# MAIN: three small experiments
# ============================================================================


def main() -> None:
    rng = np.random.default_rng(SEED)
    print(f"Fake data: candidate is truly {TRUE_DIFF:+.1f} points vs reference. "
          f"Quality guard: CI lower bound >= {MARGIN:+.0f}.\n")

    # --- Experiment 1: paired vs unpaired on the SAME 500 tasks -------------
    print("1) Same 500 tasks, two ways of bootstrapping:")
    ref, cand = make_fake_scores(500, rng)
    show("paired", *_flat(paired_bootstrap(ref, cand, rng)))
    show("unpaired", *_flat(unpaired_bootstrap(ref, cand, rng)))
    print("   Same data, same average. Pairing removes the task-difficulty noise,\n"
          "   so the paired interval is much narrower and can actually pass.\n")

    # --- Experiment 2: how many tasks do we need? ----------------------------
    print("2) Paired bootstrap with more and more tasks (new fake data each time):")
    for n in [50, 200, 500, 2000]:
        ref, cand = make_fake_scores(n, rng)
        show(f"{n} tasks", *_flat(paired_bootstrap(ref, cand, rng)))
    print("   More tasks -> narrower interval. With too few tasks even a good\n"
          "   candidate fails, because 'we are not sure' does not pass.\n"
          "   That's why the brief says: size the final test set in week 1 so it\n"
          "   can resolve the 1-point margin.")


def _flat(result):
    """(mean, (lo, hi)) -> (mean, lo, hi), just for printing."""
    mean, (lo, hi) = result
    return mean, lo, hi


if __name__ == "__main__":
    main()
