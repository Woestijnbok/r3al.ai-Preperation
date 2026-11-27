# Week 4, task 5: quality guard (GSM8K)

| candidate | n | acc ref % | acc cand % | diff (pts) | 95% CI | ref only / cand only | verdict | candidate run |
|---|---|---|---|---|---|---|---|---|
| fp8 | 1319 | 74.2 | 73.4 | -0.83 | [-2.58, +0.91] | 73 / 62 | FAIL (inconclusive: -1 is inside the interval) | 20261127-142008_fp8 |

Reference: 20261127-141544_baseline_a_eval (74.22% of 1319; failed 0, truncated 45).
Rule: PASS if the CI lower bound >= -1 point; inconclusive counts as FAIL.
Paired percentile bootstrap, 10,000 resamples, seed 0 (week-2/bootstrap.py).
Scores: 100 = correct, 0 = wrong; failed requests score 0 and stay in.
