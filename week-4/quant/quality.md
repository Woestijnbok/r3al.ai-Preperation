# Week 4, task 5: quality guard (GSM8K)

| candidate | n | acc ref % | acc cand % | diff (pts) | 95% CI | ref only / cand only | answers differ | eval s ref / cand | spec acc/draft | verdict | candidate run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp8 | 1319 | 74.2 | 73.4 | -0.83 | [-2.58, +0.91] | 73 / 62 | 282 | 215 / 142 | - | FAIL (inconclusive: -1 is inside the interval) | 20261127-142008_fp8 |
| spec_ngram_4 | 1319 | 74.2 | 74.2 | +0.00 | [-1.14, +1.14] | 30 / 30 | 139 | 215 / 330 | 0.49 | FAIL (inconclusive: -1 is inside the interval) | 20261127-144352_spec_ngram_4 |

Reference: 20261127-141544_baseline_a_eval (74.22% of 1319; failed 0, truncated 45).
Rule: PASS if the CI lower bound >= -1 point; inconclusive counts as FAIL.
Paired percentile bootstrap, 10,000 resamples, seed 0 (week-2/bootstrap.py).
Scores: 100 = correct, 0 = wrong; failed requests score 0 and stay in.
answers differ: questions where the extracted final answer is not the same (exactness check).
eval s: wall time of the whole eval (not a benchmark, but a fair same-day comparison).
spec acc/draft: accepted draft tokens per verify step during the eval ('-' = no speculation).
