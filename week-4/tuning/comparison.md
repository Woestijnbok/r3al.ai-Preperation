# Week 4, task 4: profile comparison

| run (time_profile) | status | Cmax chat | Cmax long | chat c32 TTFT p95 ms | vs base | chat c32 ITL p95 ms | vs base | chat c32 out tok/s | vs base | chat c64 TTFT p95 ms | chat c64 SLO ok | long c1 TTFT p95 ms | vs base | spec acc/draft chat c1 | spec acc/draft chat c32 | startup s | peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20261126-160451_baseline_a | done | 32 (c64: ttft_p95<=1s) | 1 (c2: ttft_p95<=1s) | 958 (735-989) | (base) | 19.0 (19.0-19.2) | (base) | 1331 (1325-1336) | (base) | 1043 | 29% | 851 (843-854) | (base) | - | - | 47 | 11362 |
| 20261126-163022_mbt_512 | done | 64 | 1 (c2: ttft_p95<=1s) | 388 | -59% | 74.2 | +291% | 1278 | -4% | 622 (620-622) | 100% (100%-100%) | 914 (913-930) | +7% | - | - | 73 | 11463 |
| 20261126-163607_mbt_8192 | done | 16 (c32: ttft_p95<=1s) | 1 (c2: ttft_p95<=1s) | 1764 | +84% | 19.1 | +1% | 1338 | +1% | not run | not run | 866 (851-867) | +2% | - | - | 75 | 11911 |
| 20261126-164047_seqs_32 | done | 32 (c64: ttft_p95<=1s) | 1 (c2: ttft_p95<=1s) | 947 (737-948) | -1% | 19.2 (19.2-19.2) | +1% | 1329 (1329-1330) | -0% | 7665 | 0% | 848 (847-848) | -0% | - | - | 67 | 10938 |
| 20261126-164616_no_prefix_cache | done | 32 (c64: ttft_p95<=1s) | 1 (c2: ttft_p95<=1s) | 963 (741-964) | +1% | 19.2 (19.0-19.2) | +1% | 1330 (1327-1330) | -0% | 1044 | 55% | 845 (845-845) | -1% | - | - | 42 | 11166 |
| 20261126-165104_kv_2gib | done | 32 (c64: ttft_p95<=1s) | 1 (c2: ttft_p95<=1s) | 963 (963-964) | +1% | 19.1 (19.0-19.2) | +1% | 1331 (1331-1332) | +0% | 1051 | 26% | 848 (847-849) | -0% | - | - | 42 | 7003 |
| 20261127-142008_fp8 | done | 16 (c32: ttft_p95<=1s) | 1 (c2: ttft_p95<=1s) | 798 (789-1041) | -17% | 13.2 (13.2-13.4) | -31% | 1745 (1729-1756) | +31% | 1120 | 80% | 906 (902-907) | +6% | - | - | 75 | 10252 |
| 20261127-144352_spec_ngram_4 | done | 16 (c32: itl_p95<=100ms, decode_p05>=20tok/s) | 1 (c2: ttft_p95<=1s) | 586 | -39% | 102.0 | +437% | 498 | -63% | not run | not run | 895 (877-921) | +5% | 0.02 | 0.17 | 83 | 11250 |
| 20261127-152359_eager | done | 32 (c64: ttft_p95<=1s) | 1 (c2: ttft_p95<=1s) | 758 (757-994) | -21% | 36.9 (36.8-37.2) | +94% | 958 (957-973) | -28% | 1069 | 62% | 874 (872-876) | +3% | - | - | 38 | 10781 |
| 20261127-153133_compile_no_graphs | done | 32 (c64: ttft_p95<=1s) | 1 (c2: ttft_p95<=1s) | 994 (977-998) | +4% | 39.9 (31.9-43.9) | +110% | 1046 (1000-1093) | -21% | 1133 | 23% | 876 (870-911) | +3% | - | - | 63 | 10886 |

Values: median over the repeats at that level, range in brackets when it ran more than once.
'not run': the sweep stopped earlier (first failure at a lower level).
'vs base': change of the median against the newest 'baseline_a' run.
For TTFT and ITL lower is better; for out tok/s higher is better.
spec acc/draft: accepted draft tokens per verify step ('-' = no speculative decoding).
Peak VRAM includes what Windows uses (~1.2 GiB); 12,288 MiB total, >= 10% headroom = <= 11,059 MiB.
Practice-size sweeps: a difference inside the baseline's own repeat range is noise, not a result.
