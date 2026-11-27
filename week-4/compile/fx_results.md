# Week 4, task 7: torch.fx rewrite (add + RMSNorm -> fused op)

Rewrites: add + norm1  ->  fused_add_rmsnorm_default; add_1 + norm2  ->  fused_add_rmsnorm_default_1

| tokens | eager original us | fx rewrite us | compile original us | compile rewrite us | compile+graphs orig. us | compile+graphs rewr. us | rewrite vs eager | rewrite vs compile | with graphs: rewr. vs orig. |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 109.6 | 27.6 | 29.7 | 27.6 | 31.7 | 30.7 | 3.96x | 1.07x | 1.03x |
| 32 | 113.7 | 31.7 | 30.7 | 31.7 | 41.0 | 41.0 | 3.58x | 0.97x | 1.00x |
| 2048 | 1233.9 | 537.4 | 567.3 | 537.6 | 650.2 | 621.6 | 2.30x | 1.06x | 1.05x |

Speed-up columns: > 1.00x means the rewrite is FASTER than that version.
'with graphs' compares like with like under CUDA graphs (no launch overhead):
that column decides whether the rewrite beats what vLLM already runs.
The block also contains a Linear (matmul), the same in every version, so the
differences come from the add + RMSNorm parts and from launch overhead.
Verified first: 7 cases, bf16, rtol = atol = 0.016. GPU: NVIDIA GeForce RTX 3060, torch 2.15.0+cu132, triton 3.9.0.
