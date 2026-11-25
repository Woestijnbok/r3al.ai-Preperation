# Nsight Compute summary

RTX 3060 (WSL2), ncu with --set full, clocks locked to base by ncu: read % of peak, not times. Ridge point ~75 FLOP/byte.

| kernel | time us | DRAM % | SM % | tensor % | DRAM MB | ideal MB | FLOP/B | occ ach/th | regs | spill B | sect/req |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vector_add_b32 | 4177.7 | 68.0 | 9.7 | 0.0 | 820.7 | 805.3 | 0.08 | 23/33 | 16 | 0 | 4.0 |
| vector_add_b256 | 2403.8 | 96.0 | 13.5 | 0.0 | 807.9 | 805.3 | 0.08 | 84/100 | 16 | 0 | 4.0 |
| copy_stride1 | 1681.1 | 91.6 | 39.9 | 0.0 | 539.0 | 536.9 | n/a | 85/100 | 16 | 0 | 4.0 |
| copy_stride8 | 7206.4 | 96.3 | 9.3 | 0.0 | 2430.2 | 536.9 | n/a | 77/100 | 16 | 0 | 32.0 |
| rmsnorm | 407.2 | 94.5 | 10.9 | 0.0 | 134.8 | 134.2 | 0.62 | 95/100 | 40 | 0 | 16.0 |
| matmul | 5317.9 | 29.8 | 48.3 | 49.7 | 555.1 | 100.7 | 247.58 | 17/17 | 250 | 0 | 16.0 |
| qwen_gemm_1 | 169.0 | 94.8 | 53.1 | 0.0 | 56.1 | 55.1 | 0.98 | 66/67 | 64 | 0 | 2.0 |
| qwen_gemm_16 | 186.6 | 87.2 | 36.6 | 39.0 | 56.9 | 55.7 | 15.47 | 8/8 | 88 | 0 | 16.0 |

Kernels profiled:
- `vector_add_b32`: `vector_add(const float *, const float *, float *, int)` (grid 2097152, block 32)
- `vector_add_b256`: `vector_add(const float *, const float *, float *, int)` (grid 262144, block 256)
- `copy_stride1`: `strided_copy(const int *, int *, int, int)` (grid 262144, block 256)
- `copy_stride8`: `strided_copy(const int *, int *, int, int)` (grid 262144, block 256)
- `rmsnorm`: `_fused_add_rmsnorm_kernel` (grid 4096, block 256)
- `matmul`: `matmul_kernel` (grid 1024, block 128)
- `qwen_gemm_1`: `void gemv2T_kernel_val<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, 128, 16, 4, 4, 0, 0, cubl` (grid 2240, block 128)
- `qwen_gemm_16`: `void Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x10_tn_align8>(Params)` (grid 280, block 128)

