# Profiler summary: 20261125-135203

vLLM 0.33 (week-2/server/serve.sh), Qwen2.5-1.5B BF16, RTX 3060, chat workload, PyTorch profiler via --profiler-config. Profiling adds overhead: use for WHERE time goes, not for speed numbers.

## c01

GPU window (first to last GPU activity): 14.01 s
GPU busy: **97.9 %**, idle (gaps): **2.1 %**

| gap length | count | total gap time | share of window |
|---|---|---|---|
| 0-10 us | 253,971 | 89.5 ms | 0.6 % |
| 10-100 us | 4,600 | 144.2 ms | 1.0 % |
| 100-1000 us | 160 | 36.2 ms | 0.3 % |
| > 1000 us | 8 | 21.9 ms | 0.2 % |

Kernels: 501,372 launches (35,784 per second), 45 different kernels, 13.73 s of kernel time

| category | share of kernel time |
|---|---|
| GEMM (matmul) | 91.5 % |
| attention | 4.4 % |
| sampling / logits | 1.3 % |
| copy / fill / cast | 1.2 % |
| norm | 1.0 % |
| activation | 0.4 % |
| other | 0.1 % |

Top 10 kernels by total time:

| # | kernel (shortened) | category | calls | total ms | share | avg us |
|---|---|---|---|---|---|---|
| 1 | `void gemv2T_kernel_val<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bf` | GEMM (matmul) | 34,688 | 7486.3 | 54.5 % | 215.8 |
| 2 | `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_1` | GEMM (matmul) | 33,488 | 3389.9 | 24.7 % | 101.2 |
| 3 | `void gemv2T_kernel_val<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bf` | GEMM (matmul) | 33,488 | 816.0 | 5.9 % | 24.4 |
| 4 | `void gemv2T_kernel_val<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bf` | GEMM (matmul) | 33,488 | 583.0 | 4.2 % | 17.4 |
| 5 | `void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, ` | attention | 33,488 | 322.5 | 2.3 % | 9.6 |
| 6 | `void flash::flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<1` | attention | 33,488 | 213.4 | 1.6 % | 6.4 |
| 7 | `_topk_topp_kernel` | sampling / logits | 1,200 | 154.6 | 1.1 % | 128.9 |
| 8 | `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_25` | GEMM (matmul) | 112 | 125.3 | 0.9 % | 1118.5 |
| 9 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn` | GEMM (matmul) | 224 | 83.0 | 0.6 % | 370.6 |
| 10 | `triton_red_fused_fused_add_rms_norm_2` | norm | 33,600 | 71.4 | 0.5 % | 2.1 |

CPU-side launch calls: `cudaLaunchKernel` 15,836, `cuLaunchKernelEx` 13,300, `cudaGraphLaunch` 1,312

Client view (loadgen, slowed by profiling): 4/4 requests ok, median ITL 11.2 ms, median decode rate 87 tok/s per user

## c16

GPU window (first to last GPU activity): 10.20 s
GPU busy: **98.7 %**, idle (gaps): **1.3 %**

| gap length | count | total gap time | share of window |
|---|---|---|---|
| 0-10 us | 98,137 | 42.5 ms | 0.4 % |
| 10-100 us | 2,496 | 69.4 ms | 0.7 % |
| 100-1000 us | 91 | 21.9 ms | 0.2 % |
| > 1000 us | 1 | 2.1 ms | 0.0 % |

Kernels: 253,155 launches (24,821 per second), 51 different kernels, 10.07 s of kernel time

| category | share of kernel time |
|---|---|
| GEMM (matmul) | 82.2 % |
| attention | 11.0 % |
| sampling / logits | 2.2 % |
| copy / fill / cast | 1.7 % |
| activation | 1.3 % |
| norm | 1.1 % |
| other | 0.4 % |

Top 10 kernels by total time:

| # | kernel (shortened) | category | calls | total ms | share | avg us |
|---|---|---|---|---|---|---|
| 1 | `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64` | GEMM (matmul) | 16,716 | 3143.8 | 31.2 % | 188.1 |
| 2 | `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x6_tn` | GEMM (matmul) | 16,716 | 1590.0 | 15.8 % | 95.1 |
| 3 | `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_25` | GEMM (matmul) | 616 | 1308.4 | 13.0 % | 2124.1 |
| 4 | `void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, ` | attention | 16,716 | 919.5 | 9.1 % | 55.0 |
| 5 | `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x6_tn` | GEMM (matmul) | 606 | 890.6 | 8.8 % | 1469.7 |
| 6 | `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_relu_f2f_stages_64x6_` | GEMM (matmul) | 16,716 | 636.3 | 6.3 % | 38.1 |
| 7 | `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_3` | GEMM (matmul) | 16,716 | 316.1 | 3.1 % | 18.9 |
| 8 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn` | GEMM (matmul) | 392 | 210.4 | 2.1 % | 536.8 |
| 9 | `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_12` | GEMM (matmul) | 56 | 175.7 | 1.7 % | 3137.4 |
| 10 | `triton_poi_fused_mul_silu_slice_1` | activation | 16,996 | 126.4 | 1.3 % | 7.4 |

CPU-side launch calls: `cudaLaunchKernel` 8,760, `cuLaunchKernelEx` 6,927, `cuLaunchKernel` 1,744, `cudaGraphLaunch` 655

Client view (loadgen, slowed by profiling): 32/32 requests ok, median ITL 13.8 ms, median decode rate 66 tok/s per user

