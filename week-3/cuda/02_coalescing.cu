// =============================================================================
// Week 3, step 1, exercise 2: coalesced vs strided memory access.
//
// WHY THIS EXISTS
//   VRAM is not read one float at a time. The memory system moves 32-byte
//   SECTORS (8 floats). When the 32 threads of a warp read 32 CONSECUTIVE
//   floats, that is 128 bytes = 4 sectors, every byte used: "coalesced".
//   When the threads read floats that are far apart, each thread needs its
//   own sector, of which it uses 4 bytes and throws 28 away. Same useful
//   work, up to 8x more bytes really moved -> up to 8x slower.
//
//   In the trial this is why strides, contiguity and KV-cache layout matter:
//   a kernel that is CORRECT but reads with a stride can be several times slower.
//
// WHAT THIS PROGRAM DOES
//   Copies a 256 MB array of 4-byte ints with the SAME kernel, but with different read
//   patterns. Every variant reads every element exactly once (it is a
//   permutation), so the useful bytes are identical; only the ORDER differs.
//
//   stride s: view the array as a matrix with s columns and read it
//   column by column. Neighbouring threads then read addresses s floats
//   apart. s = 1 is a plain coalesced copy. Writes stay coalesced in all
//   variants so we isolate the effect of the READ pattern.
//
//   Reported GB/s counts only USEFUL bytes (read n + write n floats), so a
//   drop in GB/s is exactly the waste caused by the access pattern.
//
// HOW TO RUN
//   week-3/cuda/build.sh && week-3/cuda/build/02_coalescing
// =============================================================================
#include "common.cuh"

// Thread i reads element src[(i % rows) * stride + (i / rows)], rows = n / stride.
//   stride 1  -> src[i]                       (thread i, i+1 read neighbours)
//   stride 8  -> thread i reads 8 floats after thread i-1 -> 1 sector per thread
// Threads i and i + rows read neighbouring elements, but they run much later,
// by which time that sector has long left the 2.25 MB L2 cache.
__global__ void strided_copy(const int* __restrict__ src, int* __restrict__ dst, int n,
                             int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int rows = n / stride;
    int src_idx = (i % rows) * stride + (i / rows);
    dst[i] = src[src_idx];
}

int main() {
    print_device();

    // ---- FROZEN SETTINGS ----------------------------------------------------
    const int n = 1 << 26;  // 64 Mi floats = 256 MB, much larger than L2
    const int block = 256;
    const int strides[] = {1, 2, 4, 8, 16, 32, 64};
    const size_t bytes = size_t(n) * sizeof(int);
    const double useful_bytes = 2.0 * bytes;  // read each element once + write it once

    std::vector<int> h_src(n), h_dst(n);  // ints, not floats: float(i) is not exact above 2^24, so the check could miss a wrong read
    for (int i = 0; i < n; ++i) h_src[i] = i;  // every element unique -> a read from the wrong place is caught

    int *src, *dst;
    CUDA_CHECK(cudaMalloc(&src, bytes));
    CUDA_CHECK(cudaMalloc(&dst, bytes));
    CUDA_CHECK(cudaMemcpy(src, h_src.data(), bytes, cudaMemcpyHostToDevice));

    const int blocks = (n + block - 1) / block;
    double base_gbps = 0.0;

    std::printf("copy of %d 4-byte ints, block = %d, GB/s counts useful bytes only\n\n", n, block);
    std::printf("%7s %10s %10s %10s %10s %8s %12s\n", "stride", "median ms", "min ms", "max ms",
                "GB/s", "% peak", "vs stride 1");

    for (int s : strides) {
        // correctness: every dst[i] must equal the src element we meant to read
        CUDA_CHECK(cudaMemset(dst, 0, bytes));
        strided_copy<<<blocks, block>>>(src, dst, n, s);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_dst.data(), dst, bytes, cudaMemcpyDeviceToHost));
        const int rows = n / s;
        for (int i = 0; i < n; ++i) {
            int expect_idx = (i % rows) * s + (i / rows);
            if (h_dst[i] != h_src[expect_idx]) {
                std::printf("WRONG at stride %d, i=%d\n", s, i);
                return 1;
            }
        }

        Timing t = time_kernel([&] { strided_copy<<<blocks, block>>>(src, dst, n, s); });
        double g = gbps(useful_bytes, t.median_ms);
        if (s == 1) base_gbps = g;
        std::printf("%7d %10.3f %10.3f %10.3f %10.1f %7.1f%% %11.2fx\n", s, t.median_ms, t.min_ms,
                    t.max_ms, g, 100.0 * g / PEAK_GBPS, base_gbps / g);
    }

    std::printf("\nAll copies verified against the CPU.\n");
    std::printf("Expect: slowdown grows until stride 8 (8 floats = one 32-byte sector),\n"
                "then flattens: from there every thread already wastes a whole sector.\n");
    CUDA_CHECK(cudaFree(src));
    CUDA_CHECK(cudaFree(dst));
    return 0;
}
