// =============================================================================
// Week 3, step 1, exercise 1: vector add + achieved memory bandwidth.
//
// WHY THIS EXISTS
//   c[i] = a[i] + b[i] does 1 FLOP per 12 bytes moved (read a, read b, write c,
//   4 bytes each) -> arithmetic intensity ~0.08 FLOP/byte, far below the ridge
//   point. So it is purely MEMORY-BOUND: its speed tells you how much of the
//   360 GB/s you can actually get. That number is the ceiling for every
//   memory-bound kernel you will write (RMSNorm, residual add, decode GEMV).
//
// WHAT THIS PROGRAM DOES
//   1. Prints the GPU's hardware numbers (SMs, L2, registers, shared memory).
//   2. Allocates 3 arrays of 64 Mi floats (256 MB each). Far bigger than the
//      2.25 MB L2 cache, so every byte really comes from VRAM.
//   3. Runs the same kernel with block sizes 32 / 64 / 128 / 256 / 512 / 1024.
//      Small blocks -> the "max blocks per SM" limit caps how many warps are
//      resident -> low occupancy -> less latency hiding -> lower bandwidth.
//   4. Checks the result on the CPU (always verify before trusting a timing).
//   5. Prints median / min / max time and achieved GB/s and % of 360 GB/s.
//
// HOW TO RUN
//   week-3/cuda/build.sh && week-3/cuda/build/01_vector_add
// =============================================================================
#include "common.cuh"

// ---------------------------------------------------------------------------
// The kernel. One thread computes one element.
//   blockIdx.x  : which block this thread is in      (= workgroup id)
//   blockDim.x  : threads per block                  (= workgroup size)
//   threadIdx.x : position inside the block          (= local invocation id)
// `i` is therefore the global thread index (= gl_GlobalInvocationID.x).
// Consecutive threads touch consecutive addresses -> coalesced (exercise 2).
// ---------------------------------------------------------------------------
__global__ void vector_add(const float* __restrict__ a, const float* __restrict__ b,
                           float* __restrict__ c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];  // the grid is rounded UP, so guard the tail
}

int main() {
    print_device();

    // ---- FROZEN SETTINGS ----------------------------------------------------
    const int n = 1 << 26;                  // 64 Mi elements -> 256 MB per array
    const int block_sizes[] = {32, 64, 128, 256, 512, 1024};
    const size_t bytes = size_t(n) * sizeof(float);
    const double bytes_moved = 3.0 * bytes;  // read a, read b, write c

    // ---- host data ------------------------------------------------------------
    std::vector<float> h_a(n), h_b(n), h_c(n);
    for (int i = 0; i < n; ++i) {
        h_a[i] = float(i % 1000);
        h_b[i] = 0.5f * float(i % 7);
    }

    // ---- device data (cudaMalloc = allocate VRAM, like vkAllocateMemory) -------
    float *a, *b, *c;
    CUDA_CHECK(cudaMalloc(&a, bytes));
    CUDA_CHECK(cudaMalloc(&b, bytes));
    CUDA_CHECK(cudaMalloc(&c, bytes));
    CUDA_CHECK(cudaMemcpy(a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    std::printf("vector add, n = %d floats, %.0f MB moved per launch\n\n", n, bytes_moved / 1e6);
    std::printf("%6s %8s %10s %10s %10s %10s %8s\n", "block", "blocks", "median ms", "min ms",
                "max ms", "GB/s", "% peak");

    for (int bs : block_sizes) {
        int blocks = (n + bs - 1) / bs;  // round up so every element gets a thread

        // correctness first: clear c, run once, compare every element on the CPU
        CUDA_CHECK(cudaMemset(c, 0, bytes));
        vector_add<<<blocks, bs>>>(a, b, c, n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_c.data(), c, bytes, cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) {
            // exact compare is fine here: one float add, same rounding on CPU and GPU
            if (h_c[i] != h_a[i] + h_b[i]) {
                std::printf("WRONG at i=%d: got %f expected %f\n", i, h_c[i], h_a[i] + h_b[i]);
                return 1;
            }
        }

        // then timing
        Timing t = time_kernel([&] { vector_add<<<blocks, bs>>>(a, b, c, n); });
        double g = gbps(bytes_moved, t.median_ms);
        std::printf("%6d %8d %10.3f %10.3f %10.3f %10.1f %7.1f%%\n", bs, blocks, t.median_ms,
                    t.min_ms, t.max_ms, g, 100.0 * g / PEAK_GBPS);
    }

    std::printf("\nAll results verified against the CPU.\n");
    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));
    CUDA_CHECK(cudaFree(c));
    return 0;
}
