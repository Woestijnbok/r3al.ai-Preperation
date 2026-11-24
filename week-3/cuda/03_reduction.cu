// =============================================================================
// Week 3, step 1, exercise 3: sum reduction (the core of RMSNorm and softmax).
//
// WHY THIS EXISTS
//   RMSNorm needs sum(x^2) over the hidden vector; softmax needs a max and a
//   sum. Many threads must combine their values into ONE number. How you do
//   that decides speed, accuracy AND whether the result is reproducible.
//
// WHAT THIS PROGRAM DOES
//   Sums 64 Mi floats (uniform in [0,1), sum ~ 33.5 million) four ways:
//
//   v1 atomic_naive     every thread does atomicAdd(&total, x[i]).
//                       67 million updates to ONE address: they serialize.
//                       Also: one float running total. A float has 24 bits of
//                       mantissa, so at 2^24 = 16,777,216 the gap between
//                       neighbouring floats becomes 2.0. Adding any x < 1 then
//                       rounds back to the same value: the total gets STUCK at
//                       exactly 16,777,216 (half the true sum). "Accumulate in
//                       FP32" is not enough; the ORDER of additions matters too.
//   v2 block_shared     each block of 256 threads sums its 256 values in
//                       SHARED MEMORY (tree: 128 pairs, 64, 32 ... 1), then ONE
//                       atomicAdd per block. 256x fewer atomics.
//   v3 shuffle_grid     fixed grid (8 blocks per SM). Each thread first sums
//                       many elements in a REGISTER (grid-stride loop), then
//                       the warp combines its 32 values with __shfl_down_sync
//                       (register-to-register, no memory = Vulkan subgroupAdd),
//                       warps combine via shared memory, one atomicAdd per block.
//   v4 two_pass         v3, but each block WRITES its partial sum to an array
//                       and a second tiny kernel adds those in a fixed order.
//                       No atomics -> bit-identical result every run.
//
//   For each version: correctness vs a CPU sum in double precision, speed
//   (GB/s of input read), and a DETERMINISM check (5 runs, same bits?).
//   Atomics finish in whatever order the hardware schedules, and float
//   addition is not associative, so v1-v3 may give slightly different bits
//   each run. For the trial that matters: "same seed, same result" only holds
//   if the kernels are deterministic.
//
// TOLERANCE (frozen BEFORE the first run, see primer ch. 5)
//   RTOL = 1e-5 relative to the double-precision reference.
//   Reasoning: FP32 epsilon ~1.2e-7; a tree-shaped sum over 2^26 values has
//   ~26 levels, so expected error is a few 1e-6. 1e-5 leaves margin for that,
//   but not for an algorithm that is genuinely losing precision.
//   If a version fails: fix the algorithm, not this number.
//
// HOW TO RUN
//   week-3/cuda/build.sh && week-3/cuda/build/03_reduction
// =============================================================================
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>

#include "common.cuh"

constexpr double RTOL = 1e-5;  // FROZEN, see header
constexpr int BLOCK = 256;     // threads per block for all versions
constexpr int WARP = 32;

// ---------------------------------------------------------------------------
// v1: one atomic per element
// ---------------------------------------------------------------------------
__global__ void sum_atomic_naive(const float* __restrict__ x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);
}

// ---------------------------------------------------------------------------
// v2: tree reduction in shared memory, one atomic per block
// ---------------------------------------------------------------------------
__global__ void sum_block_shared(const float* __restrict__ x, float* out, int n) {
    __shared__ float s[BLOCK];  // groupshared: visible to all threads of this block
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    s[tid] = (i < n) ? x[i] : 0.f;
    __syncthreads();  // = barrier(): wait until every thread wrote its value

    // halve the active threads each round: 128 add the upper half, then 64, ...
    for (int half = blockDim.x / 2; half > 0; half /= 2) {
        if (tid < half) s[tid] += s[tid + half];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, s[0]);
}

// ---------------------------------------------------------------------------
// Shared building block for v3 and v4: reduce one block to a single float.
// ---------------------------------------------------------------------------
__device__ float warp_sum(float v) {
    // Each step, lane L adds the value held by lane L+offset (16, 8, 4, 2, 1).
    // After 5 steps lane 0 holds the sum of all 32 lanes. No shared memory,
    // no __syncthreads: the warp runs in lockstep. 0xffffffff = all 32 lanes take part.
    for (int offset = WARP / 2; offset > 0; offset /= 2)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__device__ float block_sum(float v) {
    __shared__ float warp_totals[BLOCK / WARP];  // one slot per warp (8 here)
    int lane = threadIdx.x % WARP;
    int warp = threadIdx.x / WARP;

    v = warp_sum(v);                     // 1) every warp reduces itself
    if (lane == 0) warp_totals[warp] = v;  // 2) warp leaders publish
    __syncthreads();
    // 3) first warp reduces the 8 warp totals (lanes 8..31 contribute 0)
    v = (threadIdx.x < BLOCK / WARP) ? warp_totals[lane] : 0.f;
    if (warp == 0) v = warp_sum(v);
    return v;  // valid in thread 0
}

// Grid-stride loop: thread t handles elements t, t + G, t + 2G, ... where G is
// the total number of threads. Consecutive threads still read consecutive
// addresses (coalesced), and the grid size no longer depends on n.
__device__ float thread_partial(const float* __restrict__ x, int n) {
    float acc = 0.f;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) acc += x[i];
    return acc;
}

// ---------------------------------------------------------------------------
// v3: registers -> warp shuffle -> shared memory -> one atomic per block
// ---------------------------------------------------------------------------
__global__ void sum_shuffle_grid(const float* __restrict__ x, float* out, int n) {
    float v = block_sum(thread_partial(x, n));
    if (threadIdx.x == 0) atomicAdd(out, v);
}

// ---------------------------------------------------------------------------
// v4: same, but deterministic: partials to memory, then a fixed-order final pass
// ---------------------------------------------------------------------------
__global__ void sum_partials(const float* __restrict__ x, float* partials, int n) {
    float v = block_sum(thread_partial(x, n));
    if (threadIdx.x == 0) partials[blockIdx.x] = v;
}
__global__ void sum_final(const float* __restrict__ partials, float* out, int m) {
    // one block: thread t sums partials t, t+256, ... in a fixed order, then block_sum
    float acc = 0.f;
    for (int i = threadIdx.x; i < m; i += blockDim.x) acc += partials[i];
    acc = block_sum(acc);
    if (threadIdx.x == 0) *out = acc;
}

// ---------------------------------------------------------------------------
int main() {
    print_device();

    // ---- FROZEN SETTINGS ----------------------------------------------------
    const int n = 1 << 26;
    const int determinism_runs = 5;
    const size_t bytes = size_t(n) * sizeof(float);

    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const int grid_fixed = sms * 8;          // v3/v4: enough blocks to fill every SM
    const int grid_full = (n + BLOCK - 1) / BLOCK;  // v1/v2: one thread per element

    // ---- data: fixed-seed pseudo-random floats in [0,1), reference in double ----
    std::vector<float> h_x(n);
    uint32_t state = 12345u;  // fixed seed -> identical data every run
    for (int i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;          // simple LCG
        h_x[i] = float(state >> 8) / float(1u << 24);   // top 24 bits -> [0,1)
    }
    double ref = 0.0;
    for (int i = 0; i < n; ++i) ref += double(h_x[i]);

    float *x, *out, *partials;
    CUDA_CHECK(cudaMalloc(&x, bytes));
    CUDA_CHECK(cudaMalloc(&out, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&partials, grid_fixed * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(x, h_x.data(), bytes, cudaMemcpyHostToDevice));

    struct Version {
        const char* name;
        int timing_repeats;  // v1 is very slow, fewer repeats
        std::function<void()> run;  // clears `out` and launches; result in *out
    };
    std::vector<Version> versions = {
        {"v1 atomic_naive", 3,
         [&] {
             CUDA_CHECK(cudaMemsetAsync(out, 0, sizeof(float)));
             sum_atomic_naive<<<grid_full, BLOCK>>>(x, out, n);
         }},
        {"v2 block_shared", 20,
         [&] {
             CUDA_CHECK(cudaMemsetAsync(out, 0, sizeof(float)));
             sum_block_shared<<<grid_full, BLOCK>>>(x, out, n);
         }},
        {"v3 shuffle_grid", 20,
         [&] {
             CUDA_CHECK(cudaMemsetAsync(out, 0, sizeof(float)));
             sum_shuffle_grid<<<grid_fixed, BLOCK>>>(x, out, n);
         }},
        {"v4 two_pass", 20,
         [&] {
             sum_partials<<<grid_fixed, BLOCK>>>(x, partials, n);
             sum_final<<<1, BLOCK>>>(partials, out, grid_fixed);
         }},
    };

    std::printf("sum of %d floats, reference (double) = %.3f, RTOL = %.0e\n\n", n, ref, RTOL);
    std::printf("%-17s %14s %10s %5s %13s %10s %7s %7s\n", "version", "result", "rel err",
                "pass", "deterministic", "median ms", "GB/s", "% peak");

    bool all_pass = true;
    for (auto& v : versions) {
        // correctness + determinism: run several times, keep the raw bits
        std::vector<uint32_t> bits(determinism_runs);
        float result = 0.f;
        for (int r = 0; r < determinism_runs; ++r) {
            v.run();
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(&result, out, sizeof(float), cudaMemcpyDeviceToHost));
            std::memcpy(&bits[r], &result, sizeof(float));
        }
        bool deterministic = std::all_of(bits.begin(), bits.end(),
                                         [&](uint32_t b) { return b == bits[0]; });
        double rel = std::fabs(double(result) - ref) / std::fabs(ref);
        bool pass = rel <= RTOL;
        all_pass &= pass;

        Timing t = time_kernel(v.run, /*warmup=*/2, v.timing_repeats);
        double g = gbps(double(bytes), t.median_ms);
        std::printf("%-17s %14.3f %10.2e %5s %13s %10.3f %7.1f %6.1f%%\n", v.name, result, rel,
                    pass ? "yes" : "NO", deterministic ? "yes" : "no", t.median_ms, g,
                    100.0 * g / PEAK_GBPS);
    }

    std::printf("\n%s\n", all_pass ? "All versions within tolerance."
                                   : "Some versions FAILED the frozen tolerance (see rel err).");
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(out));
    CUDA_CHECK(cudaFree(partials));
    return 0;  // a failed version is a RESULT of this exercise, not a crash
}
