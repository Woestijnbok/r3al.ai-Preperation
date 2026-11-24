// =============================================================================
// Week 3, step 1: shared helpers for the three CUDA exercises.
//
// WHAT IS IN HERE
//   CUDA_CHECK(...)   wrap every CUDA API call: CUDA returns error codes instead
//                     of throwing, and an unchecked error silently poisons every
//                     later call. Kernel launches return nothing, so after a
//                     launch we call CUDA_CHECK(cudaGetLastError()).
//   time_kernel(...)  measure a GPU operation the honest way (the brief's
//                     "warm up, repeat"): warmup launches first, then N timed
//                     repeats, each between two CUDA events. Returns all
//                     repeats so the caller can report median AND spread.
//   print_device()    the hardware numbers from the explanation (SM count,
//                     L2 size, registers/shared memory per SM, ...), read from
//                     the driver instead of trusting my memory.
//
// WHY CUDA EVENTS AND NOT A CPU TIMER
//   A kernel launch returns to the CPU immediately; the GPU runs it later.
//   A CPU timer around the launch only measures how long QUEUEING took.
//   An event is a marker placed IN the GPU's stream: the GPU stamps the time
//   when it reaches the marker, so start/stop events bracket the real GPU work.
//   cudaEventSynchronize(stop) makes the CPU wait until the GPU got there.
// =============================================================================
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",               \
                         cudaGetErrorName(err_), __FILE__, __LINE__,           \
                         cudaGetErrorString(err_));                            \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// RTX 3060 (12 GB) spec-sheet bandwidth: 15 Gbps GDDR6 x 192-bit bus / 8
// = 360 GB/s. Real kernels reach ~80-90% of this at best.
constexpr double PEAK_GBPS = 360.0;

struct Timing {
    double median_ms, min_ms, max_ms;
};

// `launch` is any callable that enqueues GPU work (one or more kernel launches).
template <class F>
Timing time_kernel(F launch, int warmup = 5, int repeats = 20) {
    for (int i = 0; i < warmup; ++i) launch();  // JIT, clocks ramping up, caches
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<double> ms(repeats);
    for (int i = 0; i < repeats; ++i) {
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));  // CPU waits for the GPU here
        CUDA_CHECK(cudaGetLastError());
        float t = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&t, start, stop));
        ms[i] = t;
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    std::sort(ms.begin(), ms.end());
    return {ms[repeats / 2], ms.front(), ms.back()};
}

// bytes moved / seconds -> GB/s (1 GB = 1e9 bytes, same unit as the spec sheet)
inline double gbps(double bytes, double ms) { return bytes / (ms * 1e-3) / 1e9; }

inline void print_device() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    std::printf("GPU               : %s (sm_%d%d)\n", p.name, p.major, p.minor);
    std::printf("SMs               : %d\n", p.multiProcessorCount);
    std::printf("max threads / SM  : %d (= %d warps)\n", p.maxThreadsPerMultiProcessor,
                p.maxThreadsPerMultiProcessor / 32);
    std::printf("registers / SM    : %d\n", p.regsPerMultiprocessor);
    std::printf("shared mem / SM   : %zu KB\n", p.sharedMemPerMultiprocessor / 1024);
    std::printf("L2 cache          : %d KB\n", p.l2CacheSize / 1024);
    std::printf("VRAM              : %.1f GB (peak bandwidth assumed %.0f GB/s)\n\n",
                p.totalGlobalMem / 1e9, PEAK_GBPS);
}
