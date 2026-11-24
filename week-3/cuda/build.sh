#!/usr/bin/env bash
# =============================================================================
# Week 3, step 1: compile the CUDA exercises.
#
# WHAT IT DOES
#   Compiles every NN_*.cu in this folder into build/NN_* with nvcc.
#
# FLAGS
#   -O3              optimize host code (device code is optimized by default)
#   -arch=sm_86      generate code for Ampere consumer GPUs (RTX 30xx). Without
#                    it nvcc picks a default arch and the driver has to JIT.
#   -lineinfo        keep source-line info in the binary so Nsight Compute
#                    (step 5) can show which LINE of the kernel is slow.
#                    Costs no speed (unlike -G, which disables optimization).
#   -std=c++17       lambdas, structured code in the helpers
#
# WHY THE FULL nvcc PATH
#   The toolkit lives in /usr/local/cuda/bin, which is not on PATH by default.
#   CUDA_HOME can override the location.
#
# HOW TO RUN
#   week-3/cuda/build.sh
#   week-3/cuda/build/01_vector_add      (then 02_coalescing, 03_reduction)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
NVCC="$CUDA_HOME/bin/nvcc"
mkdir -p build

"$NVCC" --version | tail -1
for src in [0-9][0-9]_*.cu; do
    out="build/${src%.cu}"
    echo "nvcc $src -> $out"
    "$NVCC" -O3 -arch=sm_86 -lineinfo -std=c++17 -o "$out" "$src"
done
