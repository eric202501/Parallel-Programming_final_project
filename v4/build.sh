#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd .. && pwd)"
cmake -S ../v0 -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
  -DPPL_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_FLAGS=-Xptxas=-v \
  -DPPL_KERNEL_SOURCES="$PWD/v4_adapter.cu;$PWD/v4.cu;$root/v1/v1.cu;$root/v2/v2.cu;$root/v3/v3.cu"
cmake --build build -j 4 2>&1 | tee build/incremental.log
if grep -q 'Function properties for _ZN2v45fused' build/incremental.log; then
    cp build/incremental.log build/ptxas.log
fi
obj=build/CMakeFiles/ppl_bench.dir${PWD}
/usr/local/cuda-13.5/bin/nvcc -O3 -std=c++17 -arch=sm_75 -I. -I../v0/include \
  tests/alignment.cu "$obj/v4.cu.o" "$obj/v4_adapter.cu.o" \
  "$obj/../v1/v1.cu.o" "$obj/../v2/v2.cu.o" "$obj/../v3/v3.cu.o" \
  build/libppl_core.a -o build/alignment_tests
./build/ppl_bench --list
