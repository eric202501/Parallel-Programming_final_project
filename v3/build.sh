#!/bin/bash
# 用法（在實驗室機器上）：
#   ./build.sh            第一次：CMake 設定 + 編譯；之後：只重新編譯
#   ./build.sh regs       另外用 nvcc -Xptxas -v 輸出每個 kernel 的 register／shared memory 用量
#                         （單獨編譯，不影響 ppl_bench 的編譯參數，避免計時結果的編譯設定和 V2 不同）
set -euo pipefail
source /etc/profile.d/cuda.sh 2>/dev/null || true

ROOT=/home/ppl_project
cd "$ROOT/v3"

if [ ! -f build/build.ninja ]; then
  cmake -S ../v0 -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
    -DPPL_KERNEL_SOURCES="$ROOT/v3/v3_adapter.cu;$ROOT/v3/v3.cu;$ROOT/v2/v2.cu"
fi
cmake --build build -j 4

if [ "${1:-}" = "regs" ]; then
  mkdir -p results
  /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O3 -lineinfo -arch=sm_75 -Xptxas -v \
    -I ../v0/include -I build/generated -c v3.cu -o /dev/null 2>&1 \
    | tee results/v3-ptxas.txt
fi
