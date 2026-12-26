#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./common.sh
require_idle_gpu
mkdir -p results
mkdir "$out"
mkdir "$out"/{manifest,correctness,compiler}
hostname > "$out/manifest/hostname"
"$smi" --query-gpu=uuid --format=csv,noheader > "$out/manifest/gpu_uuid"
snapshot_gpu | tee "$out/manifest/gpu.csv"
sha256sum v4.cu v4.hpp v4_adapter.cu build.sh verify.sh common.sh tests/alignment.cu \
  ../v0/CMakeLists.txt ../v0/include/ppl/* ../v0/src/* ../v1/v1.cu ../v2/v2.cu \
  ../v3/v3.cu ../v3/v3_policy.inc "$bench" build/alignment_tests > "$out/manifest/sha256.txt"
cp build/ptxas.log "$out/compiler/"
cp build/generated/ppl/build_config.hpp "$out/manifest/"
"$bench" --list > "$out/manifest/registered.txt"
dir="$out/correctness"
ctest --test-dir build --output-on-failure | tee "$dir/ctest.log"
grep -q 'gpu_harness_contract .*Passed' "$dir/ctest.log"
for suite in quick full; do
    "$bench" --impl all --suite "$suite" --csv "$dir/$suite.csv" > "$dir/$suite.log"
    tail -2 "$dir/$suite.log"
done
grep -q 'GPU PASS=845 | FAIL=0 | ERROR=0' "$dir/full.log"
./build/alignment_tests | tee "$dir/alignment.log"
if /usr/local/cuda-13.5/bin/compute-sanitizer --tool memcheck --error-exitcode 5 \
    ./build/alignment_tests compact 2>&1 | tee "$dir/memcheck.log"
then
    grep -q 'ERROR SUMMARY: 0 errors' "$dir/memcheck.log"
    echo PASS > "$dir/memcheck.status"
elif grep -q 'Failed to initialize WDDM debugger interface' "$dir/memcheck.log" &&
     grep -q 'PASS: 93 extra' "$dir/memcheck.log" &&
     grep -q 'ERROR SUMMARY: 2 errors' "$dir/memcheck.log"; then
    echo 'UNAVAILABLE: WDDM debugger interface' | tee "$dir/memcheck.status"
else
    exit 1
fi
date -Is > "$dir/PASS"  # Numerical verification only, see memcheck.status separately.
