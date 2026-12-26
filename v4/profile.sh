#!/usr/bin/env bash
# Only the individual kernels inside cudaProfilerStart/Stop are profiled.
set -euo pipefail
cd "$(dirname "$0")"
source ./common.sh
check_verified
[[ -f "$out/benchmark/PASS" ]] || { echo 'finish run_bench.sh first'; exit 1; }
require_idle_gpu
dir="$out/profiling"
mkdir "$dir"
sha256sum profile.sh analysis/common.py > "$dir/script.sha256"
{
    date -Is
    snapshot_gpu
    "$ncu" --version
} | tee "$dir/experiment.log"
python3 -B -c 'from analysis.common import PROFILES, V4
for n,h in PROFILES:
    for impl in V4 + ("v3b256",):
        print(impl, n, h)' > "$dir/cases.txt"
while read -r impl n h; do
    file="$dir/${impl}_N${n}_H${h}"
    echo "$(date -Is) $file" | tee -a "$dir/experiment.log"
    "$ncu" --profile-from-start off --set full --target-processes all \
        --cache-control all --replay-mode kernel -o "$file" \
        "$bench" --impl "$impl" --mode profile --rows "$n" --cols "$h" --seed 2026 --warmup 20 \
        > "$file.log" 2>&1 || { tail -20 "$file.log"; exit 1; }
    grep -q 'GPU PASS=1 | FAIL=0 | ERROR=0' "$file.log"
    reports=("$file".ncu-rep*)
    [[ ${#reports[@]} == 1 && -s "${reports[0]}" ]]
    "$ncu" --import "${reports[0]}" --csv --page raw --print-units base > "$file.csv"
done < "$dir/cases.txt"
snapshot_gpu >> "$dir/experiment.log"
check_verified
date -Is > "$dir/PASS"
