#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./common.sh
check_verified
require_idle_gpu
dir="$out/benchmark"
mkdir "$dir"
# Step five is coprime with 13. Rotate without --baseline, which would reorder the list.
impl=(v1 v4_sr v4_sk v3b256 v4_pr v4_pk v2 v4_fr v4_fk v3 v4_sr_u1 v3b256u1 v3b512)
sha256sum run_bench.sh > "$dir/script.sha256"
for ((run=1; run<=9; run++)); do
    if ((run>1)); then
        sleep 2
        require_idle_gpu
    fi
    start=$(( (run-1)*5 % ${#impl[@]} ))
    order=("${impl[@]:start}" "${impl[@]:0:start}")
    names=$(IFS=,; echo "${order[*]}")
    {
        echo "run=$run start=$(date -Is) order=$names"
        snapshot_gpu
    } | tee -a "$dir/experiment.log"
    "$bench" --impl "$names" --mode bench --suite sweep --seed 2026 \
        --warmup 20 --repeats 100 --trials 7 --csv "$dir/run$run.csv" > "$dir/run$run.log"
    grep -q 'GPU PASS=546 | FAIL=0 | ERROR=0' "$dir/run$run.log"
    snapshot_gpu >> "$dir/experiment.log"
    echo "run=$run finished=$(date -Is)" | tee -a "$dir/experiment.log"
done
check_verified
date -Is > "$dir/PASS"
