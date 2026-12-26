#!/bin/bash
set -e
TAG=${1:-$(date +%m%d)}
RUNS=${2:-9}
for k in $(seq 1 $RUNS); do
  echo "=== run $k / $RUNS : V1 ==="
  cd /home/ppl_project/v1
  ./build/ppl_bench --impl v1 --mode bench --suite sweep \
    --warmup 20 --repeats 100 --trials 7 \
    --csv results/v1-bench-$TAG-run$k.csv > /dev/null
  echo "=== run $k / $RUNS : V2 ==="
  cd /home/ppl_project/v2
  ./build/ppl_bench --impl v2 --mode bench --suite sweep \
    --warmup 20 --repeats 100 --trials 7 \
    --csv results/v2-bench-$TAG-run$k.csv > /dev/null
done
echo "完成：tag=$TAG，各 $RUNS 次"
