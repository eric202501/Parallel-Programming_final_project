#!/bin/bash
# V3 benchmark（在實驗室機器上執行）
#
# 用法：
#   ./run_bench.sh calib   TAG [RUNS]   sweep 的 42 個尺寸 × 候選設定，重複 RUNS 次（預設 9）
#   ./run_bench.sh heldout TAG [RUNS]   held-out 的 25 個尺寸 × 候選設定 + dispatcher（v3）
#
# 輸出：
#   calib   → results/calib-TAG/run1.csv … runK.csv
#   heldout → results/heldout-TAG/run1/N4_H512.csv …（每個尺寸一份）
#   兩者都會留一份 results/<mode>-TAG.log，記錄時間、版本、原始碼 md5 與 GPU 狀態
#
# 環境變數：
#   IMPLS="v3w4,v3b256"  只量這些版本（逗號分隔）
#   FORCE=1              偵測到其他 GPU 工作，或輸出資料夾已存在時，仍然執行
#   DRY_RUN=1            只印出會執行的指令，不跑 GPU
#
# 每一次 run 會把版本的順序轉一格（run1: A,B,C；run2: B,C,A；…），
# 避免某個版本永遠排在同一個尺寸的第一個或最後一個量。
set -euo pipefail

MODE=${1:-}
TAG=${2:-}
RUNS=${3:-9}
if [[ -z "$MODE" || -z "$TAG" || ! "$MODE" =~ ^(calib|heldout)$ ]]; then
  sed -n '2,20p' "$0"; exit 2
fi

cd "$(dirname "$0")"
BENCH=./build/ppl_bench
NVSMI=/usr/lib/wsl/lib/nvidia-smi
TIMING=(--mode bench --warmup 20 --repeats 100 --trials 7)

CALIB_IMPLS=v2,v3w4,v3w8,v3b128,v3b256,v3b512
HELDOUT_IMPLS=v3,v2,v3w4,v3w8,v3b128,v3b256,v3b512
HELDOUT_N=(4 16 64 256 1024)
HELDOUT_H=(512 2048 3072 5120 12288)

if [[ "$MODE" == calib ]]; then IMPLS=${IMPLS:-$CALIB_IMPLS}; else IMPLS=${IMPLS:-$HELDOUT_IMPLS}; fi
OUT=results/$MODE-$TAG
LOG=results/$MODE-$TAG.log

# 把逗號分隔的清單轉 k 格
rotate() {
  local -a items; IFS=, read -ra items <<< "$1"
  local n=${#items[@]} k=$(( $2 % ${#items[@]} )) i out=()
  for (( i = 0; i < n; i++ )); do out+=("${items[$(( (i + k) % n ))]}"); done
  local IFS=,; echo "${out[*]}"
}

run() {
  if [[ -n "${DRY_RUN:-}" ]]; then echo "  $*"; else "$@" > /dev/null; fi
}

check_gpu() {
  local others util
  others=$(pgrep -a -f 'ppl_bench|ppl_fixture_runner|nsight-compute|/ncu' || true)
  util=$("$NVSMI" --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  echo "GPU 使用率：${util:-?}%"
  if [[ -n "$others" ]]; then echo "偵測到其他 GPU 工作："; echo "$others"; fi
  [[ "$util" =~ ^[0-9]+$ ]] || util=0
  if [[ -n "$others" || "$util" -gt 20 ]] && [[ -z "${FORCE:-}" && -z "${DRY_RUN:-}" ]]; then
    echo "GPU 可能有人在用，先停止。確認沒問題後可用 FORCE=1 強制執行。"; exit 1
  fi
}

[[ -x "$BENCH" ]] || { echo "找不到 $BENCH，先執行 ./build.sh"; exit 1; }
if [[ -e "$OUT" && -z "${FORCE:-}" && -z "${DRY_RUN:-}" ]]; then
  echo "$OUT 已存在。換一個 TAG，或用 FORCE=1 覆蓋。"; exit 1
fi
check_gpu

if [[ -z "${DRY_RUN:-}" ]]; then
  mkdir -p "$OUT"
  {
    echo "mode=$MODE tag=$TAG runs=$RUNS impls=$IMPLS"
    echo "start=$(date '+%F %T %z') user=$(whoami)"
    md5sum v3.cu v3_policy.inc v3_adapter.cu ../v2/v2.cu "$BENCH"
    "$NVSMI" --query-gpu=name,driver_version,utilization.gpu,temperature.gpu,clocks.sm,clocks.mem --format=csv
  } > "$LOG"
fi

for (( k = 1; k <= RUNS; k++ )); do
  order=$(rotate "$IMPLS" $(( k - 1 )))
  echo "=== $MODE $TAG：run $k / $RUNS（順序 $order）$(date '+%T') ==="
  if [[ "$MODE" == calib ]]; then
    run "$BENCH" --impl "$order" --suite sweep "${TIMING[@]}" --csv "$OUT/run$k.csv"
  else
    [[ -n "${DRY_RUN:-}" ]] || mkdir -p "$OUT/run$k"
    for n in "${HELDOUT_N[@]}"; do
      for h in "${HELDOUT_H[@]}"; do
        run "$BENCH" --impl "$order" --rows "$n" --cols "$h" "${TIMING[@]}" --csv "$OUT/run$k/N${n}_H${h}.csv"
      done
    done
  fi
done

[[ -n "${DRY_RUN:-}" ]] || echo "end=$(date '+%F %T %z')" >> "$LOG"
echo "完成：$OUT"
