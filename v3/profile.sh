#!/bin/bash
# V3 的 Nsight Compute 分析（在實驗室機器上執行）
#
# 用法：
#   ./profile.sh TAG          依下面 CASES 的清單逐一擷取
#
# 輸出：results/ncu-TAG/<版本>_N<n>_H<h>.ncu-rep(z) 完整報告（可用 Nsight Compute GUI 開啟）
#       results/ncu-TAG/<版本>_N<n>_H<h>.csv       同一份報告的 raw metrics（給 ncu_summary.py 用）
#       results/ncu-TAG.log                         時間、原始碼 md5、GPU 狀態
# 之後彙整：python3 ncu_summary.py results/ncu-TAG
#
# 注意：
#   - Nsight 會固定 GPU 時脈並重播 kernel 多次，裡面的時間不是 benchmark 結果；
#     正式時間一律用 run_bench.sh 的結果。這裡只看計數器（DRAM 流量、cache hit rate、occupancy、stall）。
#   - Nsight 預設在每次重播前清空 cache，所以量到的 cache 命中只來自同一次 kernel 內的重複讀取
#     （也就是第二輪重新讀 X、R），不受前一次執行殘留的影響。
#
# 環境變數：FORCE=1 偵測到其他 GPU 工作或輸出已存在時仍執行；DRY_RUN=1 只印指令。
set -euo pipefail

TAG=${1:-}
[[ -n "$TAG" ]] || { sed -n '2,20p' "$0"; exit 2; }
cd "$(dirname "$0")"

NCU=/opt/nvidia/nsight-compute/2026.4.0/ncu
NVSMI=/usr/lib/wsl/lib/nvidia-smi
BENCH=./build/ppl_bench
OUT=results/ncu-$TAG
LOG=results/ncu-$TAG.log

# 版本 N H：每組要回答的問題寫在註解
CASES=(
  # A. 列數多時 warp-per-row 為什麼輸：第二輪重新讀 X、R 時有沒有命中 cache
  "v3w8 2048 1024"   "v3b256 2048 1024"  "v3b512 2048 1024"  "v2 2048 1024"
  # A'. H=4096 時 b512 比 b256 快：同時在跑的列較少，重讀較容易命中 L2？
  "v3w8 2048 4096"   "v3b256 2048 4096"  "v3b512 2048 4096"
  # A''. 列很長時誰都放不進 cache，應該都接近 5 份流量
  "v3w8 2048 16384"  "v3b256 2048 16384" "v3b512 2048 16384"
  # B. 列少、列長：一列的 thread 數與迴圈展開的影響
  "v3w8 1 16384"     "v2 1 16384"        "v3b256u1 1 16384"  "v3b256 1 16384"  "v3b512 1 16384"
  # C. 列多、列短：reduction 寫法與迴圈展開的影響
  "v3w8 2048 128"    "v2 2048 128"       "v3b256u1 2048 128" "v3b256 2048 128" "v3b128 2048 128"
)

[[ -x "$BENCH" ]] || { echo "找不到 $BENCH，先執行 ./build.sh"; exit 1; }
[[ -x "$NCU" ]] || { echo "找不到 $NCU"; exit 1; }
if [[ -e "$OUT" && -z "${FORCE:-}" && -z "${DRY_RUN:-}" ]]; then
  echo "$OUT 已存在。換一個 TAG，或用 FORCE=1 覆蓋。"; exit 1
fi
others=$(pgrep -a -f 'ppl_bench|ppl_fixture_runner|nsight-compute|/ncu' || true)
if [[ -n "$others" && -z "${FORCE:-}" && -z "${DRY_RUN:-}" ]]; then
  echo "偵測到其他 GPU 工作，先停止（FORCE=1 可強制執行）："; echo "$others"; exit 1
fi

if [[ -z "${DRY_RUN:-}" ]]; then
  mkdir -p "$OUT"
  {
    echo "tag=$TAG start=$(date '+%F %T %z') user=$(whoami)"
    md5sum v3.cu v3_policy.inc v3_adapter.cu ../v2/v2.cu "$BENCH"
    "$NCU" --version | tail -1
    "$NVSMI" --query-gpu=name,driver_version,utilization.gpu,temperature.gpu --format=csv
  } > "$LOG"
fi

total=${#CASES[@]}; k=0
for c in "${CASES[@]}"; do
  read -r impl n h <<< "$c"
  k=$((k + 1))
  name="$OUT/${impl}_N${n}_H${h}"
  echo "=== [$k/$total] $impl N=$n H=$h $(date '+%T') ==="
  cmd=("$NCU" --profile-from-start off --set full --target-processes all -f -o "$name"
       "$BENCH" --impl "$impl" --mode profile --rows "$n" --cols "$h")
  if [[ -n "${DRY_RUN:-}" ]]; then echo "  ${cmd[*]}"; continue; fi
  "${cmd[@]}" > "$name.log" 2>&1 || { echo "失敗，見 $name.log"; tail -5 "$name.log"; exit 1; }
  grep -q "PASS" "$name.log" || { echo "沒有看到 PASS，見 $name.log"; exit 1; }
  # 依 Nsight 版本不同，報告副檔名是 .ncu-rep 或 .ncu-repz
  rep=$(ls "$name".ncu-rep* 2>/dev/null | head -1)
  [[ -n "$rep" ]] || { echo "找不到 $name 的報告檔"; exit 1; }
  "$NCU" --import "$rep" --csv --page raw --print-units base > "$name.csv"
done

[[ -n "${DRY_RUN:-}" ]] || echo "end=$(date '+%F %T %z')" >> "$LOG"
echo "完成：$OUT（彙整：python3 ncu_summary.py $OUT）"
