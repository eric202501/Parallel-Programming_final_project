# V4 · Register retention 與 float4 實驗

本目錄使用 V0 runner，與 V1、V2、V3 同一個 Release 執行檔。原始 baseline、V3 policy 及舊結果維持原狀。

[實驗結論](RESULTS.md) · [離線圖表](results/gtx1660s-02/figures/index.html) · [整理後的 CSV](results/gtx1660s-02/summary/) · [SASS 檢查](results/gtx1660s-02/compiler/kernels.csv)

## 在實驗室主機重現

以下指令在 `/home/ppl_project/v4` 執行。腳本沿用實驗室 WSL 的 CUDA 13.5、Nsight Compute 2026.4.0 與 nvidia-smi 路徑。GTX 1660 SUPER 需空閒，benchmark、profiling 依序進行。每次重新量測都選一個新的 tag，避免覆蓋原始資料。

```bash
cd /home/ppl_project/v4
tag="gtx1660s-$(date +%Y%m%d-%H%M%S)"
./build.sh &&
./verify.sh "$tag" &&
./inspect_sass.sh "$tag" &&
./run_bench.sh "$tag" &&
./profile.sh "$tag" &&
./analyze.sh "$tag"
```

只重算現有資料時，使用 `./analyze.sh gtx1660s-02`。分析程式僅使用 Python 標準函式庫，重新產生摘要和圖表，無需 GPU。原始 CSV、trial、.meta.txt 及 NCU 報告不會被分析程式覆寫。

若只需要驗證某個 kernel，可在建置完成後使用以下指令。

```bash
./build/ppl_bench --list
./build/ppl_bench --impl v4_sr,v4_sk --suite full
./build/ppl_bench --impl v4_pr,v4_pk,v4_fr,v4_fk --rows 7 --cols 1028 --pattern near_cancellation
```

## 實驗設計

七個版本都使用一列一個 block、256 threads、FP32、同一個 warp XOR shuffle + 8 個 shared partial sums + 一個 shared scale。每列有兩次 block barrier，callback 使用傳入 stream，無 workspace。輸出為 `(X + R) * scale * gamma`，沿用 V0 的 epsilon、atol 和 rtol。

| 版本 | 每個 thread 第 k 輪負責的欄位 | Z | 資料迴圈 |
|---|---|---|---|
| v4_sr_u1 | t + 256k | 重算 | unroll 1 |
| v4_sr | t + 256k | 重算 | 完全展開 |
| v4_sk | t + 256k | 保留 | 完全展開 |
| v4_pr | 4(t + 256k) + [0,3] | 重算 | 完全展開，4 個 scalar |
| v4_pk | 4(t + 256k) + [0,3] | 保留 | 完全展開，4 個 scalar |
| v4_fr | 4(t + 256k) + [0,3] | 重算 | 完全展開，float4 |
| v4_fk | 4(t + 256k) + [0,3] | 保留 | 完全展開，float4 |

* R 和 K 共用 kernel template。Z 只在 K 版保留，所有版本都在第二階段讀取 gamma。編譯器自行排程及配置 registers。
* S 對 P 會改變 thread-to-element mapping、相鄰 lane 的存取間距、每次迭代負責的元素和加總順序。P 對 F 固定四元素分組，只改動 X、R、gamma、Y 的存取寬度。S 對 F 衡量整體變化。
* 資料迴圈上限 K 是每個 thread 的 group 數，sweep 使用確切 K。其他 H 向上選擇容量 1、2、3、4、8、16、32、64，逐組檢查界線。沒有工作量的 lane 仍參與 reduction。
* P、F 都檢查 X、R、gamma、Y 實際位址和 H。任一位址不滿足 16-byte 對齊或 H 無法整除 4，整次運算改用同策略 S。H 超過 16384 統一改用通用 scalar recompute。這些 fallback 只供正確性驗證。正式 sweep 不經過 fallback。
* v4_sr_u1 只限制兩輪資料迴圈。H ≤ 256 時 K=1，無法從這些點推論 loop unrolling。V3 使用 runtime H 和編譯器自選 unrolling，與 V4 相比只能解讀整體效果。

## 檔案與驗收

| 檔案 | 工作 |
|---|---|
| `v4.cu`、`v4.hpp` | Kernel、dispatch、對齊檢查 |
| `v4_adapter.cu` | 唯一 registry，註冊 7 個 V4 和 6 個 baseline |
| `build.sh` | V0 CMake + Ninja，sm_75、C++17、-O3、-lineinfo、-Xptxas=-v，無 fast-math |
| `verify.sh`、`tests/alignment.cu` | CTest、V0 quick/full、不同 seed、aligned patterns、偏移與邊界保護測試、memcheck |
| `inspect_sass.sh` | 從相同 binary 擷取 cuobjdump，核對 ptxas、指令寬度、兩次 barrier 前後的 load/store |
| `run_bench.sh` | V0 sweep，9 輪，13 個版本每輪輪替 5 格，無 --baseline |
| `profile.sh` | Nsight Compute full set，獨立擷取 9 shapes × 8 kernels |
| `analyze.sh`、`analysis/` | 驗證原始 trial、彙整各種對照組、解析 NCU 和繪製 SVG |

`results/<tag>/correctness/PASS` 表示數值及保護區檢查通過。Compute Sanitizer 的狀態獨立記在 `memcheck.status` 和 `memcheck.log`。若 WDDM debugger 環境無法啟動，狀態是 UNAVAILABLE，不能視為通過。主機管理者啟用介面後，可在 v4/ 另執行 `compute-sanitizer --tool memcheck --error-exitcode 5 ./build/alignment_tests`。原始數值測試無法偵測所有越界讀取。

## 量測與分析

* V0 使用 seed 2026，epsilon 1e-6f、atol 1e-5、rtol 1e-4。每個 shape 先檢查，再 warm-up 20 次。每個 GPU event trial 計 100 次完整 callback 後除以 100。Host + sync 獨立量測。完成後重新檢查。
* 每輪取 7 個 trial 平均時間的中位數，再取 9 輪中位數。Speedup = baseline 中位數 / variant 中位數。每組另保留同輪配對比值的 quartiles、min、max 與勝出次數。跨 shape 使用等權 geometric mean。
* Heatmap 上色條件為 speedup > 1.03 且配對 Q1 > 1，或 speedup < 1/1.03 且配對 Q3 < 1。灰色代表其餘案例。這是描述性的波動檢查，沒有做顯著性檢定。極短 kernel 會受 WSL 提交間隔和顯示活動影響。
* NCU 在 V0 profile range 內擷取單一 callback，kernel replay、cache-control all。只使用 counter 分析，benchmark 使用常駐輸入且不清 cache。實際 DRAM 流量要分讀寫。DRAM copies = (read + write) / (4NH)。L2 整體命中率與 read hit 是不同指標。
* 量測形狀 H 都是 128 的倍數，完整 warp 下每 32 個輸出元素的理論 global load 指令數為 S/P 的 5（重算）或 3（保留），F 再除以 4。Packed scalar 可能讓每條指令請求更多 sectors。register spill、local access 與 register allocation 分開檢查。

## 結果目錄

每個 tag 內含 `manifest/`（來源、binary SHA256 與主機）、`correctness/`、`compiler/`、`benchmark/`、`profiling/`、`summary/` 和 `figures/`。若變更 kernel、adapter 或 baseline，請重新建置、重新驗證及另取 tag。

正式資料使用 `gtx1660s-02`。`gtx1660s-01` 僅保留最初的數值測試和 memcheck 初始化失敗紀錄，未納入效能分析。

| `summary/` 內的 CSV | 用途 |
|---|---|
| `verification`、`paths` | 逐版本誤差與 V0 配置下的預期 dispatch 路徑 |
| `latency`、`baselines` | 各尺寸延遲、相對 6 個 baseline 的 speedup 及分組幾何平均 |
| `contrasts`、`geomeans` | 10 組變因對照、同輪配對分布及跨尺寸幾何平均 |
| `profiling` | 逐筆 NCU 計數器、指令數預測與實測比對，吞吐量單位為十進位 GB/s |

`sweep` 涵蓋 42 組，`large` 為 N ≥ 512 且 H ≥ 4096，`few_long` 為 N ≤ 32 且 H ≥ 4096，`many_short` 為 N ≥ 512 且 H ≤ 1024。僅 unrolling 另列 `multiple_iterations`，排除 H ≤ 256 的 12 組。
