---
title: V4 交接說明（D）｜Register Retention 與 float4
tags: NYCU, Parallel Programming, CUDA
---

# V4 交接說明（D）

**CUDA-Based Residual-RMSNorm Kernel Fusion and Performance Analysis**  
交接日期 2026/12/18 · 實測日期 2026/12/16 · GTX 1660 SUPER

> **給整合報告的組員**  
> 在 6 組大型輸入中，同樣使用 `float4`，從重算改為保留中間值 Z 的加速比為 **1.609×**。保留 Z 並固定四元素分組後，從 scalar 換成 `float4` 的加速比只有 **1.010×**。主要收益來自省下第二次讀取 X、R。  
> 若要和 V3 比較，`v4_fk` 相對 V3 dispatcher 在全部 42 組的幾何平均為 **1.145×**。短列仍有 V3 較快的情況。

**工作目錄**　`/home/ppl_project/v4/`  
**正式結果**　`results/gtx1660s-02/`。`gtx1660s-01` 僅供初次驗證。

## 1. V4 改了什麼？

V3 依輸入形狀選擇 thread mapping。V4 固定採用 `v3b256` 的分工與 reduction，每列一個 block、256 threads。N 是列數，H 是每列的元素數。所有 V4 版本都用一個 FP32 kernel 完成以下步驟。

1. 每個 thread 讀取 X、R，計算 `Z = X + R` 並累加自己的平方和。
2. 各 warp 先用 shuffle 加總，再由第一個 warp 合併 8 個部分和，算出整列共用的 `scale = rsqrt(sum / H + ε)`。
3. **Recompute** 重新讀取 X、R 計算 Z。**Retention** 直接使用先前保留的 Z。兩者都在此時讀取 gamma，寫出 `Y = Z × scale × gamma`。

### 七個版本怎麼對照？

| 每個 thread 每輪的工作 | Recompute | Retention |
|---|---|---|
| S · Striped scalar，處理 1 個元素，相鄰 thread 處理相鄰欄位 | `v4_sr` | `v4_sk` |
| P · Packed scalar，連續 4 個元素，分 4 次 scalar 存取 | `v4_pr` | `v4_pk` |
| F · float4，連續 4 個元素，使用 128-bit 存取 | `v4_fr` | `v4_fk` |

第七版 `v4_sr_u1` 將兩段資料迴圈設成 `#pragma unroll 1`，與完全展開的 `v4_sr` 比較。其餘六版都將每個 thread 的迴圈上限定為編譯期常數，展開後讓編譯器能把保留的 Z 分配到 registers。實際配置再用 `ptxas`、SASS 和 Nsight Compute 核對。

**對齊與邊界**　P、F 要求 X、R、gamma、Y 的位址都滿足 16-byte 對齊，且 H 可被 4 整除。任一條件不符就改用相同 Z 策略的 S 版。H 超過 16384 時一律改用通用 scalar recompute。正式 42 組都走原定路徑。

## 2. 哪個改動帶來加速？

加速比為「改動前延遲 ÷ 改動後延遲」，大於 1 代表改動後較快。跨尺寸取等權幾何平均。大型組包含 N 為 512 或 2048，且 H 為 4096、8192 或 16384 的六種組合。所有數字都只涵蓋 Residual-RMSNorm 運算。

| 只改動的項目 | 對照版本（省略 `v4_`） | 全部 42 組 | 大型 6 組 |
|---|---|---:|---:|
| 保留 Z，striped scalar | sr → sk | 1.113× | 1.477× |
| 保留 Z，packed scalar | pr → pk | 1.161× | 1.609× |
| 保留 Z，float4 | fr → fk | 1.140× | 1.609× |
| 改用 float4，重算 Z | pr → fr | 1.069× | 1.010× |
| 改用 float4，保留 Z | pk → fk | 1.050× | 1.010× |
| 完全展開資料迴圈 | sr_u1 → sr | 1.069× | 1.019× |

**為什麼多做 packed scalar？** 直接比較 sk → fk 會同時改變欄位分工、加總順序和存取寬度。大型組的 1.107× 可拆成 sk → pk 的 1.097×，以及 pk → fk 的 1.010×。後一組才固定了每個 thread 處理的四個元素。

H ≤ 256 時，striped 只有一輪，無從觀察展開效益。只看有多輪的 30 組，loop unrolling 的幾何平均為 **1.103×**。

## 3. 哪些尺寸值得用？

下表為 **V3 dispatcher 時間 ÷ `v4_fk` 時間**。42 組中，`v4_fk` 有 33 組的延遲中位數較低。粗體標出 V3 較快的 9 組。接近 1 的小差距可能受量測波動影響。

| H ／ N | 1 | 8 | 32 | 128 | 512 | 2048 |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1.053 | 1.028 | **0.973** | 1.020 | **0.739** | **0.644** |
| 256 | **0.985** | **0.997** | 1.089 | **0.983** | **0.862** | **0.916** |
| 768 | 1.081 | 1.014 | 1.027 | 1.044 | 1.054 | 1.027 |
| 1024 | 1.047 | 1.032 | **0.980** | 1.101 | 1.081 | 1.111 |
| 4096 | 1.137 | 1.037 | 1.259 | 1.335 | 1.387 | 1.402 |
| 8192 | 1.242 | 1.151 | 1.341 | 1.624 | 1.667 | 1.664 |
| 16384 | 1.167 | 1.547 | 1.523 | 1.595 | 1.621 | 1.622 |

- **短列，N = 2048、H = 128。** V3 選用 warp-per-row，耗時 16.16 µs。`v4_fk` 需 25.08 µs。每個 thread 處理 4 個元素，整個 block 只有 32 個 thread 負責資料，其餘仍參與 reduction。
- **列數少，N = 8、H = 16384。** 固定 striped scalar，重算只需 21.10 µs，保留 Z 反而要 23.82 µs。兩版都只有 8 個 blocks 可排程，實測 occupancy 皆約 25%。

## 4. 最大尺寸的硬體數據

N = 2048、H = 16384。延遲取自正式 benchmark，其餘數字取自獨立的 Nsight Compute 擷取。此尺寸 V3 dispatcher 為 2320.67 µs。

| 指標 | `v4_pr` | `v4_pk` | `v4_fr` | `v4_fk` |
|---|---:|---:|---:|---:|
| GPU 延遲（µs） | 2268.73 | 1389.98 | 2284.40 | 1430.83 |
| Registers / thread | 33 | 80 | 34 | 98 |
| 理論 occupancy | 100% | 75% | 100% | 50% |
| 實測 occupancy | 98.40% | 73.41% | 98.68% | 49.05% |
| DRAM 讀取（MiB） | 516.41 | 259.53 | 517.67 | 261.01 |
| DRAM 寫入（MiB） | 127.61 | 127.51 | 127.55 | 127.42 |
| L2 read hit rate | 19.28% | 36.02% | 12.02% | 18.84% |
| DRAM 吞吐量（GB/s） | 298.25 | 293.73 | 297.47 | 287.73 |

**保留 Z 的代價是什麼？** fr → fk 每個 thread 多用 64 個 registers，理論 occupancy 減半。但 DRAM 讀取也減少約一半，寫入量幾乎相同，最終加速 **1.597×**。

**為什麼指令變少，時間卻沒縮短？** pk → fk 每 32 個輸出的 warp 級 global load 指令由 3 降到 0.75，兩版的 DRAM 讀取量仍接近。此尺寸 pk 在九輪都較快，延遲比 fk 低約 2.9%，差距小於本次採用的 3% 描述性門檻。

## 5. 測試狀態與量測方式

- **正確性**　V0 full 通過 845/845，包含 7 個 V4 各 65 例。另通過 931 項對齊、邊界與特殊輸入測試。沿用 `ε = 1e-6`、`atol = 1e-5`、`rtol = 1e-4`。
- **Benchmark**　同一台 GTX 1660 SUPER，CUDA 13.5、Release、`sm_75`。13 個版本輪替順序，42 組尺寸各跑 9 輪。固定 seed 2026，先 warm-up 20 次，每個 trial 以 CUDA events 量 100 次完整運算的平均時間。每輪取 7 個 trial 的中位數，再取 9 輪中位數。
- **Profiling**　7 個 V4 和固定配置 `v3b256` 各測 9 組，共 72 份報告。實測指令數符合預期，未觀察到 register spilling 或 local memory 存取。Benchmark 重用常駐輸入，profiling 使用 kernel replay 與 cache control，報告中的 speedup 一律採用 benchmark 延遲。
- **尚未完成**　Compute Sanitizer 無法初始化 Windows WDDM debugger 介面，`memcheck.status` 為 `UNAVAILABLE`。數值及保護區測試無法排除所有越界讀取。

## 6. 組員如何接手？

程式都在 `/home/ppl_project/v4/`。`v4.cu`、`v4.hpp` 負責 kernel 和 dispatch，`v4_adapter.cu` 註冊 7 個 V4 與 6 個 baseline。V3 原有 policy 保持不變。執行時請指定完整名稱，例如 `v4_fk`。

### 直接取用正式資料

下列位置都以 `/home/ppl_project/v4/results/gtx1660s-02/` 為起點。

| 需要的資料 | 檔案 |
|---|---|
| 18 張圖的離線索引 | `figures/index.html`，請保留同目錄 SVG |
| 投影片建議用圖 | `figures/keep_float4.svg`、`figures/vector_keep.svg`、`figures/traffic.svg` |
| 各尺寸延遲、跨版本加速比 | `summary/latency.csv`、`summary/baselines.csv` |
| 各項改動的配對結果與幾何平均 | `summary/contrasts.csv`、`summary/geomeans.csv` |
| 硬體指標、編譯器資源用量 | `summary/profiling.csv`、`compiler/kernels.csv` |
| 正確性與 memcheck 紀錄 | `summary/verification.csv`、`correctness/memcheck.log` |

### 只重算摘要和圖表

以下指令不需要 GPU，會重新產生衍生表格與圖表，保留原始量測資料。

```bash
cd /home/ppl_project/v4
./analyze.sh gtx1660s-02
```

### 從頭重跑實驗

先確認實驗室 GPU 空閒，使用新的 tag 保留正式資料。腳本會先驗證與檢查 SASS，完成 benchmark 後才開始 profiling。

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
