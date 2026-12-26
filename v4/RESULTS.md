# V4 實測摘要

**大型輸入的主要收益來自 register retention。** 固定四元素分組與 reduction 後，保留 Z 可達 **1.61×**，單獨改用 float4 約 **1.01×**。跨全部 42 組，`v4_fk`（float4 retention）相對 V3 dispatcher 的幾何平均為 **1.145×**，相對固定 `v3b256` 為 **1.250×**。短列仍有 V3 領先的案例。

[離線圖表](results/gtx1660s-02/figures/index.html) · [逐尺寸延遲](results/gtx1660s-02/summary/latency.csv) · [配對分布](results/gtx1660s-02/summary/contrasts.csv) · [各版比較](results/gtx1660s-02/summary/baselines.csv) · [重現步驟](README.md)

## 分開比較三個因素

每列一個 block，固定 256 threads 與兩層 shuffle reduction。表中為各尺寸的「原版時間 ÷ 改動後時間」幾何平均。大型組指 N ≥ 512 且 H ≥ 4096。

| 改動 | 對照 | 全部 42 組 | 大型 6 組 |
|---|---|---:|---:|
| 保留 Z，striped scalar | sr → sk | 1.113× | 1.477× |
| 保留 Z，packed scalar | pr → pk | 1.161× | 1.609× |
| 保留 Z，float4 | fr → fk | 1.140× | 1.609× |
| 128-bit 存取，重算 Z | pr → fr | 1.069× | 1.010× |
| 128-bit 存取，保留 Z | pk → fk | 1.050× | 1.010× |
| 完全展開，striped scalar 重算 | sr_u1 → sr | 1.069× | 1.019× |

* 每個 thread 都負責連續四個元素時，packed scalar 與 float4 的加總順序相同。直接比較 sk → fk 還包含 mapping 的影響，大型組可見 1.107×。其中 sk → pk 為 1.097×，pk → fk 為 1.010×。
* H ≤ 256 時，striped 只執行一輪。排除這些尺寸後，unrolling 在其餘 30 組平均為 1.103×。詳見[分組結果](results/gtx1660s-02/summary/geomeans.csv)。

## 最大尺寸的效能取捨

N = 2048，H = 16384。延遲來自獨立 benchmark，其餘欄位來自 [Nsight Compute](results/gtx1660s-02/summary/profiling.csv)。同尺寸 V3 延遲為 2320.67 µs。

| 版本 | 延遲 µs | Reg/thread | Occupancy 理論／實測 | DRAM 讀／寫 MiB | L2 read hit | DRAM GB/s |
|---|---:|---:|---:|---:|---:|---:|
| pr | 2268.73 | 33 | 100%／98.4% | 516.4／127.6 | 19.3% | 298.3 |
| pk | 1389.98 | 80 | 75%／73.4% | 259.5／127.5 | 36.0% | 293.7 |
| fr | 2284.40 | 34 | 100%／98.7% | 517.7／127.5 | 12.0% | 297.5 |
| fk | 1430.83 | 98 | 50%／49.0% | 261.0／127.4 | 18.8% | 287.7 |

fr → fk 使 DRAM 讀取減少約 50%，即使 occupancy 下降，仍加速 1.597×。pk → fk 每 32 個輸出所需的 warp load 指令從 3 降至 0.75，L1/TEX load sectors 從 48 降至 12，DRAM 讀取卻很接近。pk 在九輪都較快，差距約 2.9%，低於本次 3% 的描述性門檻。

## 適用範圍與驗證

* **短列**　2048 × 128 時，fr、fk 的 DRAM 讀取皆約 2.01 MiB。V3 選用 warp-per-row，耗時 16.16 µs，fk 為 25.08 µs。
* **列數少**　8 × 16384 時，striped retention 從重算版的 21.10 µs 增至 23.82 µs。兩者實測 occupancy 皆約 25%，僅有 8 個 blocks 可供 22 個 SM 排程。
* 2026-12-16 同一台 GTX 1660 SUPER，CUDA 13.5，Release sm_75。13 版輪替順序，9 輪共 4,914 筆。計時重用常駐輸入，NCU 獨立擷取並啟用 cache control。短 kernel 易受 WSL 排程影響，分組數字僅描述本次測量。
* [V0 full](results/gtx1660s-02/summary/verification.csv) 通過 845/845，含 455 筆 V4。另通過 [931 筆對齊、邊界與特殊輸入測試](results/gtx1660s-02/correctness/alignment.log)。
* [48 個特化版本](results/gtx1660s-02/compiler/kernels.csv) 的 SASS 均符合預期存取寬度。72 份 NCU 報告（7 個 V4 與 v3b256 各 9 組）實測的 global load/store 指令數均符合預測，未觀察到 spill 或 local memory 存取。
* **尚未完成 memcheck**　[Compute Sanitizer](results/gtx1660s-02/correctness/memcheck.log) 無法初始化 Windows WDDM debugger 介面。數值和保護區檢查無法排除全部越界讀取。
