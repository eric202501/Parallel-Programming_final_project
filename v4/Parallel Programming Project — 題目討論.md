---
title: Parallel Programming Project — 題目討論

---

# Parallel Programming Project

> **目前共識更新（2026-11-02）：** 必做範圍已擴充為 **V0–V4**，**V5 為延伸目標（Stretch Goal，選做）**。原第 3～5 節保留早期討論紀錄；版本範圍、研究問題與必做／選做的區分，請以文末的[「目前共識補充」](#scope-update-20261102)為準。

## CUDA-Based Residual-RMSNorm Kernel Fusion and Performance Analysis

**中文：基於 CUDA 之 Residual-RMSNorm Kernel Fusion 與效能分析**

> **文件目的：** 讓三位組員了解整個 Project 的研究目標、實作內容與預計分工，並一起討論尚未確定的技術細節。
>
> 目前狀態：已決定題目方向，實作細節與研究範圍仍可調整。
>
> - Proposal Deadline：2026/10/29
> - Final Report Deadline：2026/12/28

---

# 1. 我們的 Project 在做什麼？

## 1.1 一句話介紹

我們想研究：**如何利用 CUDA，讓 Transformer 中的 Residual Addition + RMSNorm 在 GPU 上執行得更快。**

我們不需要訓練完整的 Transformer，也不是要做出一個 LLM。

而是挑選 Transformer 裡面的兩個運算，自己寫 GPU 程式，研究怎麼最佳化它們的執行效率。

## 1.2 核心想法：Kernel Fusion

先理解兩個名詞：

- **CUDA Kernel：** 一個在 GPU 上執行的函式，能讓許多 GPU Threads 分工處理資料。
- **Kernel Fusion：** 把原本分開執行的運算，合併成同一個 Kernel。

### 原本的做法（Separate Kernels）

```text
       Input X、R
            |
            v
   [Kernel 1：加法]
            |
            v
     將結果 Z 存入
     GPU Global Memory
            |
            v
   [Kernel 2：RMSNorm]
            |
            v
         Output Y
```

### 我們想嘗試的做法（Fused Kernel）

```text
       Input X、R
            |
            v
   [一個 Fused Kernel]
   ┌─────────────────┐
   │ Residual 加法   │
   │        ↓        │
   │     RMSNorm     │
   └─────────────────┘
            |
            v
         Output Y
```

**為什麼這樣可能比較快？**

因為原本的做法需要：

1. 啟動第一個 GPU Kernel。
2. 將中間結果寫到 GPU Memory。
3. 啟動第二個 GPU Kernel，再讀取中間結果。

合併後可以嘗試減少：

- **Kernel Launch Overhead：** 啟動 Kernel 的額外成本。
- **Global Memory Access：** 不必要的中間資料讀寫。

不過 Fusion 不保證一定比較快，所以我們需要實際測量效能。

**這就是本 Project 的第一個研究重點。**

---

# 2. Residual Addition 和 RMSNorm 是什麼？

## 2.1 Residual Addition

就是把兩個 Tensor 對應位置的數字相加。

例如：

```text
X = [1, 2, 3, 4]
R = [1, 1, 1, 1]

Z = X + R

Z = [2, 3, 4, 5]
```

這個運算很適合 GPU 平行化。

因為每個數字的加法彼此獨立，可以分配給不同 Threads 同時進行。

## 2.2 RMSNorm

RMSNorm（Root Mean Square Normalization）是 Transformer 常用的一種正規化運算。

它的功能是**根據一組數值的均方根（RMS），調整這組數值的尺度**。

例如前面算出的：

`Z = [2, 3, 4, 5]`

RMSNorm 大致會進行：

1. 每個數字平方。
2. 將平方結果加總並取平均。
3. 計算 RMS。
4. 每個數字除以 RMS，再乘上對應的縮放權重 gamma。

其中比較值得研究的是步驟 2：

**如何讓 GPU 上的多個 Threads 合作完成加總？**

這種將多筆資料合併成一個結果的操作叫做：

**Reduction（歸約運算）**

例如：

```text
原始資料：
[1, 4, 9, 16]

第一輪同時計算：
1 + 4 = 5
9 + 16 = 25

第二輪：
5 + 25 = 30

最後得到 Sum = 30
```

這就是 Parallel Reduction 的簡化概念。

因此 RMSNorm 除了適合研究 Kernel Fusion，也能研究不同的平行加總方法。

---

# 3. 我們實際要寫哪些程式？

預計實作四個版本。

| 版本 | 實作內容 | 目的 |
|---|---|---|
| V0 | CPU Reference | 確保答案正確 |
| V1 | Separate CUDA Kernels | GPU 效能基準 |
| V2 | Fused CUDA Kernel | 研究 Kernel Fusion |
| V3 | Optimized Fused CUDA Kernel | 進一步研究平行化最佳化 |

## V0：CPU Reference

先使用一般 C++ Sequential Code 實作 Residual Addition + RMSNorm。

這個版本不需要 CUDA。

**用途：提供正確答案，驗證 GPU 平行化計算的結果。**

## V1：Separate CUDA Kernels

自己使用 CUDA 實作兩個 Kernels：

- Kernel 1：Residual Addition。
- Kernel 2：RMSNorm。

兩個 Kernels 依序執行，中間結果透過 GPU Global Memory 傳遞。

這是我們的 **GPU Baseline**。

## V2：Fused CUDA Kernel

自己實作一個 Kernel，同時完成：

- Residual Addition。
- Parallel Reduction。
- RMSNorm。

觀察是否能透過 Kernel Fusion 減少 GPU 執行時間。

**最主要的比較是 V1 vs. V2。**

## V3：Optimized Fused CUDA Kernel

在 V2 的基礎上，再嘗試不同最佳化策略：

**方向 A：Reduction Strategy**

研究 GPU Threads 使用不同合作方式執行加總，哪種效率比較好。

例如：

- Shared Memory Reduction
- Warp Shuffle Reduction

**方向 B：Thread Block Size**

GPU Threads 會被分成多個群組（Blocks）。

例如：

- 每個 Block 128 Threads
- 每個 Block 256 Threads
- 每個 Block 512 Threads

我們可以測試不同分組方式，觀察執行效率是否改變。

以上兩個方向可以依開發進度決定研究深度。

---

# 4. 怎麼評估 Project 的成果？

老師要求的不只是完成 Parallel Code，而是進行效能實驗與分析。

因此我們需要回答幾個研究問題。

## 4.1 Research Questions

**RQ1：Kernel Fusion 是否能提升執行效率？**

比較 Separate Kernels 和 Fused Kernel 的執行時間。

**RQ2：不同的 Reduction Strategy，哪種比較有效率？**

比較不同平行加總方法對 RMSNorm 的影響。

**RQ3：不同 Thread Block Size，是否會影響 GPU 效能？**

比較 128、256、512 Threads / Block 等配置。

## 4.2 Benchmark

預計測量：

| 指標 | 意思 |
|---|---|
| Latency | 執行運算花多少時間 |
| Speedup | 最佳化後比原本快多少 |
| Memory Traffic | GPU 需要搬動多少資料 |
| Profiling Results | 分析程式慢在哪裡 |

另外也要測試不同 Input Size，因為少量資料和大量資料可能有不同的效能瓶頸。

例如：

- 小型資料：Kernel Launch Overhead 可能較重要。
- 大型資料：Memory Bandwidth、GPU 平行處理效率可能更重要。

最終希望不只得到「加速幾倍」，也能解釋**為什麼加速，或為什麼沒有加速**。

實驗前也必須先用 CPU Reference 確認各版本計算結果正確。

---

# 5. 工作分工與專題規劃

## 5.1 三人分工構想

希望三個人可以盡量同步開發，減少互相等待。

| 組員 | 主要工作 |
|---|---|
| A | CPU Reference + Separate CUDA Kernels |
| B | Fused CUDA Kernel + Reduction Optimization |
| C | Benchmark Framework + GPU Profiling |

一開始先共同決定：

- Input / Output Format
- CUDA Function Interface
- 使用的 Data Type
- 正確性驗證方法
- 統一的 Benchmark 方法

之後三個人就可以分別開發自己的部分，最後再整合。

分工尚未確定，也可以討論其他方式，確保每個人都有實質程式開發和研究貢獻。

## 5.2 預期開發順序

**第一階段：理解與準備**

- 了解 Residual Addition、RMSNorm。
- 學習基本 CUDA。
- 確認 GPU 環境。
- 訂定實作介面與研究方法。

**第二階段：完成基本版本**

- CPU Reference。
- Separate CUDA Kernels。
- Fused CUDA Kernel。
- 確認計算結果正確。

**第三階段：最佳化與實驗**

- Reduction Optimization。
- Thread Block Configuration。
- Benchmark & Profiling。
- 分析 Performance Bottleneck。

**第四階段：成果整理**

- 實驗數據與圖表。
- Final Report。
- Presentation。

## 5.3 工作量控制

**優先完成：**

- [ ] CPU Reference
- [ ] Separate CUDA Kernels
- [ ] Fused CUDA Kernel
- [ ] Correctness Testing
- [ ] Kernel Fusion Performance Evaluation

**進一步研究：**

- [ ] Reduction Strategy Comparison
- [ ] Thread Block Size Optimization
- [ ] Profiling / Memory Analysis
- [ ] 不同 Input Size 下的效能比較

如果進度允許，再增加更進階的 GPU Optimization。

---

# 6. 目前需要大家一起討論的問題

## 技術問題

- [ ] 我們三個人目前對 CUDA 熟悉多少？
- [ ] 使用哪一張 NVIDIA GPU？
- [ ] 是否具備 CUDA 開發與 Profiling 環境？
- [ ] V1 和 V2 的實作範圍是否足夠？
- [ ] Reduction Optimization 要做到多深入？

## 分工問題

- [ ] 三人分別負責哪些版本？
- [ ] 能否讓三個人同步開發？
- [ ] 如何使用 GitHub 協作？
- [ ] 要多久同步一次進度？

## Proposal 前需要決定

- [ ] 確定 Project Title。
- [ ] 確定 Research Questions。
- [ ] 確定 Proposed Approach。
- [ ] 確認與其他組題目不重複。
- [ ] 蒐集 Related Work。
- [ ] 規劃 Timetable。
- [ ] 10/29 前提交 Proposal。

---

# 7. References

- [NYCU Parallel Programming Project](https://nycu-sslab.github.io/PP-f26/project/)
- [RMSNorm Paper](https://arxiv.org/abs/1910.07467)
- [PyTorch RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html)
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [NVIDIA CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [NVIDIA Nsight Compute](https://docs.nvidia.com/nsight-compute/)

---

# Meeting Notes

**日期：**

**參與組員：**

### 已達成共識

-

### 尚待討論

-

### 分工與 Next Actions

| Member | Task | Deadline |
|---|---|---|
| A | TBD | TBD |
| B | TBD | TBD |
| C | TBD | TBD |


---

<a id="scope-update-20261102"></a>

# 目前共識補充（2026-11-02）

本節補充後續討論確認的研究範圍，保留上方原有文字作為早期討論紀錄。原第 3 節「預計實作四個版本」及第 5.3 節「進一步研究」的分類，已由以下規劃更新：**V0–V4 為必做，V5 為選做的延伸目標。**

## 更新後的版本與範圍

| 版本 | 實作／分析內容 | 定位 |
|---|---|---|
| V0 | C++ CPU Reference，提供數值正確性驗證基準 | 必做 |
| V1 | 分開的 Residual Addition 與 RMSNorm CUDA Kernels | 必做；GPU 效能基準 |
| V2 | 基本 Fused Residual-RMSNorm Kernel，採固定 Block-per-Row 配置 | 必做；與 V1 比較融合效果 |
| V3 | Workload-Adaptive Thread Mapping，比較 Warp-per-Row、Block-per-Row 與不同 Block Size，加入依輸入形狀選擇配置的 Dispatcher | 必做；分析工作負載與執行緒分工的關係 |
| V4 | Register Pressure vs. Memory Traffic Trade-off Profiling，比較保留中間值與重新讀取輸入的策略 | 必做；分析記憶體流量與硬體資源的取捨 |
| V5 | Multi-Block Parallel Reduction | 選做；Stretch Goal |

### V3：依輸入形狀調整執行緒分工

令 N 為 token 列數（攤平 batch 與 sequence 維度），H 為 hidden dimension。Warp-per-Row 由一個 Warp 處理一列；Block-per-Row 由同一個 Block 的多個 Warps 合作處理一列。比較不同 (N, H) 與 Block Size（如 128、256、512 Threads），再由輕量的 Host-side Dispatcher 依形狀選擇配置。哪種配置較快、切換點在哪裡，都需要實驗確認。

### V4：暫存器使用量與記憶體流量的取捨

- **策略 A：保留中間值。** 計算 Z = X + R 後，將每個 Thread 負責的 Z 值保留在 Registers，待平方和 Reduction 完成後直接使用。
- **策略 B：重新讀取輸入。** Reduction 完成後，再從 Global Memory 讀取 X、R 並重算 Z，以減少長時間保留中間值所需的 Registers。
- 比較兩種策略的 Latency、Memory Traffic、Registers per Thread、Occupancy 與 Register Spilling，利用編譯器資源報告及 Nsight Compute 分析原因。
- 配合 Overleaf 目前的規劃，評估 128-bit Vectorized Memory Access（float4）；比較時將向量化效果與中間值保留策略的效果分開觀察。

目標是找出不同輸入形狀下的取捨，並非預先認定其中一種策略一定較快。

### V5：Multi-Block Reduction（選做）

當 N 很小、H 很大時，一列只使用一個 Block 可能無法充分利用 GPU。若進度允許，嘗試讓多個 Blocks 合作處理一列，使用兩階段 Reduction，分析額外 Kernel Launch 與跨 Block 中間資料讀寫的成本是否能被增加的平行度抵銷。**V5 不列入必做完成條件。**

## 研究問題與評估補充

在原有 Fusion、Reduction 與 Block Size 問題的基礎上，補充：

1. Fusion 在哪些 (N, H) 下能降低延遲，在哪些情況下效益有限或變慢？
2. Warp-per-Row 與 Block-per-Row 的適用範圍為何？依形狀選擇配置的 Dispatcher，相較固定配置能帶來多少效益與額外成本？
3. 保留中間值與重新讀取輸入，在不同 H 與執行緒配置下如何影響記憶體流量、暫存器使用量與延遲？
4. 若實作 V5，多 Block 合作的平行度收益何時足以抵銷額外成本？（選做）

各版本先驗證數值正確性，再測量效能；比較時維持一致的運算、資料型別、輸出需求與計時條件。以 (N, H) 的延遲圖、配置選擇 Heatmap 與 Profiling 結果解釋效能差異。結論限於此運算的效能，完整 Transformer 的加速仍需另外整合與測量。

## 工作量規劃補充

- **必做：** V0–V4、正確性驗證、Fusion 比較、Thread Mapping／Block Size 比較、依形狀選配置、暫存器與記憶體取捨分析，以及不同輸入形狀的 Benchmark／Profiling。
- **選做：** V5 Multi-Block Reduction；完成必做項目後依進度安排。
- 先完成 V0–V2，再進行 V3、V4 與結果分析。原有組員分工表保留，V3／V4 的具體負責人與時程另由組員確認。


建議沿用 **A 負責共用驗證、B 負責 V1–V2、C 負責 V3、你（D）負責 V4**。每個人都交付自己的程式、測試結果、圖表和報告段落。B 交出穩定的 V2 後，再協助你做 `float4`，讓工作量在不同階段比較平均。

## 工作分工

### A 負責 V0、正確性驗證與共用測試框架

- **實作 V0 CPU reference。** 用 C++17 實作 residual addition + RMSNorm，平方和用 double 累加。依 proposal 統一輸入為連續的 row-major FP32，輸出為 \(Y\)。
- **建立 validator。** 逐元素依 \(|Y-Y_{\rm ref}|\le 10^{-5}+10^{-4}|Y_{\rm ref}|\) 驗證，測試一般尺寸、不規則尺寸、全零輸入和 \(X+R\) 接近零的案例。
- **建立共用 benchmark。** 讓大家能指定版本、\(N,H\) 和亂數種子。統一 warm-up、重複次數、計時範圍與 CSV 格式。各模組主責者用這套工具執行自己的實驗。

**交付成果**是 CPU reference、共用測試與計時指令，以及全組可重現的輸入產生方式。

### B 負責 V1、V2 與 fusion 的基準比較

- **實作 V1 分離版。** 第一個 kernel 計算 $(Z=X+R)$，第二個 kernel 讀取 \(Z\) 並完成 RMSNorm。
- **實作 V2 基本融合版。** 從 proposal 的每列一個 block、每 block 256 threads 起步。讓 V1 的 RMSNorm 與 V2 使用可比較的 reduction 策略，方便解讀融合帶來的差異。
- **完成 V1 與 V2 的比較。** V1 的 GPU 計時包含兩個 kernels。兩版使用相同輸入、輸出規格及計時範圍。
- **交接穩定的 V2。** 提供通過共用測試的 commit、執行指令，以及現有的中間值重用方式。交接後協助 D 處理 `float4` 的載入、對齊與邊界測試。

**交付成果**是可重跑的 V1／V2、fusion 的延遲與加速比圖，以及 C、D 可以接著開發的基準版本。

### C 負責 V3、執行緒配置比較與 dispatcher

- **實作 warp-per-row 與 block-per-row。** V2 整合前可以先做 reduction 原型。整合後，固定記憶體策略，比較兩種 mapping 和 proposal 中的 block 大小。
- **建立依輸入尺寸選擇配置的規則。** 用一組 $(N,H)$ 校準，定下規則後，再用另一組未參與校準的尺寸驗證。
- **衡量 dispatcher 是否值得。** 比較 dispatcher、固定配置，以及每個尺寸實測最快的候選配置。記錄選擇配置本身的成本。

**交付成果**是 V3 kernels、dispatcher、配置選擇熱圖，以及規則在哪些尺寸有效、在哪些尺寸選錯的分析。

### D（你）負責 V4、記憶體最佳化與效能分析

1. **從 B 交付的 V2 開始，先做兩個 scalar 版本。** 固定 mapping、block 大小與 reduction。第一版保留每個 thread 算出的 \(Z\)，等 reduction 完再使用。第二版在 reduction 後重讀 \(X,R\)，重新算出 \(Z\)。
2. **先驗證正確性，再量延遲。** 用 A 的 validator 跑兩版，接著在相同尺寸與條件下比較。用 `ptxas` 查看每個 thread 的 register 用量和 spill，挑代表性尺寸用 Nsight Compute 觀察 occupancy 與記憶體流量。正式延遲與 profiling 分開測，因為收集指標時可能重跑 kernel。[CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#register-pressure) · [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
3. **跟 B 一起加入 `float4`，單獨量它的效果。** 選定同一種中間值策略，再比較 scalar 與 `float4`。測試實際存取位址是否符合 16-byte 對齊，並驗證不對齊或剩餘元素的 scalar 路徑。[CUDA 向量型別對齊規格](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#built-in-vector-types)

**交付成果**是兩種中間值策略的實作與比較、`float4` 的獨立比較，以及一段用數據解釋「哪些尺寸值得保留 \(Z\)，哪些尺寸重讀更快」的分析。兩種策略沒有明顯差異，也可以如實報告。

實驗室主機另指定一位**環境主責**和一位**協助者**，確認登入、CUDA 編譯、GPU 執行與 Nsight Compute 權限。由主機聯絡人協調使用時段，四人各自驗證自己的版本能跑，正式數據統一在同一台主機量測。

第一次交接可以約定一個具體驗收點：**A、B 先讓 V0–V2 能用同一套指令跑過正確性測試。** 同時 C 做 mapping 原型，你先確認 profiling 能用並定好 V4 的比較方式。V2 交接後，C、D 就能各自接續，B 也能轉去支援向量化。