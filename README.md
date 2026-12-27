<h1 align="center">CUDA-Based Residual-RMSNorm<br>Kernel Fusion and Performance Analysis</h1>

<p align="center"><strong>Parallel Programming Final Project · Team 35</strong></p>

<p align="center">
  <a href="https://docs.google.com/presentation/d/1hvGOXa6Bjn-gKMqtsWQ17JTJf3gYYKbRGenL7iERPxI/edit?slide=id.h174f8f4e188f6806_4_18#slide=id.h174f8f4e188f6806_4_18">期末報告簡報</a> ·
  <a href="./v0_float/results/speedup_vs_cpu_all.csv">各版本實測數據</a> ·
  <a href="./v3/results/v3-mapping-heatmap.svg">平行化配置熱圖</a> ·
  <a href="./v4/RESULTS.md">V4 效能分析</a>
</p>

我們用 CUDA 實作 Transformer 中相鄰的兩個運算，先做 residual addition，再做 RMSNorm。實驗分別量測三種優化能省下多少時間，包括合併 kernel、調整執行緒分工，以及將中間值保留在暫存器。

在 GTX 1660 SUPER 上，**合併 kernel 讓 42 組輸入的延遲都下降了**。在最大測試尺寸（2,048 × 16,384）下，V1 需要 2.90 ms，V4 只需 1.39 ms，**加速達 2.08×**。

## 組員與分工

| 組員 | 負責版本 | 主要工作 |
|---|---|---|
| 羅宣祐 Hsuan-Yu Lo | [V0](./v0/) | 建置實驗環境，實作 CPU 參考版本、逐元素驗證與共用計時框架。 |
| 李東諺 Tung-Yen Lee | [V1](./v1/v1.cu)、[V2](./v2/v2.cu) | 實作分離與融合的 CUDA kernels，量測 kernel fusion 的效益。 |
| 許哲瑋 Che-Wei Hsu | [V3](./v3/v3.cu) | 比較 warp 與 block 的分工方式，實作依輸入形狀選擇 kernel 的 dispatcher。 |
| 温揚 Yang Wen | [V4](./v4/v4.cu) | 比較暫存器重用與 `float4` 存取，分析 DRAM 流量和 occupancy。 |

## 專案架構

每筆輸入包含兩個 `N × H` 的 FP32 矩陣 X、R，以及長度為 H 的權重向量 γ。**N 是 token 數，H 是每個 token 的特徵數**。各列可以獨立計算，但同一列的 H 個元素要先加總平方，才能共用同一個縮放係數。

$$
Z_{ij}=X_{ij}+R_{ij},\qquad
Y_{ij}=\frac{\gamma_j Z_{ij}}{\sqrt{\frac{1}{H}\sum_{k=1}^{H} Z_{ik}^{2}+\varepsilon}},\qquad \varepsilon=10^{-6}
$$

```text
Parallel-Programming_final_project/
├── v0/        CPU 參考答案、測試資料、驗證器與 CUDA 計時框架
├── v0_float/  單執行緒 FP32 CPU 效能基準
├── v1/        分兩個 kernel 執行，將中間矩陣 Z 寫入全域記憶體
├── v2/        融合為一個 kernel，輸出前重新計算 Z
├── v3/        比較 warp-per-row、block-per-row，依 N 和 H 選擇配置
└── v4/        固定每列 256 個 threads，分別測試保留 Z 與向量化存取
```

[V0](./v0/README.md) 使用 double 累加平方和，提供 GPU 各版本共同的正確性標準。[v0_float](./v0_float/v0_float.cpp) 使用 FP32，供 CPU 與 GPU 比較執行時間。V3 的 [dispatcher](./v3/v3_policy.inc) 從五種執行緒配置中挑選一種，V4 則固定配置，單獨量測資料重用與存取寬度的影響。

## 實驗結果

同樣處理 2,048 個 token，改變每列的特徵數，最快的實作也跟著改變。下表為 GPU 執行時間，單位為 μs，粗體標出每列最低值。

| 輸入形狀 N × H | V1 分離 | V2 融合 | V3 Dispatcher | V4 Packed scalar 保留 Z | V4 float4 保留 Z |
|---|---:|---:|---:|---:|---:|
| 2,048 × 128 | 49.42 | 37.62 | **16.16** | 26.19 | 25.08 |
| 2,048 × 16,384 | 2,897.24 | 2,346.46 | 2,320.67 | **1,389.98** | 1,430.83 |

- **[Kernel fusion](./v2/results/speedup_final.csv)**　V2 比 V1 少啟動一次 kernel，也省去中間矩陣 Z 的寫回。42 組輸入的加速比介於 **1.06× 至 2.00×**。
- **[執行緒分工](./v3/results/heldout-eval.csv)**　在 25 組未參與校正的輸入上，V3 dispatcher 的延遲比各組最快的候選配置平均高 **1.3%**。固定使用每個 block 256 個 threads 時，平均高 **9.9%**。
- **[暫存器重用](./v4/results/gtx1660s-02/summary/geomeans.csv)**　在 6 組大型輸入（N ≥ 512、H ≥ 4,096）上，固定使用 packed scalar 時，保留 Z 的幾何平均加速比為 **1.61×**。同樣保留 Z，將 packed scalar 改成 `float4` 的加速比為 **1.01×**。主要收益來自省去第二次讀取 X 和 R。

### 測試環境與方法

測試平台為 NVIDIA GeForce GTX 1660 SUPER（6 GB、22 SM）、Windows 11 + WSL 2、CUDA 13.5。各 GPU 版本先與 V0 逐元素比對，測試涵蓋 42 組常規尺寸與 23 組邊界案例。

計時時輸入已在 GPU 上，CUDA events 涵蓋完整運算，V1 包含兩個 kernel。每個尺寸取 9 次量測的中位數，不含記憶體配置及 CPU 與 GPU 間的資料傳輸。另以 Nsight Compute 分析[記憶體流量與 occupancy](./v4/results/gtx1660s-02/summary/profiling.csv)。

<details>
<summary><strong>建置與快速驗證</strong></summary>

以下指令從專案根目錄執行，需具備支援 CUDA 的 NVIDIA GPU、CUDA Toolkit、C++17 編譯器、CMake 3.24 以上、Ninja 與 Python 3。專案的建置腳本預設使用 `/usr/local/cuda-13.5/bin/nvcc` 和 `sm_75`，其他環境請先調整 [build.sh](./v4/build.sh)。

```bash
bash v4/build.sh
./v4/build/ppl_bench --list
./v4/build/ppl_bench --impl v1,v2,v3,v4_pk,v4_fk --suite quick
```

整合版使用 [V0 的 CMake 專案](./v0/CMakeLists.txt) 和 [V4 的註冊表](./v4/v4_adapter.cu) 建置。將 `quick` 換成 `full` 可執行完整的 65 個驗證案例。

[共用測試框架](./v0/README.md) · [正確性驗證](./v0/VERIFICATION.md) · [效能量測與分析步驟](./v4/README.md)

</details>
