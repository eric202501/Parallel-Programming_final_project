---
title: 平行程式ppl-project

---

# PPL 專案：環境架設與 V0 工作紀錄、交接說明

- **專案名稱：** CUDA-Based Residual-RMSNorm Kernel Fusion and Performance Analysis
- 環境、V0、正確性驗證與共用測試／計時程式

目前已經整理成大家能遠端使用的 CUDA 開發環境

V0 用 CPU 算出參考答案。

B、C、D 寫好 GPU kernel 後，把程式接進共用介面，就能用同一套資料檢查答案，再比較速度。

```text
產生同一份測試資料 X、R、gamma
                  ↓
       ┌──────────┴──────────┐
       ↓                     ↓
  CPU V0 算參考答案      組員的 GPU kernel 計算
       └──────────┬──────────┘
                  ↓
          比對每一個輸出元素
                  ↓
  答案正確：測量速度，輸出結果
  答案錯誤：指出錯誤，不採用這次計時
```

| 項目 | 狀態與用途 |
|---|---|
| WSL／CUDA 環境 | 已建立，可在 Ubuntu 裡編譯並使用 GPU |
| 遠端連線 | 已啟用 Tailscale SSH，可透過指定帳號登入 |
| 共用資料夾 | `/home/ppl_project`，組員透過 `ppl` 群組共用 |
| V0 CPU reference | 使用 double 精度累加 |
| 測試資料與 validator | 包含固定 seed、65 個測試案例、逐元素檢查 |
| 計時與報告 | 提供 GPU／host 計時、CSV 和環境紀錄 |
| 組員接入介面 | 提供函式介面與註冊範例 |
| V1–V4 | 由各自實作，再接到這套框架驗證 |
## 連線



1. 到 [Tailscale 官方下載頁](https://tailscale.com/download) 安裝對應作業系統的版本。
2. 使用自己的身分接受邀請，並以同一身分登入 Tailscale App。
3. 確認選到實驗室的 tailnet。
4. 在自己的電腦開終端機，輸入 SSH 指令

```bash
ssh max910329@100.72.148.92
ssh iandy@100.72.148.92
ssh jasper@100.72.148.92
```
不用密碼 應該就可以連到了 home有個ppl_project的資料夾

- `nvidia-smi` 看得到顯卡裝置。
- `nvcc --version` 看得到 CUDA 編譯器版本。



## 4. V0



```bash
cd /home/ppl_project/v0
./build/ppl_bench --list
./build/ppl_bench --impl v0 --suite quick \
  --csv "results/$(whoami)/v0-quick.csv"
```

這段指令的意思：

| 部分 | 意思 |
|---|---|
| `./build/ppl_bench` | 執行已編譯好的共用測試程式 |
| `--list` | 列出這個執行檔有接入哪些版本 |
| `--impl v0` | 選 CPU 參考版本 |
| `--suite quick` | 先跑 10 個代表性案例 |
| `--csv ...` | 把結果寫成 CSV |
| `$(whoami)` | 自動換成目前帳號，讓不同人的報告分開存 |

**看到 `REFERENCE` 是正常的。** 它表示 CPU 已算出參考答案，不代表測過 V1 或 V2。交付時的預設執行檔只有 V0；要測組員的版本，需要先接入並重新編譯。

報告存放位置例如：

```text
/home/ppl_project/v0/results/iandy/v0-quick.csv
```

同一路徑再次輸出會覆蓋舊報告。正式實驗請在檔名加上版本、設定或日期，避免把之前的結果蓋掉。

## 5. 環境架設紀錄：做了哪些事、為什麼這樣做？



| 處理項目 | 當時情況與處理結果 |
|---|---|
| 確認機器規格 | 查看 Windows、WSL、RAM、儲存空間與 GPU；確認已有 Ubuntu WSL 2 |
| 更新 NVIDIA 驅動 | 原本回報 466.50，更新後 Windows 顯示 621.14；WSL 也能看到 GPU |
| 評估直接外網 SSH | 桌機是區網位址；路由器 HTTP 埠有回應 TCP 連線，但網頁回傳空內容，無法進入設定。未建立可用的公開 SSH 路徑 |
| 改用 Tailscale | 避開當時無法處理的路由器轉發設定，讓組員透過私人網路連線 |
| 設定 Tailscale SSH | 在 WSL Ubuntu 內啟用，使用 Tailscale 身分驗證登入 |
| 建立組員帳號 | 建立 `max910329`、`iandy`、`jasper`，停用密碼登入，加入 `ppl` 群組 |
| 設定共用目錄 | 在 `/home/ppl_project` 設定 ACL，讓組員能修改專案檔案，而不用給所有人 sudo |
| 安裝開發工具 | 安裝 C++、CUDA Toolkit、CMake、Ninja、Nsight Compute 等工具，設定 CUDA 的 PATH |
| 排除 profiling 問題 | 先遇到效能計數器權限問題，再遇到 profiling 初始化錯誤；調整 Windows NVIDIA 控制面板設定並重開機後，實際擷取成功 |
| 完成 V0 與測試 | 編譯 CPU reference、測試框架及測試用 GPU kernel，完成正確性、計時、錯誤偵測與 profiling 驗證 |
| 修復檔案共用權限 | 檔案傳輸曾縮小 ACL mask，造成群組不能寫入；已恢復 `ppl` 的共用寫入權限 |
| 整理交接資料 | 保留實驗室版本，以及 Mac 上可閱讀的原始碼、報告副本 |

### 目前記錄的軟硬體

以下是架設及驗證時記錄的版本，目的在於重現實驗。組員不需要重新安裝，也不必各自更新成最新版。

| 項目 | 記錄版本／規格 | 作用 |
|---|---|---|
| Windows | Windows 11 家用版，build 26200 | 執行 WSL 與顯示卡驅動 |
| 主機記憶體 | 約 16 GB | CPU 記憶體；WSL 可用量另外受設定限制 |
| GPU | GTX 1660 SUPER，6 GB，22 個 SM，compute capability 7.5 | 執行 CUDA kernel |
| Windows NVIDIA 驅動 | 621.14 | 讓 Windows／WSL 使用 GPU |
| Linux | Ubuntu 26.04.1 LTS，WSL 2 | 大家實際使用的開發環境 |
| g++ | 15.2.0 | 編譯 CPU C++ 程式 |
| CUDA Toolkit／nvcc | 13.5.37 | 編譯 CUDA 程式，提供 GPU 記憶體操作與計時 API |
| CMake／Ninja | 4.2.3／1.13.2 | 整理編譯設定並執行編譯 |
| CTest | 隨 CMake 提供 | 一次執行自動測試 |
| Python | 3.14.4，只使用標準函式庫 | 啟動整合測試並檢查結果 |
| Nsight Compute | 2026.4.0 | 分析 kernel 的記憶體流量、暫存器與 occupancy 等資訊 |
| Git | 已安裝 | 版本管理工具；這次交付沒有建立遠端 Git 儲存庫 |
| Tailscale | 實驗室與連線端使用 | 提供遠端連線與身分驗證 |

工具的固定位置：

```text
CUDA 編譯器：/usr/local/cuda-13.5/bin/nvcc
Nsight Compute：/opt/nvidia/nsight-compute/2026.4.0/ncu
GPU 狀態工具：/usr/lib/wsl/lib/nvidia-smi
CUDA PATH 設定：/etc/profile.d/cuda.sh
```

本專案目前不依賴 PyTorch、NumPy、Triton 或 cuDNN，也不需要額外安裝 pip 套件。一般驗證和計時不需要開 Nsight；只有要分析「為什麼某個 kernel 快或慢」時才另外使用它。

2026/11/17 的檢查確認了 Ubuntu 版本、工具路徑、Tailscale IP、服務狀態、Tailscale SSH、帳號群組與 ACL。後面列出的數值測試結果是 2026/11/14 的實測紀錄，沒有因為改寫文件而重跑。


## V0 程式

### 7.1 用 CPU 算參考答案

這個專案計算的是 residual addition 加上 RMSNorm。輸入 `X`、`R` 是 `N × H` 的矩陣，`gamma` 是長度 `H` 的向量。

可以先用三個步驟理解：

1. 把 `X` 和 `R` 對應位置相加，得到 `Z`。
2. 每一列計算平方平均，加上 `epsilon` 後取平方根的倒數。
3. 將 `Z` 乘上該列的縮放值，再乘上對應的 `gamma`，得到 `Y`。

```text
Z[i,j]     = float32(X[i,j] + R[i,j])
scale[i]   = 1 / sqrt(sum_j(double(Z[i,j]) * double(Z[i,j])) / H + epsilon)
Y_ref[i,j] = double(gamma[j]) * double(Z[i,j]) * scale[i]
```

所有輸入是連續、row-major 的 FP32 資料，`N`、`H` 必須大於零。V0 使用循序 C++17，不做平行 reduction；相加先保留 FP32 的捨入行為，累加、正規化與參考輸出則使用 double，減少參考答案本身的累加誤差。

目前正式介面只輸出 `Y`，不另外回傳更新後的 residual。

### 7.2 固定測試資料，讓大家公平比較

預設 seed 是 `2026`，使用 `std::mt19937` 產生資料。同樣的 `N`、`H`、資料模式與 seed 會得到相同資料，不會因為測試順序不同就改變輸入。

| 測試集合 | 案例數 | 什麼時候用 |
|---|---:|---|
| `quick` | 10 | 剛編譯完，先快速檢查基本流程 |
| `sweep` | 42 | 文件指定的矩陣大小，用來做主要效能比較 |
| `edge` | 23 | 不規則寬度、特殊數值與邊界處理 |
| `full` | 65 | `sweep` 加 `edge`；正式計時前先通過這個 |

`sweep` 的組合是：

```text
N = 1, 8, 32, 128, 512, 2048
H = 128, 256, 768, 1024, 4096, 8192, 16384
```

資料模式包括一般亂數、全零、完全相消、接近相消、固定數值，以及不同量級的數值。這些案例用來抓只在特殊輸入或尾端處理才出現的錯誤。

每次只把一個案例放入記憶體。資料與 CPU 答案是在記憶體中產生的；輸出的 CSV 是測試摘要，不會把所有矩陣數值完整存進檔案。

### 7.3 檢查每一個 GPU 輸出

驗證規則按照原始文件：

```text
epsilon = 1e-6f

每個元素都必須符合：
abs(Y_gpu - Y_ref) <= 1e-5 + 1e-4 * abs(Y_ref)
```

`epsilon` 是計算公式的一部分；`1e-5` 和 `1e-4` 是允許的數值誤差。浮點數計算順序不同會有微小差異，因此不要求 GPU 和 CPU 每個 bit 都相同，但不能為了讓錯誤版本過關就任意放寬容許值。

檢查程式也會：

- 在執行前把輸出填成 NaN，抓出沒有被 kernel 寫到的位置。
- 拒絕 NaN 或 infinity 等非有限輸出。
- 確認 `X`、`R`、`gamma` 沒有被改動。
- 顯示錯誤數量、最大絕對誤差、最大容許誤差比例，以及第一個錯誤的列／欄。
- 在計時後再檢查一次；如果結果變錯，不輸出可採用的計時結果。

這些檢查不能取代專門的 GPU 記憶體越界檢查工具，但能抓到常見的計算及介面錯誤。

### 7.4 正確後再計時

| 測量 | 意思 |
|---|---|
| GPU event time | 用 CUDA events 測量同一個 stream 上完整操作的經過時間；V1 包含兩個 kernel |
| Host + sync time | CPU 發出操作、檢查 launch 錯誤，直到等待 GPU 完成的時間 |

預設先暖機 20 次，再做 7 輪測量，每輪重複 100 次，計算每次操作的平均時間，最後對這些輪次平均值統計中位數、p25、p75、最小與最大值。p25／p75 可以用來觀察波動。

記憶體配置、CPU 與 GPU 資料傳輸、參考答案產生和驗證不計入這兩種時間。輸入保留在 GPU 上重複使用，沒有每次清快取，也沒有固定 GPU 時脈。非常短的 kernel 可能讓 GPU event 時間包含 CPU 提交工作不及所產生的間隔，因此它是 stream 經過時間，並非 profiler 裡各 kernel 時間的單純加總。

Nsight profiling 另外執行，避免分析工具本身的額外負擔混入正式計時。


## 8. 組員如何編譯、接入 kernel、做實驗？

以下先假設你負責 **V1**，帶你從自己的程式接到共用測試工具。**全部終端機指令都在 SSH 登入後的實驗室 Ubuntu 執行。**

你要做的事情是：**寫好兩個 GPU kernel，再用 `launch_v1` 把它們串起來。** 測試資料、GPU 記憶體配置、CPU 參考答案、驗證與計時，都由 V0 框架處理。

### 8.1 第一步：進入自己的資料夾

`v1`～`v4` 已經建立好了。負責 V1 的人先執行：

```bash
cd /home/ppl_project/v1
```

用你習慣的編輯器建立或編輯這個檔案：

```text
/home/ppl_project/v1/v1.cu
```

後面的指令都在 `v1` 資料夾執行，不需要切換到 `v0`。每一步成功後再進行下一步；若編譯失敗，先處理錯誤，不要繼續執行舊的測試執行檔。

### 8.2 第二步：在 `v1.cu` 寫好兩個 kernel

V1 分成兩個運算：

```text
第一個 kernel：X + R → Z
第二個 kernel：對 Z 做 RMSNorm，再乘 gamma → Y
```

在 `v1.cu` 的開頭加入：

```cpp
#include "ppl/gpu.hpp"
```

例如，你的兩個 kernel 可以使用下面的名稱和參數：

```cpp
__global__ void add_kernel(
    const float* x,
    const float* residual,
    float* z,
    std::size_t count
);

__global__ void rmsnorm_kernel(
    const float* z,
    const float* gamma,
    float* y,
    std::size_t h,
    float epsilon
);
```

**上面只是函式宣告，不是完成的 kernel。兩個函式的計算內容要由你實作。**

這個例子的配置約定如下：

- `add_kernel`：每個 thread 處理一個元素，並檢查索引是否小於 `count`。
- `rmsnorm_kernel`：每個 block 處理一列，透過 `blockIdx.x` 取得列編號，該列有 `h` 個元素。
- 下一步會用每個 block 256 個 threads 啟動它們；RMSNorm 的 reduction 與尾端處理必須支援這個配置。

如果你已經寫好 kernel，可以沿用自己的名稱和參數。下一步的呼叫方式配合你的實作調整即可，不必為了框架重寫演算法。

### 8.3 第三步：加上 `launch_v1`，讓測試程式呼叫你

在 `v1.cu` 的兩個 kernel 後面加上以下函式。這個函式的**名稱、參數和型別要保留**，因為共用工具會依這個介面呼叫它。

```cpp
void launch_v1(
    const float* x,
    const float* residual,
    const float* gamma,
    float* y,
    void* workspace,
    ppl::Shape shape,
    float epsilon,
    cudaStream_t stream
) {
    // V0 已配置好暫存空間，拿來放 Z。
    float* z = static_cast<float*>(workspace);

    const std::size_t count = shape.n * shape.h;
    const unsigned threads = 256;
    const unsigned blocks =
        static_cast<unsigned>((count + threads - 1) / threads);

    // 第一步：Z = X + R。
    add_kernel<<<blocks, threads, 0, stream>>>(
        x, residual, z, count
    );

    // 第二步：Y = RMSNorm(Z) * gamma。
    // 此範例假設一個 block 處理一列。
    rmsnorm_kernel<<<static_cast<unsigned>(shape.n), threads, 0, stream>>>(
        z, gamma, y, shape.h, epsilon
    );
}
```

上面兩次 kernel 呼叫的名稱、參數與執行配置，要和你第二步寫的 kernel 一致。範例的第三個 launch 參數是 `0`，表示沒有配置額外的動態 shared memory；如果你的 kernel 使用 `extern __shared__`，這個位置要改成它需要的位元組數。

這些參數可以這樣理解：

| 參數 | 誰準備、你怎麼使用 |
|---|---|
| `x`、`residual`、`gamma` | 框架已放在 GPU，直接傳給 kernel 讀取，不要修改 |
| `y` | 框架已配置的 GPU 輸出空間，你的 kernel 每次都要完整寫入 |
| `workspace` | 框架替 V1 配置的暫存空間，用來放 Z，大小是 `N * H * sizeof(float)` |
| `shape.n`、`shape.h` | N、H，也就是列數與每列長度 |
| `epsilon` | RMSNorm 公式的穩定項，直接使用傳入值 |
| `stream` | 兩個 kernel 都要使用的 CUDA stream；同一 stream 會維持操作順序 |

整個流程就是：

```text
測試程式呼叫 launch_v1
    → launch_v1 啟動 add_kernel
    → launch_v1 啟動 rmsnorm_kernel
    → 測試程式等待完成，再檢查 y
```

你不用在 `launch_v1` 裡再做 `cudaMalloc`、`cudaMemcpy` 或 `cudaDeviceSynchronize`，也不要在這裡印訊息，這些都會干擾共同計時。`v1.cu` 不需要定義 `main()` 或 `ppl::registered_kernels()`，共用工具已經提供；如果你原本有獨立測試用的 `main()`，請留在另一份不參與本次編譯的檔案。

### 8.4 第四步：把 V1 和測試程式一起編譯

**完成前面的 kernel 與 `launch_v1` 後**，在終端機貼上：

```bash
cd /home/ppl_project/v1

cmake -S ../v0 -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
  -DPPL_KERNEL_SOURCES="/home/ppl_project/v0/examples/v1_adapter.cu;/home/ppl_project/v1/v1.cu"
```

等上一段成功後，再執行：

```bash
cmake --build build -j 4
```

這段編譯設定的意思：

| 設定 | 意思 |
|---|---|
| `-S ../v0` | 使用 V0 的共用編譯設定與測試程式 |
| `-B build` | 把編譯產物放在目前 `v1` 資料夾的 `build` |
| `v1_adapter.cu` | 已經準備好的接入範本，不用由組員重寫 |
| `v1.cu` | 你自己寫的 kernel 與 `launch_v1` |

`v1_adapter.cu` 的工作就是告訴框架：**選擇 `v1` 時，呼叫 `launch_v1`，並預先配置存放 Z 的空間。**

編譯成功後，執行檔會在：

```text
/home/ppl_project/v1/build/ppl_bench
```

如果你的 kernel 拆成多份 `.cu`，要把其他檔案也用分號加入 `PPL_KERNEL_SOURCES`，再重新執行 CMake 設定。只修改同一份 `v1.cu` 的內容時，通常不需要重跑設定。

### 8.5 第五步：確認有接進去，再檢查答案

先執行：

```bash
./build/ppl_bench --list
```

應該會看到包含：

```text
v1: Team V1 implementation
```

這表示 V1 已經註冊到執行檔。接著先跑 10 個代表性案例：

```bash
./build/ppl_bench --impl v1 --suite quick
```

通過後，再跑全部 65 個案例並保存結果：

```bash
./build/ppl_bench --impl v1 --suite full \
  --csv results/v1-correctness.csv
```

框架會自動產生資料、用 CPU V0 算答案、呼叫你的 `launch_v1`，最後比對輸出。你要確認是自己的 **`v1` 顯示 `PASS`**。如果 `FAIL` 或 `ERROR`，先看錯誤訊息與第一個出錯位置，不要直接進入正式效能測量。

要另外檢查共用框架本身，可以執行：

```bash
ctest --test-dir build --output-on-failure
```

`ctest` 是測試 CPU reference 和框架的測試案例，不能取代上面對自己 V1 執行的完整驗證。

### 8.6 第六步：全部通過後，測量速度

先和其他人確認沒有同時使用 GPU，再執行：

```bash
./build/ppl_bench --impl v1 --mode bench --suite sweep \
  --warmup 20 --repeats 100 --trials 7 \
  --csv results/v1-benchmark.csv
```

它會測量 V1 的完整操作，也就是兩個 kernel 一起算。結果都留在自己的資料夾：

```text
v1/
├── v1.cu
├── build/
│   └── ppl_bench
└── results/
    ├── v1-correctness.csv
    ├── v1-benchmark.csv
    ├── v1-benchmark.csv.trials.csv
    └── v1-benchmark.csv.meta.txt
```

同名報告會被覆蓋。要保留不同次實驗，先另存結果或修改 `--csv` 的檔名。不要把同時有其他人跑 GPU 工作時的數字直接拿來比較。

### 8.7 之後修改 `v1.cu`，需要重做哪些事？

回到 V1 資料夾並重新編譯：

```bash
cd /home/ppl_project/v1
cmake --build build -j 4
```

確認編譯成功後，再驗證：

```bash
./build/ppl_bench --impl v1 --suite full \
  --csv results/v1-correctness.csv
```

全部通過，才重新執行上一節的 benchmark。修改 kernel 之後要重新量測，不能直接沿用舊版效能結果。

### 8.8 要分析「為什麼快或慢」時，再用 Nsight

一般開發先完成前面的驗證與計時；需要看 GPU 瓶頸時，再貼下面這段：

```bash
cd /home/ppl_project/v1
mkdir -p results

/opt/nvidia/nsight-compute/2026.4.0/ncu \
  --profile-from-start off --set basic \
  -o "results/v1-128x4096-$(date +%Y%m%d-%H%M%S)" \
  ./build/ppl_bench --impl v1 --mode profile \
  --rows 128 --cols 4096
```

這次分析 N=128、H=4096，檔名附上時間以區分不同次執行。框架會先驗證、暖機，再擷取一次完整操作；V1 的兩個 kernel 都會納入。Nsight 是拿來分析原因，正式速度使用沒有開 profiler 的 benchmark 結果。

### 8.9 如果我是 V2、V3 或 V4，要改哪裡？

步驟相同，只需依自己的版本使用下表中的檔案與名稱。**各版本的 `launch_vN` 參數型別與 V1 相同，但函式裡要啟動自己的 kernel，不能直接照搬 V1 的兩個 kernel 呼叫。**

| 項目 | V1 | V2 | V3 | V4 |
|---|---|---|---|---|
| 工作資料夾 | `v1` | `v2` | `v3` | `v4` |
| 自己的原始碼 | `v1.cu` | `v2.cu` | `v3.cu` | `v4.cu` |
| 框架會呼叫的函式 | `launch_v1` | `launch_v2` | `launch_v3` | `launch_v4` |
| 已準備好的 adapter | `v1_adapter.cu` | `v2_adapter.cu` | `v3_adapter.cu` | `v4_adapter.cu` |
| 測試選項 | `--impl v1` | `--impl v2` | `--impl v3` | `--impl v4` |

例如 V2 的首次編譯設定是：

```bash
cd /home/ppl_project/v2

cmake -S ../v0 -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
  -DPPL_KERNEL_SOURCES="/home/ppl_project/v0/examples/v2_adapter.cu;/home/ppl_project/v2/v2.cu"
```

設定成功後，編譯：

```bash
cmake --build build -j 4
```

編譯成功後，驗證：

```bash
./build/ppl_bench --impl v2 --suite full \
  --csv results/v2-correctness.csv
```

V3、V4 依照表格替換資料夾、原始碼、adapter、函式與 `--impl` 名稱即可。V2～V4 的 adapter 預設不配置額外暫存空間，因此 `workspace` 是空指標；

目前每個執行檔只接入自己的 GPU 版本，所以在 V2 的執行檔裡不能直接用 `--impl v1,v2 --baseline v1`。比較速度時，先確認兩份報告的環境、測量設定、N、H、pattern、seed 與誤差標準一致，再計算：

```text
speedup = V1 的 gpu_median_us / 被比較版本的 gpu_median_us
```



## 10. 已完成的測試紀錄

以下是 **2026/11/14** 在實驗室 GTX 1660 SUPER 上的紀錄：

| 測試項目 | 結果 |
|---|---|
| CPU reference、validator 等檢查 | 41 項通過 |
| CUDA、CSV、錯誤處理等整合檢查 | 31 項通過 |
| 完整 CPU 參考資料產生 | 65 個案例完成 |
| 測試用 GPU kernel 的完整驗證 | 65／65 通過 |
| 比對輸出元素總數 | 84,378,566 個 |
| 最大測試形狀 | N=2048、H=16384 |
| 完整 GPU 測試的最大絕對誤差 | 1.19209254912e-7 |
| 最大容許誤差比例 | 0.000567478780159，通過門檻是 1 |
| Nsight 擷取 | 成功擷取測試程式的兩個 kernel |

除了正確版本，也刻意測了幾種錯誤：算錯數值、漏寫最後一個輸出、修改輸入，以及第一次正確但後面開始算錯。框架都有偵測到，並且沒有保留錯誤版本的計時作為有效結果。

CPU 參考程式也用手算案例檢查，另有一個會讓 FP32 累加遺失小數值貢獻的案例，用來確認參考計算確實使用 double 累加。

測試用 GPU 版本使用循序 double 運算，再接一個 copy kernel。目的在驗


## 9. 結果檔案怎麼看？

指定 `--csv results/run.csv` 時，會得到三份檔案：

| 檔案 | 內容與用途 |
|---|---|
| `run.csv` | 每個案例／版本的正確性與計時摘要，可用試算表開啟 |
| `run.csv.trials.csv` | 每一輪 GPU／host 測量的平均時間，方便追查波動 |
| `run.csv.meta.txt` | 硬體、CUDA、編譯器、參數、指令、時間與測量條件 |

| 狀態／欄位 | 意思 |
|---|---|
| `REFERENCE` | CPU 參考答案已產生，沒有驗證 GPU |
| `PASS` | 該次 GPU 輸出全部符合誤差要求 |
| `FAIL` | 有數值不符合，查看第一個錯誤的位置 |
| `ERROR` | 執行或介面有問題，查看錯誤訊息 |
| `max_abs_error` | 所有輸出中最大的絕對誤差 |
| `max_tolerance_ratio` | 誤差除以容許值的最大比例；不超過 1 才通過 |
| `gpu_median_us` | GPU 計時的中位數，單位為微秒 |
| 空白的計時欄位 | 沒有測量或結果不被採用，不是 0 微秒 |

錯誤列／欄從 0 開始編號。程式結束碼為：`0` 成功、`1` 數值錯誤、`2` 使用方式或執行錯誤、`77` 沒有可用 GPU。CTest 若因為沒有 GPU 而跳過測試，不能當成 GPU 驗證已通過。

## 10. 已完成的測試紀錄

以下是 **2026/11/14** 在實驗室 GTX 1660 SUPER 上的紀錄：

| 測試項目 | 結果 |
|---|---|
| CPU reference、validator 等檢查 | 41 項通過 |
| CUDA、CSV、錯誤處理等整合檢查 | 31 項通過 |
| 完整 CPU 參考資料產生 | 65 個案例完成 |
| 測試用 GPU kernel 的完整驗證 | 65／65 通過 |
| 比對輸出元素總數 | 84,378,566 個 |
| 最大測試形狀 | N=2048、H=16384 |
| 完整 GPU 測試的最大絕對誤差 | 1.19209254912e-7 |
| 最大容許誤差比例 | 0.000567478780159，通過門檻是 1 |
| Nsight 擷取 | 成功擷取測試程式的兩個 kernel |



## 11. 程式檔案在哪裡？要改哪個？

| 檔案 | 主要內容 |
|---|---|
| `src/core.cpp`、`include/ppl/core.hpp` | 產生資料、CPU 參考答案、驗證與統計 |
| `src/gpu.cu`、`include/ppl/gpu.hpp` | GPU 介面、記憶體、驗證、計時與 profiling |
| `src/main.cpp` | 命令列選項、測試流程、終端機與報告輸出 |
| `src/registry.cpp` | 預設空的 GPU 版本清單 |
| `examples/team_adapter.cu` | 組員接入 kernel 的範例 |
| `tests/core_tests.cpp` | CPU／validator 的自動測試 |
| `tests/fixture_adapter.cu` | 正確與故意算錯的 GPU 測試 kernel |
| `tests/integration.py` | 從執行程式到檢查報告的整合測試 |
| `CMakeLists.txt` | 編譯與 CTest 設定 |
| `QUICKSTART.md` | 簡短英文使用指南 |
| `README.md` | 詳細英文介面與操作說明 |
| `PROJECT_REPORT.md` | 這份中文工作紀錄與交接文件 |

通常只需要處理自己的 kernel 和 adapter，不需要為了接入版本去重寫 `core.cpp` 或 `gpu.cu`


