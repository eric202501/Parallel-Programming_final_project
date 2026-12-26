#include "ppl/gpu.hpp"

#include <cstddef>
#include <iterator>

// V3：warp-per-row 與 block-per-row 兩種 fused kernel，加上依 (N, H) 選擇的 dispatcher。

namespace v3 {

constexpr unsigned kFullMask = 0xffffffffu;
constexpr unsigned kWarpSize = 32;

// Butterfly 加總：結束後 warp 內每個 lane 都拿到總和，不需要再 broadcast。
// 呼叫時整個 warp 的 32 個 lane 都必須在場。
__device__ __forceinline__ float warp_sum(float v) {
    for (unsigned offset = kWarpSize / 2; offset > 0; offset /= 2) {
        v += __shfl_xor_sync(kFullMask, v, offset);
    }
    return v;
}

// ---------------------------------------------------------------------------
// Warp-per-row：一個 warp 處理一列，一個 block 放 kWarps 個 warp（處理 kWarps 列）。
// Lane l 處理第 l, l+32, l+64, ... 個元素。沒有 __syncthreads()。
// ---------------------------------------------------------------------------
template <unsigned kWarps>
__global__ void __launch_bounds__(kWarps * kWarpSize)
warp_row_kernel(const float* x, const float* residual, const float* gamma,
                float* y, std::size_t n, std::size_t h, float epsilon) {
    const unsigned lane = threadIdx.x % kWarpSize;
    const unsigned warp = threadIdx.x / kWarpSize;
    const std::size_t row = static_cast<std::size_t>(blockIdx.x) * kWarps + warp;
    // 最後一個 block 可能有多出來的 warp；整個 warp 一起離開，
    // 留下來的 warp 仍然 32 個 lane 都在場，full-mask shuffle 安全。
    if (row >= n) return;

    const std::size_t offset = row * h;
    const float* xr = x + offset;
    const float* rr = residual + offset;
    float*       yr = y + offset;

    float local = 0.0f;
    for (std::size_t i = lane; i < h; i += kWarpSize) {
        float z = xr[i] + rr[i];
        local += z * z;
    }

    const float sum = warp_sum(local);
    const float scale = rsqrtf(sum / static_cast<float>(h) + epsilon);

    for (std::size_t i = lane; i < h; i += kWarpSize) {
        float z = xr[i] + rr[i];
        yr[i] = z * scale * gamma[i];
    }
}

// ---------------------------------------------------------------------------
// Block-per-row：一個 block（kThreads 個 thread）處理一列。
// 兩層 reduction：warp 內 shuffle → 各 warp 的 lane 0 寫入 shared memory →
// __syncthreads() → warp 0 合併並算 scale → __syncthreads() → 全部讀 scale。
// ---------------------------------------------------------------------------
template <unsigned kThreads>
__global__ void __launch_bounds__(kThreads)
block_row_kernel(const float* x, const float* residual, const float* gamma,
                 float* y, std::size_t h, float epsilon) {
    static_assert(kThreads % kWarpSize == 0 && kThreads <= 1024,
                  "kThreads must be a multiple of 32 and at most 1024");
    constexpr unsigned kWarps = kThreads / kWarpSize;

    __shared__ float partial[kWarps];
    __shared__ float shared_scale;

    const unsigned lane = threadIdx.x % kWarpSize;
    const unsigned warp = threadIdx.x / kWarpSize;

    const std::size_t offset = static_cast<std::size_t>(blockIdx.x) * h;
    const float* xr = x + offset;
    const float* rr = residual + offset;
    float*       yr = y + offset;

    float local = 0.0f;
    for (std::size_t i = threadIdx.x; i < h; i += kThreads) {
        float z = xr[i] + rr[i];
        local += z * z;
    }

    local = warp_sum(local);
    if (lane == 0) partial[warp] = local;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < kWarps) ? partial[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) shared_scale = rsqrtf(v / static_cast<float>(h) + epsilon);
    }
    __syncthreads();
    const float scale = shared_scale;

    for (std::size_t i = threadIdx.x; i < h; i += kThreads) {
        float z = xr[i] + rr[i];
        yr[i] = z * scale * gamma[i];
    }
}

// ---------------------------------------------------------------------------
// 對照組：與 block_row_kernel 完全相同，只是兩個迴圈都加上 #pragma unroll 1 禁止展開。
// block_row_kernel 的迴圈間隔是編譯期常數，編譯器會展開迴圈；V2 的間隔是執行時的
// blockDim.x，沒有展開。用這個版本把 V2 與 v3b256 的差距拆成兩部分：
//   V2 ÷ v3b256u1      → reduction 寫法（tree vs warp shuffle）
//   v3b256u1 ÷ v3b256  → 迴圈展開
// 只用於分析，不是 dispatcher 的候選。另外寫一個 kernel，不改動 block_row_kernel，
// 確保已量測的 v3b128／b256／b512 編譯結果不變。
// ---------------------------------------------------------------------------
template <unsigned kThreads>
__global__ void __launch_bounds__(kThreads)
block_row_kernel_no_unroll(const float* x, const float* residual, const float* gamma,
                           float* y, std::size_t h, float epsilon) {
    static_assert(kThreads % kWarpSize == 0 && kThreads <= 1024,
                  "kThreads must be a multiple of 32 and at most 1024");
    constexpr unsigned kWarps = kThreads / kWarpSize;

    __shared__ float partial[kWarps];
    __shared__ float shared_scale;

    const unsigned lane = threadIdx.x % kWarpSize;
    const unsigned warp = threadIdx.x / kWarpSize;

    const std::size_t offset = static_cast<std::size_t>(blockIdx.x) * h;
    const float* xr = x + offset;
    const float* rr = residual + offset;
    float*       yr = y + offset;

    float local = 0.0f;
#pragma unroll 1
    for (std::size_t i = threadIdx.x; i < h; i += kThreads) {
        float z = xr[i] + rr[i];
        local += z * z;
    }

    local = warp_sum(local);
    if (lane == 0) partial[warp] = local;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < kWarps) ? partial[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) shared_scale = rsqrtf(v / static_cast<float>(h) + epsilon);
    }
    __syncthreads();
    const float scale = shared_scale;

#pragma unroll 1
    for (std::size_t i = threadIdx.x; i < h; i += kThreads) {
        float z = xr[i] + rr[i];
        yr[i] = z * scale * gamma[i];
    }
}

template <unsigned kThreads>
void launch_block_row_no_unroll(const float* x, const float* residual, const float* gamma,
                                float* y, ppl::Shape shape, float epsilon, cudaStream_t stream) {
    block_row_kernel_no_unroll<kThreads><<<static_cast<unsigned>(shape.n), kThreads, 0, stream>>>(
        x, residual, gamma, y, shape.h, epsilon);
}

template <unsigned kWarps>
void launch_warp_row(const float* x, const float* residual, const float* gamma,
                     float* y, ppl::Shape shape, float epsilon, cudaStream_t stream) {
    const unsigned blocks = static_cast<unsigned>((shape.n + kWarps - 1) / kWarps);
    warp_row_kernel<kWarps><<<blocks, kWarps * kWarpSize, 0, stream>>>(
        x, residual, gamma, y, shape.n, shape.h, epsilon);
}

template <unsigned kThreads>
void launch_block_row(const float* x, const float* residual, const float* gamma,
                      float* y, ppl::Shape shape, float epsilon, cudaStream_t stream) {
    block_row_kernel<kThreads><<<static_cast<unsigned>(shape.n), kThreads, 0, stream>>>(
        x, residual, gamma, y, shape.h, epsilon);
}

// ---------------------------------------------------------------------------
// Dispatcher
// ---------------------------------------------------------------------------
enum class Config { W4, W8, B128, B256, B512 };

// 規則表 policy::kN、kH、kTable 來自 v3_policy.inc：
// calibration 量完後由 v3_analysis.py policy 產生，重新編譯後即固定。
#include "v3_policy.inc"

static_assert(std::size(policy::kTable) == std::size(policy::kN),
              "v3_policy.inc: kTable rows must match kN");

// 在 log 尺度上找最近的格點，剛好在中間時取較大的。
// 用整數比較 v*v 與相鄰兩點的乘積（幾何中點），與 v3_analysis.py 的 nearest() 相同。
template <std::size_t K>
std::size_t nearest(const std::size_t (&grid)[K], std::size_t v) {
    std::size_t idx = 0;
    for (std::size_t i = 0; i + 1 < K; ++i) {
        if (v * v >= grid[i] * grid[i + 1]) idx = i + 1;
    }
    return idx;
}

Config choose(ppl::Shape shape) {
    return policy::kTable[nearest(policy::kN, shape.n)][nearest(policy::kH, shape.h)];
}

}  // namespace v3

// ---------------------------------------------------------------------------
// 框架呼叫的進入點（簽名與 ppl::Launch 相同；V3 不使用 workspace）
// ---------------------------------------------------------------------------
#define PPL_V3_LAUNCH(name, call)                                                     \
    void name(const float* x, const float* residual, const float* gamma, float* y,    \
              void* workspace, ppl::Shape shape, float epsilon, cudaStream_t stream) { \
        (void)workspace;                                                              \
        call(x, residual, gamma, y, shape, epsilon, stream);                          \
    }

PPL_V3_LAUNCH(launch_v3w4,   v3::launch_warp_row<4>)
PPL_V3_LAUNCH(launch_v3w8,   v3::launch_warp_row<8>)
PPL_V3_LAUNCH(launch_v3b128, v3::launch_block_row<128>)
PPL_V3_LAUNCH(launch_v3b256, v3::launch_block_row<256>)
PPL_V3_LAUNCH(launch_v3b512, v3::launch_block_row<512>)
PPL_V3_LAUNCH(launch_v3b256u1, v3::launch_block_row_no_unroll<256>)  // 對照組，不是 dispatcher 候選

#undef PPL_V3_LAUNCH

void launch_v3(const float* x, const float* residual, const float* gamma, float* y,
               void* workspace, ppl::Shape shape, float epsilon, cudaStream_t stream) {
    (void)workspace;
    switch (v3::choose(shape)) {
        case v3::Config::W4:   v3::launch_warp_row<4>(x, residual, gamma, y, shape, epsilon, stream); break;
        case v3::Config::W8:   v3::launch_warp_row<8>(x, residual, gamma, y, shape, epsilon, stream); break;
        case v3::Config::B128: v3::launch_block_row<128>(x, residual, gamma, y, shape, epsilon, stream); break;
        case v3::Config::B256: v3::launch_block_row<256>(x, residual, gamma, y, shape, epsilon, stream); break;
        case v3::Config::B512: v3::launch_block_row<512>(x, residual, gamma, y, shape, epsilon, stream); break;
    }
}
