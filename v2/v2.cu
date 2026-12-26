#include "ppl/gpu.hpp"

constexpr unsigned kThreads = 256;   

// V2：fused Residual + RMSNorm
// 每個 block 處理一列；reduction 後重讀 X、R 重算 Z，不保留中間值。
__global__ void fused_kernel(
    const float* x,
    const float* residual,
    const float* gamma,
    float* y,
    std::size_t h,
    float epsilon
) {
    __shared__ float s[kThreads];

    const std::size_t offset = static_cast<std::size_t>(blockIdx.x) * h;
    const float* xr = x + offset;
    const float* rr = residual + offset;
    float*       yr = y + offset;

    
    float local = 0.0f;
    for (std::size_t i = threadIdx.x; i < h; i += blockDim.x) {
        float z = xr[i] + rr[i];
        local += z * z;
    }

    
    s[threadIdx.x] = local;
    __syncthreads();

    
    for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s[threadIdx.x] += s[threadIdx.x + stride];
        }
        __syncthreads();
    }

    
    float scale = rsqrtf(s[0] / static_cast<float>(h) + epsilon);

    
    for (std::size_t i = threadIdx.x; i < h; i += blockDim.x) {
        float z = xr[i] + rr[i];
        yr[i] = z * scale * gamma[i];
    }
}

void launch_v2(
    const float* x,
    const float* residual,
    const float* gamma,
    float* y,
    void* workspace,
    ppl::Shape shape,
    float epsilon,
    cudaStream_t stream
) {
    (void)workspace;   
    fused_kernel<<<static_cast<unsigned>(shape.n), kThreads, 0, stream>>>(
        x, residual, gamma, y, shape.h, epsilon
    );
}