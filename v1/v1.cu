#include "ppl/gpu.hpp"

constexpr unsigned kThreads = 256;

__global__ void add_kernel(
    const float* x,
    const float* residual,
    float* z,
    std::size_t count
) {
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i< count) {
        z[i] = x[i] + residual[i];
    }

}

__global__ void rmsnorm_kernel(
    const float* z,
    const float* gamma,
    float* y,
    std::size_t h,
    float epsilon
) {
    __shared__ float s[kThreads];
    const float* zr = z + static_cast<std::size_t>(blockIdx.x) * h;
    float* yr = y + static_cast<std::size_t>(blockIdx.x) * h;
    float local = 0.0f;

    for (std::size_t i = threadIdx.x; i < h; i += blockDim.x) {
        local += zr[i] * zr[i];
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
        yr[i] = zr[i] * scale * gamma[i];
    }
}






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