#include "v4.hpp"

namespace v4 {
__device__ __forceinline__ float warp_sum(float value) {
    for (int d = 16; d; d >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, d);
    return value;
}

// Same reduction and scale broadcast as v3b256. Even inactive lanes enter both barriers.
__device__ __forceinline__ float row_scale(float sum, std::size_t h, float eps) {
    constexpr unsigned warps = threads / 32;
    __shared__ float partial[warps], scale;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    sum = warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = warp_sum(lane < warps ? partial[lane] : 0.0f);
        if (lane == 0) scale = rsqrtf(total / static_cast<float>(h) + eps);
    }
    __syncthreads();
    return scale;
}

template<int W> struct Values { float a[W]; };

template<int L> constexpr int width = L == striped ? 1 : 4;

template<int L>
__device__ __forceinline__ Values<width<L>> read_group(const float* p) {
    if constexpr (L == vector4) {
        const float4 v = *reinterpret_cast<const float4*>(p);
        return {{v.x, v.y, v.z, v.w}};
    } else {
        Values<width<L>> v;
        #pragma unroll
        for (int j = 0; j < width<L>; ++j) v.a[j] = p[j];
        return v;
    }
}

template<int L>
__device__ __forceinline__ void write_group(float* p, Values<width<L>> v) {
    if constexpr (L == vector4) {
        *reinterpret_cast<float4*>(p) = make_float4(v.a[0], v.a[1], v.a[2], v.a[3]);
    } else {
        #pragma unroll
        for (int j = 0; j < width<L>; ++j) p[j] = v.a[j];
    }
}

template<int L>
__device__ __forceinline__ Values<width<L>> add_group(const float* x, const float* r) {
    auto z = read_group<L>(x);
    auto residual = read_group<L>(r);
    #pragma unroll
    for (int j = 0; j < width<L>; ++j) z.a[j] += residual.a[j];
    return z;
}

// K counts groups, not floats. The same bounds predicate guards both passes.
// Keeping K fixed makes every retained value statically addressable after unrolling.
template<int L, bool Keep, int K, bool Roll>
__global__ void __launch_bounds__(threads)
fused(const float* x, const float* r, const float* g, float* y, std::size_t h, float eps) {
    static_assert(!Roll || !Keep);
    constexpr int W = width<L>;
    constexpr int expansion = Roll ? 1 : K;
    const std::size_t base = std::size_t(blockIdx.x) * h;
    x += base;
    r += base;
    y += base;
    Values<W> saved[Keep ? K : 1];
    float sum = 0.0f;
    #pragma unroll expansion
    for (int k = 0; k < K; ++k) {
        const unsigned i = W * (threadIdx.x + k * threads);
        if (i < h) {
            const auto z = add_group<L>(x + i, r + i);
            if constexpr (Keep) saved[k] = z;
            #pragma unroll
            for (int j = 0; j < W; ++j) sum += z.a[j] * z.a[j];
        }
    }
    const float scale = row_scale(sum, h, eps);
    #pragma unroll expansion
    for (int k = 0; k < K; ++k) {
        const unsigned i = W * (threadIdx.x + k * threads);
        if (i < h) {
            Values<W> z;
            if constexpr (Keep) z = saved[k];
            else z = add_group<L>(x + i, r + i);
            const auto gamma = read_group<L>(g + i);
            #pragma unroll
            for (int j = 0; j < W; ++j) z.a[j] = z.a[j] * scale * gamma.a[j];
            write_group<L>(y + i, z);
        }
    }
}

// Out-of-range widths use an unbounded scalar loop. Never benchmark as a specialized path.
__global__ void __launch_bounds__(threads)
fallback(const float* x, const float* r, const float* g, float* y, std::size_t h, float eps) {
    const std::size_t base = std::size_t(blockIdx.x) * h;
    float sum = 0.0f;
    for (std::size_t i = threadIdx.x; i < h; i += threads) {
        const float z = x[base + i] + r[base + i];
        sum += z * z;
    }
    const float scale = row_scale(sum, h, eps);
    for (std::size_t i = threadIdx.x; i < h; i += threads)
        y[base + i] = (x[base + i] + r[base + i]) * scale * g[i];
}

template<int L, bool Keep, bool Roll = false>
void dispatch(const float* x, const float* r, const float* g, float* y,
              ppl::Shape shape, float eps, cudaStream_t stream) {
    if (shape.n > 0x7fffffffU) throw std::invalid_argument("N exceeds grid.x capacity");
    const auto n = static_cast<unsigned>(shape.n);
    const auto h = shape.h;
    if (h > max_h) {
        fallback<<<n, threads, 0, stream>>>(x, r, g, y, h, eps);
        return;
    }
    if constexpr (L != striped) {
        if (!can_pack(x, r, g, y, h))
            return dispatch<striped, Keep>(x, r, g, y, shape, eps, stream);
    }
    const unsigned groups = (h + width<L> * threads - 1) / (width<L> * threads);
    // Exact K on sweep. Round up intermediate widths, masking all excess groups.
    #define LAUNCH(K) fused<L, Keep, K, Roll><<<n, threads, 0, stream>>>(x, r, g, y, h, eps)
    if (groups == 1) LAUNCH(1);
    else if (groups == 2) LAUNCH(2);
    else if (groups == 3) LAUNCH(3);
    else if (groups == 4) LAUNCH(4);
    else if (groups <= 8) LAUNCH(8);
    else if (groups <= 16) LAUNCH(16);
    else if constexpr (L == striped) {
        if (groups <= 32) LAUNCH(32);
        else LAUNCH(64);
    }
    #undef LAUNCH
}
} // namespace v4

#define REGISTER_VARIANT(id, layout, keep, roll) \
    PPL_LAUNCH(launch_v4_##id) { \
        (void)workspace; \
        v4::dispatch<v4::layout, keep, roll>(x, r, g, y, shape, epsilon, stream); \
    }
REGISTER_VARIANT(sr_u1, striped, false, true)
REGISTER_VARIANT(sr, striped, false, false)
REGISTER_VARIANT(sk, striped, true, false)
REGISTER_VARIANT(pr, packed, false, false)
REGISTER_VARIANT(pk, packed, true, false)
REGISTER_VARIANT(fr, vector4, false, false)
REGISTER_VARIANT(fk, vector4, true, false)
