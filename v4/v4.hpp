#pragma once
#include "ppl/gpu.hpp"
#include <cstdint>

namespace v4 {
constexpr unsigned threads = 256;
constexpr unsigned max_h = 16384;
enum Layout { striped, packed, vector4 };

inline bool can_pack(const float* x, const float* r, const float* g, const float* y,
                     std::size_t h) {
    const auto addresses = reinterpret_cast<std::uintptr_t>(x) |
                           reinterpret_cast<std::uintptr_t>(r) |
                           reinterpret_cast<std::uintptr_t>(g) |
                           reinterpret_cast<std::uintptr_t>(y);
    return h % 4 == 0 && (addresses & 15u) == 0;
}
} // namespace v4

#define PPL_LAUNCH(name) void name(const float* x, const float* r, const float* g, \
    float* y, void* workspace, ppl::Shape shape, float epsilon, cudaStream_t stream)
PPL_LAUNCH(launch_v4_sr_u1);
PPL_LAUNCH(launch_v4_sr);
PPL_LAUNCH(launch_v4_sk);
PPL_LAUNCH(launch_v4_pr);
PPL_LAUNCH(launch_v4_pk);
PPL_LAUNCH(launch_v4_fr);
PPL_LAUNCH(launch_v4_fk);
