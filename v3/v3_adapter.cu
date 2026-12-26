// V3 的 adapter：同一個執行檔註冊 V3 的所有候選設定、dispatcher，以及 V2 作為參考。
#include "ppl/gpu.hpp"

#define PPL_DECLARE_LAUNCH(name)                                                       \
    void name(const float* x, const float* residual, const float* gamma, float* y,     \
              void* workspace, ppl::Shape shape, float epsilon, cudaStream_t stream);

PPL_DECLARE_LAUNCH(launch_v2)
PPL_DECLARE_LAUNCH(launch_v3)
PPL_DECLARE_LAUNCH(launch_v3w4)
PPL_DECLARE_LAUNCH(launch_v3w8)
PPL_DECLARE_LAUNCH(launch_v3b128)
PPL_DECLARE_LAUNCH(launch_v3b256)
PPL_DECLARE_LAUNCH(launch_v3b512)
PPL_DECLARE_LAUNCH(launch_v3b256u1)

#undef PPL_DECLARE_LAUNCH

namespace ppl {
std::vector<Kernel> registered_kernels() {
    return {
        {"v2",     "V2 fused, block-per-row 256 threads, shared-memory tree reduction (reference)", launch_v2, nullptr},
        {"v3",     "V3 shape-based dispatcher over the candidates below", launch_v3, nullptr},
        {"v3w4",   "V3 warp-per-row, 4 warps (rows) per block", launch_v3w4, nullptr},
        {"v3w8",   "V3 warp-per-row, 8 warps (rows) per block", launch_v3w8, nullptr},
        {"v3b128", "V3 block-per-row, 128 threads, warp-shuffle reduction", launch_v3b128, nullptr},
        {"v3b256", "V3 block-per-row, 256 threads, warp-shuffle reduction", launch_v3b256, nullptr},
        {"v3b512", "V3 block-per-row, 512 threads, warp-shuffle reduction", launch_v3b512, nullptr},
        {"v3b256u1", "Control: v3b256 with loop unrolling disabled (analysis only, not a dispatcher candidate)", launch_v3b256u1, nullptr},
    };
}
}
