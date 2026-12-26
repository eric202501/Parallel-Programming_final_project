// Adapter only: implement launch_v3 in /home/ppl_project/v3/v3.cu.
// V1 receives an FP32 Z buffer; V2-V4 request no additional workspace.
#include "ppl/gpu.hpp"

void launch_v3(const float* x, const float* residual, const float* gamma,
                float* y, void* workspace, ppl::Shape shape, float epsilon,
                cudaStream_t stream);

namespace ppl {
std::vector<Kernel> registered_kernels() {
    return {{"v3", "Team V3 implementation", launch_v3, nullptr}};
}
}
