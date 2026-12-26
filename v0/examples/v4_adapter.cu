// Adapter only: implement launch_v4 in /home/ppl_project/v4/v4.cu.
// V1 receives an FP32 Z buffer; V2-V4 request no additional workspace.
#include "ppl/gpu.hpp"

void launch_v4(const float* x, const float* residual, const float* gamma,
                float* y, void* workspace, ppl::Shape shape, float epsilon,
                cudaStream_t stream);

namespace ppl {
std::vector<Kernel> registered_kernels() {
    return {{"v4", "Team V4 implementation", launch_v4, nullptr}};
}
}
