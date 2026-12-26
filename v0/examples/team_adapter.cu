// Integration template, not a completed V1 implementation.
// Copy this file to the team's adapter source and implement launch_v1 in V1's
// own source file. See README.md for the complete build command.
#include "ppl/gpu.hpp"

void launch_v1(const float* x, const float* residual, const float* gamma,
               float* y, void* workspace, ppl::Shape shape, float epsilon,
               cudaStream_t stream);

namespace {
std::size_t v1_workspace(ppl::Shape shape) {
    // Space for V1's FP32 intermediate Z = X + R.
    return ppl::float_bytes(shape);
}
}
namespace ppl {
std::vector<Kernel> registered_kernels() {
    return {{"v1", "Separate residual-add and RMSNorm kernels", launch_v1, v1_workspace}};
    // Add v2, v3, v4 entries here once their launch functions are available.
    // Use nullptr for workspace_bytes if the implementation needs no workspace.
}
}
