#pragma once
#include "ppl/core.hpp"
#include <cuda_runtime_api.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppl {
// Launch one COMPLETE operator on stream, including both kernels for V1.
// All pointers are device pointers. Inputs are read-only; Y is the only output.
// Allocate workspace once via workspace_bytes; do not allocate or synchronize
// inside launch. Every invocation must overwrite every Y element.
using Launch = void (*)(const float* x, const float* residual, const float* gamma,
                       float* y, void* workspace, Shape shape, float epsilon,
                       cudaStream_t stream);
struct Kernel {
    std::string name;
    std::string description;
    Launch launch;
    std::size_t (*workspace_bytes)(Shape) = nullptr;
};
// Define this once in the team's registry source. The default registry is empty.
std::vector<Kernel> registered_kernels();

struct GpuUnavailable : std::runtime_error { using std::runtime_error::runtime_error; };
struct DeviceInfo {
    std::string name;
    int major, minor, sms, driver_version, runtime_version;
    std::size_t total_bytes;
};
DeviceInfo device_info();
struct TimingConfig { int warmup = 20, repeats = 100, trials = 7; };
struct Timings {
    Statistics gpu_us, host_us;
    std::vector<double> gpu_trials_us, host_trials_us;
};
class GpuRun {
public:
    GpuRun(const Kernel& kernel, const Inputs& in, Shape shape, float epsilon);
    ~GpuRun();
    GpuRun(const GpuRun&) = delete;
    GpuRun& operator=(const GpuRun&) = delete;
    Validation check(const std::vector<double>& expected, double atol, double rtol);
    Timings benchmark(TimingConfig config);
    void profile(int warmup);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
