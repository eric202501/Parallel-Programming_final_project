#include "ppl/gpu.hpp"
#include <cuda_profiler_api.h>
#include <chrono>
#include <cstring>
#include <limits>
#include <sstream>

namespace ppl {
namespace {
void checked(cudaError_t code, const char* operation) {
    if (code != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(code));
}
struct Stream {
    cudaStream_t value{};
    Stream() { checked(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "Create stream"); }
    ~Stream() { if (value) cudaStreamDestroy(value); }
};
struct Buffer {
    void* value = nullptr;
    void allocate(std::size_t bytes) { if (bytes) checked(cudaMalloc(&value, bytes), "Allocate device buffer"); }
    ~Buffer() { if (value) cudaFree(value); }
    float* floats() const { return static_cast<float*>(value); }
};
struct Event {
    cudaEvent_t value{};
    Event() { checked(cudaEventCreate(&value), "Create timing event"); }
    ~Event() { if (value) cudaEventDestroy(value); }
};
}

DeviceInfo device_info() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess || count == 0)
        throw GpuUnavailable(std::string("No usable CUDA device: ") + cudaGetErrorString(status));
    checked(cudaSetDevice(0), "Select device 0");
    cudaDeviceProp prop{};
    checked(cudaGetDeviceProperties(&prop, 0), "Read device properties");
    int driver = 0, runtime = 0;
    checked(cudaDriverGetVersion(&driver), "Read CUDA driver API version");
    checked(cudaRuntimeGetVersion(&runtime), "Read CUDA runtime version");
    return {prop.name, prop.major, prop.minor, prop.multiProcessorCount, driver, runtime, prop.totalGlobalMem};
}

struct GpuRun::Impl {
    Kernel kernel;
    const Inputs& host;
    Shape shape;
    float epsilon;
    std::size_t bytes;
    Stream stream;
    Buffer x, residual, gamma, y, workspace;

    Impl(const Kernel& k, const Inputs& in, Shape s, float eps)
        : kernel(k), host(in), shape(s), epsilon(eps), bytes(float_bytes(s)) {
        if (!kernel.launch) throw std::invalid_argument("Kernel has no launch function.");
        if (in.x.size() != elements(s) || in.residual.size() != elements(s) || in.gamma.size() != s.h)
            throw std::invalid_argument("GPU input dimensions do not match the shape.");
        const auto scratch = kernel.workspace_bytes ? kernel.workspace_bytes(s) : 0;
        const auto gamma_bytes = s.h * sizeof(float);
        const auto max = std::numeric_limits<std::size_t>::max();
        if (bytes > (max-gamma_bytes)/3 || scratch > max-(3*bytes+gamma_bytes))
            throw std::overflow_error("GPU allocation byte count overflows size_t.");
        const auto required = 3*bytes + gamma_bytes + scratch;
        std::size_t free_bytes = 0, total_bytes = 0;
        checked(cudaMemGetInfo(&free_bytes, &total_bytes), "Read free GPU memory");
        if (required > free_bytes) {
            std::ostringstream error;
            error << "Insufficient GPU memory: need " << required << " bytes; available " << free_bytes << ".";
            throw std::runtime_error(error.str());
        }
        x.allocate(bytes); residual.allocate(bytes); gamma.allocate(gamma_bytes);
        y.allocate(bytes); workspace.allocate(scratch);
        checked(cudaMemcpyAsync(x.value, in.x.data(), bytes, cudaMemcpyHostToDevice, stream.value), "Upload X");
        checked(cudaMemcpyAsync(residual.value, in.residual.data(), bytes, cudaMemcpyHostToDevice, stream.value), "Upload R");
        checked(cudaMemcpyAsync(gamma.value, in.gamma.data(), gamma_bytes, cudaMemcpyHostToDevice, stream.value), "Upload gamma");
        sync();
    }
    void launch() {
        kernel.launch(x.floats(), residual.floats(), gamma.floats(), y.floats(),
                      workspace.value, shape, epsilon, stream.value);
    }
    void launch_status() { checked(cudaGetLastError(), "Kernel launch"); }
    void sync() { checked(cudaStreamSynchronize(stream.value), "Complete CUDA stream"); }
    void check_input(const Buffer& buffer, const std::vector<float>& original, const char* label) {
        std::vector<float> copy(original.size());
        checked(cudaMemcpy(copy.data(), buffer.value, original.size()*sizeof(float), cudaMemcpyDeviceToHost), "Read back input");
        if (std::memcmp(copy.data(), original.data(), original.size()*sizeof(float)) != 0)
            throw std::runtime_error(std::string("Kernel modified read-only input ") + label + ".");
    }
    void warmup(int count) {
        for (int i = 0; i < count; ++i) launch();
        launch_status();
        sync();
    }
};

GpuRun::GpuRun(const Kernel& k, const Inputs& in, Shape s, float eps)
    : impl_(std::make_unique<Impl>(k, in, s, eps)) {}
GpuRun::~GpuRun() = default;

Validation GpuRun::check(const std::vector<double>& expected, double atol, double rtol) {
    auto& p = *impl_;
    // All-one bits encode an FP32 NaN: forgotten writes must fail validation.
    checked(cudaMemsetAsync(p.y.value, 0xff, p.bytes, p.stream.value), "Poison output with NaNs");
    p.launch(); p.launch_status(); p.sync();
    std::vector<float> actual(elements(p.shape));
    checked(cudaMemcpy(actual.data(), p.y.value, p.bytes, cudaMemcpyDeviceToHost), "Read output");
    p.check_input(p.x, p.host.x, "X");
    p.check_input(p.residual, p.host.residual, "R");
    p.check_input(p.gamma, p.host.gamma, "gamma");
    return validate(expected, actual, atol, rtol);
}

Timings GpuRun::benchmark(TimingConfig c) {
    if (c.warmup < 0 || c.repeats <= 0 || c.trials <= 0)
        throw std::invalid_argument("Invalid timing configuration.");
    auto& p = *impl_;
    p.warmup(c.warmup);
    Event start, stop;
    Timings result{};
    for (int t = 0; t < c.trials; ++t) {
        checked(cudaEventRecord(start.value, p.stream.value), "Record start event");
        for (int i = 0; i < c.repeats; ++i) p.launch();
        p.launch_status();
        checked(cudaEventRecord(stop.value, p.stream.value), "Record stop event");
        checked(cudaEventSynchronize(stop.value), "Wait for stop event");
        float ms = 0;
        checked(cudaEventElapsedTime(&ms, start.value, stop.value), "Read event elapsed time");
        result.gpu_trials_us.push_back(static_cast<double>(ms)*1000.0/c.repeats);
    }
    // Separate measurement: each host invocation includes completion sync.
    // No device allocation, reference calculation, or data transfers are timed.
    for (int t = 0; t < c.trials; ++t) {
        const auto start_host = std::chrono::steady_clock::now();
        for (int i = 0; i < c.repeats; ++i) { p.launch(); p.launch_status(); p.sync(); }
        const auto stop_host = std::chrono::steady_clock::now();
        result.host_trials_us.push_back(std::chrono::duration<double, std::micro>(stop_host-start_host).count()/c.repeats);
    }
    result.gpu_us = summarize(result.gpu_trials_us);
    result.host_us = summarize(result.host_trials_us);
    return result;
}

void GpuRun::profile(int warmup) {
    if (warmup < 0) throw std::invalid_argument("Warmup must be nonnegative.");
    auto& p = *impl_;
    p.warmup(warmup);
    checked(cudaProfilerStart(), "Start profiling range");
    try { p.launch(); p.launch_status(); p.sync(); }
    catch (...) { cudaProfilerStop(); throw; }
    checked(cudaProfilerStop(), "Stop profiling range");
}
}
