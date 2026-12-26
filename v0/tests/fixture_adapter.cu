// TEST ONLY. Sequential double-precision CUDA oracle used to exercise the
// harness. These are not V1/V2/V3/V4 implementations or performance results.
#include "ppl/gpu.hpp"
#include <cmath>

namespace {
__global__ void serial(const float* x, const float* r, const float* g, float* scratch,
                       std::size_t n, std::size_t h, float epsilon) {
    const std::size_t row = blockIdx.x*blockDim.x+threadIdx.x;
    if (row >= n) return;
    double sum = 0;
    for (std::size_t j = 0; j < h; ++j) {
        const float z = x[row*h+j]+r[row*h+j];
        sum += static_cast<double>(z)*z;
    }
    const double scale = 1.0/sqrt(sum/h+epsilon);
    for (std::size_t j = 0; j < h; ++j) {
        const float z = x[row*h+j]+r[row*h+j];
        scratch[row*h+j] = static_cast<float>(static_cast<double>(g[j])*z*scale);
    }
}
__global__ void copy(const float* source, float* dest, std::size_t count, int mode) {
    const std::size_t k = blockIdx.x*blockDim.x+threadIdx.x;
    if (k < count && !(mode == 2 && k+1 == count)) dest[k] = source[k]+(mode == 1 ? 1.0f : 0.0f);
}
__global__ void mutate(float* x) { x[0] += 1; }

void run(const float* x, const float* r, const float* g, float* y, void* w,
         ppl::Shape s, float eps, cudaStream_t stream, int mode) {
    auto* scratch = static_cast<float*>(w);
    serial<<<static_cast<unsigned>((s.n+127)/128),128,0,stream>>>(x,r,g,scratch,s.n,s.h,eps);
    copy<<<static_cast<unsigned>((s.n*s.h+255)/256),256,0,stream>>>(scratch,y,s.n*s.h,mode);
    if (mode == 3) mutate<<<1,1,0,stream>>>(const_cast<float*>(x));
}
void good(const float* x, const float* r, const float* g, float* y, void* w, ppl::Shape s, float e, cudaStream_t t) { run(x,r,g,y,w,s,e,t,0); }
void wrong(const float* x, const float* r, const float* g, float* y, void* w, ppl::Shape s, float e, cudaStream_t t) { run(x,r,g,y,w,s,e,t,1); }
void missing(const float* x, const float* r, const float* g, float* y, void* w, ppl::Shape s, float e, cudaStream_t t) { run(x,r,g,y,w,s,e,t,2); }
void modifies(const float* x, const float* r, const float* g, float* y, void* w, ppl::Shape s, float e, cudaStream_t t) { run(x,r,g,y,w,s,e,t,3); }
void late_bad(const float* x, const float* r, const float* g, float* y, void* w, ppl::Shape s, float e, cudaStream_t t) {
    static int calls = 0;
    run(x,r,g,y,w,s,e,t,++calls > 2 ? 1 : 0);
}
}
namespace ppl {
std::vector<Kernel> registered_kernels() {
    return {
        {"fixture_serial", "TEST ONLY: serial FP64 GPU oracle + workspace copy",good,float_bytes},
        {"fixture_wrong", "TEST ONLY: wrong numerical output",wrong,float_bytes},
        {"fixture_missing", "TEST ONLY: one missing output write",missing,float_bytes},
        {"fixture_mutates", "TEST ONLY: modifies input X",modifies,float_bytes},
        {"fixture_late_bad", "TEST ONLY: fails after initial validation",late_bad,float_bytes}};
}
}
