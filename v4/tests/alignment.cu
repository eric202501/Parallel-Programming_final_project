// Exercise the actual V4 callbacks with nonzero, independent device-pointer offsets.
// The V0 runner allocates aligned buffers and therefore cannot test this case.
#include "v4.hpp"
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

struct Buffer {
    std::vector<float> host;
    float* ptr = nullptr;
    unsigned offset;
    Buffer(const std::vector<float>& data, unsigned shift) : host(data.size()+12, -12345.0f), offset(4+shift) {
        std::copy(data.begin(), data.end(), host.begin()+offset);
        check(cudaMalloc(&ptr, host.size()*sizeof(float)));
        check(cudaMemcpy(ptr, host.data(), host.size()*sizeof(float), cudaMemcpyHostToDevice));
    }
    ~Buffer() { cudaFree(ptr); }
    float* data() { return ptr+offset; }
    void verify() {
        std::vector<float> got(host.size());
        check(cudaMemcpy(got.data(), ptr, got.size()*sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(got.data(), host.data(), host.size()*sizeof(float)))
            throw std::runtime_error("Modified input or guard");
    }
};

int run(ppl::Shape s, const std::string& pattern, unsigned seed, std::array<unsigned,4> shifts,
        cudaStream_t stream, bool compact) {
    auto input = ppl::generate(s, pattern, seed);
    const auto ref = ppl::reference(input, s, 1e-6f);
    Buffer x(input.x, shifts[0]), r(input.residual, shifts[1]), g(input.gamma, shifts[2]);
    Buffer y(std::vector<float>(ref.size(), std::numeric_limits<float>::quiet_NaN()), shifts[3]);
    const bool aligned = s.h % 4 == 0 && shifts == std::array<unsigned,4>{};
    if (v4::can_pack(x.data(), r.data(), g.data(), y.data(), s.h) != aligned)
        throw std::runtime_error("Alignment guard disagrees with offsets");
    int count = 0;
    for (const auto& kernel : ppl::registered_kernels()) {
        if (kernel.name.find("v4_") != 0) continue;
        if (compact && kernel.name != "v4_fk" && kernel.name != "v4_fr" && kernel.name != "v4_pk") continue;
        check(cudaMemcpyAsync(y.ptr, y.host.data(), y.host.size()*sizeof(float), cudaMemcpyHostToDevice, stream));
        kernel.launch(x.data(), r.data(), g.data(), y.data(), nullptr, s, 1e-6f, stream);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        std::vector<float> got(y.host.size());
        check(cudaMemcpy(got.data(), y.ptr, got.size()*sizeof(float), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < got.size(); ++i)
            if ((i < y.offset || i >= y.offset+ref.size()) && got[i] != y.host[i])
                throw std::runtime_error("Y guard overwritten by "+kernel.name);
        const auto first = got.begin()+y.offset;
        auto result = ppl::validate(ref, std::vector<float>(first, first+ref.size()));
        if (!result.passed()) throw std::runtime_error(kernel.name+" H="+std::to_string(s.h)+
            " "+pattern+" index="+std::to_string(result.first_failure));
        x.verify(); r.verify(); g.verify();
        ++count;
    }
    if (count != (compact ? 3 : 7)) throw std::runtime_error("Missing variants");
    return count;
}
}

int main(int argc, char**) try {
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    int count = 0;
    const bool compact = argc > 1;
    if (!compact) {
        for (unsigned h : {4,8,12,132,260,764,772,1020,1024,1028,2052,4092,4096,4100,8192,16380,16384})
            for (const auto& p : ppl::patterns())
                count += run({5,h},p,42,{},stream,false);
    }
    for (unsigned h : {1,2,3,4,257,512,513,1023,1024,1025,1026,1027,1028,4097,8196,16383,16384,16385,16388})
        count += run({3,h},"random",17,{},stream,compact);
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned shift = 1; shift <= 3; ++shift) {
            std::array<unsigned,4> shifts{};
            shifts[i] = shift;
            count += run({7,1028},"near_cancellation",2027,shifts,stream,compact);
        }
    check(cudaStreamDestroy(stream));
    std::cout << "PASS: " << count << " extra alignment, pattern, boundary and guard checks\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
