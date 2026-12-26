#include "ppl/core.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace ppl {
std::size_t elements(Shape s) {
    if (!s.n || !s.h) throw std::invalid_argument("N and H must be positive.");
    if (s.n > std::numeric_limits<std::size_t>::max() / s.h)
        throw std::overflow_error("N * H overflows size_t.");
    const auto count = s.n * s.h;
    // The largest per-element host allocation is the FP64 reference.
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(double))
        throw std::overflow_error("Tensor byte size overflows size_t.");
    return count;
}
std::size_t float_bytes(Shape s) { return elements(s) * sizeof(float); }

const std::vector<std::string>& patterns() {
    static const std::vector<std::string> names = {
        "random", "zeros", "cancellation", "near_cancellation", "constant", "wide_range"};
    return names;
}

Inputs generate(Shape s, const std::string& pattern, std::uint32_t seed) {
    const auto& names = patterns();
    if (std::find(names.begin(), names.end(), pattern) == names.end())
        throw std::invalid_argument("Unknown input pattern: " + pattern);
    const auto count = elements(s);
    Inputs in{std::vector<float>(count), std::vector<float>(count), std::vector<float>(s.h)};
    std::mt19937 rng(seed);
    // Explicit conversion keeps the sequence independent of the C++ standard
    // library's uniform_real_distribution implementation.
    const auto random = [&]() { return static_cast<float>(rng() >> 8) * 0x1p-23f - 1.0f; };
    for (std::size_t k = 0; k < count; ++k) {
        const float a = random(), b = random();
        if (pattern == "zeros") { in.x[k] = 0; in.residual[k] = 0; }
        else if (pattern == "cancellation") { in.x[k] = a; in.residual[k] = -a; }
        else if (pattern == "near_cancellation") { in.x[k] = a; in.residual[k] = -a + 1e-4f*b; }
        else if (pattern == "constant") { in.x[k] = 1; in.residual[k] = 2; }
        else if (pattern == "wide_range") {
            const float scales[] = {1e-3f, 1.0f, 1e3f};
            in.x[k] = a * scales[k % 3];
            in.residual[k] = b * scales[(k + 1) % 3];
        } else { in.x[k] = a; in.residual[k] = b; }
    }
    for (auto& value : in.gamma) value = 1.5f * random();
    return in;
}

std::vector<Case> cases(const std::string& suite) {
    std::vector<Case> result;
    if (suite == "quick") return {
        {{1,1},"random"}, {{3,33},"random"}, {{8,128},"random"},
        {{32,1024},"random"}, {{128,4096},"random"}, {{7,129},"zeros"},
        {{7,257},"cancellation"}, {{7,769},"near_cancellation"},
        {{3,31},"constant"}, {{3,4097},"wide_range"}};
    if (suite != "sweep" && suite != "edge" && suite != "full")
        throw std::invalid_argument("Unknown suite: " + suite);
    if (suite == "sweep" || suite == "full")
        for (std::size_t n : {1,8,32,128,512,2048})
            for (std::size_t h : {128,256,768,1024,4096,8192,16384})
                result.push_back({{n,h}, "random"});
    if (suite == "edge" || suite == "full") {
        for (std::size_t h : {1,31,32,33,127,129,255,257,767,769,1023,1025,
                              4095,4097,8191,8193,16383,16385})
            result.push_back({{3,h}, "random"});
        for (const auto* p : {"zeros", "cancellation", "near_cancellation", "constant", "wide_range"})
            result.push_back({{7,257}, p});
    }
    return result;
}

std::vector<double> reference(const Inputs& in, Shape s, float epsilon) {
    const auto count = elements(s);
    if (!std::isfinite(epsilon) || epsilon <= 0)
        throw std::invalid_argument("Epsilon must be finite and positive.");
    if (in.x.size() != count || in.residual.size() != count || in.gamma.size() != s.h)
        throw std::invalid_argument("Input dimensions do not match N and H.");
    std::vector<double> out(count);
    // Sequential C++17 oracle. No parallel reduction and no fast-math.
    for (std::size_t i = 0; i < s.n; ++i) {
        double sum = 0;
        for (std::size_t j = 0; j < s.h; ++j) {
            const float z = in.x[i*s.h+j] + in.residual[i*s.h+j];
            sum += static_cast<double>(z) * z;
        }
        const double inv_rms = 1.0 / std::sqrt(sum / static_cast<double>(s.h) + epsilon);
        for (std::size_t j = 0; j < s.h; ++j) {
            const float z = in.x[i*s.h+j] + in.residual[i*s.h+j];
            out[i*s.h+j] = static_cast<double>(in.gamma[j]) * z * inv_rms;
        }
    }
    return out;
}

Validation validate(const std::vector<double>& expected, const std::vector<float>& actual,
                    double atol, double rtol) {
    if (expected.empty() || expected.size() != actual.size())
        throw std::invalid_argument("Validation requires equal, nonempty output buffers.");
    if (!std::isfinite(atol) || !std::isfinite(rtol) || atol < 0 || rtol < 0)
        throw std::invalid_argument("Tolerances must be finite and nonnegative.");
    Validation v;
    v.checked = expected.size();
    for (std::size_t k = 0; k < expected.size(); ++k) {
        const double ref = expected[k], got = actual[k];
        const bool finite = std::isfinite(ref) && std::isfinite(got);
        const double error = finite ? std::abs(got-ref) : std::numeric_limits<double>::infinity();
        const double limit = atol + rtol*std::abs(ref);
        const double ratio = !finite ? std::numeric_limits<double>::infinity() :
            (limit == 0 ? (error == 0 ? 0 : std::numeric_limits<double>::infinity()) : error/limit);
        v.max_abs_error = std::max(v.max_abs_error, error);
        v.max_tolerance_ratio = std::max(v.max_tolerance_ratio, ratio);
        if (!finite || error > limit) {
            if (v.failures++ == 0) {
                v.first_failure = k;
                v.first_expected = ref;
                v.first_actual = got;
            }
        }
    }
    return v;
}

Statistics summarize(std::vector<double> values) {
    if (values.empty()) throw std::invalid_argument("Cannot summarize an empty sample set.");
    for (double value : values)
        if (!std::isfinite(value) || value < 0)
            throw std::invalid_argument("Timing samples must be finite and nonnegative.");
    std::sort(values.begin(), values.end());
    const auto quantile = [&](double q) {
        const double index = q * (values.size()-1);
        const auto lo = static_cast<std::size_t>(index);
        const auto hi = std::min(lo+1, values.size()-1);
        return values[lo] + (values[hi]-values[lo]) * (index-lo);
    };
    return {values.front(), quantile(.25), quantile(.5), quantile(.75), values.back()};
}
} // namespace ppl
