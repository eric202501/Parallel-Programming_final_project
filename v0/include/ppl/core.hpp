#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ppl {
struct Shape { std::size_t n, h; };
std::size_t elements(Shape shape);
std::size_t float_bytes(Shape shape);

struct Inputs {
    std::vector<float> x, residual, gamma;
};
struct Case { Shape shape; std::string pattern; };

const std::vector<std::string>& patterns();
Inputs generate(Shape shape, const std::string& pattern, std::uint32_t seed);
std::vector<Case> cases(const std::string& suite);

// X, R and gamma are FP32. Z = float(X + R). Reduction and the final
// reference expression use FP64; the returned oracle is not rounded to FP32.
std::vector<double> reference(const Inputs& inputs, Shape shape, float epsilon);

struct Validation {
    std::size_t checked = 0, failures = 0;
    double max_abs_error = 0, max_tolerance_ratio = 0;
    std::size_t first_failure = static_cast<std::size_t>(-1);
    double first_expected = 0, first_actual = 0;
    bool passed() const { return failures == 0; }
};
Validation validate(const std::vector<double>& expected,
                    const std::vector<float>& actual,
                    double atol = 1e-5, double rtol = 1e-4);

struct Statistics { double min, p25, median, p75, max; };
Statistics summarize(std::vector<double> samples);
}
