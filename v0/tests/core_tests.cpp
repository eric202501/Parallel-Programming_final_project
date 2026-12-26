#include "ppl/core.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
int checks = 0;
void require(bool condition, const char* message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}
template<class F> void rejects(F function, const char* message) {
    bool threw = false;
    try { function(); } catch (const std::exception&) { threw = true; }
    require(threw, message);
}
bool close(double a, double b) { return std::abs(a-b) <= 1e-13*std::max(1.0,std::abs(b)); }
}
int main() {
    try {
        const float eps = 1e-6f;
        // Hand-calculated rows: Z=[3,4] and Z=[0,0], with gamma=[2,-1].
        const auto y = ppl::reference({{1,2,0,0},{2,2,0,0},{2,-1}}, {2,2}, eps);
        require(close(y[0],6.0/std::sqrt(12.5+eps)), "Reference positive output / row reduction");
        require(close(y[1],-4.0/std::sqrt(12.5+eps)), "Reference negative gamma");
        require(y[2] == 0 && y[3] == 0, "Zero row uses epsilon without producing NaNs");
        const auto scalar = ppl::reference({{2},{-.5f},{-2}}, {1,1}, eps);
        require(close(scalar[0],-3.0/std::sqrt(2.25+eps)), "H=1 normalization");
        // Residual addition must round to FP32 before the FP64 reduction.
        const auto rounded = ppl::reference({{16777216.0f,1.0f},{1.0f,0.0f},{1,1}}, {1,2}, eps);
        const double norm = std::sqrt((16777216.0*16777216.0+1.0)/2.0+eps);
        require(close(rounded[0],16777216.0/norm) && close(rounded[1],1.0/norm), "FP32 residual rounding contract");

        // A float accumulator loses each +1 after 1e8; a double accumulator
        // retains them. This catches an accidental FP32 oracle reduction.
        ppl::Inputs precision{std::vector<float>(65537,1.0f),
                              std::vector<float>(65537,0.0f),
                              std::vector<float>(65537,1.0f)};
        precision.x[0] = 10000.0f;
        const auto precise = ppl::reference(precision,{1,65537},eps);
        const double precise_norm = std::sqrt((100000000.0+65536.0)/65537.0+eps);
        require(close(precise[0],10000.0/precise_norm) && close(precise.back(),1.0/precise_norm),
                "Reference reduction retains contributions lost by FP32 accumulation");

        auto v = ppl::validate({1.0,0.0},{1.5f,.5f},.5,0);
        require(v.passed() && v.checked == 2 && v.max_tolerance_ratio == 1, "Tolerance boundary is inclusive");
        v = ppl::validate({1.0,0.0},{1.0f,.5001f},.5,0);
        require(!v.passed() && v.failures == 1 && v.first_failure == 1, "Failure count and index");
        require(ppl::validate({100.0},{100.5f},0,.01).passed(), "Relative tolerance");
        require(ppl::validate({0.0},{0.0f},0,0).passed(), "Exact zero with zero tolerance");
        require(!ppl::validate({0.0},{1e-30f},0,0).passed(), "Zero tolerance rejects nonzero values");
        const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
        require(ppl::validate({0,0},{nan,inf}).failures == 2, "Nonfinite GPU values fail");
        require(!ppl::validate({std::numeric_limits<double>::infinity()},{inf}).passed(), "Nonfinite reference fails");
        rejects([] { ppl::validate({1,2},{1}); }, "Mismatched output lengths rejected");
        rejects([] { ppl::validate({},{}); }, "Empty validation rejected");
        rejects([] { ppl::validate({1},{1},-1,0); }, "Negative tolerance rejected");
        rejects([] { ppl::validate({1},{1},0,std::numeric_limits<double>::quiet_NaN()); }, "NaN tolerance rejected");

        const auto a = ppl::generate({3,33},"random",2026);
        const auto b = ppl::generate({3,33},"random",2026);
        const auto c = ppl::generate({3,33},"random",2027);
        require(a.x == b.x && a.residual == b.residual && a.gamma == b.gamma, "Seed reproduces all input arrays");
        require(a.x != c.x, "Different seeds change inputs");
        require(a.x.size() == 99 && a.gamma.size() == 33, "Generator dimensions");
        for (const auto* pattern : {"zeros","cancellation"}) {
            const auto in = ppl::generate({7,257},pattern,17);
            const auto out = ppl::reference(in,{7,257},eps);
            bool zero = true;
            for (double value : out) zero = zero && value == 0;
            require(zero, "Zero/cancellation oracle is exactly zero");
        }
        for (const auto& pattern : ppl::patterns()) {
            const auto out = ppl::reference(ppl::generate({3,33},pattern,2026),{3,33},eps);
            bool finite = true;
            for (double value : out) finite = finite && std::isfinite(value);
            require(finite, "All supported patterns have finite reference outputs");
        }
        const auto sweep = ppl::cases("sweep");
        require(sweep.size() == 42, "Official sweep contains 42 shapes");
        require(sweep.back().shape.n == 2048 && sweep.back().shape.h == 16384, "Largest required shape included");
        require(ppl::cases("full").size() == 65 && ppl::cases("edge").size() == 23, "Full suite includes edge cases");
        const auto s = ppl::summarize({9,1,5,3,7});
        require(s.min == 1 && s.p25 == 3 && s.median == 5 && s.p75 == 7 && s.max == 9, "Timing quantiles");
        require(ppl::summarize({3,1}).median == 2, "Even-sized median interpolation");
        rejects([] { ppl::summarize({}); }, "Empty timing samples rejected");
        rejects([] { ppl::summarize({-1}); }, "Negative timing samples rejected");
        rejects([] { ppl::elements({0,1}); }, "Zero shape rejected");
        rejects([] { ppl::elements({std::numeric_limits<std::size_t>::max(),2}); }, "Shape overflow rejected");
        rejects([] { ppl::reference({{1},{1},{1}},{1,1},0); }, "Zero epsilon rejected");
        rejects([] { ppl::reference({{1},{1},{1}},{1,2},1e-6f); }, "Bad input dimensions rejected");
        rejects([] { ppl::generate({1,1},"unknown",0); }, "Unknown pattern rejected");
        rejects([] { ppl::cases("unknown"); }, "Unknown suite rejected");
        std::cout << "PASS: " << checks << " CPU/reference/validator contract checks.\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}
