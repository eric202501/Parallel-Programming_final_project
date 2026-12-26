// v0_float: CPU 循序 baseline（單執行緒、FP32 累加），用來和 GPU 版本比較 speedup。
//
// 計算方式與 GPU V2 相同：
//   第一輪：z = float(x + r)，sum += z * z（float 累加）
//   scale = 1 / sqrt(sum / H + epsilon)
//   第二輪：重算 z，y = z * scale * gamma[j]
//
// 正確性：另外用 double 算一份參考答案（公式同 V0），逐元素檢查
//   |y - ref| <= 1e-5 + 1e-4 * |ref|
//
// 計時：暖機後量 7 輪，每輪重複 R 次取平均，對 7 輪取中位數。
//   R 會自動調整，讓每輪至少約 20 ms（最多 100 次），避免大尺寸跑太久。
//   不計入：配置記憶體、產生資料、參考答案與驗證。
//
// 編譯：g++ -O3 -march=native -std=c++17 -o v0_float v0_float.cpp
// 用法：./v0_float [--suite sweep|quick] [--rows N --cols H] [--csv 檔名]
//               [--trials 7] [--warmup 3] [--target-ms 20] [--max-repeats 100] [--seed 2026]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr float kEpsilon = 1e-6f;
constexpr double kAtol = 1e-5;
constexpr double kRtol = 1e-4;

// ---------- 受測的計算本體 ----------
void residual_rmsnorm_float(const float* x, const float* r, const float* gamma,
                            float* y, std::size_t n, std::size_t h, float eps) {
    for (std::size_t i = 0; i < n; ++i) {
        const float* xr = x + i * h;
        const float* rr = r + i * h;
        float* yr = y + i * h;

        float sum = 0.0f;
        for (std::size_t j = 0; j < h; ++j) {
            float z = xr[j] + rr[j];
            sum += z * z;
        }
        float scale = 1.0f / std::sqrt(sum / static_cast<float>(h) + eps);

        for (std::size_t j = 0; j < h; ++j) {
            float z = xr[j] + rr[j];
            yr[j] = z * scale * gamma[j];
        }
    }
}

// ---------- double 參考答案（公式同 V0） ----------
void reference_double(const float* x, const float* r, const float* gamma,
                      std::vector<double>& ref, std::size_t n, std::size_t h, float eps) {
    for (std::size_t i = 0; i < n; ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < h; ++j) {
            double z = static_cast<double>(static_cast<float>(x[i * h + j] + r[i * h + j]));
            sum += z * z;
        }
        double scale = 1.0 / std::sqrt(sum / static_cast<double>(h) + static_cast<double>(eps));
        for (std::size_t j = 0; j < h; ++j) {
            double z = static_cast<double>(static_cast<float>(x[i * h + j] + r[i * h + j]));
            ref[i * h + j] = static_cast<double>(gamma[j]) * z * scale;
        }
    }
}

struct Check { bool pass; std::size_t bad; double max_abs, max_ratio; std::size_t first; };

Check validate(const std::vector<float>& y, const std::vector<double>& ref) {
    Check c{true, 0, 0.0, 0.0, 0};
    for (std::size_t k = 0; k < y.size(); ++k) {
        double a = y[k];
        if (!std::isfinite(a)) { if (c.bad++ == 0) c.first = k; c.pass = false; continue; }
        double err = std::fabs(a - ref[k]);
        double tol = kAtol + kRtol * std::fabs(ref[k]);
        c.max_abs = std::max(c.max_abs, err);
        c.max_ratio = std::max(c.max_ratio, err / tol);
        if (err > tol) { if (c.bad++ == 0) c.first = k; c.pass = false; }
    }
    return c;
}

double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    double pos = p * (v.size() - 1);
    std::size_t lo = static_cast<std::size_t>(pos);
    std::size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (pos - lo) * (v[hi] - v[lo]);
}

volatile float g_sink;  // 防止編譯器把計算整段優化掉

struct Options {
    std::string suite = "sweep", csv;
    std::size_t rows = 0, cols = 0;
    int trials = 7, warmup = 3, max_repeats = 100;
    double target_ms = 20.0;
    std::uint32_t seed = 2026;
};

void usage() {
    std::puts("用法：./v0_float [--suite sweep|quick] [--rows N --cols H] [--csv 檔名]\n"
              "                [--trials 7] [--warmup 3] [--target-ms 20] [--max-repeats 100] [--seed 2026]");
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            return argv[++i];
        };
        if (a == "--suite") o.suite = next();
        else if (a == "--rows") o.rows = std::strtoull(next(), nullptr, 10);
        else if (a == "--cols") o.cols = std::strtoull(next(), nullptr, 10);
        else if (a == "--csv") o.csv = next();
        else if (a == "--trials") o.trials = std::atoi(next());
        else if (a == "--warmup") o.warmup = std::atoi(next());
        else if (a == "--target-ms") o.target_ms = std::atof(next());
        else if (a == "--max-repeats") o.max_repeats = std::atoi(next());
        else if (a == "--seed") o.seed = static_cast<std::uint32_t>(std::strtoul(next(), nullptr, 10));
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else { std::fprintf(stderr, "未知選項：%s\n", a.c_str()); usage(); return 2; }
    }

    std::vector<std::pair<std::size_t, std::size_t>> cases;
    if (o.rows && o.cols) {
        cases.push_back({o.rows, o.cols});
    } else if (o.suite == "sweep") {
        for (std::size_t n : {1, 8, 32, 128, 512, 2048})
            for (std::size_t h : {128, 256, 768, 1024, 4096, 8192, 16384})
                cases.push_back({n, h});
    } else if (o.suite == "quick") {
        cases = {{1, 1}, {3, 33}, {8, 128}, {32, 1024}, {128, 4096}, {7, 129}, {7, 257}, {3, 4097}};
    } else {
        std::fprintf(stderr, "未知 suite：%s\n", o.suite.c_str()); return 2;
    }

    std::FILE* csv = nullptr;
    if (!o.csv.empty()) {
        csv = std::fopen(o.csv.c_str(), "w");
        if (!csv) { std::perror(o.csv.c_str()); return 2; }
        std::fprintf(csv, "implementation,n,h,pattern,seed,status,median_us,p25_us,p75_us,min_us,max_us,"
                          "repeats,trials,max_abs_error,max_tolerance_ratio\n");
    }

    std::printf("v0_float | CPU 單執行緒 FP32 | cases: %zu | seed: %u | trials: %d\n",
                cases.size(), o.seed, o.trials);
    int failures = 0;

    for (std::size_t c = 0; c < cases.size(); ++c) {
        const std::size_t n = cases[c].first, h = cases[c].second, count = n * h;
        std::mt19937 rng(o.seed ^ static_cast<std::uint32_t>(n * 1000003u + h));
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> x(count), r(count), gamma(h), y(count);
        for (auto& v : x) v = dist(rng);
        for (auto& v : r) v = dist(rng);
        for (auto& v : gamma) v = dist(rng);

        std::vector<double> ref(count);
        reference_double(x.data(), r.data(), gamma.data(), ref, n, h, kEpsilon);

        // 先驗證一次（輸出先填 NaN，抓漏寫）
        std::fill(y.begin(), y.end(), std::nanf(""));
        residual_rmsnorm_float(x.data(), r.data(), gamma.data(), y.data(), n, h, kEpsilon);
        Check chk = validate(y, ref);

        std::printf("Case %zu/%zu | N=%zu H=%zu | ", c + 1, cases.size(), n, h);
        if (!chk.pass) {
            ++failures;
            std::printf("FAIL | bad=%zu first=(row %zu, col %zu) max_ratio=%.3g\n",
                        chk.bad, chk.first / h, chk.first % h, chk.max_ratio);
            if (csv) std::fprintf(csv, "v0_float,%zu,%zu,random,%u,FAIL,,,,,,,,%.12g,%.12g\n",
                                  n, h, o.seed, chk.max_abs, chk.max_ratio);
            continue;
        }

        using clk = std::chrono::steady_clock;
        auto run_once = [&] {
            residual_rmsnorm_float(x.data(), r.data(), gamma.data(), y.data(), n, h, kEpsilon);
            g_sink = y[count - 1];
        };

        for (int w = 0; w < o.warmup; ++w) run_once();

        // 估計單次時間，決定每輪重複次數
        auto t0 = clk::now(); run_once(); auto t1 = clk::now();
        double one_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        int repeats = static_cast<int>(std::ceil(o.target_ms / std::max(one_ms, 1e-6)));
        repeats = std::max(1, std::min(repeats, o.max_repeats));

        std::vector<double> trial_us;
        for (int t = 0; t < o.trials; ++t) {
            auto s = clk::now();
            for (int k = 0; k < repeats; ++k) run_once();
            auto e = clk::now();
            trial_us.push_back(std::chrono::duration<double, std::micro>(e - s).count() / repeats);
        }

        // 計時後再驗證一次
        Check after = validate(y, ref);
        if (!after.pass) {
            ++failures;
            std::printf("FAIL（計時後結果變錯）\n");
            if (csv) std::fprintf(csv, "v0_float,%zu,%zu,random,%u,FAIL,,,,,,,,%.12g,%.12g\n",
                                  n, h, o.seed, after.max_abs, after.max_ratio);
            continue;
        }

        double med = percentile(trial_us, 0.5);
        double p25 = percentile(trial_us, 0.25), p75 = percentile(trial_us, 0.75);
        double mn = *std::min_element(trial_us.begin(), trial_us.end());
        double mx = *std::max_element(trial_us.begin(), trial_us.end());
        std::printf("PASS | median %.2f us (p25 %.2f, p75 %.2f) | repeats=%d | max_ratio=%.3g\n",
                    med, p25, p75, repeats, chk.max_ratio);
        if (csv) std::fprintf(csv, "v0_float,%zu,%zu,random,%u,PASS,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d,%.12g,%.12g\n",
                              n, h, o.seed, med, p25, p75, mn, mx, repeats, o.trials,
                              chk.max_abs, chk.max_ratio);
    }

    if (csv) { std::fclose(csv); std::printf("Report: %s\n", o.csv.c_str()); }
    std::printf("Summary | PASS=%zu | FAIL=%d\n", cases.size() - failures, failures);
    return failures ? 1 : 0;
}