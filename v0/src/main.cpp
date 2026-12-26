#include "ppl/build_config.hpp"
#include "ppl/gpu.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <sys/utsname.h>

namespace {
using Clock = std::chrono::steady_clock;
struct Options {
    std::string impl = "v0", mode = "verify", suite = "quick", pattern = "random";
    std::string csv, baseline;
    std::size_t n = 0, h = 0;
    std::uint32_t seed = 2026;
    float epsilon = 1e-6f;
    double atol = 1e-5, rtol = 1e-4;
    ppl::TimingConfig timing;
    bool help = false, list = false, suite_set = false, pattern_set = false;
};
const char* help = R"help(Residual + RMSNorm | V0 reference and shared CUDA harness

Usage: ppl_bench [options]
  --impl v0|all|NAME[,NAME...]  Implementations to run (default: v0)
  --mode verify|bench|profile  Validate only, benchmark, or capture one operator
  --suite quick|sweep|edge|full Default: quick; sweep is the proposal's 42 shapes
  --rows N --cols H           One shape instead of a suite
  --pattern NAME              Single-shape pattern (default: random)
  --seed INTEGER              Deterministic FP32 input seed (default: 2026)
  --epsilon VALUE             RMSNorm epsilon (default: 1e-6)
  --atol VALUE --rtol VALUE    Elementwise tolerance (defaults: 1e-5, 1e-4)
  --warmup N                  Warmup invocations (default: 20)
  --repeats N                 Invocations per timing trial (default: 100)
  --trials N                  Timing trials (default: 7)
  --baseline NAME             GPU speedup = baseline time / variant time
  --csv PATH                  Summary CSV plus metadata and raw-trial sidecars
  --list                      List available implementations
  --help                      Show this help

Patterns: random, zeros, cancellation, near_cancellation, constant, wide_range
V0 produces the FP64 oracle; it is not compared with itself or used as a GPU
speedup baseline. GPU implementations must first be added to the registry.
Profile mode requires one GPU implementation and an explicit single shape.
Exit codes: 0 success, 1 numerical failure, 2 usage/execution error, 77 no GPU.
)help";

std::uint64_t integer(const std::string& value, const std::string& key) {
    std::uint64_t result = 0;
    auto parsed = std::from_chars(value.data(), value.data()+value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data()+value.size())
        throw std::invalid_argument(key + " requires a nonnegative integer.");
    return result;
}
double real(const std::string& value, const std::string& key) {
    std::size_t end = 0;
    const double result = std::stod(value, &end);
    if (end != value.size() || !std::isfinite(result))
        throw std::invalid_argument(key + " requires a finite number.");
    return result;
}
Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help") { o.help = true; continue; }
        if (key == "--list") { o.list = true; continue; }
        if (i+1 == argc) throw std::invalid_argument("Missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--impl") o.impl = value;
        else if (key == "--mode") o.mode = value;
        else if (key == "--suite") { o.suite = value; o.suite_set = true; }
        else if (key == "--pattern") { o.pattern = value; o.pattern_set = true; }
        else if (key == "--csv") o.csv = value;
        else if (key == "--baseline") o.baseline = value;
        else if (key == "--rows" || key == "--cols") {
            const auto v = integer(value, key);
            if (!v || v > std::numeric_limits<std::size_t>::max())
                throw std::invalid_argument(key + " must be a positive size_t.");
            (key == "--rows" ? o.n : o.h) = static_cast<std::size_t>(v);
        } else if (key == "--seed") {
            const auto v = integer(value, key);
            if (v > std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument("Seed exceeds uint32_t.");
            o.seed = static_cast<std::uint32_t>(v);
        } else if (key == "--epsilon") o.epsilon = static_cast<float>(real(value,key));
        else if (key == "--atol") o.atol = real(value,key);
        else if (key == "--rtol") o.rtol = real(value,key);
        else if (key == "--warmup" || key == "--repeats" || key == "--trials") {
            const auto v = integer(value,key);
            if (v > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
                throw std::invalid_argument(key + " exceeds int range.");
            if (key == "--warmup") o.timing.warmup = static_cast<int>(v);
            if (key == "--repeats") o.timing.repeats = static_cast<int>(v);
            if (key == "--trials") o.timing.trials = static_cast<int>(v);
        } else throw std::invalid_argument("Unknown option: " + key);
    }
    if (!std::isfinite(o.epsilon) || o.epsilon <= 0 || o.atol < 0 || o.rtol < 0)
        throw std::invalid_argument("Epsilon must be positive; tolerances must be nonnegative.");
    if (o.timing.repeats <= 0 || o.timing.trials <= 0)
        throw std::invalid_argument("Repeats and trials must be positive.");
    if (o.mode != "verify" && o.mode != "bench" && o.mode != "profile")
        throw std::invalid_argument("Mode must be verify, bench, or profile.");
    if ((o.n == 0) != (o.h == 0)) throw std::invalid_argument("Supply both --rows and --cols.");
    if (o.suite_set && o.n) throw std::invalid_argument("Choose a suite OR a single shape.");
    if (o.pattern_set && !o.n) throw std::invalid_argument("--pattern requires --rows and --cols.");
    if (!o.baseline.empty() && o.mode != "bench") throw std::invalid_argument("--baseline requires bench mode.");
    return o;
}

std::string timestamp() {
    const auto now = std::time(nullptr);
    std::tm utc{};
    gmtime_r(&now, &utc);
    std::ostringstream text;
    text << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
    return text.str();
}
std::string quote(const std::string& value) {
    std::string out = "\"";
    for (char c : value) { if (c == '"') out += '"'; out += c; }
    return out + '"';
}
std::string number(double x) {
    std::ostringstream out;
    out << std::setprecision(12) << x;
    return out.str();
}
std::string cuda_version(int x) {
    return std::to_string(x/1000) + "." + std::to_string((x%1000)/10);
}
struct Record {
    std::string impl, status, error;
    ppl::Case test;
    double reference_ms = 0;
    std::optional<ppl::Validation> validation;
    std::optional<ppl::Timings> timing;
    std::optional<double> speedup;
};

class Report {
    const Options& options;
    std::ofstream csv, trials, meta;
public:
    Report(const Options& o, const std::optional<ppl::DeviceInfo>& gpu,
           const std::vector<ppl::Kernel>& kernels, int argc, char** argv) : options(o) {
        if (o.csv.empty()) return;
        const auto parent = std::filesystem::path(o.csv).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
        csv.open(o.csv); trials.open(o.csv+".trials.csv"); meta.open(o.csv+".meta.txt");
        if (!csv || !trials || !meta) throw std::runtime_error("Cannot create report files at " + o.csv);
        csv << "implementation,mode,status,N,H,pattern,seed,epsilon,atol,rtol,reference_ms,checked,failures,max_abs_error,max_tolerance_ratio,first_failure_row,first_failure_col,expected,actual,gpu_min_us,gpu_p25_us,gpu_median_us,gpu_p75_us,gpu_max_us,host_min_us,host_p25_us,host_median_us,host_p75_us,host_max_us,baseline,gpu_speedup,warmup,repeats,trials,error\n";
        trials << "implementation,N,H,pattern,seed,measurement,trial,us_per_invocation\n";
        meta << "PPL V0 / shared harness " << ppl::build::version << "\nStarted UTC: " << timestamp()
             << "\nBuild type: " << ppl::build::type << "\nC++ compiler: " << ppl::build::cxx
             << "\nCUDA compiler: " << ppl::build::cuda << "\nCUDA architectures: " << ppl::build::architectures
             << "\nC++ flags: " << ppl::build::cxx_flags << "\nCUDA flags: " << ppl::build::cuda_flags;
        utsname os{};
        if (uname(&os) == 0) meta << "\nOS: " << os.sysname << ' ' << os.release << ' ' << os.machine;
        if (gpu) meta << "\nGPU: " << gpu->name << "\nCompute capability: " << gpu->major << '.' << gpu->minor
                      << "\nSMs: " << gpu->sms << "\nDevice memory bytes: " << gpu->total_bytes
                      << "\nCUDA driver API version: " << cuda_version(gpu->driver_version)
                      << "\nCUDA runtime version: " << cuda_version(gpu->runtime_version);
        else meta << "\nGPU: not queried (CPU reference run)";
        meta << "\nCommand arguments:";
        for (int i = 0; i < argc; ++i) meta << ' ' << quote(argv[i]);
        meta << "\nEpsilon (FP32): " << std::setprecision(12) << o.epsilon
             << "\nTolerance: abs(error) <= " << o.atol << " + " << o.rtol << " * abs(reference)"
             << "\nCache policy: reuse the same resident inputs; no cache flush between invocations."
             << "\nGPU timing: CUDA events around repeated complete operator launches; divide by repeats."
             << "\nHost timing: repeated launch + error check + stream completion sync; divide by repeats."
             << "\nTiming exclusions: allocation, H2D/D2H copies, reference, validation, profiling."
             << "\nTrial statistics: interpolated p25/median/p75 of per-trial averages."
             << "\nClock control: none; Windows display activity and other GPU jobs can affect results."
             << "\nAdapter-specific compiler options are the adapter author's responsibility to record.\n";
        for (const auto& k : kernels) meta << "Implementation " << k.name << ": " << k.description << '\n';
        meta.flush();
    }
    void row(const Record& r) {
        if (options.csv.empty()) return;
        std::vector<std::string> fields = {r.impl, options.mode, r.status,
            std::to_string(r.test.shape.n), std::to_string(r.test.shape.h), r.test.pattern,
            std::to_string(options.seed), number(options.epsilon), number(options.atol), number(options.rtol), number(r.reference_ms)};
        if (r.validation) {
            const auto& v = *r.validation;
            fields.insert(fields.end(), {std::to_string(v.checked), std::to_string(v.failures),
                number(v.max_abs_error), number(v.max_tolerance_ratio)});
            if (!v.passed()) fields.insert(fields.end(), {std::to_string(v.first_failure/r.test.shape.h),
                std::to_string(v.first_failure%r.test.shape.h), number(v.first_expected), number(v.first_actual)});
            else fields.insert(fields.end(), 4, "");
        } else fields.insert(fields.end(), 8, "");
        if (r.timing) {
            for (const auto& s : {r.timing->gpu_us, r.timing->host_us})
                fields.insert(fields.end(), {number(s.min), number(s.p25), number(s.median), number(s.p75), number(s.max)});
        } else fields.insert(fields.end(), 10, "");
        fields.insert(fields.end(), {options.baseline, r.speedup ? number(*r.speedup) : "",
            std::to_string(options.timing.warmup), std::to_string(options.timing.repeats),
            std::to_string(options.timing.trials), r.error});
        for (std::size_t i = 0; i < fields.size(); ++i) csv << (i ? "," : "") << quote(fields[i]);
        csv << '\n'; csv.flush();
        if (r.timing) {
            for (const auto& kind : {std::string("gpu_event"), std::string("host_sync")}) {
                const auto& samples = kind == "gpu_event" ? r.timing->gpu_trials_us : r.timing->host_trials_us;
                for (std::size_t t = 0; t < samples.size(); ++t)
                    trials << quote(r.impl) << ',' << r.test.shape.n << ',' << r.test.shape.h << ','
                           << quote(r.test.pattern) << ',' << options.seed << ',' << kind << ',' << t+1 << ',' << number(samples[t]) << '\n';
            }
            trials.flush();
        }
        if (!csv || !trials) throw std::runtime_error("Failed while writing CSV reports.");
    }
    void finish(int code) {
        if (options.csv.empty()) return;
        meta << "Finished UTC: " << timestamp() << "\nExit code: " << code << '\n';
        meta.flush();
        if (!meta) throw std::runtime_error("Failed while writing report metadata.");
    }
};

void show(const Record& r) {
    std::cout << "  " << r.impl << ": " << r.status;
    if (r.validation) {
        const auto& v = *r.validation;
        std::cout << " | checked=" << v.checked << " | failures=" << v.failures
                  << " | max_abs_error=" << std::scientific << std::setprecision(3) << v.max_abs_error
                  << " | max_tolerance_ratio=" << v.max_tolerance_ratio << std::defaultfloat << '\n';
        if (!v.passed())
            std::cout << "    First failure [row=" << v.first_failure/r.test.shape.h
                      << ", col=" << v.first_failure%r.test.shape.h << "]: expected=" << std::setprecision(12)
                      << v.first_expected << ", actual=" << v.first_actual << '\n';
    } else std::cout << '\n';
    if (r.timing) {
        const auto line = [](const char* label, const ppl::Statistics& s) {
            std::cout << "    " << label << ": median=" << std::fixed << std::setprecision(3) << s.median
                      << " us | p25=" << s.p25 << " | p75=" << s.p75 << " | min=" << s.min << " | max=" << s.max
                      << std::defaultfloat << '\n';
        };
        line("GPU event", r.timing->gpu_us); line("Host + sync", r.timing->host_us);
    }
    if (r.speedup) std::cout << "    GPU speedup vs baseline: " << std::fixed << std::setprecision(3) << *r.speedup << "x\n" << std::defaultfloat;
    if (!r.error.empty()) std::cout << "    " << r.error << '\n';
}

int run(int argc, char** argv) {
    const auto o = parse(argc, argv);
    if (o.help) { std::cout << help; return 0; }
    auto registry = ppl::registered_kernels();
    std::set<std::string> names;
    for (const auto& k : registry) {
        if (k.name.empty() || k.name == "v0" || k.name == "all" || k.name.find(',') != std::string::npos || !k.launch || !names.insert(k.name).second)
            throw std::invalid_argument("Invalid or duplicate GPU registry entry: " + k.name);
    }
    if (o.list) {
        std::cout << "v0: sequential C++17 reference with FP64 accumulation\n";
        for (const auto& k : registry) std::cout << k.name << ": " << k.description << '\n';
        if (registry.empty()) std::cout << "No GPU implementations registered. See examples/team_adapter.cu.\n";
        return 0;
    }
    const bool cpu = o.impl == "v0";
    std::vector<ppl::Kernel> selected;
    if (!cpu) {
        if (o.impl == "all") selected = registry;
        else {
            std::set<std::string> used;
            std::istringstream parts(o.impl);
            std::string name;
            if (o.impl.empty() || o.impl.back() == ',') throw std::invalid_argument("Empty implementation name.");
            while (std::getline(parts, name, ',')) {
                const auto it = std::find_if(registry.begin(), registry.end(), [&](const auto& k) { return k.name == name; });
                if (it == registry.end()) throw std::invalid_argument("Unknown GPU implementation: " + name + ". Use --list.");
                if (!used.insert(name).second) throw std::invalid_argument("Duplicate requested implementation: " + name);
                selected.push_back(*it);
            }
        }
        if (selected.empty()) throw std::invalid_argument("No GPU kernels are registered. Add V1-V4 adapters first; use --impl v0 for the CPU oracle.");
    }
    if (cpu && o.mode != "verify") throw std::invalid_argument("V0 is the correctness oracle. Use --mode verify; benchmark a registered GPU implementation.");
    if (!o.baseline.empty()) {
        const auto it = std::find_if(selected.begin(), selected.end(), [&](const auto& k) { return k.name == o.baseline; });
        if (it == selected.end()) throw std::invalid_argument("Baseline must be a selected GPU implementation.");
        std::rotate(selected.begin(), it, it+1);
    }
    if (o.mode == "profile" && (!o.n || selected.size() != 1))
        throw std::invalid_argument("Profile mode requires one GPU implementation and explicit --rows and --cols.");
    const auto tests = o.n ? std::vector<ppl::Case>{{{o.n,o.h},o.pattern}} : ppl::cases(o.suite);
    for (const auto& test : tests) {
        ppl::elements(test.shape);
        const auto& p = ppl::patterns();
        if (std::find(p.begin(),p.end(),test.pattern) == p.end()) throw std::invalid_argument("Unknown pattern: " + test.pattern);
    }
    std::optional<ppl::DeviceInfo> gpu;
    if (!cpu) gpu = ppl::device_info();
    Report report(o, gpu, selected, argc, argv);
    std::cout << "Residual + RMSNorm | V0 and shared CUDA harness " << ppl::build::version << '\n'
              << "Mode: " << o.mode << " | cases: " << tests.size() << " | seed: " << o.seed << '\n'
              << "Tolerance: |actual - reference| <= " << o.atol << " + " << o.rtol << " * |reference|\n"
              << "Epsilon: " << o.epsilon << " | max_tolerance_ratio <= 1 means PASS\n";
    if (gpu) std::cout << "GPU: " << gpu->name << " | compute capability " << gpu->major << '.' << gpu->minor << '\n';
    int passed = 0, failed = 0, errors = 0;
    std::size_t index = 0;
    for (const auto& test : tests) {
        std::cout << "\nCase " << ++index << '/' << tests.size() << " | N=" << test.shape.n << " H=" << test.shape.h
                  << " | pattern=" << test.pattern << '\n' << std::flush;
        const auto in = ppl::generate(test.shape, test.pattern, o.seed);
        const auto before = Clock::now();
        const auto expected = ppl::reference(in, test.shape, o.epsilon);
        const double reference_ms = std::chrono::duration<double,std::milli>(Clock::now()-before).count();
        std::cout << "  CPU reference generated: " << expected.size() << " values in " << std::fixed << std::setprecision(3)
                  << reference_ms << " ms (oracle preparation, not a GPU timing)\n" << std::defaultfloat;
        if (cpu) {
            Record r; r.impl = "v0"; r.status = "REFERENCE"; r.test = test; r.reference_ms = reference_ms;
            report.row(r); continue;
        }
        std::optional<double> baseline_time;
        for (const auto& k : selected) {
            Record r; r.impl = k.name; r.test = test; r.reference_ms = reference_ms;
            try {
                ppl::GpuRun execution(k,in,test.shape,o.epsilon);
                r.validation = execution.check(expected,o.atol,o.rtol);
                if (r.validation->passed()) {
                    if (o.mode == "bench") {
                        auto timing = execution.benchmark(o.timing);
                        const auto after = execution.check(expected,o.atol,o.rtol);
                        if (after.passed()) r.timing = std::move(timing);
                        if (!after.passed() || after.max_tolerance_ratio > r.validation->max_tolerance_ratio)
                            r.validation = after;
                    } else if (o.mode == "profile") {
                        execution.profile(o.timing.warmup);
                        r.validation = execution.check(expected,o.atol,o.rtol);
                    }
                }
                r.status = r.validation->passed() ? "PASS" : "FAIL";
                if (r.status == "PASS") ++passed; else ++failed;
                if (r.timing) {
                    if (k.name == o.baseline) baseline_time = r.timing->gpu_us.median;
                    if (baseline_time && r.timing->gpu_us.median > 0) r.speedup = *baseline_time/r.timing->gpu_us.median;
                }
            } catch (const std::exception& e) { r.status = "ERROR"; r.error = e.what(); r.timing.reset(); ++errors; }
            show(r); report.row(r);
        }
    }
    const int code = errors ? 2 : (failed ? 1 : 0);
    std::cout << "\nSummary | reference cases=" << tests.size() << " | GPU PASS=" << passed << " | FAIL=" << failed << " | ERROR=" << errors << '\n';
    if (cpu) std::cout << "Reference generation completed. No GPU implementation was tested or benchmarked.\n";
    if (o.mode == "profile" && passed == 1 && !failed && !errors)
        std::cout << "Profiling capture completed; profiler timings are not benchmark results.\n";
    report.finish(code);
    if (!o.csv.empty()) std::cout << "Reports: " << o.csv << " | " << o.csv << ".trials.csv | " << o.csv << ".meta.txt\n";
    return code;
}
}
int main(int argc, char** argv) {
    try { return run(argc,argv); }
    catch (const ppl::GpuUnavailable& e) { std::cerr << "GPU UNAVAILABLE: " << e.what() << '\n'; return 77; }
    catch (const std::exception& e) { std::cerr << "ERROR: " << e.what() << "\nUse --help for usage.\n"; return 2; }
}
