# V0: Residual + RMSNorm reference and shared test framework

This directory is A's deliverable. It supplies the sequential CPU oracle, fixed
test workloads, elementwise validator, CUDA timing harness, profiling entry
point, and a common English report format. B/C/D implement their own GPU
algorithms and connect them through the adapter interface below.

**Lab location:** `/home/ppl_project/v0` in the lab desktop's WSL Ubuntu.

For the shortest usage guide, read [QUICKSTART.md](QUICKSTART.md).

## Start here

In a terminal connected to the lab's Ubuntu, run:

```bash
cd /home/ppl_project/v0
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc
cmake --build build -j 4
ctest --test-dir build --output-on-failure
./build/ppl_bench --impl v0 --suite quick --csv results/v0-quick.csv
```

The default `ppl_bench` contains V0 only. `--list` shows registered algorithms.
Until the team adds an adapter, a GPU benchmark request exits with a clear error.
V0 rows say `REFERENCE`, not `PASS`: generating an answer is not an independent
correctness test. The automated tests check V0 against hand-calculated examples.

The separate `ppl_fixture_runner` contains **test-only** GPU kernels and
intentional errors. It verifies the harness itself. Never label its timings as
V1/V2/V3/V4 results or include them in the project's speedup claims.

## What A has completed

| Deliverable | Location | Purpose |
|---|---|---|
| Sequential C++17 CPU reference | `src/core.cpp`, `include/ppl/core.hpp` | Compute expected Y with FP64 reduction |
| Reproducible input generator | `generate()` | Give every implementation identical FP32 X, R, gamma |
| Shape and edge suites | `cases()` | Cover the proposal's sweep plus boundary conditions |
| Elementwise validator | `validate()` | Check every value, report errors and first failure |
| Common kernel interface | `include/ppl/gpu.hpp` | Plug V1/V2/V3/V4 into one runner |
| CUDA event and host timing | `src/gpu.cu` | Time the complete operator after warmup |
| Terminal / CSV / metadata output | `src/main.cpp` | Produce readable and reproducible experiment records |
| Integration template | `examples/team_adapter.cu` | Show how teammates register their kernels |
| Independent and adversarial tests | `tests/` | Verify the oracle, validator, timing/report paths |

A maintains this interface and the tests. Each teammate runs their own
implementation through the same suites. Optimization kernels, dispatcher tuning,
and analysis of their performance belong to B/C/D's implementations.

## Numerical contract

X and R are contiguous, row-major FP32 matrices of shape `[N,H]`. Gamma is a
contiguous FP32 vector of length H, shared by all rows. Y is the sole output and
has the same shape as X. N and H must be positive.

```text
Z[i,j] = float32(X[i,j] + R[i,j])
S[i]   = 1 / sqrt(sum_j(double(Z[i,j]) * double(Z[i,j])) / H + epsilon)
Y_ref[i,j] = double(gamma[j]) * double(Z[i,j]) * S[i]
```

Default epsilon is `1e-6f`. The FP32 residual addition is intentional: it matches
V1 writing a FP32 intermediate Z. The CPU reduction, normalization, and final
reference expression use double. The oracle keeps double outputs; GPU output Y
must be FP32. V0 is sequential, with no OpenMP or parallel reduction.

Every GPU result must satisfy:

```text
abs(Y_gpu - Y_ref) <= 1e-5 + 1e-4 * abs(Y_ref)
```

The boundary is inclusive. NaN or infinity in either output fails validation.
`max_tolerance_ratio` is the largest
`abs(error) / (atol + rtol * abs(reference))`; a ratio at most 1 passes.
Both zero error and zero tolerance give ratio 0. Nonzero error with zero tolerance
gives infinity. Error locations use zero-based row and column indices.

Epsilon changes the operator. `atol` and `rtol` change the acceptance criterion.
Keep all three fixed across final comparisons. Do not loosen tolerances to hide
a kernel bug. Default compiler settings do not enable fast-math.

The framework fills Y with NaNs before each correctness launch, so missing writes
fail. It also checks that X, R, and gamma remain bitwise unchanged. Verification
runs before timing and again after timing; failed results have no reported
benchmark timings. This is not a replacement for a GPU memory-safety checker.

## Test data and suites

The generator uses `std::mt19937` and an explicit integer-to-FP32 conversion.
The same `(N, H, pattern, seed)` always produces the same arrays, independently
of the order of test cases. Default seed: `2026`. All selected implementations
receive the very same generated arrays for each case.

| Suite | Cases | Content |
|---|---:|---|
| `quick` | 10 | Representative dimensions and all six patterns |
| `sweep` | 42 | Cartesian product of the N and H sets below |
| `edge` | 23 | Irregular widths, warp boundaries, zeros and cancellation |
| `full` | 65 | `sweep` + `edge` |

```text
N = 1, 8, 32, 128, 512, 2048
H = 128, 256, 768, 1024, 4096, 8192, 16384
```

The edge suite includes widths 1, 31, 32, 33, 127, 129, 255, 257, 767,
769, 1023, 1025, 4095, 4097, 8191, 8193, 16383, and 16385.

| Pattern | Input behavior |
|---|---|
| `random` | X and R in [-1,1); gamma in [-1.5,1.5) |
| `zeros` | X = R = 0; tests epsilon and zero reference values |
| `cancellation` | R = -X; exact zero residual |
| `near_cancellation` | R approximately -X; epsilon-sensitive inputs |
| `constant` | X = 1, R = 2; varying positive/negative gamma |
| `wide_range` | Mixed input scales 1e-3, 1, and 1e3 |

Only one case is resident at a time. Insufficient device memory is an `ERROR`,
not a silently skipped PASS. The program checks sizes for integer overflow.

Examples:

```bash
# Generate the complete CPU reference suite.
./build/ppl_bench --impl v0 --suite full --csv results/v0-full.csv

# A particular edge case with a second seed.
./build/ppl_bench --impl v0 --rows 7 --cols 769 \
  --pattern near_cancellation --seed 42
```

## Connect a teammate's implementation

Each algorithm supplies a host launch function with this exact signature:

```cpp
void launch_v1(const float* x, const float* residual, const float* gamma,
               float* y, void* workspace, ppl::Shape shape, float epsilon,
               cudaStream_t stream);
```

All pointers refer to device memory. `shape.n` is N and `shape.h` is H.

The launch function must:

1. Enqueue the **complete operator** on the provided stream. V1 must enqueue both
   residual-add and RMSNorm kernels in this one callback.
2. Write every Y element on every invocation and preserve all inputs.
3. Use the supplied preallocated workspace. Request its size with
   `workspace_bytes(Shape)`; use `nullptr` if no workspace is needed.
4. Avoid allocation, CPU/device copies, synchronization, and logging in the
   callback. Dispatch decisions may execute here and are included in host timing.
5. Work when called repeatedly on the same buffers. Do not depend on old output
   or uninitialized workspace contents. Device allocations are suitably aligned,
   but each row's alignment still depends on H; handle vectorization tails.

V1 normally needs `N*H*sizeof(float)` bytes for Z. The adapter template declares
`launch_v1` and registers this workspace size. **The template deliberately does
not implement V1 and cannot link until the teammate supplies that function.**

For example, once B supplies `/home/ppl_project/v1/v1.cu` implementing this
signature, build a separate runner without changing the original V0 build:

```bash
cd /home/ppl_project/v0
cmake -S . -B build-team -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
  -DPPL_KERNEL_SOURCES='/home/ppl_project/v0/examples/team_adapter.cu;/home/ppl_project/v1/v1.cu'
cmake --build build-team -j 4
./build-team/ppl_bench --list
./build-team/ppl_bench --impl v1 --suite full --csv results/v1-correctness.csv
```

For multiple variants, copy the template to a team registry file, declare their
launch functions, and return multiple entries from **one**
`ppl::registered_kernels()` definition:

```cpp
return {
    {"v1", "Separate kernels", launch_v1, v1_workspace},
    {"v2", "Fused block-per-row", launch_v2, nullptr},
    {"v3_warp", "Warp-per-row", launch_v3_warp, nullptr},
    {"v3_block256", "Block-per-row, 256 threads", launch_v3_block256, nullptr},
    {"v3_dispatch", "Shape dispatcher", launch_v3_dispatch, nullptr},
    {"v4", "Optimized fused kernel", launch_v4, nullptr}
};
```

Add all necessary `.cu` sources to the semicolon-separated `PPL_KERNEL_SOURCES`.
The include path already contains `include/`; kernels can include `ppl/gpu.hpp`.
Use distinct names for configurations so CSV records distinguish them. All
symbols must have matching declarations and definitions. If a variant has its
own workspace requirement, provide its corresponding size callback.

## Benchmark procedure

First pass the full correctness suite. Then run timings without Nsight Compute
and while no other teammate is using the GPU:

```bash
# After v1 and v2 have been registered:
./build-team/ppl_bench --impl v1,v2 --mode bench --suite sweep \
  --baseline v1 --warmup 20 --repeats 100 --trials 7 \
  --csv results/v1-v2-sweep.csv
```

`--impl all` selects all registered GPU variants. `--baseline v1` evaluates V1
first for each case and computes `median_gpu_us(v1) / median_gpu_us(variant)`.
If the baseline fails, speedup is left empty. CPU V0 is not the fusion speedup
baseline. Register several block sizes/mappings separately to compare them.

Two independent measurements are reported, in **microseconds per complete
operator invocation**:

- **GPU event:** CUDA events enclose a batch of repeated callback invocations on
  one stream. Elapsed time is divided by repeats. This includes both V1 kernels.
  Very small kernels can expose host-submission gaps between launches; this is
  stream elapsed time, not a sum of profiler-reported kernel durations.
- **Host + sync:** wall-clock time includes the callback, a CUDA launch-error
  check, and stream completion synchronization for every invocation. It is also
  averaged over repeats. This includes dispatch and completion overhead.

Each measurement has repeated trials. CSV includes min, p25, median, p75, max,
and a sidecar with all per-trial averages. Percentiles describe variation between
trial averages, not a distribution of individually timed kernels. Warmup occurs
before measurement. Reference generation, allocation, uploads/downloads,
validation, and profiler overhead are excluded from both timings.

Inputs remain resident and are reused; no cache flush is performed. Windows
display activity, power state, temperature, and concurrent GPU jobs can affect
results. No GPU clock locking is performed. Run teammates' performance
experiments one at a time, and repeat relevant measurements if conditions change.

## Reports

For `--csv results/run.csv`, three files are written:

| File | Content |
|---|---|
| `run.csv` | One row per case/implementation, correctness, timing statistics, speedup |
| `run.csv.trials.csv` | Every GPU and host timing trial; header only for verify/profile runs |
| `run.csv.meta.txt` | UTC times, GPU, CUDA versions, compiler flags, command, cache/timing policy |

Existing files at the exact requested paths are overwritten. Use descriptive
filenames for experiments. CSV error columns are empty when no error occurred.
GPU timings are empty for `REFERENCE`, `FAIL`, `ERROR`, verify mode, and profile
mode. A tiny or zero error is valid; an empty timing field is not a zero latency.

The terminal format looks like this (placeholders, not measured results):

```text
Case 1/42 | N=128 H=4096 | pattern=random
  CPU reference generated: ... values in ... ms (oracle preparation, not a GPU timing)
  v2: PASS | checked=524288 | failures=0 | max_abs_error=... | max_tolerance_ratio=...
    GPU event: median=... us | p25=... | p75=... | min=... | max=...
    Host + sync: median=... us | p25=... | p75=... | min=... | max=...
    GPU speedup vs baseline: ...x
```

Exit status is 0 for success, 1 for numerical failures, 2 for configuration or
execution errors, and 77 for an unavailable CUDA GPU. CTest treats 77 as a GPU
test skip, which does **not** prove the GPU environment works.

## Nsight Compute: separate profiling run

After registering a real variant, profile one shape:

```bash
mkdir -p results
/opt/nvidia/nsight-compute/2026.4.0/ncu \
  --profile-from-start off --set basic -o results/v2-128x4096 \
  ./build-team/ppl_bench --impl v2 --mode profile --rows 128 --cols 4096
```

The runner performs normal correctness checking and warmup outside the capture,
then brackets **one complete callback** with `cudaProfilerStart/Stop`. For V1,
both kernels are captured. It validates again afterward and does not report
benchmark latencies. D can collect more detailed sections for registers,
occupancy, and memory behavior in a separate profiling experiment.

GPU performance counters must be available in the Windows NVIDIA driver for
WSL profiling. An `ERR_NVGPUCTRPERM` message is a profiling-permission problem,
not a failed numerical test. The lab's profiling smoke test was checked during
setup; see `VERIFICATION.md` for this implementation's validation results.

## Dependencies and build notes

- C++17 compiler and standard library: CPU code and command-line runner.
- CUDA toolkit (`nvcc`, CUDA runtime): device compilation, events, allocations.
- CMake + Ninja: build configuration and compilation.
- CTest: automated test execution (comes with CMake).
- Python 3 standard library: end-to-end test orchestration; no pip packages.
- Nsight Compute: separate profiling, optional for normal validation/timing.
- Tailscale + SSH: access to the WSL lab environment, outside this codebase.

PyTorch, NumPy, Triton, and cuDNN are not dependencies. Default architecture is
`sm_75` for GTX 1660 SUPER. Override with `-DPPL_CUDA_ARCHITECTURES=...` on a
different GPU. `-DBUILD_TESTING=OFF` disables fixture/test targets and removes the
Python requirement. Keep a separate build directory per configuration; do not
let several people reconfigure the same build directory simultaneously.

Use the lab's Linux filesystem for builds. The V0 source also has a local Mac
mirror, but CUDA compilation and GPU execution must happen on the lab machine.
