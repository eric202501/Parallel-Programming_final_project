# V0 verification record

Verified on **2026-11-14** in `/home/ppl_project/v0` on the lab desktop.

## Environment

| Item | Observed value |
|---|---|
| GPU | NVIDIA GeForce GTX 1660 SUPER, 22 SMs, compute capability 7.5 |
| Device memory | 6,442,123,264 bytes |
| OS | Ubuntu under WSL 2; Linux 6.18.58.1-microsoft-standard-WSL2 |
| C++ compiler | GNU 15.2.0, C++17 |
| CUDA compiler | NVIDIA 13.5.37 |
| CUDA runtime / driver API | 13.5 / 13.5 |
| Nsight Compute | 2026.4.0 |
| CMake / Ninja | 4.2.3 / 1.13.2 |
| Python | 3.14.4, standard library only |
| Build | Release, `sm_75`, no fast-math option |

Exact commands, compiler flags, UTC timestamps, and cache policies are also
stored beside each result CSV in its `.meta.txt` file.

## Completed checks

| Check | Result | Evidence on the lab machine |
|---|---|---|
| CMake configure and compilation | Passed | `results/configure.log`, `results/build.log` |
| CPU/reference/validator contract | 41 checks passed | `results/ctest.log` |
| CUDA/CSV/error-path integration | 31 checks passed | `results/ctest.log`, `build/test-results/` |
| Full CPU reference suite | All 65 cases generated | `results/v0-full.csv` |
| Full GPU harness suite | 65 / 65 PASS; zero numerical failures | `results/harness-full.csv` |
| CUDA and host timing | Positive timings; ordered statistics; all raw trials exported | `build/test-results/fixture-bench.csv*` |
| Nsight capture | Both kernels captured; validation passed | `results/harness-profile.log`, `results/harness-profile.ncu-repz` |
| Shared folder access | `eric`, `max910329`, `iandy`, `jasper` are in `ppl`; V0 files have group write ACLs | Linux group and ACL inspection |

The full suite covers 42 proposal shapes and 23 edge cases. It checked
**84,378,566 output values** against the CPU reference. The largest case is
`N=2048, H=16384` (33,554,432 output values).

For the test-only GPU fixture across the full suite:

- Maximum absolute error: `1.19209254912e-7`.
- Maximum tolerance ratio: `0.000567478780159` (passing threshold: `1`).

The fixture uses sequential double-precision GPU arithmetic and a separate
workspace-copy kernel. It is deliberately independent of B/C/D's optimized
kernels and exercises the common interface, stream, workspace, validator, and
two-kernel timing/profiling path. These results verify the harness; **they do
not establish correctness or performance of V1, V2, V3, or V4**.

## Failure detection

Automated tests confirmed that the harness:

- Rejects a numerically wrong kernel and reports `FAIL`.
- Detects an unwritten output, including its row and column.
- Rejects mutation of read-only input X and reports `ERROR`.
- Detects a kernel that becomes incorrect after initial validation.
- Suppresses benchmark timings whenever validation fails.
- Rejects NaN/infinity, invalid dimensions, invalid tolerances, and malformed CLI options.
- Checks the CPU oracle against hand-computed examples and a case requiring
  double accumulation to retain small squared contributions.

## Reproduce

```bash
cd /home/ppl_project/v0
ctest --test-dir build --output-on-failure -V

./build/ppl_bench --impl v0 --suite full \
  --csv results/v0-full.csv

./build/ppl_fixture_runner --impl fixture_serial --suite full \
  --csv results/harness-full.csv

# A new report filename avoids replacing an existing Nsight report.
/opt/nvidia/nsight-compute/2026.4.0/ncu --profile-from-start off --set basic \
  -o results/harness-profile-repeat \
  ./build/ppl_fixture_runner --impl fixture_serial --mode profile \
  --rows 8 --cols 129 --warmup 2
```

Once a teammate provides an implementation, register it as described in
`README.md`, run the full correctness suite, and only then collect its timings.
The launch interface and common result format are ready for that integration.
