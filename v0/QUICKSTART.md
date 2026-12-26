# V0 quick start

Run these commands **inside the lab desktop's WSL Ubuntu**, either locally or
after connecting through SSH. All code is in `/home/ppl_project/v0`.

## 1. Run the existing V0

```bash
cd /home/ppl_project/v0
./build/ppl_bench --impl v0 --suite quick --csv results/v0-quick.csv
```

This generates the expected answers using the CPU. `REFERENCE` means that the
CPU answer is ready; it does not mean a teammate's GPU kernel has passed.

## 2. Rebuild and test after editing

```bash
cd /home/ppl_project/v0
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc
cmake --build build -j 4
ctest --test-dir build --output-on-failure
```

## 3. What teammates need to provide

Implement the launch function in `include/ppl/gpu.hpp`, and register it using
`examples/team_adapter.cu`. The callback receives device pointers, dimensions,
epsilon, preallocated workspace, and a CUDA stream. It must launch the complete
operator, write every output, and leave the inputs unchanged.

See **Connect a teammate's implementation** in [README.md](README.md) for the
copy-and-paste build command. V1 through V4 belong in their respective folders;
the harness stays in V0. Use a separate build directory for each team member.

After the team's V1 is registered and built as `build-team/ppl_bench`:

```bash
# Correctness first: all 42 regular shapes and 23 edge cases.
./build-team/ppl_bench --impl v1 --suite full \
  --csv results/v1-correctness.csv

# Measure only after correctness passes. Run GPU experiments one at a time.
./build-team/ppl_bench --impl v1 --mode bench --suite sweep \
  --csv results/v1-benchmark.csv
```

## 4. Read the results

| Output | Meaning |
|---|---|
| `REFERENCE` | CPU expected answers generated |
| `PASS` | Every GPU output satisfies the tolerance |
| `FAIL` | Numerical mismatch; the first failing row and column are shown |
| `ERROR` | Execution or interface error; read the accompanying message |
| `GPU event ... us` | GPU stream elapsed time per complete operator |
| `Host + sync ... us` | Host invocation and completion latency |

Each `--csv results/name.csv` writes:

- `name.csv`: correctness and timing summary, suitable for spreadsheets.
- `name.csv.trials.csv`: raw timing trials.
- `name.csv.meta.txt`: hardware, compiler, flags, command, and timing conditions.

GPU benchmark times are reported only for passing implementations. The
`ppl_fixture_runner` executable contains test kernels used to verify the harness;
its results are **not V1/V2/V3/V4 performance results**.

The already-run checks are recorded in [VERIFICATION.md](VERIFICATION.md).
