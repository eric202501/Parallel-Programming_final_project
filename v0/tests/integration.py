"""End-to-end harness contracts; Python standard library only."""
import csv
import math
import pathlib
import subprocess
import sys

fixture, production, output = sys.argv[1:]
out = pathlib.Path(output)
out.mkdir(parents=True, exist_ok=True)
checks = 0


def run(args, expected=0, binary=fixture):
    result = subprocess.run([binary, *args], text=True, capture_output=True, timeout=120)
    if result.returncode == 77:
        print(result.stderr)
        sys.exit(77)
    if result.returncode != expected:
        raise AssertionError(f"Expected exit {expected}, got {result.returncode}: {args}\n{result.stdout}\n{result.stderr}")
    return result


def rows(path):
    with path.open(newline="") as file:
        result = list(csv.DictReader(file))
    assert result and all(None not in row for row in result), "CSV column alignment"
    return result


def require(condition, message):
    global checks
    checks += 1
    if not condition:
        raise AssertionError(message)


# Uses two kernels and real scratch memory on the provided nondefault stream.
quick = out / "fixture-quick.csv"
run(["--impl", "fixture_serial", "--suite", "quick", "--csv", str(quick)])
result = rows(quick)
require(len(result) == 10 and all(r["status"] == "PASS" for r in result), "Quick correctness suite")
require(all(int(r["checked"]) == int(r["N"]) * int(r["H"]) for r in result), "Every output is checked")
require(all(float(r["max_tolerance_ratio"]) <= 1 for r in result), "Elementwise tolerance report")
require(all(not r["gpu_median_us"] for r in result), "Verify mode has no fabricated timings")

edge = out / "fixture-edge.csv"
run(["--impl", "fixture_serial", "--suite", "edge", "--csv", str(edge)])
require(len(rows(edge)) == 23 and all(r["status"] == "PASS" for r in rows(edge)), "Irregular-size edge suite")

bench = out / "fixture-bench.csv"
run(["--impl", "fixture_serial", "--rows", "8", "--cols", "129", "--mode", "bench",
     "--warmup", "2", "--repeats", "5", "--trials", "3", "--baseline", "fixture_serial", "--csv", str(bench)])
measured = rows(bench)[0]
require(measured["status"] == "PASS" and float(measured["gpu_speedup"]) == 1, "GPU baseline ratio")
for prefix in ("gpu", "host"):
    values = [float(measured[f"{prefix}_{key}_us"]) for key in ("min", "p25", "median", "p75", "max")]
    require(all(math.isfinite(x) and x > 0 for x in values) and values == sorted(values), f"{prefix} timing statistics")
require(len(rows(pathlib.Path(str(bench) + ".trials.csv"))) == 6, "All raw timing trials are exported")
metadata = pathlib.Path(str(bench) + ".meta.txt").read_text()
require("GPU:" in metadata and "CUDA flags:" in metadata and "Cache policy:" in metadata, "Reproducibility metadata")

for name, code in (("fixture_wrong", 1), ("fixture_missing", 1), ("fixture_mutates", 2), ("fixture_late_bad", 1)):
    path = out / f"{name}.csv"
    run(["--impl", name, "--rows", "3", "--cols", "33", "--mode", "bench",
         "--warmup", "0", "--repeats", "2", "--trials", "1", "--csv", str(path)], code)
    row = rows(path)[0]
    require(row["status"] == ("ERROR" if code == 2 else "FAIL"), f"Detect {name}")
    require(not row["gpu_median_us"] and not row["host_median_us"], f"Do not publish invalid timings: {name}")
    if name == "fixture_missing":
        require(row["first_failure_row"] == "2" and row["first_failure_col"] == "32", "Missing-write coordinates")
    if name == "fixture_mutates":
        require("modified read-only input X" in row["error"], "Input mutation diagnosis")

profile = run(["--impl", "fixture_serial", "--rows", "3", "--cols", "33", "--mode", "profile", "--warmup", "0"])
require("Profiling capture completed" in profile.stdout and "GPU event:" not in profile.stdout, "Profile mode excludes benchmark timings")

cpu = out / "cpu.csv"
run(["--impl", "v0", "--rows", "3", "--cols", "33", "--csv", str(cpu)], binary=production)
row = rows(cpu)[0]
require(row["status"] == "REFERENCE" and not row["checked"], "CPU oracle does not validate itself")
for args in (["--rows", "0", "--cols", "1"], ["--rows", "1"], ["--epsilon", "0"],
             ["--rtol", "nan"], ["--repeats", "0"], ["--suite", "bad"],
             ["--mode", "bench", "--impl", "v0"], ["--impl", "does_not_exist"],
             ["--rows", "3", "--cols", "33", "--suite", "quick"]):
    run(args, 2, binary=production)
    checks += 1

print(f"PASS: {checks} end-to-end CUDA/CSV/error-path checks (test fixtures only).")
