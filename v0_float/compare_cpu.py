"""把 v0_float（CPU 循序）和任意 GPU 版本的 benchmark 結果放在一起，算 speedup。

用法：
  python3 compare_cpu.py <v0_float.csv 或 glob> 名稱=<GPU csv glob>[@implementation] [...] [-o 輸出.csv]

例子：
  python3 compare_cpu.py "results/v0f-run?.csv" \
      V1="../v1/results/v1-bench-final-run?.csv" \
      V2="../v2/results/v2-bench-final-run?.csv" \
      -o results/speedup_vs_cpu.csv

- glob 符合多個檔案時（多次 run），每個尺寸取各次的中位數。
- 一個 CSV 裡有多個版本時（例如 V3、V4 的結果），在 glob 後面加 @名稱 只取該版本，
  例如 V4="../v4/results/xxx/run?.csv@v4_fk"。
- 只使用 status 為 PASS 且有時間的列。speedup = CPU 時間 ÷ GPU 時間。
"""
import csv, glob, re, statistics, sys

def pick(row, *names):
    lower = {k.lower(): v for k, v in row.items()}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    return None

def files_of(pattern):
    # 只取主報告，排除 .trials.csv / .meta.txt
    return sorted(p for p in glob.glob(pattern) if not re.search(r"\.csv\.", p))

def load(pattern, impl=None, time_cols=("median_us", "gpu_median_us")):
    files = files_of(pattern)
    if not files:
        sys.exit(f"找不到檔案：{pattern}")
    data = {}
    for path in files:
        with open(path) as f:
            for r in csv.DictReader(f):
                if impl and (pick(r, "implementation") or "") != impl:
                    continue
                if (pick(r, "status") or "PASS") != "PASS":
                    continue
                t = next((pick(r, c) for c in time_cols if pick(r, c)), None)
                n, h = pick(r, "n", "rows"), pick(r, "h", "cols")
                if not t or n is None or h is None:
                    continue
                data.setdefault((int(n), int(h)), []).append(float(t))
    if not data:
        sys.exit(f"{pattern}{'@' + impl if impl else ''} 沒有可用的資料（檢查欄位名稱或 @implementation）")
    return {k: statistics.median(v) for k, v in data.items()}, len(files)

def main(argv):
    out = None
    if "-o" in argv:
        i = argv.index("-o"); out = argv[i + 1]; del argv[i:i + 2]
    if len(argv) < 2:
        sys.exit(__doc__)
    cpu, ncpu = load(argv[0], time_cols=("median_us",))
    gpus = []
    for spec in argv[1:]:
        label, _, rest = spec.partition("=")
        pattern, _, impl = rest.partition("@")
        times, nf = load(pattern, impl or None, time_cols=("gpu_median_us",))
        gpus.append((label, times, nf))

    print(f"CPU 檔案數：{ncpu}；" + "；".join(f"{l} 檔案數：{nf}" for l, _, nf in gpus))
    keys = sorted(set(cpu).intersection(*[set(t) for _, t, _ in gpus]))
    head = f"{'N':>6} {'H':>6} {'CPU us':>11}" + "".join(f" {l + ' us':>10} {l + ' x':>8}" for l, _, _ in gpus)
    print(head)
    rows = []
    for k in keys:
        line = f"{k[0]:>6} {k[1]:>6} {cpu[k]:>11.2f}"
        rec = [k[0], k[1], f"{cpu[k]:.3f}"]
        for _, t, _ in gpus:
            line += f" {t[k]:>10.2f} {cpu[k] / t[k]:>7.2f}x"
            rec += [f"{t[k]:.3f}", f"{cpu[k] / t[k]:.3f}"]
        print(line)
        rows.append(rec)
    if out:
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["n", "h", "cpu_us"] + [c for l, _, _ in gpus for c in (f"{l}_us", f"{l}_speedup_vs_cpu")])
            w.writerows(rows)
        print(f"\n已輸出：{out}")

if __name__ == "__main__":
    main(sys.argv[1:])