import csv, sys, glob, re, statistics

def pick(row, *names):
    lower = {k.lower(): v for k, v in row.items()}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    raise KeyError(f"找不到欄位 {names}，實際欄位：{list(row.keys())}")

def load_runs(pattern):
    runs = {}
    for path in glob.glob(pattern):
        k = int(re.search(r"run(\d+)", path).group(1))
        with open(path) as f:
            for r in csv.DictReader(f):
                t = pick(r, "gpu_median_us")
                if pick(r, "status") != "PASS" or not t:
                    continue
                key = (int(pick(r, "n", "rows")), int(pick(r, "h", "cols")))
                runs.setdefault(key, {})[k] = float(t)
    return runs

v1, v2 = load_runs(sys.argv[1]), load_runs(sys.argv[2])
out = sys.argv[3] if len(sys.argv) > 3 else "speedup_summary.csv"

print(f"{'N':>6} {'H':>6} {'runs':>4}  {'V1 med':>9} {'V2 med':>9}  {'speedup':>7}  {'每次 speedup 範圍':>16}")
with open(out, "w") as f:
    f.write("n,h,runs,v1_median_us,v2_median_us,speedup,speedup_min,speedup_max\n")
    for key in sorted(v1.keys() & v2.keys()):
        common = sorted(v1[key].keys() & v2[key].keys())
        a = statistics.median(v1[key][k] for k in common)
        b = statistics.median(v2[key][k] for k in common)
        per = [v1[key][k] / v2[key][k] for k in common]
        print(f"{key[0]:>6} {key[1]:>6} {len(common):>4}  {a:>9.2f} {b:>9.2f}  {a/b:>6.2f}x  {min(per):>6.2f}–{max(per):.2f}")
        f.write(f"{key[0]},{key[1]},{len(common)},{a:.3f},{b:.3f},{a/b:.4f},{min(per):.4f},{max(per):.4f}\n")
print(f"\n已輸出：{out}")
