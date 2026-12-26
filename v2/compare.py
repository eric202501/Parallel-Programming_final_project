import csv, sys

def pick(row, *names):
    # 欄位名稱不分大小寫，找到第一個存在的就用
    lower = {k.lower(): v for k, v in row.items()}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    raise KeyError(f"找不到欄位 {names}，實際欄位：{list(row.keys())}")

def load(path):
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            status = pick(r, "status")
            t = pick(r, "gpu_median_us")
            if status != "PASS" or not t:
                continue
            key = (int(pick(r, "n", "rows")), int(pick(r, "h", "cols")), pick(r, "pattern"))
            rows[key] = float(t)
    return rows

base, new = load(sys.argv[1]), load(sys.argv[2])
print(f"{'N':>6} {'H':>6} {'pattern':>18}  {'V1 us':>10} {'V2 us':>10}  speedup")
for k in sorted(base.keys() & new.keys()):
    a, b = base[k], new[k]
    print(f"{k[0]:>6} {k[1]:>6} {k[2]:>18}  {a:>10.2f} {b:>10.2f}  {a/b:6.2f}x")
