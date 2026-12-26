import csv, glob, re, sys, os
UNIT = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9,
        "KB": 1e3, "MB": 1e6, "GB": 1e9}
def load(path):
    rows = []
    with open(path) as f:
        lines = [l for l in f if l.startswith('"')]
    for r in csv.DictReader(lines):
        rows.append(r)
    return rows
print(f"{'version':8} {'N':>5} {'H':>6} {'kernels':>7} {'read MB':>9} {'write MB':>9} {'copies':>7}  L2 hit per kernel")
for path in sorted(sum((glob.glob(p) for p in sys.argv[1:]), [])):
    m = re.search(r"(v\d)-(\d+)x(\d+)\.csv$", os.path.basename(path))
    if not m: continue
    ver, n, h = m.group(1), int(m.group(2)), int(m.group(3))
    rows = load(path)
    rd = wr = 0.0; hits = []; kernels = set()
    for r in rows:
        name, unit, val = r["Metric Name"], r["Metric Unit"], float(r["Metric Value"].replace(",", ""))
        kernels.add((r.get("ID"), r.get("Kernel Name")))
        if name == "dram__bytes_read.sum":  rd += val * UNIT.get(unit, 1)
        if name == "dram__bytes_write.sum": wr += val * UNIT.get(unit, 1)
        if name == "lts__t_sector_hit_rate.pct": hits.append(f"{val:.1f}%")
    arr = n * h * 4
    print(f"{ver:8} {n:>5} {h:>6} {len(kernels):>7} {rd/1e6:>9.1f} {wr/1e6:>9.1f} {(rd+wr)/arr:>7.2f}  {', '.join(hits)}")
