#!/usr/bin/env python3
"""彙整 profile.sh 產生的 Nsight Compute raw metrics（只用標準函式庫）。

用法：
  python3 ncu_summary.py results/ncu-TAG [-o results/ncu-TAG-summary.csv]

主要看的欄位：
  DRAM 份數   DRAM 讀＋寫的 bytes ÷ 一份陣列的 bytes（N×H×4）。
              每個版本都要讀 X、R 兩次並寫 Y：
              ≈ 5 份 → 第二輪重讀全部回到 DRAM；≈ 3 份 → 第二輪重讀全部命中 cache。
  L2 hit      L2 的 sector 命中率；L1 hit 同理。
  DRAM GB/s   Nsight 量到的 DRAM 頻寬（Nsight 會固定時脈，只用來比較版本之間，不是正式數字）
  occupancy   實際平均同時在跑的 warp 數 ÷ 硬體上限（achieved）與理論值（theoretical）。
  stall       每發出一條指令平均有幾個 warp 卡在：
                long_sb  等 global memory 回來（long scoreboard）
                barrier  等 __syncthreads()
"""
import argparse
import csv
import glob
import os
import re
import sys

# (欄名, metric 名稱)；找不到的 metric 顯示為空白，不中斷
METRICS = [
    ("time_us", "gpu__time_duration.sum"),
    ("dram_read", "dram__bytes_read.sum"),
    ("dram_write", "dram__bytes_write.sum"),
    ("dram_gbps", "dram__bytes.sum.per_second"),
    ("l2_hit", "lts__t_sector_hit_rate.pct"),
    ("l1_hit", "l1tex__t_sector_hit_rate.pct"),
    ("occ_achieved", "sm__warps_active.avg.pct_of_peak_sustained_active"),
    ("occ_theory", "sm__maximum_warps_per_active_cycle_pct"),
    ("waves", "launch__waves_per_multiprocessor"),
    ("regs", "launch__registers_per_thread"),
    ("grid", "launch__grid_size"),
    ("block", "launch__block_size"),
    ("stall_long_sb", "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"),
    ("stall_barrier", "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"),
    ("issue_active", "sm__inst_executed.avg.per_cycle_active"),
]


def read_raw(path):
    """回傳 [(kernel 名稱, {metric: (value, unit)})]。第二列是單位列。"""
    with open(path, newline="") as f:
        lines = [l for l in f if not l.startswith("==")]
    rows = list(csv.reader(lines))
    if len(rows) < 3:
        return []
    header, units, data = rows[0], rows[1], rows[2:]
    out = []
    for r in data:
        rec = {h: (v, u) for h, v, u in zip(header, r, units)}
        out.append((rec.get("Kernel Name", ("?", ""))[0], rec))
    return out


def number(rec, metric):
    if metric not in rec:
        return None
    v, unit = rec[metric]
    v = v.replace(",", "")
    try:
        x = float(v)
    except ValueError:
        return None
    # --print-units base：時間是 ns、bytes 是 byte
    if metric == "gpu__time_duration.sum" and unit in ("ns", "nsecond", ""):
        x /= 1000.0
    if metric == "dram__bytes.sum.per_second" and unit in ("byte/second", "byte/s", ""):
        x /= 1e9
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir")
    p.add_argument("-o", "--output")
    args = p.parse_args()

    records = []
    missing = set()
    for path in sorted(glob.glob(os.path.join(args.dir, "*.csv"))):
        m = re.fullmatch(r"(.+)_N(\d+)_H(\d+)\.csv", os.path.basename(path))
        if not m:
            continue
        impl, n, h = m.group(1), int(m.group(2)), int(m.group(3))
        kernels = read_raw(path)
        if not kernels:
            print(f"略過（沒有 kernel 資料）：{path}", file=sys.stderr)
            continue
        for kname, rec in kernels:
            row = {"impl": impl, "n": n, "h": h, "kernel": re.sub(r"\(.*", "", kname)}
            for col, metric in METRICS:
                val = number(rec, metric)
                if val is None:
                    missing.add(metric)
                row[col] = val
            array_bytes = n * h * 4
            if row["dram_read"] is not None and row["dram_write"] is not None:
                row["dram_copies"] = (row["dram_read"] + row["dram_write"]) / array_bytes
            else:
                row["dram_copies"] = None
            records.append(row)

    if not records:
        sys.exit(f"{args.dir} 底下沒有可用的 CSV")
    if missing:
        print("這些 metric 在報告裡找不到，顯示為空白：" + ", ".join(sorted(missing)), file=sys.stderr)

    def f(v, fmt):
        return format(v, fmt) if v is not None else "-"

    print(f"{'N':>5} {'H':>6} {'版本':>9} {'DRAM份數':>8} {'DRAM GB/s':>9} {'L2hit%':>7} {'L1hit%':>7} "
          f"{'occ實際%':>8} {'occ理論%':>8} {'waves':>6} {'regs':>4} {'long_sb':>7} {'barrier':>7} {'ncu時間us':>9}")
    for r in sorted(records, key=lambda r: (r["n"], r["h"], r["impl"])):
        print(f"{r['n']:>5} {r['h']:>6} {r['impl']:>9} {f(r['dram_copies'], '8.2f')} {f(r['dram_gbps'], '9.1f')} "
              f"{f(r['l2_hit'], '7.1f')} {f(r['l1_hit'], '7.1f')} {f(r['occ_achieved'], '8.1f')} "
              f"{f(r['occ_theory'], '8.1f')} {f(r['waves'], '6.2f')} {f(r['regs'], '4.0f')} "
              f"{f(r['stall_long_sb'], '7.2f')} {f(r['stall_barrier'], '7.2f')} {f(r['time_us'], '9.2f')}")

    if args.output:
        cols = ["n", "h", "impl", "kernel", "dram_copies"] + [c for c, _ in METRICS]
        with open(args.output, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in records:
                w.writerow({c: r[c] for c in cols})
        print(f"已輸出：{args.output}")


if __name__ == "__main__":
    main()
