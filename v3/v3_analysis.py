#!/usr/bin/env python3
"""V3 benchmark 分析（只用 Python 標準函式庫）。

三個子命令，依序使用：

1. aggregate：把 run_bench.sh 的多次結果合成一份，每個 (N, H, 版本) 取各次 gpu_median_us 的中位數
     python3 v3_analysis.py aggregate results/calib-final -o results/calib-final.csv

2. policy：由 calibration 結果訂出 dispatcher 規則，輸出 policy.json 與 v3_policy.inc
     python3 v3_analysis.py policy results/calib-final.csv -o results/policy.json --inc v3_policy.inc
   重新編譯（./build.sh）後規則即固定；之後不要再依 held-out 結果修改。

3. evaluate：在 held-out 尺寸上比較 dispatcher、best fixed 與 oracle
     python3 v3_analysis.py evaluate results/heldout-final.csv results/policy.json -o results/heldout-eval.csv

名詞：
  oracle      每個尺寸各自量到最快的候選設定（事後才知道，當作上限參考）
  best fixed  所有尺寸都用同一個設定時，calibration 上整體最好的那個（geomean 最小）
  tie         與最快的設定差距在門檻內（預設 3%）視為平手
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime

DEFAULT_CANDIDATES = ["v3w4", "v3w8", "v3b128", "v3b256", "v3b512"]
DEFAULT_TIE = 0.03


def geomean(values):
    values = list(values)
    return math.exp(sum(math.log(v) for v in values) / len(values))


def config_name(impl):
    """v3w8 → W8、v3b256 → B256（對應 v3.cu 的 enum class Config）。"""
    m = re.fullmatch(r"v3([wb])(\d+)", impl)
    if not m:
        sys.exit(f"{impl} 不是 dispatcher 可選的候選設定（格式需為 v3w<warps> 或 v3b<threads>）")
    return m.group(1).upper() + m.group(2)


def family(impl):
    return "warp" if impl.startswith("v3w") else "block"


def nearest(grid, v):
    """grid 已排序；回傳在 log 尺度上最接近 v 的索引，剛好在中間時取較大的。
    用整數比較 v*v 與相鄰兩點的乘積（幾何中點），與 v3.cu 的寫法完全相同。"""
    idx = 0
    for i in range(len(grid) - 1):
        if v * v >= grid[i] * grid[i + 1]:
            idx = i + 1
    return idx


# ---------------------------------------------------------------------------
# 讀檔
# ---------------------------------------------------------------------------
def load_aggregate(path):
    """回傳 {(n, h): {impl: row}}，row 的數值欄位已轉成 float。"""
    table = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ("gpu_median_us", "gpu_min_us", "gpu_max_us", "host_median_us"):
                r[k] = float(r[k]) if r[k] else None
            r["runs"] = int(r["runs"])
            table[(int(r["n"]), int(r["h"]))][r["impl"]] = r
    return table


def need(shape_rows, impl, shape):
    if impl not in shape_rows:
        sys.exit(f"N={shape[0]} H={shape[1]} 缺少 {impl} 的結果")
    return shape_rows[impl]["gpu_median_us"]


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------
def cmd_aggregate(args):
    paths = sorted(p for p in glob.glob(os.path.join(args.dir, "**", "*.csv"), recursive=True)
                   if not p.endswith(".trials.csv"))
    if not paths:
        sys.exit(f"{args.dir} 底下找不到 CSV")
    gpu = defaultdict(dict)    # (n, h, impl) -> {run: us}
    host = defaultdict(dict)
    problems = []
    for path in paths:
        m = re.search(r"run(\d+)", path)
        if not m:
            sys.exit(f"無法從路徑判斷是第幾次 run：{path}")
        run = int(m.group(1))
        with open(path) as f:
            for r in csv.DictReader(f):
                key = (int(r["N"]), int(r["H"]), r["implementation"])
                if r["status"] != "PASS" or not r["gpu_median_us"]:
                    problems.append(f"{path}: {key} status={r['status']} {r['error']}")
                    continue
                gpu[key][run] = float(r["gpu_median_us"])
                host[key][run] = float(r["host_median_us"])
    for p in problems:
        print("略過（未通過或沒有計時）：", p, file=sys.stderr)

    with open(args.output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "h", "impl", "runs", "gpu_median_us", "gpu_min_us", "gpu_max_us", "host_median_us"])
        for key in sorted(gpu):
            g = list(gpu[key].values())
            w.writerow([*key, len(g), f"{statistics.median(g):.3f}", f"{min(g):.3f}", f"{max(g):.3f}",
                        f"{statistics.median(host[key].values()):.3f}"])

    runs_per_key = {len(v) for v in gpu.values()}
    print(f"讀取 {len(paths)} 個檔案，{len(gpu)} 組 (N, H, 版本)，每組 run 數：{sorted(runs_per_key)}")
    if len(runs_per_key) > 1:
        print("注意：各組的 run 數不一致，可能有某次中斷或未通過。", file=sys.stderr)

    table = load_aggregate(args.output)
    impls = sorted({i for rows in table.values() for i in rows})
    print(f"\n各尺寸的 GPU 時間（µs，{max(runs_per_key)} 次中位數），* 為最快：")
    print(f"{'N':>6} {'H':>6} " + " ".join(f"{i:>9}" for i in impls))
    for (n, h), rows in sorted(table.items()):
        best = min(rows, key=lambda i: rows[i]["gpu_median_us"])
        cells = []
        for i in impls:
            if i not in rows:
                cells.append(f"{'-':>9}")
            else:
                cells.append(f"{rows[i]['gpu_median_us']:>8.2f}{'*' if i == best else ' '}")
        print(f"{n:>6} {h:>6} " + " ".join(cells))
    print(f"\n已輸出：{args.output}")


# ---------------------------------------------------------------------------
# policy
# ---------------------------------------------------------------------------
def cmd_policy(args):
    table = load_aggregate(args.aggregate)
    cands = args.candidates
    for c in cands:
        config_name(c)
    n_grid = sorted({n for n, _ in table})
    h_grid = sorted({h for _, h in table})
    missing = [(n, h) for n in n_grid for h in h_grid if (n, h) not in table]
    if missing:
        sys.exit(f"calibration 資料不是完整的格子，缺少：{missing}")

    times = {s: {c: need(table[s], c, s) for c in cands} for s in table}
    oracle = {s: min(t.values()) for s, t in times.items()}
    fixed_score = {c: geomean(times[s][c] / oracle[s] for s in times) for c in cands}
    best_fixed = min(cands, key=fixed_score.get)

    chosen = {}
    for s, t in times.items():
        best = min(t, key=t.get)
        # 平手時用 best fixed，避免雜訊決定規則，也讓規則比較單純
        chosen[s] = best_fixed if t[best_fixed] <= t[best] * (1 + args.tie) else best
    policy_score = geomean(times[s][chosen[s]] / oracle[s] for s in times)

    print("各候選設定若固定用於所有尺寸，相對 oracle 的 geomean 慢幾倍：")
    for c in sorted(cands, key=fixed_score.get):
        print(f"  {c:>7}  {fixed_score[c]:.4f}{'  ← best fixed' if c == best_fixed else ''}")
    print(f"\ndispatcher 規則（tie 門檻 {args.tie:.0%}，平手時選 {best_fixed}）：")
    corner = "N\\H"
    print(f"{corner:>6} " + " ".join(f"{h:>6}" for h in h_grid))
    for n in n_grid:
        print(f"{n:>6} " + " ".join(f"{config_name(chosen[(n, h)]):>6}" for h in h_grid))
    print(f"\ncalibration 上（in-sample）：規則相對 oracle {policy_score:.4f}，best fixed {fixed_score[best_fixed]:.4f}")

    policy = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": os.path.abspath(args.aggregate),
        "source_md5": hashlib.md5(open(args.aggregate, "rb").read()).hexdigest(),
        "candidates": cands,
        "tie_threshold": args.tie,
        "best_fixed": best_fixed,
        "fixed_geomean_vs_oracle": {c: round(v, 5) for c, v in fixed_score.items()},
        "n_grid": n_grid,
        "h_grid": h_grid,
        "table": [[chosen[(n, h)] for h in h_grid] for n in n_grid],
    }
    with open(args.output, "w") as f:
        json.dump(policy, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"已輸出：{args.output}")

    if args.inc:
        write_inc(args.inc, policy)
        print(f"已輸出：{args.inc}（重新編譯後生效）")


def write_inc(path, policy):
    rows = ",\n".join("    {" + ", ".join(f"Config::{config_name(c)}" for c in row) + "}"
                      for row in policy["table"])
    text = f"""// 由 v3_analysis.py policy 產生，請勿手動修改。
// 來源：{policy['source']}（md5 {policy['source_md5']}）
// 產生時間：{policy['created']}；tie 門檻 {policy['tie_threshold']:.0%}；best fixed = {policy['best_fixed']}
// 查表方式：N、H 各自取 log 尺度上最近的格點（剛好在中間時取較大的）。
namespace policy {{
constexpr std::size_t kN[] = {{{", ".join(map(str, policy['n_grid']))}}};
constexpr std::size_t kH[] = {{{", ".join(map(str, policy['h_grid']))}}};
constexpr Config kTable[][{len(policy['h_grid'])}] = {{
{rows}
}};
}}  // namespace policy
"""
    with open(path, "w") as f:
        f.write(text)


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------
def cmd_evaluate(args):
    table = load_aggregate(args.aggregate)
    policy = json.load(open(args.policy))
    cands, best_fixed = policy["candidates"], policy["best_fixed"]
    n_grid, h_grid = policy["n_grid"], policy["h_grid"]
    tol = args.within

    records = []
    for s in sorted(table):
        rows = table[s]
        t = {c: need(rows, c, s) for c in cands}
        oracle_impl = min(t, key=t.get)
        predicted = policy["table"][nearest(n_grid, s[0])][nearest(h_grid, s[1])]
        measured = rows.get("v3")
        disp = measured["gpu_median_us"] if measured else t[predicted]
        rec = {
            "n": s[0], "h": s[1],
            "oracle_impl": oracle_impl, "oracle_us": t[oracle_impl],
            "dispatch_impl": predicted, "dispatch_us": disp,
            "dispatch_measured": bool(measured),
            "best_fixed_us": t[best_fixed],
            "dispatch_vs_oracle": disp / t[oracle_impl],
            "best_fixed_vs_oracle": t[best_fixed] / t[oracle_impl],
            "host_overhead_us": (measured["host_median_us"] - rows[predicted]["host_median_us"]) if measured else None,
            "v2_over_v3b256": (rows["v2"]["gpu_median_us"] / t["v3b256"]) if "v2" in rows and "v3b256" in t else None,
        }
        if measured and abs(disp / t[predicted] - 1) > 0.10:
            print(f"注意：N={s[0]} H={s[1]} 的 v3 時間 {disp:.2f} µs 與預測選中的 {predicted} "
                  f"{t[predicted]:.2f} µs 差超過 10%，確認 v3_policy.inc 是否與 {args.policy} 一致並已重新編譯。",
                  file=sys.stderr)
        records.append(rec)

    print(f"{'N':>6} {'H':>6}  {'oracle':>8} {'µs':>8}  {'dispatch':>8} {'µs':>8} {'/oracle':>7}  "
          f"{best_fixed:>8} {'/oracle':>7}")
    for r in records:
        print(f"{r['n']:>6} {r['h']:>6}  {r['oracle_impl']:>8} {r['oracle_us']:>8.2f}  "
              f"{r['dispatch_impl']:>8} {r['dispatch_us']:>8.2f} {r['dispatch_vs_oracle']:>7.3f}  "
              f"{r['best_fixed_us']:>8.2f} {r['best_fixed_vs_oracle']:>7.3f}")

    k = len(records)
    d = [r["dispatch_vs_oracle"] for r in records]
    b = [r["best_fixed_vs_oracle"] for r in records]
    src = "實測 v3" if all(r["dispatch_measured"] for r in records) else "依規則預測（資料中沒有 v3）"
    print(f"\n共 {k} 個尺寸；dispatcher 時間來源：{src}")
    print(f"  dispatcher：相對 oracle geomean {geomean(d):.4f}，最差 {max(d):.3f}，"
          f"{sum(x <= 1 + tol for x in d)}/{k} 個在 oracle 的 {tol:.0%} 以內，"
          f"{sum(r['dispatch_impl'] == r['oracle_impl'] for r in records)}/{k} 個選中 oracle")
    print(f"  best fixed（{best_fixed}）：相對 oracle geomean {geomean(b):.4f}，最差 {max(b):.3f}，"
          f"{sum(x <= 1 + tol for x in b)}/{k} 個在 oracle 的 {tol:.0%} 以內")
    print(f"  dispatcher 相對 best fixed 的 geomean speedup：{geomean(bb / dd for bb, dd in zip(b, d)):.4f}")
    over = [r["host_overhead_us"] for r in records if r["host_overhead_us"] is not None]
    if over:
        print(f"  dispatcher 的 host 端額外時間（v3 − 選中設定，host+sync 中位數）：中位數 {statistics.median(over):+.3f} µs，"
              f"範圍 {min(over):+.3f} ～ {max(over):+.3f} µs")
    v2r = [r["v2_over_v3b256"] for r in records if r["v2_over_v3b256"]]
    if v2r:
        print(f"  reduction 寫法：V2（tree）÷ v3b256（shuffle）geomean {geomean(v2r):.4f}")

    if args.output:
        with open(args.output, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            for r in records:
                w.writerow({key: (f"{v:.4f}" if isinstance(v, float) else v) for key, v in r.items()})
        print(f"已輸出：{args.output}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("aggregate", help="合併多次 run，取中位數")
    a.add_argument("dir", help="run_bench.sh 的輸出資料夾，例如 results/calib-final")
    a.add_argument("-o", "--output", required=True)
    a.set_defaults(func=cmd_aggregate)

    q = sub.add_parser("policy", help="由 calibration 結果訂出 dispatcher 規則")
    q.add_argument("aggregate", help="aggregate 輸出的 CSV（calibration）")
    q.add_argument("-o", "--output", required=True, help="policy.json")
    q.add_argument("--inc", help="同時輸出給 v3.cu 使用的 v3_policy.inc")
    q.add_argument("--candidates", nargs="+", default=DEFAULT_CANDIDATES)
    q.add_argument("--tie", type=float, default=DEFAULT_TIE, help="平手門檻（預設 0.03 = 3%%）")
    q.set_defaults(func=cmd_policy)

    e = sub.add_parser("evaluate", help="評估 dispatcher、best fixed 與 oracle")
    e.add_argument("aggregate", help="aggregate 輸出的 CSV（held-out）")
    e.add_argument("policy", help="policy.json")
    e.add_argument("-o", "--output")
    e.add_argument("--within", type=float, default=0.05, help="「接近 oracle」的門檻（預設 0.05）")
    e.set_defaults(func=cmd_evaluate)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
