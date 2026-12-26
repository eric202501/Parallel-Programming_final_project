#!/usr/bin/env python3
"""畫各設定的 latency 折線圖（輸出 SVG，只用 Python 標準函式庫）。

用法：
  python3 plot_latency.py results/calib-final.csv results/v3-latency.svg

每個 N 一張小圖（small multiples），橫軸 H、縱軸 GPU 時間（兩軸都是 log 尺度，
所有小圖共用同一個縱軸範圍，方便比較不同 N）。
每條線是一個候選設定；V2 以灰色虛線當參考。滑鼠移到點上會顯示數值。
"""
import argparse
import csv
import math
from collections import defaultdict
from html import escape

# 系列：名稱、顏色（dataviz 預設類別色，依固定順序）、標記形狀
SERIES = [
    ("v3w4", "w4（warp-per-row，4 列／block）", "#257de0", "circle"),
    ("v3w8", "w8（warp-per-row，8 列／block）", "#f47230", "square"),
    ("v3b128", "b128（block-per-row）", "#00b894", "triangle"),
    ("v3b256", "b256（block-per-row）", "#f2a600", "diamond"),
    ("v3b512", "b512（block-per-row）", "#ee7fac", "down"),
]
REFERENCE = ("v2", "V2（參考）", "#8a8a8a")

SURFACE, TEXT, TEXT2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e6e6e6", "#b3b3b3"
FONT = "'PingFang TC','Noto Sans CJK TC','Microsoft JhengHei',system-ui,sans-serif"


def marker(shape, x, y, color, r=4.2):
    ring = f'stroke="{SURFACE}" stroke-width="1.5"'
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" {ring}/>'
    if shape == "square":
        s = r * 1.7
        return f'<rect x="{x - s / 2:.1f}" y="{y - s / 2:.1f}" width="{s:.1f}" height="{s:.1f}" fill="{color}" {ring}/>'
    if shape == "diamond":
        s = r * 1.35
        return (f'<polygon points="{x:.1f},{y - s:.1f} {x + s:.1f},{y:.1f} {x:.1f},{y + s:.1f} {x - s:.1f},{y:.1f}" '
                f'fill="{color}" {ring}/>')
    s = r * 1.3
    if shape == "triangle":
        pts = f"{x:.1f},{y - s:.1f} {x + s:.1f},{y + s * 0.8:.1f} {x - s:.1f},{y + s * 0.8:.1f}"
    else:  # down
        pts = f"{x:.1f},{y + s:.1f} {x + s:.1f},{y - s * 0.8:.1f} {x - s:.1f},{y - s * 0.8:.1f}"
    return f'<polygon points="{pts}" fill="{color}" {ring}/>'


def text_width(s, size=12):
    """粗估文字寬度：全形字約 1 個字高，其餘約 0.58 個字高。"""
    return sum(size if ord(c) > 0x2e80 else size * 0.58 for c in s)


def short_h(h):
    return f"{h // 1024}k" if h >= 1024 and h % 1024 == 0 else str(h)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("aggregate", help="v3_analysis.py aggregate 輸出的 CSV")
    p.add_argument("output", help="輸出的 .svg")
    p.add_argument("--gpu", default="GTX 1660 SUPER")
    p.add_argument("--cols", type=int, default=3, help="每列放幾張小圖")
    args = p.parse_args()

    data = defaultdict(dict)   # (n, h) -> {impl: us}
    runs = set()
    with open(args.aggregate) as f:
        for r in csv.DictReader(f):
            data[(int(r["n"]), int(r["h"]))][r["impl"]] = float(r["gpu_median_us"])
            runs.add(int(r["runs"]))
    n_grid = sorted({n for n, _ in data})
    h_grid = sorted({h for _, h in data})
    impls = [s[0] for s in SERIES] + [REFERENCE[0]]
    values = [v for t in data.values() for i, v in t.items() if i in impls]

    # 縱軸：log，涵蓋所有數值，所有小圖共用
    y_ticks_all = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    lo = max(t for t in y_ticks_all if t <= min(values))
    hi = min(t for t in y_ticks_all if t >= max(values))
    y_ticks = [t for t in y_ticks_all if lo <= t <= hi]
    ly0, ly1 = math.log10(lo), math.log10(hi)
    lx0, lx1 = math.log2(h_grid[0]), math.log2(h_grid[-1])

    pw, ph = 268, 190                 # 每張小圖的繪圖區
    gap_x, gap_y = 62, 64             # 小圖之間（含軸標籤）
    left, top = 70, 164
    cols = args.cols
    rows = math.ceil(len(n_grid) / cols)
    width = left + cols * pw + (cols - 1) * gap_x + 28
    height = top + rows * ph + (rows - 1) * gap_y + 96

    out = []
    add = out.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="{FONT}">')
    add('<style>.pt:hover > *:last-child{stroke:#191919;stroke-width:2}</style>')
    add(f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>')
    add(f'<text x="{left}" y="32" font-size="17" font-weight="600" fill="{TEXT}">'
        f'各設定的 GPU 時間隨 H 的變化（每個 N 一張圖）</text>')
    add(f'<text x="{left}" y="54" font-size="12" fill="{TEXT2}">'
        f'兩軸皆為 log 尺度，所有小圖共用縱軸範圍。越低越快。灰色虛線是 V2，供參考。w4 與 w8 的線幾乎完全重疊。</text>')

    # 圖例（一列，放在小圖上方）
    lx, lyy = left, 92
    for impl, label, color, shape in SERIES:
        if lx + 30 + text_width(label) > width - 20:   # 放不下就換行
            lx, lyy = left, lyy + 22
        add(f'<line x1="{lx}" x2="{lx + 22}" y1="{lyy}" y2="{lyy}" stroke="{color}" stroke-width="2"/>')
        add(marker(shape, lx + 11, lyy, color))
        add(f'<text x="{lx + 30}" y="{lyy + 4}" font-size="12" fill="{TEXT}">{escape(label)}</text>')
        lx += 30 + text_width(label) + 24
    add(f'<line x1="{lx}" x2="{lx + 22}" y1="{lyy}" y2="{lyy}" stroke="{REFERENCE[2]}" '
        f'stroke-width="2" stroke-dasharray="5 3"/>')
    add(f'<text x="{lx + 30}" y="{lyy + 4}" font-size="12" fill="{TEXT}">{REFERENCE[1]}</text>')

    for idx, n in enumerate(n_grid):
        cx = left + (idx % cols) * (pw + gap_x)
        cy = top + (idx // cols) * (ph + gap_y)
        X = lambda h: cx + (math.log2(h) - lx0) / (lx1 - lx0) * pw
        Y = lambda v: cy + ph - (math.log10(v) - ly0) / (ly1 - ly0) * ph

        add(f'<text x="{cx}" y="{cy - 12}" font-size="13" font-weight="600" fill="{TEXT}">N = {n}</text>')
        for t in y_ticks:
            y = Y(t)
            add(f'<line x1="{cx}" x2="{cx + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
            if idx % cols == 0:
                add(f'<text x="{cx - 8}" y="{y + 4:.1f}" font-size="11" fill="{TEXT2}" text-anchor="end">{t}</text>')
        add(f'<line x1="{cx}" x2="{cx + pw}" y1="{cy + ph}" y2="{cy + ph}" stroke="{AXIS}" stroke-width="1"/>')
        for k, h in enumerate(h_grid):
            x = X(h)
            add(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{cy + ph}" y2="{cy + ph + 4}" stroke="{AXIS}"/>')
            # 相鄰刻度太近（例如 768 與 1k）時，左邊的靠右對齊、右邊的靠左對齊，避免重疊
            near_prev = k > 0 and X(h) - X(h_grid[k - 1]) < 30
            near_next = k + 1 < len(h_grid) and X(h_grid[k + 1]) - X(h) < 30
            anchor, dx = ("end", 2) if near_next else ("start", -2) if near_prev else ("middle", 0)
            add(f'<text x="{x + dx:.1f}" y="{cy + ph + 17}" font-size="10.5" fill="{TEXT2}" '
                f'text-anchor="{anchor}">{short_h(h)}</text>')
        if idx % cols == 0:
            add(f'<text x="{cx - 48}" y="{cy + ph / 2}" font-size="11" fill="{TEXT2}" text-anchor="middle" '
                f'transform="rotate(-90 {cx - 48} {cy + ph / 2})">GPU 時間（µs）</text>')
        if idx // cols == rows - 1:
            add(f'<text x="{cx + pw / 2}" y="{cy + ph + 36}" font-size="11" fill="{TEXT2}" '
                f'text-anchor="middle">H（hidden dimension）</text>')

        # V2 參考線（先畫，在最下層）
        pts = [(X(h), Y(data[(n, h)]["v2"])) for h in h_grid if "v2" in data[(n, h)]]
        if pts:
            add(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" '
                f'stroke="{REFERENCE[2]}" stroke-width="1.6" stroke-dasharray="5 3"/>')
        for impl, label, color, shape in SERIES:
            pts = [(h, data[(n, h)][impl]) for h in h_grid if impl in data[(n, h)]]
            add(f'<polyline points="{" ".join(f"{X(h):.1f},{Y(v):.1f}" for h, v in pts)}" fill="none" '
                f'stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        # 點與 tooltip（最後畫，在最上層）
        for impl, label, color, shape in SERIES:
            for h in h_grid:
                t = data[(n, h)]
                if impl not in t:
                    continue
                cands = {i: t[i] for i, *_ in SERIES if i in t}
                best = min(cands, key=cands.get)
                tip = (f"N={n}  H={h}\n{impl}: {t[impl]:.2f} µs"
                       + (f"（最快）" if impl == best else f"（最快 {best} {t[best]:.2f} µs，慢 {t[impl] / t[best]:.2f} 倍）")
                       + (f"\nV2: {t['v2']:.2f} µs" if "v2" in t else ""))
                add(f'<g class="pt"><title>{escape(tip)}</title>'
                    f'<circle cx="{X(h):.1f}" cy="{Y(t[impl]):.1f}" r="9" fill="transparent"/>'
                    f'{marker(shape, X(h), Y(t[impl]), color)}</g>')

    run_text = "、".join(map(str, sorted(runs)))
    add(f'<text x="{left}" y="{height - 34}" font-size="11" fill="{TEXT2}">'
        f'{escape(args.gpu)} · GPU event 時間，每個尺寸取 {run_text} 次 run 的中位數 · pattern=random、seed 2026</text>')
    add(f'<text x="{left}" y="{height - 16}" font-size="11" fill="{TEXT2}">'
        f'約 6 µs 的水平段是 kernel 啟動成本；滑鼠移到點上可看數值與該尺寸最快的設定。完整數值見 V3_HANDOFF.md 3.1 節。</text>')
    add('</svg>')
    with open(args.output, "w") as f:
        f.write("\n".join(out))
    print("已輸出：", args.output)


if __name__ == "__main__":
    main()
