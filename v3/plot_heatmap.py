#!/usr/bin/env python3
"""畫 mapping 選擇 heatmap（輸出 SVG，只用 Python 標準函式庫）。

用法：
  python3 plot_heatmap.py results/calib-final.csv results/v3-mapping-heatmap.svg
  python3 plot_heatmap.py results/heldout-final.csv results/v3-heldout-heatmap.svg --title "held-out 尺寸"

每一格是一個 (N, H)：
  顏色  warp-per-row 最快設定與 block-per-row 最快設定的時間比（log 尺度，±2 倍封頂）。
        藍＝warp-per-row 較快，紅＝block-per-row 較快，灰＝差距在平手門檻內。
  文字  第一行是所有候選設定中最快的那個；第二行是較快的 mapping 領先幾倍。
  滑鼠移到格子上會顯示每個候選設定的時間。
"""
import argparse
import csv
import math
import re
from collections import defaultdict
from html import escape

DEFAULT_CANDIDATES = ["v3w4", "v3w8", "v3b128", "v3b256", "v3b512"]

# 顏色（diverging：藍↔紅，中點為灰；已用 dataviz validator 檢查色盲辨識度）
WARP_POLE = "#1b64be"
BLOCK_POLE = "#c73a3b"
NEUTRAL = "#efefef"
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT2 = "#666666"
FONT = "'PingFang TC','Noto Sans CJK TC','Microsoft JhengHei',system-ui,sans-serif"


# --- 色彩插值（OKLab，避免中間變髒） -------------------------------------
def _hex(c):
    return [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def _lin(u):
    return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4


def _gam(u):
    u = min(max(u, 0.0), 1.0)
    return 12.92 * u if u <= 0.0031308 else 1.055 * u ** (1 / 2.4) - 0.055


def _to_oklab(c):
    r, g, b = (_lin(u) for u in _hex(c))
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def _from_oklab(L, a, b):
    l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    rgb = (4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
           -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
           -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s)
    return "#" + "".join(f"{round(_gam(u) * 255):02x}" for u in rgb)


def mix(c1, c2, t):
    p, q = _to_oklab(c1), _to_oklab(c2)
    return _from_oklab(*(x + (y - x) * t for x, y in zip(p, q)))


def luminance(c):
    r, g, b = (_lin(u) for u in _hex(c))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def ink_for(fill):
    """選對比較高的文字顏色。"""
    lf = luminance(fill)
    dark = (lf + 0.05) / (luminance(TEXT) + 0.05)
    light = 1.05 / (lf + 0.05)
    return TEXT if dark >= light else "#ffffff"


def color_for(d, tie_log, cap=1.0):
    """d = log2(warp 最快 ÷ block 最快)：負＝warp 快，正＝block 快。"""
    if abs(d) < tie_log:
        return NEUTRAL
    t = min(abs(d), cap) / cap
    t = 0.25 + 0.75 * t   # 一超過門檻就有明顯顏色
    return mix(NEUTRAL, BLOCK_POLE if d > 0 else WARP_POLE, t)


# --- 主程式 ----------------------------------------------------------------
def load(path, cands):
    table = defaultdict(dict)
    runs = set()
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["impl"] in cands:
                table[(int(r["n"]), int(r["h"]))][r["impl"]] = float(r["gpu_median_us"])
                runs.add(int(r["runs"]))
    return table, runs


def short(impl):
    return re.sub(r"^v3", "", impl)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("aggregate", help="v3_analysis.py aggregate 輸出的 CSV")
    p.add_argument("output", help="輸出的 .svg")
    p.add_argument("--candidates", nargs="+", default=DEFAULT_CANDIDATES)
    p.add_argument("--tie", type=float, default=0.03, help="平手門檻（預設 0.03）")
    p.add_argument("--title", default="calibration 尺寸")
    p.add_argument("--gpu", default="GTX 1660 SUPER")
    args = p.parse_args()

    table, runs = load(args.aggregate, args.candidates)
    warps = [c for c in args.candidates if c.startswith("v3w")]
    blocks = [c for c in args.candidates if c.startswith("v3b")]
    if not warps or not blocks:
        raise SystemExit("候選設定裡至少要有一個 v3w* 和一個 v3b*")
    n_grid = sorted({n for n, _ in table})
    h_grid = sorted({h for _, h in table})
    tie_log = math.log2(1 + args.tie)

    cw, ch = 78, 54                       # 格子大小
    gap = 2                               # 格子之間的間隔
    left, top = 92, 122
    width = max(left + len(h_grid) * cw + 24, 780)   # 欄數少時仍放得下標題
    grid_bottom = top + len(n_grid) * ch
    height = grid_bottom + 158

    out = []
    add = out.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="{FONT}">')
    add('<style>.cell rect{transition:stroke .1s}.cell:hover rect{stroke:#191919;stroke-width:2}</style>')
    add(f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>')
    add(f'<text x="{left}" y="30" font-size="16" font-weight="600" fill="{TEXT}">'
        f'warp-per-row 與 block-per-row：哪一種比較快（{escape(args.title)}）</text>')
    add(f'<text x="{left}" y="52" font-size="12" fill="{TEXT2}">'
        f'格內：最快的設定，以及較快的 mapping 領先幾倍。顏色深淺＝領先幅度（2 倍以上同色）。</text>')

    # 欄標題（H）
    add(f'<text x="{left + len(h_grid) * cw / 2}" y="{top - 30}" font-size="12" fill="{TEXT2}" '
        f'text-anchor="middle">H（hidden dimension）</text>')
    for j, h in enumerate(h_grid):
        add(f'<text x="{left + j * cw + cw / 2}" y="{top - 10}" font-size="12" fill="{TEXT}" '
            f'text-anchor="middle">{h}</text>')
    # 列標題（N）
    add(f'<text x="22" y="{top + len(n_grid) * ch / 2}" font-size="12" fill="{TEXT2}" text-anchor="middle" '
        f'transform="rotate(-90 22 {top + len(n_grid) * ch / 2})">N（列數）</text>')
    for i, n in enumerate(n_grid):
        add(f'<text x="{left - 10}" y="{top + i * ch + ch / 2 + 4}" font-size="12" fill="{TEXT}" '
            f'text-anchor="end">{n}</text>')

    for i, n in enumerate(n_grid):
        for j, h in enumerate(h_grid):
            x, y = left + j * cw, top + i * ch
            t = table.get((n, h))
            if not t or not all(c in t for c in args.candidates):
                add(f'<rect x="{x + gap / 2}" y="{y + gap / 2}" width="{cw - gap}" height="{ch - gap}" rx="4" '
                    f'fill="none" stroke="{TEXT2}" stroke-dasharray="3 3"/>')
                continue
            bw = min(warps, key=t.get)
            bb = min(blocks, key=t.get)
            best = min(t, key=t.get)
            d = math.log2(t[bw] / t[bb])
            fill = color_for(d, tie_log)
            ink = ink_for(fill)
            lead = 2 ** abs(d)
            second = f"差 &lt;{args.tie:.0%}" if abs(d) < tie_log else f"{lead:.2f}×"
            tip = "\n".join([f"N={n}  H={h}"] +
                            [f"{c}: {t[c]:.2f} µs" + ("（最快）" if c == best else "")
                             for c in sorted(t, key=t.get)] +
                            [f"warp 最快 {short(bw)} ÷ block 最快 {short(bb)} = {t[bw] / t[bb]:.3f}"])
            add(f'<g class="cell"><title>{escape(tip)}</title>'
                f'<rect x="{x + gap / 2}" y="{y + gap / 2}" width="{cw - gap}" height="{ch - gap}" rx="4" '
                f'fill="{fill}" stroke="{fill}"/>'
                f'<text x="{x + cw / 2}" y="{y + ch / 2 - 2}" font-size="13" font-weight="600" fill="{ink}" '
                f'text-anchor="middle">{short(best)}</text>'
                f'<text x="{x + cw / 2}" y="{y + ch / 2 + 14}" font-size="11" fill="{ink}" '
                f'text-anchor="middle">{second}</text></g>')

    # 圖例：diverging 色條
    lw, lh = min(360, len(h_grid) * cw), 12
    lx, ly = left, grid_bottom + 44
    add(f'<text x="{lx}" y="{ly - 12}" font-size="12" fill="{TEXT2}">'
        f'時間比（warp-per-row 最快 ÷ block-per-row 最快）</text>')
    steps = 60
    for k in range(steps):
        d = -1 + 2 * (k + 0.5) / steps
        add(f'<rect x="{lx + k * lw / steps:.2f}" y="{ly}" width="{lw / steps + 0.5:.2f}" height="{lh}" '
            f'fill="{color_for(d, tie_log)}"/>')
    for d, label in [(-1, "0.5"), (-0.5, "0.71"), (0, "1"), (0.5, "1.41"), (1, "≥2")]:
        tx = lx + (d + 1) / 2 * lw
        add(f'<line x1="{tx:.1f}" x2="{tx:.1f}" y1="{ly + lh}" y2="{ly + lh + 4}" stroke="{TEXT2}"/>')
        add(f'<text x="{tx:.1f}" y="{ly + lh + 17}" font-size="11" fill="{TEXT2}" text-anchor="middle">{label}</text>')
    add(f'<text x="{lx}" y="{ly + lh + 36}" font-size="12" fill="{TEXT}">◀ warp-per-row 較快</text>')
    add(f'<text x="{lx + lw}" y="{ly + lh + 36}" font-size="12" fill="{TEXT}" text-anchor="end">block-per-row 較快 ▶</text>')

    run_text = "、".join(map(str, sorted(runs))) if runs else "?"
    add(f'<text x="{lx}" y="{height - 32}" font-size="11" fill="{TEXT2}">'
        f'{escape(args.gpu)} · GPU event 時間，每個尺寸取 {run_text} 次 run 的中位數</text>')
    add(f'<text x="{lx}" y="{height - 14}" font-size="11" fill="{TEXT2}">'
        f'候選：{escape("、".join(short(c) for c in args.candidates))} · 灰色＝差距小於 {args.tie:.0%} · '
        f'滑鼠移到格子上可看各設定的時間</text>')
    add('</svg>')

    with open(args.output, "w") as f:
        f.write("\n".join(out))
    print("已輸出：", args.output)


if __name__ == "__main__":
    main()
