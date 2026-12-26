# 用法：python3 plot_speedup.py speedup_final.csv [輸出.png]
import csv, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "speedup_final.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "v1_v2_speedup.png"

data = {}
with open(src) as f:
    for r in csv.DictReader(f):
        n, h = int(r["n"]), int(r["h"])
        sp = float(r["v1_median_us"]) / float(r["v2_median_us"])
        data.setdefault(n, []).append((h, sp))
        runs = r["runs"]

colors  = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
markers = ["o", "s", "^", "D", "v", "P"]
INK, INK2, GRID = "#1f1f1e", "#5f5e5a", "#e4e3df"

font = "Noto Sans CJK TC"
from matplotlib import font_manager
if not any(font in f.name for f in font_manager.fontManager.ttflist):
    font = "sans-serif"   # 沒有中文字型時，中文會變方框
plt.rcParams.update({"font.family": font, "font.size": 10, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})

fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
ax.axhline(1.0, color=INK2, lw=1, ls="--", zorder=1)
Hs = sorted({h for pts in data.values() for h, _ in pts})
ax.text(Hs[0], 1.03, "speedup = 1（相同速度）", color=INK2, fontsize=8, va="bottom")

for (n, pts), c, m in zip(sorted(data.items()), colors, markers):
    pts.sort()
    ax.plot([h for h, _ in pts], [s for _, s in pts], color=c, lw=2, marker=m, ms=6,
            mec="white", mew=1.2, label=f"N = {n}", zorder=3)

ax.set_xscale("log", base=2)
ax.set_xticks(Hs); ax.set_xticklabels([str(h) for h in Hs])
ax.set_xlabel("H（hidden dimension）")
ax.set_ylabel("speedup（V1 時間 ÷ V2 時間）")
ax.set_ylim(0, 2.4)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_title("V2 fused kernel 相對 V1 separate kernels 的加速比", color=INK, loc="left", fontsize=11)
ax.legend(ncol=3, frameon=False, loc="lower left", fontsize=9)
fig.text(0.01, 0.005, f"GTX 1660 SUPER · block-per-row · 256 threads · pattern=random · "
         f"V1、V2 交替各跑 {runs} 次，取 GPU 中位時間的中位數", color=INK2, fontsize=7)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(out)
print("已輸出：", out)