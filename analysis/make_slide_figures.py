"""발표 슬라이드용 그래프 (배경색을 슬라이드에 맞춤)"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import analyze_results as ar

BG = "#FBFAF7"
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
runs = ar.load(src)
summary = ar.summarize(runs)

# 1) 핵심 그래프: 원 논문 설정 (α=0.3, 5%)
avg, acg = runs[("FedAvg", "dir0.3_p5")], runs[("FedACG", "dir0.3_p5")]
target = avg["test_acc"].tail(ar.SMOOTH).mean()
r_acg = ar.rounds_to_target(acg, target)
fig, ax = plt.subplots(figsize=(12, 5.6)); fig.patch.set_facecolor(BG); ax.set_facecolor(BG); ar.style(ax)
for m, df in (("FedAvg", avg), ("FedACG", acg)):
    ax.plot(df["round"], df["test_acc"], color=ar.COLORS[m], lw=2.4, marker=ar.MARKERS[m], markevery=12, ms=7, label=m)
    ax.annotate(f"{m}  {df['test_acc'].tail(3).mean():.1f}%", (df["round"].iloc[-1], df["test_acc"].iloc[-1]),
                xytext=(-6, 10 if m == "FedACG" else -18), textcoords="offset points", ha="right", fontsize=12, color=ar.INK)
ax.axhline(target, color=ar.INK2, lw=1, ls=(0, (4, 4)))
ax.plot([r_acg], [target], marker="o", ms=11, mfc=BG, mec=ar.COLORS["FedACG"], mew=2.4)
ax.annotate(f"FedACG reaches FedAvg's final {target:.1f}%\nat round {r_acg} (FedAvg: round 500)", (r_acg, target), xytext=(250, 12),
            textcoords="data", fontsize=12, color=ar.INK, arrowprops=dict(arrowstyle="-", color=ar.INK2, lw=1))
ax.set_xlabel("Communication round", fontsize=12, color=ar.INK2); ax.set_ylabel("Test accuracy (%)", fontsize=12, color=ar.INK2)
ax.tick_params(labelsize=11); ax.legend(frameon=False, fontsize=12, loc="upper left")
fig.tight_layout(); fig.savefig(out / "main_curve.png", dpi=200, facecolor=BG); plt.close(fig)

# 2) 4개 설정 곡선, 3) 최종 정확도 막대 — 같은 함수, 배경만 바꿔서
orig_savefig = matplotlib.figure.Figure.savefig
def savefig_bg(self, *a, **k):
    self.patch.set_facecolor(BG)
    for x in self.axes: x.set_facecolor(BG)
    k["facecolor"] = BG
    return orig_savefig(self, *a, **k)
matplotlib.figure.Figure.savefig = savefig_bg
ar.plot_curves(runs, out / "accuracy_curves.png")
ar.plot_final_bar(summary, out / "final_accuracy.png")
print(summary[["setting", "FedAvg_final_acc", "FedACG_final_acc", "acc_gain(FedACG-FedAvg)", "FedACG_rounds_to_target", "round_saving(x)"]].to_string(index=False))
