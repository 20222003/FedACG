"""FedAvg vs FedACG 결과 분석

사용법:  python analyze_results.py <결과_폴더>
결과 폴더 안의 {방법}__{설정}.csv 파일(예: FedACG__dir0.3_p5.csv)을 모두 읽어
  - accuracy_curves.png   : 설정별 정확도–라운드 곡선 (2x2)
  - final_accuracy.png    : 설정별 최종 정확도 막대
  - summary_table.csv/.md : 최종·최고 정확도, 목표 정확도 도달 라운드, 통신 절감 배수
를 <결과_폴더>/analysis/ 에 저장한다. 끝나지 않은 실험이 있어도 있는 것만으로 그린다.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# 설정 순서와 그래프용 이름 (그래프 글꼴 문제를 피하려고 영어로 표기)
SETTINGS = [
    ("dir0.3_p5", "Dirichlet α=0.3 · 5% participation (paper setting)"),
    ("dir0.6_p5", "Dirichlet α=0.6 · 5% participation"),
    ("iid_p5", "IID · 5% participation"),
    ("dir0.3_p10", "Dirichlet α=0.3 · 10% participation"),
]
METHODS = ["FedAvg", "FedACG"]
COLORS = {"FedAvg": "#2a78d6", "FedACG": "#eb6834"}  # 범주형 1·2번 슬롯 (색약 검증 통과)
MARKERS = {"FedAvg": "o", "FedACG": "s"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SMOOTH = 3  # 마지막 평가 3개 평균을 '최종 정확도'로 쓴다


def load(result_dir: Path):
    runs = {}
    for f in sorted(result_dir.glob("*__*.csv")):
        method, setting = f.stem.split("__", 1)
        df = pd.read_csv(f).drop_duplicates("round", keep="last").sort_values("round")
        if len(df):
            runs[(method, setting)] = df
    return runs


def rounds_to_target(df, target):
    smooth = df["test_acc"].rolling(SMOOTH, min_periods=1).mean()
    hit = df.loc[smooth >= target, "round"]
    return int(hit.iloc[0]) if len(hit) else None


def summarize(runs):
    rows = []
    for key, label in SETTINGS:
        avg, acg = runs.get(("FedAvg", key)), runs.get(("FedACG", key))
        if avg is None and acg is None:
            continue
        row = {"setting": label}
        if avg is not None and acg is not None:
            # 한쪽이 덜 끝났으면 두 방법을 같은 라운드까지만 잘라서 비교한다
            common = min(avg["round"].max(), acg["round"].max())
            row["compared_up_to_round"] = int(common)
            row["FedAvg_rounds_done"], row["FedACG_rounds_done"] = int(avg["round"].max()), int(acg["round"].max())
            avg, acg = avg[avg["round"] <= common], acg[acg["round"] <= common]
        for name, df in (("FedAvg", avg), ("FedACG", acg)):
            if df is None:
                continue
            row.setdefault(f"{name}_rounds_done", int(df["round"].max()))
            row[f"{name}_final_acc"] = round(df["test_acc"].tail(SMOOTH).mean(), 2)
            row[f"{name}_best_acc"] = round(df["test_acc"].max(), 2)
        if avg is not None and acg is not None:
            row["acc_gain(FedACG-FedAvg)"] = round(row["FedACG_final_acc"] - row["FedAvg_final_acc"], 2)
            target = row["FedAvg_final_acc"]  # FedAvg가 끝에 도달한 정확도를 목표로 삼는다
            r_avg, r_acg = rounds_to_target(avg, target), rounds_to_target(acg, target)
            row["target_acc"] = target
            row["FedAvg_rounds_to_target"] = r_avg
            row["FedACG_rounds_to_target"] = r_acg
            row["round_saving(x)"] = round(r_avg / r_acg, 2) if (r_avg and r_acg) else None
        rows.append(row)
    df = pd.DataFrame(rows)
    for col in df.columns:  # 빈칸이 섞여도 라운드 수는 정수로 표시
        if "rounds" in col:
            df[col] = df[col].astype("Int64")
    return df


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_curves(runs, out: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharey=True)
    for ax, (key, label) in zip(axes.flat, SETTINGS):
        style(ax)
        ax.set_title(label, fontsize=11, color=INK, loc="left")
        drawn = False
        both = [runs[(m, key)] for m in METHODS if (m, key) in runs]
        common = min(d["round"].max() for d in both) if len(both) == 2 else None
        for m in METHODS:
            df = runs.get((m, key))
            if df is not None and common is not None:
                df = df[df["round"] <= common]  # 표와 같은 라운드까지만 비교
            if df is None:
                continue
            drawn = True
            ax.plot(df["round"], df["test_acc"], color=COLORS[m], linewidth=2, label=m,
                    marker=MARKERS[m], markevery=max(len(df) // 8, 1), markersize=6)
            last = df.iloc[-1]
            ax.annotate(f"{m} {df['test_acc'].tail(SMOOTH).mean():.1f}%",
                        (last["round"], last["test_acc"]), xytext=(-4, 8 if m == "FedACG" else -14),
                        textcoords="offset points", ha="right", fontsize=9, color=INK)
        done = {m: int(runs[(m, key)]["round"].max()) for m in METHODS if (m, key) in runs}
        if len(done) == 2 and len(set(done.values())) > 1:
            short = min(done, key=done.get)
            ax.text(0.99, 0.04, f"{short} stopped at round {done[short]}, so both are shown up to round {done[short]}",
                    transform=ax.transAxes, ha="right", fontsize=8, color=INK2)
        if not drawn:
            ax.text(0.5, 0.5, "not run yet", transform=ax.transAxes, ha="center", color=INK2)
        ax.set_xlabel("Communication round", fontsize=9, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Test accuracy (%)", fontsize=9, color=INK2)
    handles, labels = next((a.get_legend_handles_labels() for a in axes.flat if a.get_legend_handles_labels()[0]), ([], []))
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=2, fontsize=10)
    fig.suptitle("CIFAR-100 · ResNet-18 · 100 clients: FedAvg vs FedACG", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def plot_final_bar(summary: pd.DataFrame, out: Path):
    if summary.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 4.8))
    style(ax)
    width, gap = 0.36, 0.02
    x = range(len(summary))
    for i, m in enumerate(METHODS):
        col = f"{m}_final_acc"
        if col not in summary:
            continue
        vals = summary[col]
        pos = [p + (i - 0.5) * (width + gap) for p in x]
        bars = ax.bar(pos, vals.fillna(0), width, color=COLORS[m], label=m)
        for b, v in zip(bars, vals):
            if pd.notna(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(list(x))
    ax.set_xticklabels([s.replace(" · ", "\n", 1).replace(" (paper setting)", "\n(paper setting)") for s in summary["setting"]], fontsize=9)
    ax.set_ylabel(f"Final test accuracy (%, mean of last {SMOOTH} evals)", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=10, loc="upper left", ncol=2)
    ax.set_title("Final accuracy by setting", fontsize=12, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    result_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out = result_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    runs = load(result_dir)
    if not runs:
        print(f"{result_dir} 에서 결과 CSV를 찾지 못했습니다.")
        return
    print("찾은 실험:", ", ".join(f"{m}/{s}({int(df['round'].max())}R)" for (m, s), df in runs.items()))
    summary = summarize(runs)
    summary.to_csv(out / "summary_table.csv", index=False)
    (out / "summary_table.md").write_text(summary.to_markdown(index=False), encoding="utf-8")
    plot_curves(runs, out / "accuracy_curves.png")
    plot_final_bar(summary, out / "final_accuracy.png")
    print(summary.to_string(index=False))
    print(f"\n저장 위치: {out}")


if __name__ == "__main__":
    main()
