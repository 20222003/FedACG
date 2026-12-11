"""논문 「Wi-Fi 송수신 실측을 이용한 IoT 연합학습의 참여 규모별 통신 시간 분석」 수치 재현

사용법:  python analysis/paper_comm_time.py [결과_폴더] [wifi_폴더]
         (기본값: results, wifi)

학습 로그(results/*.csv)와 Wi-Fi 실측값(wifi/wifi_run_*.csv)을 결합해 논문의 표·수치를 다시 계산한다.
  1. 목표 도달 라운드 R_k(q): 최근 평가 3회의 평균 정확도가 처음으로 q 이상이 된 평가 라운드 (논문 식 (1))
  2. Wi-Fi 측정 세트별 라운드당 송수신 시간 중앙값 t̃_{s,k}와 10개/5개 시간 비율
  3. 추정 누적 통신 시간 T̂_{s,k}(q) = R_k(q) · t̃_{s,k} (식 (2))와 전환 기준 R_5/R_10 (식 (3))
  4. 로컬 학습 시간 τ를 더했을 때 두 조건의 소요 시간이 같아지는 τ (4장 5절)
  5. T4 GPU 학습 로그의 라운드당 로컬 학습 시간 (results/logs/*.log)
결과는 <결과_폴더>/paper/ 에 paper_numbers.md 와 wifi_transfer_times.png 로 저장한다.
"""
import re
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TARGETS = [40, 42, 45]          # 공통 목표 정확도 (%). 주 비교는 42%
MAIN_TARGET = 42
WINDOW = 3                      # 최근 평가 3회 평균
SETTING = "dir0.3"              # Wi-Fi 측정값을 적용하는 주 비교: Dirichlet α=0.3
PARTICIPATION = {5: "p5", 10: "p10"}
METHODS = ["FedAvg", "FedACG"]
COLORS = {5: "#2a78d6", 10: "#eb6834"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load_curve(result_dir: Path, method: str, k: int) -> pd.DataFrame:
    f = result_dir / f"{method}__{SETTING}_{PARTICIPATION[k]}.csv"
    return pd.read_csv(f).drop_duplicates("round", keep="last").sort_values("round").reset_index(drop=True)


def rounds_to_target(df: pd.DataFrame, q: float):
    """식 (1): 세 번째 평가부터 최근 3회 평균이 q 이상이 되는 최초 평가 라운드. 없으면 None(미도달)."""
    avg = df["test_acc"].rolling(WINDOW).mean()
    hit = df.loc[avg >= q, "round"]
    return int(hit.iloc[0]) if len(hit) else None


def final_acc(df: pd.DataFrame) -> float:
    return df["test_acc"].tail(WINDOW).mean()


def load_wifi(wifi_dir: Path) -> dict:
    sets = {}
    for name, f in zip("ABCDEFGH", sorted(wifi_dir.glob("wifi_run_*.csv"))):
        sets[name] = (f.name, pd.read_csv(f))
    return sets


def train_time_from_log(log: Path):
    """로그의 'Train End. Total Time' (선택된 클라이언트를 순차 학습한 시간) 중앙값."""
    if not log.exists():
        return None
    t = [float(x) for x in re.findall(r"Train End\. Total Time: ([0-9.]+)s", log.read_text(errors="ignore"))]
    return statistics.median(t) if t else None


def plot_wifi(sets: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, len(sets), figsize=(8, 3.2), sharey=True)
    for ax, (name, (_, df)) in zip(axes, sets.items()):
        for k in (5, 10):
            d = df[df["clients"] == k]
            ax.scatter(d["trial"], d["seconds"], color=COLORS[k], s=36, label=f"{k} clients",
                       marker="o" if k == 5 else "s", zorder=3)
        ax.set_title(f"Session {name}", fontsize=11, color=INK)
        ax.set_xticks(sorted(df["trial"].unique()))
        ax.set_xlabel("Trial", fontsize=9, color=INK2)
        ax.set_ylim(0, 45)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Transfer completion time (s)", fontsize=9, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def main(result_dir: Path, wifi_dir: Path) -> None:
    out_dir = result_dir / "paper"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# 논문 수치 재현 결과", "",
             f"설정: CIFAR-100 · Dirichlet α=0.3 · 목표 도달 = 최근 평가 {WINDOW}회 평균이 처음 목표 이상", ""]

    # 1. 정확도와 목표 도달 라운드
    curves = {(m, k): load_curve(result_dir, m, k) for m in METHODS for k in PARTICIPATION}
    R = {(m, k, q): rounds_to_target(curves[(m, k)], q) for m in METHODS for k in PARTICIPATION for q in TARGETS}
    lines += ["## 1. 종료부 정확도와 목표 도달 라운드", "",
              "| 방법 | 참여 | 종료부 정확도 (%) | " + " | ".join(f"R({q}%)" for q in TARGETS) + " |",
              "|---|---|---|" + "---|" * len(TARGETS)]
    for m in METHODS:
        for k in PARTICIPATION:
            r = " | ".join(str(R[(m, k, q)]) if R[(m, k, q)] else "미도달" for q in TARGETS)
            lines.append(f"| {m} | {k}개 | {final_acc(curves[(m, k)]):.2f} | {r} |")
    lines.append("")
    for k in PARTICIPATION:
        a, b = R[("FedAvg", k, MAIN_TARGET)], R[("FedACG", k, MAIN_TARGET)]
        if a and b:
            lines.append(f"- {k}개 참여, {MAIN_TARGET}% 목표: FedACG 요구 라운드가 FedAvg보다 {(1 - b / a) * 100:.1f}% 적음")
    r5, r10 = R[("FedACG", 5, MAIN_TARGET)], R[("FedACG", 10, MAIN_TARGET)]
    payload = 45_000_000
    lines += [f"- FedACG {MAIN_TARGET}% 목표: 누적 모델 송수신 {5 * r5}건 / {10 * r10}건, "
              f"누적 페이로드 {2 * payload * 5 * r5 / 1e9:.2f} GB / {2 * payload * 10 * r10 / 1e9:.2f} GB "
              f"(5개 조건이 {(1 - 5 * r5 / (10 * r10)) * 100:.1f}% 적음)", ""]

    # 2. Wi-Fi 실측
    sets = load_wifi(wifi_dir)
    med = {}
    lines += ["## 2. Wi-Fi 라운드당 송수신 시간", "",
              "| 세트 | 원본 | 5개 중앙값 (s) | 10개 중앙값 (s) | 시간 비율 |", "|---|---|---|---|---|"]
    for name, (fname, df) in sets.items():
        for k in (5, 10):
            med[(name, k)] = df.loc[df["clients"] == k, "seconds"].median()
        lines.append(f"| {name} | {fname} | {med[(name, 5)]:.3f} | {med[(name, 10)]:.3f} | "
                     f"{med[(name, 10)] / med[(name, 5)]:.3f} |")
    plot_wifi(sets, out_dir / "wifi_transfer_times.png")

    # 3. 누적 통신 시간 (FedACG)
    lines += ["", "## 3. FedACG 추정 누적 통신 시간", "",
              "| 목표 | R_5 / R_10 (전환 기준) | 세트 | 5개 (분) | 10개 (분) | 5개 조건 절감 |", "|---|---|---|---|---|---|"]
    for q in TARGETS:
        a, b = R[("FedACG", 5, q)], R[("FedACG", 10, q)]
        for name in sets:
            t5, t10 = a * med[(name, 5)], b * med[(name, 10)]
            lines.append(f"| {q}% | {a}/{b} = {a / b:.3f} | {name} | {t5 / 60:.1f} | {t10 / 60:.1f} | {(1 - t5 / t10) * 100:.1f}% |")

    # 4. 로컬 학습 시간 손익분기
    lines += ["", f"## 4. 로컬 학습 시간 τ 손익분기 (FedACG, {MAIN_TARGET}%)", "",
              "R_5(t̃_5 + τ) = R_10(t̃_10 + τ) 를 만족하는 τ. 이보다 τ가 길면 10개 참여의 소요 시간이 더 짧다.", ""]
    for name in sets:
        tau = (r10 * med[(name, 10)] - r5 * med[(name, 5)]) / (r5 - r10)
        lines.append(f"- 세트 {name}: τ ≈ {tau:.1f} s")

    # 5. T4 GPU 로컬 학습 시간
    lines += ["", "## 5. Colab T4 학습 로그의 라운드당 로컬 학습 시간 (순차 실행)", ""]
    for k in PARTICIPATION:
        t = train_time_from_log(result_dir / "logs" / f"FedACG__{SETTING}_{PARTICIPATION[k]}.log")
        if t:
            lines.append(f"- FedACG {k}개 참여: 라운드당 {t:.1f} s (클라이언트당 약 {t / k:.1f} s)")

    (out_dir / "paper_numbers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n저장: {out_dir / 'paper_numbers.md'}, {out_dir / 'wifi_transfer_times.png'}")


if __name__ == "__main__":
    result_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    wifi_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("wifi")
    main(result_dir, wifi_dir)
