"""보고서에 넣을 그림 4장을 results/*.json에서 다시 그린다. 학습과 예측은 하지 않는다.

보고서의 다른 그림과 맞추려고 그림 안의 글자는 영어로 쓴다. validation 수치는 그림에 넣지 않는다(train 교차검증만).

사용: 저장소 루트에서 `uv run python report_figures.py` → figures/report/*.png
"""
import json

import common
from src.plots import style   # 팀 저장소의 그림 스타일 (불러오면 그림 출력이 파일 저장 전용으로 바뀐다)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

OUT = common.FIGURE_DIR / "report"
LIB_NAMES = {"hgb": "HistGradientBoosting", "xgboost": "XGBoost", "lightgbm": "LightGBM"}
LIB_COLORS = {"hgb": style.BLUE_DARK, "xgboost": style.HIGHLIGHT, "lightgbm": style.BLUE_MID}
FEATURE_TEXT = {  # 3단계 분석에 쓴 feature의 영어 설명
    "tgt_lat_vel_lane": "Lateral velocity (lane frame)",
    "dvy": "Lateral relative velocity",
    "tgt_heading_lane": "Heading relative to lane",
    "time_to_ref_lane": "Time to reference lane",
    "tgt_yaw_rate_5": "Yaw rate (0.5 s)",
    "lat": "Lateral gap",
    "d_ref_lane": "Distance to reference lane",
    "own_off": "Offset in own lane",
}


def load(name):
    return json.loads((common.RESULT_DIR / f"{name}.json").read_text(encoding="utf-8"))


def configure():
    style.configure_plots()
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in (plt.rcParams["font.family"][0], "Noto Sans CJK KR", "NanumGothic") if f in installed),
                  "DejaVu Sans")
    plt.rcParams["font.family"] = family


def figure_comparison(stage1, stage5, extras):
    """같은 설정에서 라이브러리·가중치만 바꾼 A0~A4와, 탐색으로 고른 설정의 교차검증 AP."""
    rows = [("A0", "HGB\nweighted", stage1["experiments"]["A0"]["metrics"], None, style.BLUE_DARK),
            ("A1", "XGBoost", stage1["experiments"]["A1"]["metrics"], stage1["comparisons"]["A1 vs A0"], style.BLUE_LIGHT),
            ("A2", "XGBoost\nweighted", stage1["experiments"]["A2"]["metrics"], stage1["comparisons"]["A2 vs A0"], style.BLUE_MID),
            ("A3", "LightGBM", stage1["experiments"]["A3"]["metrics"], stage1["comparisons"]["A3 vs A0"], style.BLUE_LIGHT),
            ("A4", "LightGBM\nweighted", stage1["experiments"]["A4"]["metrics"], stage1["comparisons"]["A4 vs A0"], style.BLUE_MID)]
    for key, text in (("S_hgb", "Tuned\nHGB"), ("S_xgboost", "Tuned\nXGBoost"), ("S_lightgbm", "Tuned\nLightGBM")):
        rows.append((key, text, stage5["outer_cv"][key]["metrics"],
                     stage5["comparisons_reference_only"][f"{key} vs A0"], style.HIGHLIGHT))
    ensemble = extras["cv"]["E_boost3"]
    rows.append(("E_boost3", "Ensemble\n(3 tuned)", {"average_precision": ensemble["ap"], "fold_ap": ensemble["fold_ap"]},
                 None, "#d9641f"))

    fig, (left, right) = plt.subplots(1, 2, figsize=(style.FULL_WIDTH, 4.9), gridspec_kw={"width_ratios": [1.75, 1]})
    x = np.arange(len(rows))
    for i, (_, _, metrics, _, color) in enumerate(rows):
        left.bar(i, metrics["average_precision"], width=.76, color=color, zorder=2)
        left.scatter(np.full(5, i), metrics["fold_ap"], s=16, color="white", edgecolor=style.INK, lw=.8, zorder=3)
        left.text(i, .7725, f'{metrics["average_precision"]:.3f}', ha="center", va="bottom", fontsize=9, color="white",
                  fontweight="bold", zorder=4)
    left.axvline(4.5, color=style.AXIS, lw=.9, ls="--")
    left.text(2, .888, "Same settings (200 rounds, 15 leaves)", ha="center", fontsize=10.5, color=style.MUTED)
    left.text(6.5, .888, "After random search", ha="center", fontsize=10.5, color=style.MUTED)
    left.set_xticks(x, [r[1] for r in rows], fontsize=8.6)
    left.set_ylim(.77, .895)
    left.set_ylabel("Train 5-fold pooled OOF AP")
    left.set_title("Pooled AP (bars) and fold AP (dots)")
    style.grid_lines(left)

    compared = [r for r in rows if r[3] is not None][::-1]
    for i, (_, text, _, cmp_, color) in enumerate(compared):
        low, high = cmp_["bootstrap"]["ci95"]
        right.plot([low, high], [i, i], color=color, lw=3, zorder=2)
        right.scatter([cmp_["delta_ap"]], [i], s=46, color=color, edgecolor="white", lw=1, zorder=3)
        right.text(high + .0012, i, f'{cmp_["delta_ap"]:+.4f}  ({cmp_["fold_wins"]}/5)', va="center", fontsize=9.5,
                   color=style.INK)
    right.axvline(0, color=style.INK, lw=.9)
    right.set_yticks(range(len(compared)), [r[1].replace("\n", " ") for r in compared], fontsize=10)
    right.set_xlim(-.022, .04)
    right.set_xlabel("AP difference vs weighted HGB (95% CI)")
    right.set_title("Paired segment bootstrap")
    style.grid_lines(right, "x")
    style.note(fig, "Selected 76 features · GroupKFold(5) by segment_id · n/5 = folds with higher AP · "
                    "tuned settings were chosen on the same Train folds (screening only)")
    fig.tight_layout(rect=(0, .03, 1, 1))
    style.save(fig, OUT, "01_boosting_comparison")


def figure_search(stage5):
    """라이브러리별 무작위 탐색 30회와 상위 3개 재확인."""
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL_WIDTH, 4.1), sharey=True)
    for ax, lib in zip(axes, common.SEARCH_LIBS):
        trials = sorted((r for r in stage5["screen"] if r["lib"] == lib), key=lambda r: r["trial"])
        number = [r["trial"] for r in trials]
        score = [r["AP"] for r in trials]
        color = LIB_COLORS[lib]
        ax.scatter(number, score, s=22, color=color, alpha=.85, zorder=2, label="Trial (fold 1 inner validation)")
        ax.step(number, np.maximum.accumulate(score), where="post", color=color, lw=1.5, zorder=1, label="Best so far")
        rechecked = [r for r in stage5["recheck_summary"] if r["lib"] == lib]
        ax.scatter([r["trial"] for r in rechecked], [r["mean_AP"] for r in rechecked], s=70, marker="D", facecolor="white",
                   edgecolor=style.INK, lw=1.2, zorder=3, label="Top-3 recheck (5-fold mean)")
        chosen = next(r for r in rechecked if r["trial"] == stage5["chosen"][lib]["trial"])
        ax.scatter([chosen["trial"]], [chosen["mean_AP"]], s=150, marker="*", color=style.INK, zorder=4, label="Selected")
        ax.set_title(LIB_NAMES[lib])
        ax.set_xlabel("Trial")
        style.grid_lines(ax)
    axes[0].set_ylabel("Inner-validation AP")
    axes[0].legend(loc="lower left", fontsize=9)
    style.note(fig, "Selected 76 features · inner split of each fold's training part (fit 60% / validation 20%) · "
                    "early stopping on inner-validation AP")
    fig.tight_layout(rect=(0, .04, 1, 1))
    style.save(fig, OUT, "02_search_history")


def figure_early(stage1, stage5, report):
    """같은 precision에서의 남은 시간별 재현율과, 2~3초 전 놓친 양성의 분리도."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(style.FULL_WIDTH, 4.9), gridspec_kw={"width_ratios": [1.15, 1]})
    series = [("Weighted HGB", stage1["experiments"]["A0"]["at_a0_precision"], style.BLUE_DARK),
              ("Tuned LightGBM", stage5["outer_cv"]["S_lightgbm"]["at_a0_precision"], style.HIGHLIGHT)]
    bins = [name for name, _, _ in common.LEAD_HALF]
    x = np.arange(len(bins))
    for i, (label, at, color) in enumerate(series):
        values = [at["recall_by_lead_half"][b]["recall"] * 100 for b in bins]
        bars = left.bar(x + (i - .5) * .38, values, width=.36, color=color, zorder=2,
                        label=f'{label} ({at["early_2_3s_found"]}/{at["early_2_3s_total"]} at 2-3 s)')
        for bar, value in zip(bars, values):
            left.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.0f}", ha="center", fontsize=9, color=style.INK)
    totals = [series[0][1]["recall_by_lead_half"][b]["total"] for b in bins]
    left.set_xticks(x, [f"{b}\n(n={n})" for b, n in zip(bins, totals)], fontsize=9.5)
    left.set_ylim(0, 108)
    left.set_ylabel("Recall (%)")
    left.set_xlabel("Time to entry")
    left.set_title(f'Recall at matched precision ({stage1["target_precision"]:.3f})')
    left.legend(loc="upper right", fontsize=9.5, framealpha=.9, frameon=True, edgecolor="none")
    style.grid_lines(left)

    view = report["stage3"]["by_model"]["A0"]
    rows = sorted(view["hit_vs_miss"], key=lambda r: r["분리도 놓침 vs 음성"])
    y = np.arange(len(rows))
    right.barh(y + .19, [r["분리도 맞힘 vs 놓침"] for r in rows], height=.36, color=style.BLUE_LIGHT, zorder=2,
               label="Detected vs missed")
    right.barh(y - .19, [r["분리도 놓침 vs 음성"] for r in rows], height=.36, color=style.NEG, zorder=2,
               label="Missed vs negatives")
    top = len(rows)
    score = view["score_view"]["분리도 놓침 vs 음성 (모델 점수)"]
    right.barh(top - .19, score, height=.36, color=style.BLUE_DARK, zorder=2)
    right.text(score - .008, top - .19, f"{score:.3f}", ha="right", va="center", fontsize=9.5, color="white", fontweight="bold")
    right.set_yticks(list(y) + [top], [FEATURE_TEXT[r["feature"]] for r in rows] + ["Model score (weighted HGB)"], fontsize=9.5)
    right.axvline(.5, color=style.INK, lw=.9)
    right.set_xlim(.5, 1.0)
    right.set_xlabel("Separability (ROC AUC, direction-free)")
    right.set_title(f'Positives 2-3 s before entry ({view["hit"]} detected, {view["miss"]} missed)')
    right.legend(loc="lower right", fontsize=9.5, framealpha=.9, frameon=True, edgecolor="none")
    style.grid_lines(right, "x")
    style.note(fig, "Train 5-fold OOF predictions · threshold = highest recall with precision at or above the weighted "
                    "HGB operating point · time to entry is used for evaluation only")
    fig.tight_layout(rect=(0, .03, 1, 1))
    style.save(fig, OUT, "03_early_detection")


def figure_contribution(extras):
    """TreeSHAP 평균 |기여도| 상위 15개와 최종 앙상블의 확률 보정."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(style.FULL_WIDTH, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    table = {r["feature"]: r for r in extras["importance"]}
    names = extras["importance_top15_lightgbm"][::-1]
    y = np.arange(len(names))
    left.barh(y + .19, [table[n]["lightgbm"] for n in names], height=.36, color=style.HIGHLIGHT, zorder=2, label="Tuned LightGBM")
    left.barh(y - .19, [table[n]["xgboost"] for n in names], height=.36, color=style.BLUE_MID, zorder=2, label="Tuned XGBoost")
    left.set_yticks(y, names, fontsize=9.5)
    left.set_xlabel("Mean |contribution| to the logit (TreeSHAP, held-out folds)")
    left.set_title("Top 15 features of the tuned LightGBM")
    left.legend(loc="lower right", fontsize=9.5)
    style.grid_lines(left, "x")

    bins = extras["calibration"]["bins"]
    predicted = np.array([b["평균 예측"] for b in bins])
    observed = np.array([b["실제 비율"] for b in bins])
    keep = predicted > 0
    limits = [1e-5, 1.0]
    right.plot(limits, limits, color=style.MUTED, lw=1, ls="--", label="Perfect calibration")
    right.plot(predicted[keep], observed[keep], color=style.BLUE_DARK, lw=1.6, marker="o", ms=5.5,
               label="Ensemble (OOF, 10 bins)")
    right.set_xscale("log")
    right.set_yscale("log")
    right.set_xlim(limits)
    right.set_ylim(1e-3, 1.3)
    right.set_xlabel("Mean predicted probability")
    right.set_ylabel("Observed positive rate")
    c = extras["calibration"]
    right.set_title("Calibration of the final ensemble")
    right.text(.97, .06, f'mean prediction {c["mean_pred"]:.4f}\npositive rate {c["positive_rate"]:.4f}\n'
                         f'Brier {c["brier"]:.4f} · ECE {c["ece"]:.4f}', transform=right.transAxes, ha="right", va="bottom",
               fontsize=9.5, color=style.MUTED)
    right.legend(loc="upper left", fontsize=9.5)
    style.grid_lines(right, "both")
    style.note(fig, "Selected 76 features · Train 5-fold · contributions show what the models rely on, not causal effects")
    fig.tight_layout(rect=(0, .03, 1, 1))
    style.save(fig, OUT, "04_contributions_calibration")


if __name__ == "__main__":
    configure()
    OUT.mkdir(parents=True, exist_ok=True)
    stage1, stage5, extras, report = load("stage1_comparison"), load("stage5_search"), load("extras"), load("stage2_3_report")
    figure_comparison(stage1, stage5, extras)
    figure_search(stage5)
    figure_early(stage1, stage5, report)
    figure_contribution(extras)
