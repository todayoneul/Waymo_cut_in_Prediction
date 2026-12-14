# %% [markdown]
# # 2~3단계 · 입력 4종 기준표와 약한 구간 분석
# - **2단계**: 입력 4종(기본 8 · 움직임 64 · 선택 76 · 전체 99)에 다음 세 설정을 돌린다. 로지스틱 회귀·랜덤 포레스트·가중치 없는 트리 부스팅은 같은 데이터·fold로 만든 팀 저장소의 baseline 저장값(`Waymo_cut_in_Prediction/results/baseline/metrics_train_cv.json`)을 싣는다.
#   - A0: HistGradientBoosting · balanced
#   - A2: 1단계에서 AP가 가장 높은 신규 설정(XGBoost · 학습 fold 음성/양성 가중치)
#   - S_lightgbm: 5단계에서 고른 후보(LightGBM 탐색 설정). **탐색으로 고름 · 선택 76개에서 고른 설정을 그대로 적용**. 교차검증 점수는 후보 선별용이다(plan.md 4절).
#
#   선택 76개는 1·5단계 예측을 그대로 읽는다.
# - **3단계**: 저장된 예측만 쓴다(학습 없음). A0와 후보 S_lightgbm을 같은 precision에서 비교한다: 남은 시간별 재현율·AP, 진입 2~3초 전 양성의 맞힌/놓친 사례, Waymo 차량과 일반 차량의 차이.
#
# train만 쓴다. `lead_time_s`와 `reference_type`은 학습이 끝난 예측을 나눠 볼 때만 읽는다.

# %% [markdown]
# ## 실행 설정
# **실행** · 저장소의 `.venv`(uv, Python 3.12) 커널을 고르고 위에서 아래로 실행한다. 환경은 저장소 루트에서 `uv venv --python 3.12` 뒤 `uv pip install -r requirements.txt`로 만든다. 팀 저장소(`Waymo_cut_in_Prediction`)는 데이터 로더와 baseline 저장값을 읽기만 한다. 끝난 fold는 `runs/`에 저장되어 다시 실행하면 건너뛴다.

# %%
THREADS = 4          # A0·A2. 1단계와 같게 둔다. 바꾸면 설정 해시가 달라져 다시 학습한다
SEARCH_THREADS = 10  # S_lightgbm. 5단계 본평가와 같게 둔다
BOOTSTRAP = 1000
REFERENCE, CHALLENGER = "A0", "A2"   # A2는 1단계(docs/log.md)에서 AP가 가장 높은 신규 설정
CANDIDATE_LIB = "lightgbm"           # 5단계에서 고른 후보 (2026-11-28 사용자 결정, docs/log.md)
CANDIDATE = f"S_{CANDIDATE_LIB}"
LABELS = (REFERENCE, CHALLENGER, CANDIDATE)

import sys
from pathlib import Path

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "common.py").is_file())
sys.path.insert(0, str(ROOT))
import common   # 팀 저장소 위치는 common.TEAM, 데이터셋은 common.DATA_DIR (환경 변수 WAYMO_TEAM_REPO, WAYMO_DATA_DIR로 바꿀 수 있다)

DATA_DIR, RUN_DIR, RESULT_DIR, FIGURE_DIR = common.DATA_DIR, common.RUN_DIR, common.RESULT_DIR, common.FIGURE_DIR
print("팀 저장소", common.TEAM, "· 데이터", DATA_DIR)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# %%
import json
import os
import platform

import numpy as np
import pandas as pd
from IPython.display import Image, display
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from src.plots import style   # 불러오면 그림 출력이 파일 저장 전용(Agg)으로 바뀐다. 그림은 저장 뒤 Image로 보여 준다
import matplotlib.pyplot as plt

style.configure_plots()
VERSIONS = common.versions()
MACHINE = {"platform": platform.platform(), "processor": platform.processor(), "cpus": os.cpu_count(),
           "threads": {REFERENCE: THREADS, CHALLENGER: THREADS, CANDIDATE: SEARCH_THREADS}}
print(VERSIONS, MACHINE)

# %% [markdown]
# ## 입력과 fold
# 1단계에서 저장한 표본별 fold와 같은지 검사한다.

# %%
data = common.load_train(DATA_DIR)
y, groups, lead, ref_type = data.y, data.groups, data.lead, data.ref_type
folds, fold_id = common.make_folds(y, groups)
FOLD_HASH = common.fold_hash(data.ids, fold_id)
common.save_folds(RUN_DIR / "folds_train.npz", data.ids, fold_id, groups)   # 저장된 배정과 다르면 여기서 멈춘다
stage1 = json.loads((RESULT_DIR / "stage1_comparison.json").read_text())
stage5 = json.loads((RESULT_DIR / "stage5_search.json").read_text())
assert stage1["fold_hash"] == FOLD_HASH and stage5["fold_hash"] == FOLD_HASH, "1·5단계와 fold가 다르다"
CHOSEN = stage5["chosen"][CANDIDATE_LIB]
print("fold 해시", FOLD_HASH)
print(CANDIDATE, f'시도 {CHOSEN["trial"]} · 반복 {CHOSEN["rounds"]}회', CHOSEN["config"])
print({k: v.shape for k, v in data.X.items()})

# %% [markdown]
# ## 2단계 · 학습 (A0 · A2 · S_lightgbm × 입력 4종)

# %%
oof, seconds = {}, {}
for fs in common.FEATURE_SETS:
    log = lambda m, fs=fs: print(fs, m, flush=True)
    for label in (REFERENCE, CHALLENGER):
        oof[label, fs], seconds[label, fs], _ = common.run_setting(
            label, data.X[fs], data, fs, folds, FOLD_HASH, RUN_DIR, THREADS, log=log)
    oof[CANDIDATE, fs], seconds[CANDIDATE, fs], _ = common.run_chosen(
        CANDIDATE_LIB, CHOSEN, data.X[fs], data, fs, folds, FOLD_HASH, RUN_DIR, SEARCH_THREADS, log=log)

# 선택 76개의 후보 예측은 5단계 본평가 결과와 같아야 한다
assert abs(average_precision_score(y, oof[CANDIDATE, "selected_76"])
           - stage5["outer_cv"][CANDIDATE]["metrics"]["average_precision"]) < 1e-12

# %% [markdown]
# ## 2단계 · 입력 4종 기준표
# 칸의 값은 AP · F1. AP는 5개 fold 예측을 모아 계산한다. F1은 교차검증 예측에서 F1이 가장 높은 임계값 기준이라 실제보다 약간 높다. baseline 줄은 저장값이고, A0·A2·S_lightgbm 줄은 다시 학습한 값이다. A0는 선택 76개에서만 저장값과 다르다(docs/log.md). S_lightgbm은 탐색으로 고른 설정이다.

# %%
stored = json.loads(common.BASELINE_METRICS.read_text())["models"]
BASELINE_ROWS = {"logistic": "로지스틱 회귀 (저장값)", "logistic_balanced": "로지스틱 회귀 · 가중치 (저장값)",
                 "random_forest": "랜덤 포레스트 (저장값)", "boosting": "트리 부스팅 (저장값)",
                 "boosting_balanced": "트리 부스팅 · 가중치 (저장값)"}
ROW_NAMES = {REFERENCE: "A0 HGB · 가중치 (재현)", CHALLENGER: "A2 XGBoost · 가중치",
             CANDIDATE: "S_lightgbm LightGBM 탐색 (76개에서 고른 설정 적용)"}
summary = {(label, fs): common.summarize(y, s, lead, ref_type, folds) for (label, fs), s in oof.items()}
cells = {}
for key, name in BASELINE_ROWS.items():
    cells[name] = {fs: stored[f"{key} · {fs}"]["train_cv_oof"] for fs in common.FEATURE_SETS}
for label in LABELS:
    cells[ROW_NAMES[label]] = {fs: summary[label, fs] for fs in common.FEATURE_SETS}
board = pd.DataFrame({name: {style.INPUT_NAMES[fs]: f'{m["average_precision"]:.3f} · {m["f1"]:.3f}' for fs, m in row.items()}
                      for name, row in cells.items()}).T
display(board)

detail = pd.DataFrame([{
    "입력": fs, "설정": label, "AP": m["average_precision"], "ROC-AUC": m["roc_auc"],
    "fold AP": " / ".join(f"{v:.3f}" for v in m["fold_ap"]), "F1": m["f1"], "precision": m["precision"],
    "recall": m["recall"], "임계값": m["threshold"], "학습 시간(초)": sum(seconds[label, fs]),
} for (label, fs), m in summary.items()]).set_index(["입력", "설정"]).sort_index()
display(detail.round(4))

# %% [markdown]
# ## 2단계 · 입력별 A0 대비 비교와 같은 precision 비교
# 입력마다 그 입력의 재현 A0 precision을 기준으로 삼는다. A2는 미리 정한 설정이라 plan.md 4절의 판정을 적는다. S_lightgbm은 탐색으로 고른 설정이라 차이와 구간만 적는다(판정 없음).

# %%
comparisons, early = {}, {}
for fs in common.FEATURE_SETS:
    comparisons[fs] = {label: common.compare(y, oof[label, fs], oof[REFERENCE, fs], groups, folds, repeats=BOOTSTRAP)
                       for label in (CHALLENGER, CANDIDATE)}
    target = summary[REFERENCE, fs]["precision"]
    early[fs] = {label: common.at_precision(y, oof[label, fs], lead, target) for label in LABELS}
    early[fs]["target_precision"] = target
display(pd.DataFrame({(style.INPUT_NAMES[fs], label): {
    "AP 차이 (−A0)": c["delta_ap"], "95% 하한": c["bootstrap"]["ci95"][0], "95% 상한": c["bootstrap"]["ci95"][1],
    "높은 fold 수": c["fold_wins"], "판정": c["verdict"] if label == CHALLENGER else "탐색으로 고름 · 판정 없음"}
    for fs, row in comparisons.items() for label, c in row.items()}).T)
rows = []
for fs, e in early.items():
    for label in LABELS:
        p = e[label]
        rows.append({"입력": style.INPUT_NAMES[fs], "설정": label, "기준 precision": e["target_precision"],
                     **({"precision": p["precision"], "recall": p["recall"], "잘못 경고": p["false_positive"],
                         "2~3초 탐지": f'{p["early_2_3s_found"]}/{p["early_2_3s_total"]}'} if p else {"precision": "미달"})})
display(pd.DataFrame(rows).set_index(["입력", "설정"]).round(4))

# %% [markdown]
# ## 그림 ① 모델 × 입력 4종 AP

# %%
fig, ax = plt.subplots(figsize=(style.FULL_WIDTH, 5.4))
series = [("로지스틱 회귀 (저장값)", style.MODEL_COLORS["logistic"]),
          ("랜덤 포레스트 (저장값)", style.MODEL_COLORS["random_forest"]),
          ("트리 부스팅 (저장값)", style.MODEL_COLORS["boosting"]),
          (ROW_NAMES[REFERENCE], style.MODEL_COLORS["boosting_balanced"]),
          (ROW_NAMES[CHALLENGER], "#f6c7a3"),
          (ROW_NAMES[CANDIDATE], style.HIGHLIGHT)]
width, x = 0.135, np.arange(len(common.FEATURE_SETS))
for i, (name, color) in enumerate(series):
    values = [cells[name][fs]["average_precision"] for fs in common.FEATURE_SETS]
    bars = ax.bar(x + (i - 2.5) * width, values, width * 0.92, color=color, label=name)
    if name in (ROW_NAMES[REFERENCE], ROW_NAMES[CANDIDATE]):
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=9, color=style.INK)
ax.set_xticks(x, [style.INPUT_NAMES[fs] for fs in common.FEATURE_SETS])
ax.set_ylabel("AP (train 5-fold 교차검증)")
ax.set_ylim(0, 1.05)
ax.set_title("입력 4종에서 모델별 AP")
style.grid_lines(ax)
ax.legend(ncol=3, loc="upper left", fontsize=10)
style.note(fig, f"GroupKFold(5, segment_id) · train {len(y):,}건 · 양성 {y.sum():,}건 · '저장값'은 팀 baseline 결과 · "
                "S_lightgbm은 선택 76개에서 탐색으로 고른 설정이라 교차검증 점수가 낙관적일 수 있다")
style.save(fig, FIGURE_DIR, "01_model_input_ap")
display(Image(FIGURE_DIR / "01_model_input_ap.png", width=900))

# %% [markdown]
# ## 3단계 · 같은 precision에서 남은 시간별 재현율과 AP (선택 76개)
# 남은 시간 구간별 AP는 그 구간의 양성과 전체 음성으로 계산한다.

# %%
FS = "selected_76"
half = pd.DataFrame({label: {b: f'{v["found"]}/{v["total"]} ({v["recall"]:.3f})'
                             for b, v in early[FS][label]["recall_by_lead_half"].items()} for label in LABELS}).T
display(half)
display(pd.DataFrame({label: summary[label, FS]["ap_by_lead_1s"] for label in LABELS}).T.round(4))
display(pd.DataFrame({label: summary[label, FS]["ap_by_reference_type"] for label in LABELS}).T.round(4))

# %% [markdown]
# ## 그림 ③ PR 곡선과 같은 precision에서의 남은 시간별 재현율 (A0 대 후보)

# %%
SHOWN = (REFERENCE, CANDIDATE)
fig, (left, right) = plt.subplots(1, 2, figsize=(style.FULL_WIDTH, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
colors = {REFERENCE: style.BLUE_DARK, CANDIDATE: style.HIGHLIGHT}
names = {REFERENCE: "A0 HGB · 가중치", CANDIDATE: "S_lightgbm (탐색으로 고름)"}
for label in SHOWN:
    p, r, _ = precision_recall_curve(y, oof[label, FS])
    left.plot(r, p, color=colors[label], lw=1.8, label=f'{names[label]} (AP {summary[label, FS]["average_precision"]:.3f})')
    point = early[FS][label]
    left.scatter(point["recall"], point["precision"], color=colors[label], s=36, zorder=3)
left.axhline(early[FS]["target_precision"], color=style.MUTED, lw=0.8, ls="--")
left.text(0.02, early[FS]["target_precision"] + 0.012, f'A0 precision {early[FS]["target_precision"]:.3f}', fontsize=9.5, color=style.MUTED)
left.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="recall", ylabel="precision", title="PR 곡선 (선택 76개)")
style.grid_lines(left, "both")
left.legend(loc="lower left")
bins = list(early[FS][REFERENCE]["recall_by_lead_half"])
xb = np.arange(len(bins))
for i, label in enumerate(SHOWN):
    vals = [early[FS][label]["recall_by_lead_half"][b]["recall"] for b in bins]
    bars = right.bar(xb + (i - 0.5) * 0.38, vals, 0.36, color=colors[label], label=names[label])
    for b, v in zip(bars, vals):
        right.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9, color=style.INK)
totals = [early[FS][REFERENCE]["recall_by_lead_half"][b]["total"] for b in bins]
right.set_xticks(xb, [f"{b}\n(n={n})" for b, n in zip(bins, totals)], fontsize=9.5)
right.set(ylim=(0, 1.05), ylabel="재현율", title="같은 precision에서 진입까지 남은 시간별 재현율")
style.grid_lines(right)
right.legend(loc="upper right")
style.note(fig, "점: 재현 A0 precision 이상에서 재현율이 가장 높은 지점 · 남은 시간은 평가에서만 사용")
fig.tight_layout()
style.save(fig, FIGURE_DIR, "03_pr_and_lead_recall")
display(Image(FIGURE_DIR / "03_pr_and_lead_recall.png", width=900))

# %% [markdown]
# ## 3단계 · 진입 2~3초 전 양성: 맞힌 사례와 놓친 사례
# 각 모델의 같은 precision 지점에서 맞힌/놓친 2~3초 전 양성을 나눈다. 주요 feature마다 중앙값과, 한 feature만으로 두 집단을 얼마나 가를 수 있는지를 본다. 분리도는 방향과 무관한 AUC(max(AUC, 1−AUC))로, 0.5면 전혀 못 가르고 1이면 완전히 가른다. 놓친 사례를 음성과도 비교한다. 결론은 "관측한 feature로 두 집단을 구분할 수 있었는가"까지만 낸다.

# %%
X99, names99 = data.X["engineered_99"], data.names["engineered_99"]
KEY_FEATURES = {  # feature: 뜻
    "dvy": "좌우 상대속도",
    "tgt_lat_vel_lane": "차로 기준 좌우 속도",
    "tgt_yaw_rate_5": "방향 변화율(0.5초)",
    "tgt_heading_lane": "차로 대비 방향",
    "own_off": "자기 차로 안 위치",
    "d_ref_lane": "기준 차로까지 거리",
    "time_to_ref_lane": "기준 차로까지 시간",
    "lat": "좌우 거리",
}
early_pos = common.lead_masks(y, lead, common.LEAD_1S)["2-3s"]
neg = y == 0

def auc_between(a, b):
    v = np.r_[a, b]; t = np.r_[np.ones(len(a)), np.zeros(len(b))]
    ok = np.isfinite(v)
    if not ok.sum() or len(set(t[ok])) < 2:
        return np.nan
    auc = roc_auc_score(t[ok], v[ok])
    return max(auc, 1 - auc)   # 방향과 무관한 분리도

def hit_miss(label):
    s = oof[label, FS]
    threshold = early[FS][label]["threshold"]
    hit, miss = early_pos & (s >= threshold), early_pos & (s < threshold)
    rows = []
    for f, meaning in KEY_FEATURES.items():
        v = X99[:, names99.index(f)]
        rows.append({"feature": f, "뜻": meaning,
                     "맞힘 중앙값": np.nanmedian(v[hit]), "놓침 중앙값": np.nanmedian(v[miss]), "음성 중앙값": np.nanmedian(v[neg]),
                     "분리도 맞힘 vs 놓침": auc_between(v[hit], v[miss]), "분리도 놓침 vs 음성": auc_between(v[miss], v[neg]),
                     "결측 맞힘": np.isnan(v[hit]).mean(), "결측 놓침": np.isnan(v[miss]).mean()})
    q99 = np.percentile(s[neg], 99)
    return {"threshold": threshold, "hit": hit, "miss": miss, "table": pd.DataFrame(rows).set_index("feature"),
            "score_view": {"놓침 점수 중앙값": float(np.median(s[miss])), "맞힘 점수 중앙값": float(np.median(s[hit])),
                           "음성 점수 99백분위": float(q99),
                           "놓침이 음성 99백분위보다 높은 비율": float((s[miss] > q99).mean()),
                           "분리도 놓침 vs 음성 (모델 점수)": float(auc_between(s[miss], s[neg]))},
            "lead_median": {"hit": float(np.median(lead[hit])), "miss": float(np.median(lead[miss]))}}

analysis = {label: hit_miss(label) for label in SHOWN}
for label, a in analysis.items():
    print(f"{label} · 2~3초 전 양성 {early_pos.sum()}건 · 맞힘 {a['hit'].sum()} · 놓침 {a['miss'].sum()} (임계값 {a['threshold']:.4f})")
    display(a["table"].round(3))
    print(json.dumps(a["score_view"], ensure_ascii=False, indent=1), "남은 시간 중앙값", a["lead_median"])

# 두 모델이 2~3초 전 양성을 어떻게 나눠 맞히는가
a0_hit, cand_hit = analysis[REFERENCE]["hit"], analysis[CANDIDATE]["hit"]
overlap = {"둘 다 맞힘": int((a0_hit & cand_hit).sum()), "A0만 맞힘": int((a0_hit & ~cand_hit).sum()),
           "후보만 맞힘": int((~a0_hit & cand_hit & early_pos).sum()),
           "둘 다 놓침": int((early_pos & ~a0_hit & ~cand_hit).sum())}
print("2~3초 전 양성 겹침:", overlap)

# %% [markdown]
# ## 3단계 · Waymo 차량과 일반 차량
# 기준 차량 종류별로 양성 비율, 양성의 남은 시간 분포, 도로 feature 결측률, 주변 차량 수, 같은 precision 지점에서의 재현율을 본다.

# %%
road_names = set(json.loads((DATA_DIR / "feature_names.json").read_text())["X_engineered_road"])
road_cols = [names99.index(f) for f in names99 if f in road_names]
road_missing_any = np.isnan(X99[:, road_cols]).any(axis=1)
n_near = X99[:, names99.index("n_other_near")]
ref_rows = []
for t in ("waymo_sdc", "other_vehicle"):
    m = ref_type == t
    pos = m & (y == 1)
    row = {
        "기준 차량": t, "표본": int(m.sum()), "양성": int(pos.sum()), "양성 비율": y[m].mean(),
        "주행 구간 수": len(set(groups[m])),
        "양성 남은 시간 중앙값": float(np.nanmedian(lead[pos])),
        "양성 중 2~3초 비율": float(((lead[pos] > 2.005)).mean()),
        "도로 feature 결측 표본 비율": road_missing_any[m].mean(),
        "주변 차량 수 중앙값": float(np.nanmedian(n_near[m])), "주변 차량 수 평균": float(np.nanmean(n_near[m])),
    }
    for label in SHOWN:
        pred = oof[label, FS] >= early[FS][label]["threshold"]
        row[f"{label} AP"] = summary[label, FS]["ap_by_reference_type"][t]
        row[f"{label} 재현율(같은 precision)"] = float(pred[pos].mean())
        row[f"{label} precision(같은 임계값)"] = float((pred & m & (y == 1)).sum() / max((pred & m).sum(), 1))
    ref_rows.append(row)
ref_table = pd.DataFrame(ref_rows).set_index("기준 차량")
display(ref_table.T)

# 양성 비율 차이를 걷어 낸 비교: 일반 차량 음성을 무작위로 줄여 Waymo 차량의 양성 비율에 맞춘 AP (반복 200회 평균)
m_o, m_w = ref_type == "other_vehicle", ref_type == "waymo_sdc"
target_rate = y[m_w].mean()
pos_o, neg_o = np.flatnonzero(m_o & (y == 1)), np.flatnonzero(m_o & (y == 0))
n_keep = int(round(len(pos_o) * (1 - target_rate) / target_rate))
REF_RATE_MATCHED_AP = {}
for label in SHOWN:
    s = oof[label, FS]
    rng = np.random.default_rng(common.SEED)
    if n_keep < len(neg_o):
        aps = [average_precision_score(y[idx], s[idx]) for idx in
               (np.r_[pos_o, rng.choice(neg_o, n_keep, replace=False)] for _ in range(200))]
        REF_RATE_MATCHED_AP[label] = float(np.mean(aps))
        print(f"{label} · 일반 차량 음성을 Waymo 차량 양성 비율({target_rate:.4f})에 맞춘 AP 평균 {np.mean(aps):.4f}")

# %% [markdown]
# ## 저장

# %%
out = {
    "stage": "2-3", "fold_hash": FOLD_HASH, "versions": VERSIONS, "machine": MACHINE,
    "reference": REFERENCE, "challenger": CHALLENGER, "candidate": CANDIDATE, "candidate_chosen": CHOSEN,
    "baseline_table_ap_f1": {name: {fs: {"ap": m["average_precision"], "f1": m["f1"]} for fs, m in row.items()} for name, row in cells.items()},
    "runs": {f"{label} · {fs}": {"metrics": m, "seconds_per_fold": seconds[label, fs]} for (label, fs), m in summary.items()},
    "comparisons_vs_a0": comparisons,
    "at_a0_precision": early,
    "stage3": {
        "feature_set": FS, "early_2_3s_total": int(early_pos.sum()),
        "by_model": {label: {"threshold": a["threshold"], "hit": int(a["hit"].sum()), "miss": int(a["miss"].sum()),
                             "hit_vs_miss": a["table"].reset_index().to_dict(orient="records"),
                             "score_view": a["score_view"], "lead_median": a["lead_median"]}
                     for label, a in analysis.items()},
        "early_2_3s_overlap_a0_candidate": overlap,
        "by_reference_type": ref_table.reset_index().to_dict(orient="records"),
        "other_vehicle_ap_at_waymo_positive_rate": REF_RATE_MATCHED_AP,
    },
    "notes": ["baseline 줄(로지스틱·랜덤 포레스트·트리 부스팅)은 팀 baseline 저장값이고 A0·A2·S_lightgbm은 다시 학습했다. A0는 기본 8·움직임 64·전체 99에서 저장값과 정확히 같고 선택 76에서만 다르다.",
              "S_lightgbm은 선택 76개에서 탐색으로 고른 설정을 다른 입력에 그대로 적용했다. 교차검증 점수는 후보 선별용이다.",
              "F1·precision·recall은 교차검증 예측에서 고른 임계값 기준이라 실제보다 약간 높다."],
}
print("저장:", common.write_json(RESULT_DIR / "stage2_3_report.json", out))
board.to_csv(RESULT_DIR / "stage2_input_table.csv", encoding="utf-8-sig")
print("저장:", RESULT_DIR / "stage2_input_table.csv")
