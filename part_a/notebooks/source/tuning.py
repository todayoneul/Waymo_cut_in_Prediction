# %% [markdown]
# # 4~5단계 · 참조 모델 점검과 부스팅 탐색
# - **4단계**: 로지스틱 회귀와 랜덤 포레스트의 소규모 점검. 부스팅을 넘는 것이 목적이 아니라, `role.md`가 파트 A의 모델로 적은 두 모델을 baseline 수치 인용으로만 끝내지 않기 위한 것이다.
# - 선별은 fold 1의 내부 분할(`docs/plan.md` 6절)에서 하고, 모델별 1등 조합만 바깥 5-fold로 평가한다. **선별을 거친 값**이므로 A0와의 비교는 참고용이며 "개선"이라고 적지 않는다(plan.md 4절).
# - 입력은 선택 76개. 결측은 학습 구간에서 맞춘 중앙값으로 채우고, 로지스틱 회귀는 표준화한다. train만 쓴다.
#
# **실행** · 저장소의 `.venv`(uv, Python 3.12) 커널로 위에서 아래로 실행한다. 학습 결과는 `runs/`에 저장되어 다시 실행하면 건너뛴다.

# %% [markdown]
# ## 실행 설정

# %%
FEATURE_SET = "selected_76"
THREADS = 8          # 이 노트북은 학습 시간을 비교하지 않으므로 늘린다. 결과에 함께 기록한다
BOOTSTRAP = 1000
SCREEN_FOLD = 1      # 선별에 쓰는 바깥 fold

import sys
from pathlib import Path

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "common.py").is_file())
sys.path.insert(0, str(ROOT))
import common

RUN_DIR, RESULT_DIR = common.RUN_DIR, common.RESULT_DIR

# %%
import itertools
import json
import os
import platform
import time

import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

VERSIONS = common.versions()
MACHINE = {"platform": platform.platform(), "processor": platform.processor(), "cpus": os.cpu_count(), "threads": THREADS}
print(VERSIONS, MACHINE)

# %% [markdown]
# ## 입력, fold, 내부 분할

# %%
data = common.load_train(feature_sets=(FEATURE_SET,))
X, y, ids, groups, lead, ref_type = data.X[FEATURE_SET], data.y, data.ids, data.groups, data.lead, data.ref_type
folds, fold_id = common.make_folds(y, groups)
FOLD_HASH = common.fold_hash(ids, fold_id)
common.save_folds(RUN_DIR / "folds_train.npz", ids, fold_id, groups)
DATA_HASH = common.data_hash(X, data.names[FEATURE_SET], y, ids, fold_id)
stage1 = json.loads((RESULT_DIR / "stage1_comparison.json").read_text())
assert stage1["fold_hash"] == FOLD_HASH, "1단계와 fold가 다르다"

inner_fit, inner_val = common.inner_split(y, groups, folds, SCREEN_FOLD)
INNER_HASH = common.fold_hash(ids[np.r_[inner_fit, inner_val]],
                              np.r_[np.ones(len(inner_fit), np.int8), np.full(len(inner_val), 2, np.int8)])
print(f"fold {SCREEN_FOLD} 내부 학습 {len(inner_fit):,}건 (양성 {y[inner_fit].sum()}) · "
      f"내부 검증 {len(inner_val):,}건 (양성 {y[inner_val].sum()}) · 주행 구간 {len(set(groups[inner_fit]))} / {len(set(groups[inner_val]))}")

# %% [markdown]
# ## 모델과 조합
# - 로지스틱 회귀: 결측 표시 열 유무 × C 0.01 / 0.1 / 1 / 10 × 양성 가중치 1 / 8.5(√73) / 73 = 24개. lbfgs, 최대 2,000회 반복(baseline과 같음).
# - 랜덤 포레스트: 나무 500개, `class_weight="balanced_subsample"`(baseline과 같음)에서 깊이 16 / 제한 없음 × 잎당 최소 표본 5 / 20 × `max_features` √d / 0.3 = 8개.

# %%
def make_logistic(indicator, C, weight):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=indicator, keep_empty_features=True),
                         StandardScaler(),
                         LogisticRegression(C=C, class_weight={0: 1.0, 1: weight}, max_iter=2000))

def make_forest(depth, leaf, features):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         RandomForestClassifier(n_estimators=500, max_depth=depth, min_samples_leaf=leaf,
                                                max_features=features, class_weight="balanced_subsample",
                                                random_state=common.SEED, n_jobs=THREADS))

LOGISTIC_GRID = [dict(indicator=i, C=c, weight=w)
                 for i, c, w in itertools.product((False, True), (0.01, 0.1, 1.0, 10.0), (1.0, 8.5, 73.0))]
FOREST_GRID = [dict(depth=d, leaf=l, features=f)
               for d, l, f in itertools.product((16, None), (5, 20), ("sqrt", 0.3))]
BUILDERS = {"logistic": make_logistic, "forest": make_forest}

# %% [markdown]
# ## 4단계 · 선별 (fold 1 내부 분할)
# 순위는 내부 검증 예측으로 계산한 scikit-learn AP로 매긴다. 가중치 효과를 보려고 ROC-AUC, recall 0.5에서의 precision, precision 0.8에서의 recall도 함께 적는다.

# %%
def point_metrics(yt, s):
    p, r, _ = precision_recall_curve(yt, s)
    return {"AP": float(average_precision_score(yt, s)), "ROC-AUC": float(roc_auc_score(yt, s)),
            "precision@recall0.5": float(p[r >= 0.5].max()),
            "recall@precision0.8": float(r[p >= 0.8].max()) if (p >= 0.8).any() else 0.0}

def screen(model, params):
    settings = dict(stage=4, model=model, params=params, feature_set=FEATURE_SET, data=DATA_HASH,
                    inner=INNER_HASH, versions=VERSIONS)
    def compute():
        est = BUILDERS[model](**params)
        start = time.perf_counter()
        with threadpool_limits(limits=THREADS):
            est.fit(X[inner_fit], y[inner_fit])
            scores = est.predict_proba(X[inner_val])[:, 1]
        extra = {}
        if model == "logistic":
            extra["n_iter"] = int(est[-1].n_iter_[0])
        return scores, time.perf_counter() - start, extra
    name = f"{model} " + " ".join(f"{k}={v}" for k, v in params.items())
    scores, seconds, extra = common.run_once(RUN_DIR / "stage4_screen" / model, settings, compute,
                                             log=lambda m: print(m, flush=True), name=name)
    return {"model": model, **params, **point_metrics(y[inner_val], scores), "seconds": seconds, **extra}

screen_rows = [screen("logistic", p) for p in LOGISTIC_GRID] + [screen("forest", p) for p in FOREST_GRID]
screen_table = pd.DataFrame(screen_rows)
for model in ("logistic", "forest"):
    display(screen_table[screen_table.model == model].dropna(axis=1, how="all")
            .sort_values("AP", ascending=False).round(4).reset_index(drop=True))

# %% [markdown]
# ## 4단계 · 로지스틱 회귀의 양성 가중치
# baseline에서는 가중치를 주면 ROC-AUC는 0.951 → 0.964로 오르는데 AP는 0.616 → 0.451로 떨어졌다. 가중치 세 단계에서 같은 현상이 나오는지, 결측 표시 열·C마다 같은 방향인지 본다.

# %%
lr = screen_table[screen_table.model == "logistic"]
weight_view = lr.pivot_table(index=["indicator", "C"], columns="weight",
                             values=["AP", "ROC-AUC", "precision@recall0.5", "recall@precision0.8"])
display(weight_view.round(4))
display(lr.groupby("weight")[["AP", "ROC-AUC", "precision@recall0.5", "recall@precision0.8"]].agg(["min", "median", "max"]).round(4))

# %% [markdown]
# ## 4단계 · 1등 조합의 바깥 5-fold 평가
# 선별에 쓴 fold 1 내부 검증 표본은 바깥 평가에서도 쓰이므로 이 점수는 약간 낙관적일 수 있다.

# %%
best = {}
for model in ("logistic", "forest"):
    row = screen_table[screen_table.model == model].sort_values("AP", ascending=False).iloc[0]
    keys = ("indicator", "C", "weight") if model == "logistic" else ("depth", "leaf", "features")
    best[model] = {k: (None if pd.isna(row[k]) else row[k].item() if hasattr(row[k], "item") else row[k]) for k in keys}
    if model == "forest" and best[model]["depth"] is not None:
        best[model]["depth"] = int(best[model]["depth"])
    if model == "forest":
        best[model]["leaf"] = int(best[model]["leaf"])
    print(model, best[model], f'내부 검증 AP {row["AP"]:.4f}')

oof, seconds = {}, {}
for model, params in best.items():
    label = {"logistic": "R1_logistic", "forest": "R2_forest"}[model]
    settings = dict(label=label, feature_set=FEATURE_SET, folds=FOLD_HASH, data=DATA_HASH,
                    model=BUILDERS[model](**params).get_params(), versions=VERSIONS, threads=THREADS)
    oof[label], seconds[label], _ = common.run_cv(
        label, lambda w, m=model, p=params: BUILDERS[m](**p), X, y, ids, folds, RUN_DIR / FEATURE_SET, settings,
        THREADS, balanced=False, log=lambda m: print(m, flush=True))

# A0(1단계 예측)를 같은 표에 놓는다
a0_folder = ROOT / stage1["experiments"]["A0"]["run_folder"]
oof["A0"] = np.empty(len(y))
for i, (_, held) in enumerate(folds, 1):
    with np.load(a0_folder / f"fold_{i}.npz") as saved:
        assert np.array_equal(saved["sample_id"], ids[held])
        oof["A0"][held] = saved["scores"]

summary = {label: common.summarize(y, s, lead, ref_type, folds) for label, s in oof.items()}
target = summary["A0"]["precision"]
early = {label: common.at_precision(y, s, lead, target) for label, s in oof.items()}
stored = json.loads(common.BASELINE_METRICS.read_text())["models"]
table = pd.DataFrame({label: {
    "AP": m["average_precision"], "ROC-AUC": m["roc_auc"], "fold AP": " / ".join(f"{v:.3f}" for v in m["fold_ap"]),
    "F1": m["f1"], "precision": m["precision"], "recall": m["recall"],
    "A0 precision에서 recall": early[label]["recall"] if early[label] else None,
    "잘못 경고": early[label]["false_positive"] if early[label] else None,
    "2~3초 탐지": f'{early[label]["early_2_3s_found"]}/{early[label]["early_2_3s_total"]}' if early[label] else "precision 미달",
    "5 fold 학습 시간(초)": sum(seconds[label]) if label in seconds else None,
} for label, m in summary.items()}).T
display(table)
print("baseline 저장값 (선택 76개):",
      {k: round(stored[f"{k} · {FEATURE_SET}"]["train_cv_oof"]["average_precision"], 4)
       for k in ("logistic", "logistic_balanced", "random_forest")})

comparisons = {f"{label} vs A0": common.compare(y, oof[label], oof["A0"], groups, folds, repeats=BOOTSTRAP)
               for label in ("R1_logistic", "R2_forest")}
display(pd.DataFrame({k: {"AP 차이": c["delta_ap"], "95% 하한": c["bootstrap"]["ci95"][0],
                          "95% 상한": c["bootstrap"]["ci95"][1], "높은 fold 수": c["fold_wins"]}
                      for k, c in comparisons.items()}).T)

# %% [markdown]
# ## 4단계 · 저장

# %%
out = {
    "stage": 4, "feature_set": FEATURE_SET, "fold_hash": FOLD_HASH, "data_hash": DATA_HASH,
    "screen": {"fold": SCREEN_FOLD, "inner_fit": int(len(inner_fit)), "inner_val": int(len(inner_val)),
               "inner_val_positive": int(y[inner_val].sum()), "inner_hash": INNER_HASH,
               "rows": screen_table.replace({np.nan: None}).to_dict(orient="records")},
    "best": best,
    "outer_cv": {label: {"metrics": summary[label], "at_a0_precision": early[label],
                         "seconds_per_fold": seconds.get(label)} for label in oof},
    "comparisons_reference_only": comparisons,
    "versions": VERSIONS, "machine": MACHINE, "threads": THREADS,
    "notes": ["R1·R2는 fold 1 내부 분할에서 선별한 설정이다. 교차검증 점수는 참고용이며 '개선' 판정에 쓰지 않는다.",
              "F1·precision·recall은 교차검증 예측에서 고른 임계값 기준이라 실제보다 약간 높다."],
}
print("저장:", common.write_json(RESULT_DIR / "stage4_reference_models.json", out))

# %% [markdown]
# ## 5단계 · 부스팅 3종 하이퍼파라미터 탐색
# 1. **선별**: 라이브러리별 무작위 30회를 fold 1 내부 분할에서 학습하고, 내부 검증 AP(scikit-learn으로 다시 계산)로 순위를 매긴다.
# 2. **재확인**: 라이브러리별 상위 3개를 5개 fold 각각의 내부 분할에서 다시 학습해 내부 검증 평균 AP로 하나를 정한다. fold 1은 선별과 같은 학습이라 저장값을 읽는다.
# 3. **본평가**: 정한 설정을 각 바깥 fold의 학습 구간 전체로 다시 학습한다. 반복 수는 재확인 5개 fold의 최적 반복 수 중앙값으로 고정한다.
#
# 반복 수는 상한 1,500회, 내부 검증 AP가 50회 동안 오르지 않으면 멈춘다(XGBoost `aucpr`, LightGBM `average_precision`, HGB는 50회씩 늘리며 단계별 AP). 양성 가중치는 1단계 결과로 고정한다: HGB `balanced`, XGBoost 학습 fold 음성/양성, LightGBM 1. **탐색으로 고른 모델의 교차검증 점수는 후보 선별용이다.**

# %%
SEARCH_THREADS = 10
configs = {lib: common.sample_configs(lib) for lib in common.SEARCH_LIBS}
inner = {k: common.inner_split(y, groups, folds, k) for k in range(1, 6)}
inner_hash = {k: common.fold_hash(ids[np.r_[f, v]], np.r_[np.ones(len(f), np.int8), np.full(len(v), 2, np.int8)])
              for k, (f, v) in inner.items()}
assert inner_hash[SCREEN_FOLD] == INNER_HASH

def search_fit(lib, c, fold):
    f, v = inner[fold]
    settings = dict(stage=5, lib=lib, config=c, fold=fold, inner=inner_hash[fold], data=DATA_HASH,
                    balanced=common.SEARCH_BALANCED[lib], max_rounds=common.MAX_ROUNDS, patience=common.PATIENCE,
                    versions=VERSIONS)
    def compute():
        start = time.perf_counter()
        scores, best_iter, trained = common.fit_early_stopping(lib, c, X[f], y[f], X[v], y[v], SEARCH_THREADS)
        return scores, time.perf_counter() - start, {"best_iter": best_iter, "trained": trained}
    scores, seconds, extra = common.run_once(RUN_DIR / "stage5_search" / lib, settings, compute,
                                             log=lambda m: print(m, flush=True), name=f"{lib} 시도 {c['trial']} fold {fold}")
    return {"lib": lib, "fold": fold, **c, "AP": float(average_precision_score(y[v], scores)), "seconds": seconds, **extra}

# %% [markdown]
# ### 선별 (fold 1 내부 분할, 라이브러리당 30회)

# %%
search_rows = [search_fit(lib, c, SCREEN_FOLD) for lib in common.SEARCH_LIBS for c in configs[lib]]
search_table = pd.DataFrame(search_rows)
for lib in common.SEARCH_LIBS:
    display(search_table[search_table.lib == lib].dropna(axis=1, how="all")
            .sort_values("AP", ascending=False).head(10).round(4).reset_index(drop=True))
print(search_table.groupby("lib")[["AP", "best_iter", "seconds"]].describe().round(3).T)

# %% [markdown]
# ### 재확인 (상위 3개 × 5개 fold 내부 분할)

# %%
top3 = {lib: search_table[search_table.lib == lib].sort_values("AP", ascending=False).trial.head(3).tolist()
        for lib in common.SEARCH_LIBS}
recheck_rows = [search_fit(lib, configs[lib][t], k) for lib in common.SEARCH_LIBS for t in top3[lib] for k in range(1, 6)]
recheck = pd.DataFrame(recheck_rows)
recheck_summary = recheck.groupby(["lib", "trial"]).agg(
    mean_AP=("AP", "mean"), std_AP=("AP", "std"), min_AP=("AP", "min"),
    median_best_iter=("best_iter", "median"), fold_AP=("AP", lambda s: " / ".join(f"{v:.3f}" for v in s))).reset_index()
display(recheck_summary.round(4))

chosen = {}
for lib in common.SEARCH_LIBS:
    row = recheck_summary[recheck_summary.lib == lib].sort_values("mean_AP", ascending=False).iloc[0]
    rounds = int(round(row.median_best_iter))
    chosen[lib] = {"trial": int(row.trial), "config": configs[lib][int(row.trial)], "rounds": rounds,
                   "recheck_mean_ap": float(row.mean_AP),
                   "recheck_best_iters": recheck[(recheck.lib == lib) & (recheck.trial == row.trial)].best_iter.tolist()}
    print(lib, f"시도 {int(row.trial)} · 반복 {rounds}회 · 재확인 평균 AP {row.mean_AP:.4f}", configs[lib][int(row.trial)])

# %% [markdown]
# ### 본평가 (바깥 5-fold, 반복 수 고정)

# %%
SEARCH_LABELS = {lib: f"S_{lib}" for lib in common.SEARCH_LIBS}
for lib, ch in chosen.items():
    label = SEARCH_LABELS[lib]
    build = lambda w, lib=lib, ch=ch: common.make_search_model(lib, ch["config"], ch["rounds"], w, SEARCH_THREADS)
    settings = dict(label=label, feature_set=FEATURE_SET, folds=FOLD_HASH, data=DATA_HASH,
                    model=build(1.0).get_params(), balanced=common.SEARCH_BALANCED[lib], versions=VERSIONS,
                    threads=SEARCH_THREADS)
    oof[label], seconds[label], _ = common.run_cv(
        label, build, X, y, ids, folds, RUN_DIR / FEATURE_SET, settings, SEARCH_THREADS,
        balanced=(lib == "xgboost"), log=lambda m: print(m, flush=True))   # HGB는 class_weight="balanced"가 처리한다

for label in SEARCH_LABELS.values():
    summary[label] = common.summarize(y, oof[label], lead, ref_type, folds)
    early[label] = common.at_precision(y, oof[label], lead, target)
    comparisons[f"{label} vs A0"] = common.compare(y, oof[label], oof["A0"], groups, folds, repeats=BOOTSTRAP)

labels5 = ["A0", *SEARCH_LABELS.values()]
display(pd.DataFrame({label: {
    "AP": summary[label]["average_precision"], "fold AP": " / ".join(f"{v:.3f}" for v in summary[label]["fold_ap"]),
    "F1": summary[label]["f1"], "A0 precision에서 recall": early[label]["recall"] if early[label] else None,
    "잘못 경고": early[label]["false_positive"] if early[label] else None,
    "2~3초 탐지": f'{early[label]["early_2_3s_found"]}/{early[label]["early_2_3s_total"]}' if early[label] else "precision 미달",
    "AP Waymo / 일반": " / ".join(f"{v:.3f}" for v in summary[label]["ap_by_reference_type"].values()),
    "5 fold 학습 시간(초)": sum(seconds[label]) if label in seconds else None,   # A0는 1단계(스레드 4)에서 학습
} for label in labels5}).T)
display(pd.DataFrame({k: {"AP 차이": c["delta_ap"], "95% 하한": c["bootstrap"]["ci95"][0],
                          "95% 상한": c["bootstrap"]["ci95"][1], "높은 fold 수": c["fold_wins"]}
                      for k, c in comparisons.items() if k.startswith("S_")}).T)
print("탐색으로 고른 설정이므로 위 차이는 후보 선별용이다. A0와의 공식 비교는 validation에서 한다(plan.md 4절).")

# %% [markdown]
# ### 그림 ② 탐색 기록

# %%
from src.plots import style
import matplotlib.pyplot as plt
from IPython.display import Image

style.configure_plots()
FIGURE_DIR = common.FIGURE_DIR
names = {"hgb": "HistGradientBoosting", "xgboost": "XGBoost", "lightgbm": "LightGBM"}
colors = {"hgb": style.BLUE_DARK, "xgboost": style.HIGHLIGHT, "lightgbm": style.BLUE_LIGHT}
fig, axes = plt.subplots(1, 3, figsize=(style.FULL_WIDTH, 4.2), sharey=True)
a0_inner = None
for ax, lib in zip(axes, common.SEARCH_LIBS):
    part = search_table[search_table.lib == lib].sort_values("trial")
    ax.scatter(part.trial, part.AP, s=22, color=colors[lib], alpha=.85, label="시도 (fold 1 내부 검증)")
    ax.plot(part.trial, part.AP.cummax(), color=colors[lib], lw=1.4, drawstyle="steps-post", label="그때까지 최고")
    for t in top3[lib]:
        r = recheck_summary[(recheck_summary.lib == lib) & (recheck_summary.trial == t)].iloc[0]
        ax.scatter(t, r.mean_AP, s=60, marker="D", facecolor="none", edgecolor=style.INK, lw=1.1,
                   label="재확인 5 fold 평균" if t == top3[lib][0] else None)
    ax.scatter(chosen[lib]["trial"], chosen[lib]["recheck_mean_ap"], s=110, marker="*", color=style.INK, zorder=4,
               label="선택")
    ax.set(title=names[lib], xlabel="시도 번호")
    style.grid_lines(ax)
axes[0].set_ylabel("내부 검증 AP")
lo = search_table.AP.quantile(0.02)
axes[0].set_ylim(lo - 0.01, max(search_table.AP.max(), recheck_summary.mean_AP.max()) + 0.01)
axes[0].legend(loc="lower left", fontsize=9.5)
style.note(fig, "선택 76개 · fold 1 내부 분할(학습 60% / 검증 20%) · 재확인은 상위 3개를 5개 fold 내부 분할에서 다시 학습")
fig.tight_layout()
style.save(fig, FIGURE_DIR, "02_search_history")
display(Image(FIGURE_DIR / "02_search_history.png", width=900))

# %% [markdown]
# ### 5단계 저장

# %%
out5 = {
    "stage": 5, "feature_set": FEATURE_SET, "fold_hash": FOLD_HASH, "data_hash": DATA_HASH,
    "max_rounds": common.MAX_ROUNDS, "patience": common.PATIENCE, "balanced": common.SEARCH_BALANCED,
    "inner_hash": inner_hash, "screen": search_table.replace({np.nan: None}).to_dict(orient="records"),
    "top3": top3, "recheck": recheck.replace({np.nan: None}).to_dict(orient="records"),
    "recheck_summary": recheck_summary.to_dict(orient="records"),
    "chosen": chosen,
    "outer_cv": {label: {"metrics": summary[label], "at_a0_precision": early[label], "seconds_per_fold": seconds[label]}
                 for label in SEARCH_LABELS.values()},
    "comparisons_reference_only": {k: c for k, c in comparisons.items() if k.startswith("S_")},
    "versions": VERSIONS, "machine": MACHINE, "threads": SEARCH_THREADS,
    "notes": ["탐색으로 고른 설정의 바깥 5-fold 점수는 낙관적일 수 있어 후보 선별에만 쓴다(plan.md 4·6절).",
              "HGB 재확인은 warm_start로 50회씩 늘려 반복 수를 정했고, 본평가는 고정 반복 수로 새로 학습했다."],
}
print("저장:", common.write_json(RESULT_DIR / "stage5_search.json", out5))
