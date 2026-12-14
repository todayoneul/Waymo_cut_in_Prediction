# %% [markdown]
# # 선택 항목 · 양성 가중치, 앙상블, 중요도, undersampling, 확률 보정
# `docs/plan.md` 5절 선택 항목을 차례대로 한다. 대상은 현재 최종 모델 S_lightgbm(선택 76개, LightGBM 탐색 설정, 반복 638회)이다.
# - 항목 안의 설정 선택은 train 5-fold 교차검증(1~5단계와 같은 fold)으로 끝낸다.
# - 최종 모델을 바꿀 수 있는 후보만 validation 비교 규칙(plan.md 5절)으로 그때의 최종 모델과 비교한다: train 전체로 학습해 validation을 예측하고, 주행 구간 bootstrap(1,000회, seed 1729) AP 차이 95% 구간 하한 > 0이면 교체한다. 비교는 최대 4번이다.
# - 중요도와 확률 보정은 train 교차검증 예측으로만 분석한다. **test는 읽지 않는다.**
#
# **실행** · 저장소의 `.venv`(uv, Python 3.12) 커널로 위에서 아래로 실행한다. 학습 결과는 `runs/`에 저장되어 다시 실행하면 건너뛴다.

# %% [markdown]
# ## 실행 설정

# %%
FEATURE_SET = "selected_76"
THREADS = 10         # 5단계 본평가·validation 비교와 같게 둔다
BOOTSTRAP = 1000

import sys
from pathlib import Path

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "common.py").is_file())
sys.path.insert(0, str(ROOT))
import common

RUN_DIR, RESULT_DIR, FIGURE_DIR = common.RUN_DIR, common.RESULT_DIR, common.FIGURE_DIR

# %%
import json
import os
import platform
import time

import numpy as np
import pandas as pd
from IPython.display import Image, display
from sklearn.metrics import average_precision_score, brier_score_loss
from threadpoolctl import threadpool_limits

from src.dataset import evaluate, validation_threshold
from src.plots import style
import matplotlib.pyplot as plt

style.configure_plots()
VERSIONS = common.versions()
MACHINE = {"platform": platform.platform(), "processor": platform.processor(), "cpus": os.cpu_count(), "threads": THREADS}
print(VERSIONS, MACHINE)

# %% [markdown]
# ## 데이터, fold, 이전 결과

# %%
train = common.load_split("train", feature_sets=(FEATURE_SET,))
val = common.load_split("validation", feature_sets=(FEATURE_SET,))
X, y, ids, groups, lead, ref_type = train.X[FEATURE_SET], train.y, train.ids, train.groups, train.lead, train.ref_type
Xva, yva = val.X[FEATURE_SET], val.y
folds, fold_id = common.make_folds(y, groups)
FOLD_HASH = common.fold_hash(ids, fold_id)
DATA_HASH = common.data_hash(X, train.names[FEATURE_SET], y, ids, fold_id)
stage5 = json.loads((RESULT_DIR / "stage5_search.json").read_text())
first_val = json.loads((RESULT_DIR / "validation_comparison.json").read_text())
assert stage5["fold_hash"] == FOLD_HASH
CHOSEN = stage5["chosen"]
CFG, ROUNDS = CHOSEN["lightgbm"]["config"], CHOSEN["lightgbm"]["rounds"]
fold_ratio = [float((len(f) - y[f].sum()) / y[f].sum()) for f, _ in folds]   # 학습 fold 음성/양성
full_ratio = float((len(y) - y.sum()) / y.sum())
print(f"train {len(y):,} · validation {len(yva):,} · fold 해시 {FOLD_HASH[:16]} · 학습 fold 음성/양성 {np.round(fold_ratio, 2)} · 전체 {full_ratio:.2f}")

# %% [markdown]
# ## 공통 도구
# - 교차검증 예측: `common.run_cv`(fold별 저장).
# - validation 예측: train 전체로 학습해 validation을 예측하고 `runs/validation/`에 저장한다. S_lightgbm은 validation 노트북과 같은 설정이라 저장값을 읽는다.
# - 판정: 그때의 최종 모델 대비 validation AP 차이의 bootstrap 95% 구간.

# %%
def cv(label, build, balanced=False, extra=None):
    settings = dict(label=label, feature_set=FEATURE_SET, folds=FOLD_HASH, data=DATA_HASH,
                    model=build(1.0).get_params(), balanced=balanced, versions=VERSIONS, threads=THREADS, **(extra or {}))
    scores, seconds, _ = common.run_cv(label, build, X, y, ids, folds, RUN_DIR / FEATURE_SET, settings, THREADS,
                                       balanced=balanced, log=lambda m: print(m, flush=True))
    return scores, seconds

def split_hash(Xs, ys, idss):
    return common.data_hash(Xs, train.names[FEATURE_SET], ys, idss, np.zeros(len(ys), np.int8))

def val_predict(label, build):
    """train 전체로 학습해 validation 확률을 돌려준다(validation 노트북과 같은 저장 규칙)."""
    settings = dict(stage="validation", label=label, feature_set=FEATURE_SET, model=build().get_params(),
                    train=split_hash(X, y, ids), validation=split_hash(Xva, yva, val.ids), versions=VERSIONS, threads=THREADS)
    def compute():
        model = build()
        start = time.perf_counter()
        with threadpool_limits(limits=THREADS):
            model.fit(X, y)
            s = model.predict_proba(Xva)[:, 1]
        return s, time.perf_counter() - start, {}
    s, _, _ = common.run_once(RUN_DIR / "validation" / label, settings, compute, log=lambda m: print(m, flush=True), name=label)
    return s

lgbm = lambda weight=1.0, seed=common.SEED, rounds=ROUNDS: common.make_search_model("lightgbm", CFG, rounds, weight, THREADS, seed)
oof, val_scores = {}, {}
oof["S_lightgbm"], _, _ = common.run_chosen("lightgbm", CHOSEN["lightgbm"], X, train, FEATURE_SET, folds, FOLD_HASH, RUN_DIR, THREADS,
                                            log=lambda m: print(m, flush=True))
val_scores["S_lightgbm"] = val_predict("S_lightgbm", lambda: lgbm())
assert abs(average_precision_score(yva, val_scores["S_lightgbm"]) - first_val["ap"]["S_lightgbm"]) < 1e-12

final = {"label": "S_lightgbm"}          # 그때의 최종 모델
val_log = [{"n": 1, "new": "S_lightgbm", "ref": "A0", "ap_new": first_val["ap"]["S_lightgbm"], "ap_ref": first_val["ap"]["A0"],
            "ci95": first_val["bootstrap_s_minus_a0"]["ci95"], "verdict": first_val["verdict"], "final_after": "S_lightgbm"}]

def val_compare(new):
    ref = final["label"]
    boot = common.bootstrap_ap_diff(yva, val_scores[new], val_scores[ref], val.groups, repeats=BOOTSTRAP)
    lo, hi = boot["ci95"]
    verdict = "개선" if lo > 0 else "나빠짐" if hi < 0 else "개선 확인 안 됨"
    if verdict == "개선":
        final["label"] = new
    row = {"n": len(val_log) + 1, "new": new, "ref": ref,
           "ap_new": float(average_precision_score(yva, val_scores[new])), "ap_ref": float(average_precision_score(yva, val_scores[ref])),
           "ci95": [lo, hi], "verdict": verdict, "final_after": final["label"]}
    val_log.append(row)
    assert len(val_log) <= 5, "validation 비교는 선택 항목에서 최대 4번이다"
    print(f'validation 비교 {row["n"]}번째 · {new} 대 {ref} · AP {row["ap_new"]:.5f} 대 {row["ap_ref"]:.5f} · '
          f'차이 95% 구간 [{lo:+.5f}, {hi:+.5f}] · {verdict} · 최종 모델 {final["label"]}')
    return row

def cv_row(label, s, sec=None):
    m = common.summarize(y, s, lead, ref_type, folds)
    return {"AP": m["average_precision"], "fold AP": " / ".join(f"{v:.3f}" for v in m["fold_ap"]),
            "F1": m["f1"], "임계값": m["threshold"], "5 fold 학습 시간(초)": sum(sec) if sec else None}

# %% [markdown]
# ## 1. 양성 가중치 1 / 8.5 / 73
# S_lightgbm 설정에서 양성 가중치만 바꾼다. 73은 학습 fold의 음성/양성 비다. train 교차검증 AP가 가장 높은 가중치가 1이 아니면 validation에 올린다.

# %%
s, sec_w85 = cv("S_lightgbm_w8.5", lambda w: lgbm(8.5))
oof["S_lightgbm_w8.5"] = s
s, sec_wbal = cv("S_lightgbm_wbal", lambda w: lgbm(w), balanced=True)
oof["S_lightgbm_wbal"] = s
weights = {"S_lightgbm": 1.0, "S_lightgbm_w8.5": 8.5, "S_lightgbm_wbal": "음성/양성"}
w_table = pd.DataFrame({label: {"양성 가중치": weights[label], **cv_row(label, oof[label])} for label in weights}).T
display(w_table)
best_w = max(weights, key=lambda k: average_precision_score(y, oof[k]))
print("train 교차검증 최고:", best_w)
if best_w != "S_lightgbm":
    full_w = 8.5 if best_w.endswith("8.5") else full_ratio
    val_scores[best_w] = val_predict(best_w, lambda: lgbm(full_w))
    val_compare(best_w)
else:
    print("현재 가중치(1)가 가장 높아 validation에 올리지 않는다.")

# %% [markdown]
# ## 2. 앙상블
# ① 부스팅 탐색 3종 평균: HGB(`balanced`)·XGBoost(음성/양성)는 가중치만큼 logit을 되돌린 뒤 세 logit을 평균한다. 교차검증에서는 학습 fold의 음성/양성 비, validation 예측에서는 train 전체의 비로 되돌린다.
# ② S_lightgbm seed 5개(1729~1733) 평균. 가중치가 1이라 확률을 그대로 평균한다.

# %%
for lib in ("hgb", "xgboost"):
    oof[f"S_{lib}"], _, _ = common.run_chosen(lib, CHOSEN[lib], X, train, FEATURE_SET, folds, FOLD_HASH, RUN_DIR, THREADS,
                                              log=lambda m: print(m, flush=True))

def ens3(hgb, xgb, lgb, ratio):
    return common.sigmoid((common.logit(common.undo_weight(hgb, ratio)) + common.logit(common.undo_weight(xgb, ratio))
                           + common.logit(lgb)) / 3)

oof["E_boost3"] = np.empty(len(y))
for (_, held), r in zip(folds, fold_ratio):
    oof["E_boost3"][held] = ens3(oof["S_hgb"][held], oof["S_xgboost"][held], oof["S_lightgbm"][held], r)

SEEDS = [common.SEED + k for k in range(5)]
seed_oof = [oof["S_lightgbm"]] + [cv(f"S_lightgbm_seed{sd}", lambda w, sd=sd: lgbm(seed=sd))[0] for sd in SEEDS[1:]]
oof["E_seed5"] = np.mean(seed_oof, axis=0)
ens_table = pd.DataFrame({label: cv_row(label, oof[label]) for label in
                          ("S_lightgbm", "S_hgb", "S_xgboost", "E_boost3", "E_seed5")}).T
display(ens_table)
print("seed별 교차검증 AP:", [round(average_precision_score(y, s), 4) for s in seed_oof])

# validation 예측
val_scores["S_hgb"] = val_predict("S_hgb", lambda: common.make_search_model("hgb", CHOSEN["hgb"]["config"], CHOSEN["hgb"]["rounds"], 1.0, THREADS))
val_scores["S_xgboost"] = val_predict("S_xgboost", lambda: common.make_search_model(
    "xgboost", CHOSEN["xgboost"]["config"], CHOSEN["xgboost"]["rounds"], full_ratio, THREADS))
val_scores["E_boost3"] = ens3(val_scores["S_hgb"], val_scores["S_xgboost"], val_scores["S_lightgbm"], full_ratio)
seed_val = [val_scores["S_lightgbm"]] + [val_predict(f"S_lightgbm_seed{sd}", lambda sd=sd: lgbm(seed=sd)) for sd in SEEDS[1:]]
val_scores["E_seed5"] = np.mean(seed_val, axis=0)
print("validation AP (참고):", {k: round(average_precision_score(yva, val_scores[k]), 4)
                                for k in ("S_lightgbm", "S_hgb", "S_xgboost", "E_boost3", "E_seed5")})
val_compare("E_boost3")
val_compare("E_seed5")

# %% [markdown]
# ## 3. 중요도 해석
# S_lightgbm과 S_xgboost를 각 fold의 학습 구간으로 학습하고, 그 fold의 평가 구간에서 라이브러리 내장 기여도(`pred_contrib`, TreeSHAP)를 계산한다. 5개 평가 fold를 모아 feature별 평균 |기여도|(logit 단위)로 순위를 매긴다. 기여도는 모델이 무엇에 기대는지를 보여 줄 뿐 인과를 뜻하지 않는다.

# %%
names = train.names[FEATURE_SET]

def contributions(lib):
    cfg, rounds = CHOSEN[lib]["config"], CHOSEN[lib]["rounds"]
    out = np.zeros((len(y), X.shape[1] + 1))
    for k, ((fit, held), r) in enumerate(zip(folds, fold_ratio), 1):
        weight = r if lib == "xgboost" else 1.0
        settings = dict(stage="extras-contrib", lib=lib, config=cfg, rounds=rounds, weight=weight, fold=k,
                        folds=FOLD_HASH, data=DATA_HASH, versions=VERSIONS)
        def compute(fit=fit, held=held, weight=weight):
            model = common.make_search_model(lib, cfg, rounds, weight, THREADS)
            start = time.perf_counter()
            with threadpool_limits(limits=THREADS):
                model.fit(X[fit], y[fit])
                if lib == "lightgbm":
                    c = model.predict(X[held], pred_contrib=True)
                else:
                    import xgboost
                    c = model.get_booster().predict(xgboost.DMatrix(X[held], missing=np.nan), pred_contribs=True)
            return c, time.perf_counter() - start, {}
        c, _, _ = common.run_once(RUN_DIR / "extras_contrib" / lib, settings, compute,
                                  log=lambda m: print(m, flush=True), name=f"{lib} 기여도 fold {k}")
        out[held] = c
    return out

contrib = {lib: contributions(lib) for lib in ("lightgbm", "xgboost")}
importance = pd.DataFrame({lib: np.abs(c[:, :-1]).mean(axis=0) for lib, c in contrib.items()}, index=names)
importance["양성에서 평균 기여"] = contrib["lightgbm"][y == 1, :-1].mean(axis=0)
importance["순위 LightGBM"] = importance.lightgbm.rank(ascending=False).astype(int)
importance["순위 XGBoost"] = importance.xgboost.rank(ascending=False).astype(int)
top15 = importance.sort_values("lightgbm", ascending=False).head(15)
display(top15.round(4))
overlap15 = sorted(set(top15.index) & set(importance.sort_values("xgboost", ascending=False).head(15).index))
print(f"두 모델 상위 15개 중 겹치는 feature {len(overlap15)}개")
# 기여도 합 + 기준값이 모델 출력(logit)과 같은지 확인한다
lg_logit = contrib["lightgbm"].sum(axis=1)
print("LightGBM 기여도 합과 교차검증 예측 logit의 최대 차이:", float(np.abs(lg_logit - common.logit(oof["S_lightgbm"])).max()))

# %% [markdown]
# ### 그림 ④ 기여도 상위 15개

# %%
fig, axes = plt.subplots(1, 2, figsize=(style.FULL_WIDTH, 5.6), sharex=False)
for ax, lib, color in zip(axes, ("lightgbm", "xgboost"), (style.HIGHLIGHT, style.BLUE_DARK)):
    top = importance.sort_values(lib, ascending=False).head(15)[::-1]
    ax.barh(range(len(top)), top[lib], color=color, height=0.7)
    ax.set_yticks(range(len(top)), top.index, fontsize=10)
    ax.set(title={"lightgbm": "S_lightgbm", "xgboost": "S_xgboost"}[lib], xlabel="평균 |기여도| (logit)")
    style.grid_lines(ax, "x")
style.note(fig, "선택 76개 · train 5-fold 평가 구간의 TreeSHAP 기여도(pred_contrib) · 두 모델 모두 E_boost3의 구성 모델 · 인과를 뜻하지 않는다")
fig.tight_layout()
style.save(fig, FIGURE_DIR, "04_feature_contributions")
display(Image(FIGURE_DIR / "04_feature_contributions.png", width=900))

# %% [markdown]
# ## 4. 음성 undersampling 1:10, 1:30
# 학습 fold의 양성은 모두 두고 음성만 무작위로 줄인다(seed 1729). 반복 수는 638회로 고정한다. 예측 확률은 줄인 배수만큼 logit을 되돌린다(AP는 순위 지표라 이 보정에 영향받지 않는다). train 교차검증 AP가 더 높은 쪽을 validation에 올린다.

# %%
under = {}
for ratio in (10, 30):
    label = f"S_lightgbm_under{ratio}"
    oof[label], sec = cv(label, lambda w, ratio=ratio: common.UnderSampled(lgbm(), ratio))
    under[label] = sec
display(pd.DataFrame({label: cv_row(label, oof[label], sec) for label, sec in
                      {"S_lightgbm": None, **under}.items()}).T)
best_u = max(under, key=lambda k: average_precision_score(y, oof[k]))
val_scores[best_u] = val_predict(best_u, lambda: common.UnderSampled(lgbm(), int(best_u.removeprefix("S_lightgbm_under"))))
val_compare(best_u)

# %% [markdown]
# ## 5. 확률 보정 점검 (최종 모델)
# 최종 모델의 train 교차검증 예측 확률을 구간으로 나눠 평균 예측과 실제 양성 비율을 비교한다. 양성이 드물어 확률 구간은 로그 간격으로 나눈다.

# %%
FINAL = final["label"]
p = oof[FINAL]
edges = np.array([0, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0 + 1e-9])
bin_id = np.digitize(p, edges) - 1
calib = pd.DataFrame([{"구간": f"{edges[b]:.3g}~{min(edges[b + 1], 1):.3g}", "표본": int((bin_id == b).sum()),
                       "양성": int(y[bin_id == b].sum()), "평균 예측": float(p[bin_id == b].mean()),
                       "실제 비율": float(y[bin_id == b].mean())} for b in range(len(edges) - 1) if (bin_id == b).any()])
display(calib.round(4))
CALIB = {"model": FINAL, "brier": float(brier_score_loss(y, p)), "mean_pred": float(p.mean()), "positive_rate": float(y.mean()),
         "ece": float(sum(r["표본"] * abs(r["평균 예측"] - r["실제 비율"]) for r in calib.to_dict("records")) / len(y)),
         "bins": calib.to_dict(orient="records")}
print({k: v for k, v in CALIB.items() if k != "bins"})

from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
fig, ax = plt.subplots(figsize=(6.4, 5.6))
ax.plot([1e-6, 1], [1e-6, 1], color=style.AXIS, lw=1, ls="--", label="완전 보정")
ok = calib["실제 비율"] > 0
ax.plot(calib["평균 예측"][ok], calib["실제 비율"][ok], marker="o", color=style.HIGHLIGHT, lw=1.6, label=FINAL)
for i, (_, r) in enumerate(calib[ok].iterrows()):
    if r["평균 예측"] < 0.5:   # 오른쪽 위는 점이 몰려 숫자를 생략한다(표에 있음)
        ax.annotate(f'{r["양성"]}/{r["표본"]:,}', (r["평균 예측"], r["실제 비율"]), textcoords="offset points",
                    xytext=(6, -12), fontsize=8.5, color=style.MUTED)
ticks = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]
ax.set(xscale="log", yscale="log", xlim=(1e-5, 1.3), ylim=(1e-3, 1.3), xlabel="평균 예측 확률 (로그)", ylabel="실제 양성 비율 (로그)",
       title="확률 보정 (train 5-fold 교차검증)")
for axis in (ax.xaxis, ax.yaxis):   # 로그 눈금을 소수로 적는다(수학 글꼴의 음수 기호가 깨지지 않게)
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
style.grid_lines(ax, "both")
ax.legend(loc="upper left")
style.note(fig, "점 옆 숫자: 구간의 양성 / 표본 · 실제 비율이 0인 구간은 생략")
fig.tight_layout()
style.save(fig, FIGURE_DIR, "05_calibration")
display(Image(FIGURE_DIR / "05_calibration.png", width=520))

# %% [markdown]
# ## 최종 모델과 임계값
# 최종 모델이 바뀌었으면 임계값을 그 모델의 validation F1 최대 지점으로 다시 정한다.

# %%
s = val_scores[FINAL]
THRESHOLD = validation_threshold(yva, s)
m = evaluate(yva, s, THRESHOLD)
print(f"최종 모델 {FINAL} · validation AP {m['average_precision']:.5f} · 임계값 {THRESHOLD!r} · "
      f"F1 {m['f1']:.4f} (P {m['precision']:.4f} / R {m['recall']:.4f}, 임계값을 고른 데이터라 낙관적)")
display(pd.DataFrame(val_log))

# %% [markdown]
# ## 저장

# %%
summary_cv = {label: common.summarize(y, s_, lead, ref_type, folds) for label, s_ in oof.items()}
out = {
    "stage": "extras", "feature_set": FEATURE_SET, "fold_hash": FOLD_HASH, "data_hash": DATA_HASH,
    "cv": {label: {"ap": m_["average_precision"], "fold_ap": m_["fold_ap"], "f1": m_["f1"], "threshold": m_["threshold"]}
           for label, m_ in summary_cv.items()},
    "weights": {"best_cv": best_w},
    "ensemble": {"seed_cv_ap": [float(average_precision_score(y, s_)) for s_ in seed_oof], "seeds": SEEDS},
    "importance": importance.reset_index(names="feature").to_dict(orient="records"),
    "importance_top15_lightgbm": top15.index.tolist(), "importance_top15_overlap": overlap15,
    "undersampling": {"best_cv": best_u},
    "calibration": CALIB,
    "validation_comparisons": val_log,
    "validation_ap": {k: float(average_precision_score(yva, v)) for k, v in val_scores.items()},
    "final": {"model": FINAL, "threshold": THRESHOLD, "validation_metrics": m},
    "versions": VERSIONS, "machine": MACHINE,
    "notes": ["validation은 후보 비교에만 쓰고 분석·그림은 train 교차검증으로 만들었다. test는 읽지 않았다.",
              "validation 점수는 여러 번 비교에 써서 낙관적이다. 최종 성능은 test에서 한 번 평가한다."],
}
print("저장:", common.write_json(RESULT_DIR / "extras.json", out))
final_out = {"model": FINAL, "feature_set": FEATURE_SET, "threshold": THRESHOLD,
             "validation_ap": m["average_precision"], "validation_comparisons": len(val_log),
             "how_to_build": {
                 "E_boost3": "S_hgb·S_xgboost·S_lightgbm(results/stage5_search.json의 chosen 설정·반복 수)을 각각 train 전체로 학습한다. "
                             "S_xgboost의 양성 가중치는 train 음성/양성 비, S_hgb는 class_weight='balanced'. 예측 때 S_hgb·S_xgboost 확률은 "
                             "logit에서 log(train 음성/양성 비)를 빼서 되돌리고, 세 logit을 평균해 sigmoid한다 (notebooks/source/extras.py의 ens3).",
                 "train_negative_positive_ratio": full_ratio}.get(FINAL, "notebooks/source/extras.py의 val_predict 규칙: train 전체로 학습"),
             "train_negative_positive_ratio": full_ratio,
             "decided": "2026-11-28"}
print("저장:", common.write_json(RESULT_DIR / "final_model.json", final_out))
