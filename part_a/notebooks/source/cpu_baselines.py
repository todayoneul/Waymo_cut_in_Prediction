# %% [markdown]
# # 0~1단계 · A0 재현과 1차 비교 (A0~A4)
# 같은 주행 구간 분할(GroupKFold 5, 그룹 `segment_id`)과 같은 입력(선택 76개)에서 부스팅 라이브러리와 양성 가중치가 AP에 미치는 영향을 비교한다. 5개 설정 × 5 fold = 25번 학습한다. train만 쓰고 validation·test는 쓰지 않는다.
#
# | 설정 | 모델 | 양성 가중치 |
# |---|---|---|
# | A0 | HistGradientBoosting (baseline과 같음) | `balanced` |
# | A1 | XGBoost | 1 |
# | A2 | XGBoost | 학습 fold의 음성 수 / 양성 수 |
# | A3 | LightGBM | 1 |
# | A4 | LightGBM | 학습 fold의 음성 수 / 양성 수 |
#
# 학습률 0.07 · 200회 · L2 1.0 · seed 1729 · 잎 15개로 맞춘다. 판정 기준은 `docs/plan.md` 4절이다.
#
# **실행** · 저장소의 `.venv`(uv, Python 3.12) 커널을 고르고 위에서 아래로 실행한다. 환경은 저장소 루트에서 `uv venv --python 3.12` 뒤 `uv pip install -r requirements.txt`로 만든다. 팀 저장소(`Waymo_cut_in_Prediction`)는 데이터 로더와 baseline 저장값을 읽기만 한다. 끝난 fold는 `runs/`에 저장되어 다시 실행하면 건너뛴다.

# %% [markdown]
# ## 실행 설정

# %%
FEATURE_SET = "selected_76"
THREADS = 4      # 학습 시간을 비교하므로 다섯 설정 모두 같은 값으로 고정한다
BOOTSTRAP = 1000

import sys
from pathlib import Path

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "common.py").is_file())
sys.path.insert(0, str(ROOT))
import common   # 팀 저장소 위치는 common.TEAM, 데이터셋은 common.DATA_DIR (환경 변수 WAYMO_TEAM_REPO, WAYMO_DATA_DIR로 바꿀 수 있다)

DATA_DIR, RUN_DIR, RESULT_DIR, FIGURE_DIR = common.DATA_DIR, common.RUN_DIR, common.RESULT_DIR, common.FIGURE_DIR
print("팀 저장소", common.TEAM, "· 데이터", DATA_DIR)

# %%
import json
import os
import platform

import numpy as np
import pandas as pd
from IPython.display import display

VERSIONS = common.versions()
MACHINE = {"platform": platform.platform(), "processor": platform.processor(), "cpus": os.cpu_count(),
           "threads": THREADS}
print(VERSIONS)
print(MACHINE)

# %% [markdown]
# ## 0단계 · train 입력과 공통 5-fold
# 표본별 fold 배정을 저장하고 해시를 기록한다. 이후 모든 파트 A 노트북은 이 해시로 같은 분할인지 검사한다. 진입까지 남은 시간과 기준 차량 종류는 평가에서만 쓴다.

# %%
data = common.load_train(DATA_DIR, (FEATURE_SET,))
X, y, ids, groups = data.X[FEATURE_SET], data.y, data.ids, data.groups
folds, fold_id = common.make_folds(y, groups)
FOLD_HASH = common.fold_hash(ids, fold_id)
DATA_HASH = common.data_hash(X, data.names[FEATURE_SET], y, ids, fold_id)
common.save_folds(RUN_DIR / "folds_train.npz", ids, fold_id, groups)

print(f"train {len(y):,}건 · 양성 {y.sum():,}건 ({y.mean():.2%}) · 음성/양성 {(1 - y).sum() / y.sum():.1f} · 입력 {X.shape[1]}개")
print(f"결측 있는 열 {int(np.isnan(X).any(axis=0).sum())}개 · 남은 시간 없는 양성 {int(np.isnan(data.lead[y == 1]).sum())}건")
print("fold 해시", FOLD_HASH)
display(pd.crosstab(fold_id, y, rownames=["fold"], colnames=["label"]))

# %% [markdown]
# ## 모델 설정
# - A0는 `src.models.boosting(0.07, 15, 60, 200, "balanced")`로 baseline과 같은 함수를 쓴다.
# - XGBoost는 잎 수 기준(`lossguide`, `max_leaves=15`, `max_depth=0`)으로 키운다. 잎당 최소 표본과 같은 뜻의 설정이 없어 `min_child_weight`는 기본값이다.
# - LightGBM은 L2 기본값이 0이므로 `reg_lambda=1.0`을 적는다.

# %%
EXPERIMENTS = common.EXPERIMENTS
for label, (name, balanced) in EXPERIMENTS.items():
    print(label, name, "양성 가중치 음성/양성" if balanced else "", common.make_model(name, 1.0, THREADS))

# %% [markdown]
# ## 학습 (끝난 fold는 저장값을 읽음)

# %%
oof, seconds, folders = {}, {}, {}
for label in EXPERIMENTS:
    oof[label], seconds[label], folders[label] = common.run_setting(
        label, X, data, FEATURE_SET, folds, FOLD_HASH, RUN_DIR, THREADS, log=lambda m: print(m, flush=True))

# %% [markdown]
# ## 0단계 · A0 재현 확인
# 팀 저장소에 저장된 baseline 결과(`Waymo_cut_in_Prediction/results/baseline/metrics_train_cv.json`)와 같은 값이 나오면 데이터·fold·환경이 같다는 뜻이다.

# %%
summary = {label: common.summarize(y, s, data.lead, data.ref_type, folds) for label, s in oof.items()}
stored = json.loads(common.BASELINE_METRICS.read_text())
stored = stored["models"][f"boosting_balanced · {FEATURE_SET}"]["train_cv_oof"]
a0 = summary["A0"]
check = pd.DataFrame({
    "저장값": [stored[k] for k in ("average_precision", "f1", "threshold", "precision", "recall", "true_positive", "false_positive")]
              + [stored["recall_by_lead_time"][b]["found"] for b in ("0-1s", "1-2s", "2-3s")]
              + [stored["ap_by_reference_type"][t] for t in ("waymo_sdc", "other_vehicle")],
    "재현값": [a0[k] for k in ("average_precision", "f1", "threshold", "precision", "recall", "true_positive", "false_positive")]
              + [a0["recall_by_lead_1s"][b]["found"] for b in ("0-1s", "1-2s", "2-3s")]
              + [a0["ap_by_reference_type"][t] for t in ("waymo_sdc", "other_vehicle")],
}, index=["AP", "F1", "임계값", "precision", "recall", "맞힌 양성", "잘못 경고",
          "0-1s 탐지", "1-2s 탐지", "2-3s 탐지", "AP Waymo 차량", "AP 일반 차량"])
check["차이"] = check["재현값"] - check["저장값"]
REPRODUCED = bool(np.allclose(check["재현값"], check["저장값"], rtol=0, atol=1e-9))
display(check)
print("A0 재현:", "저장값과 일치" if REPRODUCED else "저장값과 다름 — train 표본 수, 양성 수, feature 목록, fold 순으로 확인한다")

# %% [markdown]
# ## 0단계 · 평가 도구 확인
# bootstrap에 쓰는 직접 구현 AP가 scikit-learn의 `average_precision_score`와 같은지 가중치 없이·있이 확인한다.

# %%
AP_CHECK = {label: common.check_ap_function(y, s, groups) for label, s in oof.items()}
print({k: f"{v:.2e}" for k, v in AP_CHECK.items()})
assert max(AP_CHECK.values()) < 1e-10

# %% [markdown]
# ## 1단계 · 비교표
# AP는 5개 fold의 교차검증 예측을 모아 계산한다. F1·precision·recall은 교차검증 예측에서 F1이 가장 높은 임계값 기준이라 실제보다 약간 높다. 학습 시간은 5 fold 합(학습+예측)이다.

# %%
table = pd.DataFrame({label: {
    "모델": EXPERIMENTS[label][0], "양성 가중치": "balanced" if label == "A0" else ("음성/양성" if EXPERIMENTS[label][1] else "1"),
    "AP": m["average_precision"], "ROC-AUC": m["roc_auc"], "F1": m["f1"], "precision": m["precision"],
    "recall": m["recall"], "임계값": m["threshold"], "학습 시간(초)": sum(seconds[label]),
} for label, m in summary.items()}).T
display(table)
fold_table = pd.DataFrame({label: m["fold_ap"] for label, m in summary.items()}, index=pd.Index(range(1, 6), name="fold"))
display(fold_table.round(5))

# %% [markdown]
# ## 1단계 · 판정
# A0 대비: 같은 fold 짝 비교에서 4개 이상 높고, 주행 구간 bootstrap(1,000회, seed 1729) AP 차이 95% 구간이 0보다 크면 "개선". 가중치 효과(A2 대 A1, A4 대 A3)도 같은 방법으로 본다.

# %%
pairs = [("A1", "A0"), ("A2", "A0"), ("A3", "A0"), ("A4", "A0"), ("A2", "A1"), ("A4", "A3")]
comparisons = {f"{new} vs {ref}": common.compare(y, oof[new], oof[ref], groups, folds, repeats=BOOTSTRAP)
               for new, ref in pairs}
display(pd.DataFrame({k: {"AP 차이": c["delta_ap"], "95% 하한": c["bootstrap"]["ci95"][0],
                          "95% 상한": c["bootstrap"]["ci95"][1], "높은 fold 수": c["fold_wins"],
                          "판정": c["verdict"]} for k, c in comparisons.items()}).T)

# %% [markdown]
# ## 1단계 · 조기 탐지 (같은 precision)
# 각 모델에서 재현한 A0의 precision(반올림하지 않음) 이상인 지점 중 재현율이 가장 높은 지점을 고른다. 잘못 경고 건수와 진입 2~3초 전 탐지 건수를 함께 본다.

# %%
TARGET_PRECISION = summary["A0"]["precision"]
early = {label: common.at_precision(y, s, data.lead, TARGET_PRECISION) for label, s in oof.items()}
print(f"기준 precision {TARGET_PRECISION!r}")
display(pd.DataFrame({label: {"임계값": e["threshold"], "precision": e["precision"], "recall": e["recall"],
                              "맞힌 양성": e["true_positive"], "잘못 경고": e["false_positive"],
                              "2~3초 탐지": f'{e["early_2_3s_found"]}/{e["early_2_3s_total"]}'}
                      for label, e in early.items() if e}).T)
display(pd.DataFrame({label: {b: v["recall"] for b, v in e["recall_by_lead_half"].items()}
                      for label, e in early.items() if e}).T.round(3))

# %% [markdown]
# ## 저장
# 결과는 `results/stage1_comparison.json`(Git 포함), 표본별 예측은 `runs/`(Git 제외)에 둔다.

# %%
out = {
    "stage": "0-1", "feature_set": FEATURE_SET, "data_hash": DATA_HASH, "fold_hash": FOLD_HASH,
    "counts": {"train": int(len(y)), "positive": int(y.sum())},
    "versions": VERSIONS, "machine": MACHINE, "threads": THREADS,
    "a0_reproduced": REPRODUCED, "a0_stored": {k: stored[k] for k in ("average_precision", "f1", "threshold", "precision", "recall")},
    "ap_function_max_abs_diff": max(AP_CHECK.values()),
    "experiments": {label: {"model": EXPERIMENTS[label][0], "balanced": EXPERIMENTS[label][1] or label == "A0",
                            "params": common.make_model(EXPERIMENTS[label][0], 1.0, THREADS).get_params(),
                            "metrics": summary[label], "seconds_per_fold": seconds[label],
                            "at_a0_precision": early[label], "run_folder": str(folders[label].relative_to(ROOT))}
                    for label in EXPERIMENTS},
    "target_precision": TARGET_PRECISION,
    "comparisons": comparisons,
    "notes": "F1·precision·recall은 교차검증 예측에서 고른 임계값 기준이라 실제보다 약간 높다.",
}
print("저장:", common.write_json(RESULT_DIR / "stage1_comparison.json", out))
