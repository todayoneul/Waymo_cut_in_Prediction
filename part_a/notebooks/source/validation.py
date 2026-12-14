# %% [markdown]
# # validation 비교 · A0 대 S_lightgbm
# `docs/plan.md` 5절 "validation 비교 규칙"을 따른다. 규칙은 결과를 보기 전에 정했다.
# - 두 모델을 train 전체로 한 번 학습하고 validation을 예측한다. 설정·반복 수는 train 단계에서 정한 그대로다.
# - 판정: validation AP 차이의 주행 구간 bootstrap(1,000회, seed 1729) 95% 구간. 하한 > 0이면 "개선", 상한 < 0이면 "나빠짐", 그 외 "개선 확인 안 됨".
# - 최종 후보: "개선"이면 S_lightgbm, 아니면 A0. 임계값은 최종 후보의 validation 예측에서 F1이 가장 높은 지점.
# - **test는 읽지 않는다.** `common.load_split`은 test를 거부한다.
#
# **실행** · 저장소의 `.venv`(uv, Python 3.12) 커널로 위에서 아래로 실행한다. 학습 결과는 `runs/validation/`에 저장된다.

# %% [markdown]
# ## 실행 설정

# %%
FEATURE_SET = "selected_76"
THREADS = 10
BOOTSTRAP = 1000
CANDIDATE_LIB = "lightgbm"

import sys
from pathlib import Path

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "common.py").is_file())
sys.path.insert(0, str(ROOT))
import common

RUN_DIR, RESULT_DIR = common.RUN_DIR, common.RESULT_DIR

# %%
import json
import os
import platform
import time

import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from src.dataset import evaluate, validation_threshold
from src.models import boosting

VERSIONS = common.versions()
MACHINE = {"platform": platform.platform(), "processor": platform.processor(), "cpus": os.cpu_count(), "threads": THREADS}
print(VERSIONS, MACHINE)

# %% [markdown]
# ## 데이터
# train과 validation만 읽는다. 두 분할에 같은 주행 구간이 없는지는 팀 로더가 검사한다.

# %%
train = common.load_split("train", feature_sets=(FEATURE_SET,))
val = common.load_split("validation", feature_sets=(FEATURE_SET,))
Xtr, ytr = train.X[FEATURE_SET], train.y
Xva, yva = val.X[FEATURE_SET], val.y
assert train.names[FEATURE_SET] == val.names[FEATURE_SET]
assert not set(train.groups) & set(val.groups)
print(f"train {len(ytr):,}건 · 양성 {ytr.sum():,} ({ytr.mean():.2%})")
print(f"validation {len(yva):,}건 · 양성 {yva.sum():,} ({yva.mean():.2%}) · 주행 구간 {len(set(val.groups)):,}")
print("validation 기준 차량:", pd.Series(val.ref_type).value_counts().to_dict(),
      "· 남은 시간 없는 양성", int(np.isnan(val.lead[yva == 1]).sum()))

stage5 = json.loads((RESULT_DIR / "stage5_search.json").read_text())
CHOSEN = stage5["chosen"][CANDIDATE_LIB]
print("S_lightgbm 설정", CHOSEN["config"], "반복", CHOSEN["rounds"])

# %% [markdown]
# ## 학습 (train 전체) 과 validation 예측

# %%
def train_hash(X, y, ids):
    return common.data_hash(X, train.names[FEATURE_SET], y, ids, np.zeros(len(y), np.int8))

MODELS = {
    "A0": lambda: boosting(0.07, 15, 60, 200, "balanced"),
    "S_lightgbm": lambda: common.make_search_model(CANDIDATE_LIB, CHOSEN["config"], CHOSEN["rounds"], 1.0, THREADS),
}
scores, seconds = {}, {}
for label, build in MODELS.items():
    settings = dict(stage="validation", label=label, feature_set=FEATURE_SET, model=build().get_params(),
                    train=train_hash(Xtr, ytr, train.ids), validation=train_hash(Xva, yva, val.ids),
                    versions=VERSIONS, threads=THREADS)
    def compute(build=build):
        model = build()
        start = time.perf_counter()
        with threadpool_limits(limits=THREADS):
            model.fit(Xtr, ytr)
            s = model.predict_proba(Xva)[:, 1]
        return s, time.perf_counter() - start, {}
    scores[label], seconds[label], _ = common.run_once(RUN_DIR / "validation" / label, settings, compute,
                                                     log=lambda m: print(m, flush=True), name=label)

# %% [markdown]
# ## 판정 (AP 차이와 주행 구간 bootstrap)

# %%
ap = {label: float(average_precision_score(yva, s)) for label, s in scores.items()}
boot = common.bootstrap_ap_diff(yva, scores["S_lightgbm"], scores["A0"], val.groups, repeats=BOOTSTRAP)
lo, hi = boot["ci95"]
VERDICT = "개선" if lo > 0 else "나빠짐" if hi < 0 else "개선 확인 안 됨"
FINAL = "S_lightgbm" if VERDICT == "개선" else "A0"
print(f"validation AP · A0 {ap['A0']:.5f} · S_lightgbm {ap['S_lightgbm']:.5f} · 차이 {ap['S_lightgbm'] - ap['A0']:+.5f}")
print(f"bootstrap 95% 구간 [{lo:+.5f}, {hi:+.5f}] · 판정: {VERDICT} · 최종 후보: {FINAL}")

# %% [markdown]
# ## 임계값과 지표
# 각 모델의 validation F1 최대 임계값 기준 지표(임계값을 고른 데이터라 낙관적)와, A0 validation precision 이상에서 재현율이 가장 높은 지점을 함께 본다. 최종 임계값은 최종 후보의 F1 최대 임계값이다.

# %%
detail = {}
for label, s in scores.items():
    thr = validation_threshold(yva, s)
    m = evaluate(yva, s, thr)
    m["recall_by_lead_1s"] = common.recall_by_lead(yva, s, val.lead, thr, common.LEAD_1S)
    m["recall_by_lead_half"] = common.recall_by_lead(yva, s, val.lead, thr, common.LEAD_HALF)
    m["ap_by_lead_1s"] = common.ap_by_lead(yva, s, val.lead)
    m["ap_by_reference_type"] = common.ap_by_ref(yva, s, val.ref_type)
    detail[label] = m
target = detail["A0"]["precision"]
early = {label: common.at_precision(yva, s, val.lead, target) for label, s in scores.items()}
display(pd.DataFrame({label: {
    "AP": m["average_precision"], "ROC-AUC": m["roc_auc"], "F1 최대 임계값": m["threshold"], "F1": m["f1"],
    "precision": m["precision"], "recall": m["recall"], "맞힌 양성": m["true_positive"], "잘못 경고": m["false_positive"],
    "AP Waymo / 일반": " / ".join(f"{v:.3f}" for v in m["ap_by_reference_type"].values()),
    "AP 0~1 / 1~2 / 2~3초": " / ".join(f"{v:.3f}" for v in m["ap_by_lead_1s"].values()),
    "학습 시간(초)": seconds[label],
} for label, m in detail.items()}).T)
print(f"A0 validation precision {target!r} 이상에서:")
display(pd.DataFrame({label: {"임계값": e["threshold"], "precision": e["precision"], "recall": e["recall"],
                              "잘못 경고": e["false_positive"],
                              "2~3초 탐지": f'{e["early_2_3s_found"]}/{e["early_2_3s_total"]}',
                              **{b: v["recall"] for b, v in e["recall_by_lead_half"].items()}}
                      for label, e in early.items() if e}).T)

THRESHOLD = detail[FINAL]["threshold"]
print(f"최종 후보 {FINAL} · test에 쓸 임계값 {THRESHOLD!r}")

# train 교차검증에서 같은 규칙으로 고른 임계값과 비교 (참고)
stage1 = json.loads((RESULT_DIR / "stage1_comparison.json").read_text())
cv_thr = {"A0": stage1["experiments"]["A0"]["metrics"]["threshold"],
          "S_lightgbm": stage5["outer_cv"]["S_lightgbm"]["metrics"]["threshold"]}
print("train 교차검증 F1 최대 임계값(참고):", cv_thr)

# %% [markdown]
# ## 저장

# %%
out = {
    "stage": "validation", "feature_set": FEATURE_SET, "rule": "docs/plan.md 5절 validation 비교 규칙",
    "counts": {"train": int(len(ytr)), "train_positive": int(ytr.sum()),
               "validation": int(len(yva)), "validation_positive": int(yva.sum()),
               "validation_segments": len(set(val.groups))},
    "candidate_chosen": CHOSEN,
    "ap": ap, "bootstrap_s_minus_a0": boot, "verdict": VERDICT, "final": FINAL, "threshold": THRESHOLD,
    "metrics_at_own_f1_threshold": detail, "at_a0_validation_precision": early, "target_precision": target,
    "train_cv_threshold_reference": cv_thr, "seconds": seconds,
    "versions": VERSIONS, "machine": MACHINE,
    "notes": ["F1·precision·recall은 validation에서 고른 임계값 기준이라 낙관적이다. 최종 성능은 test에서 한 번 평가한다.",
              "test는 읽지 않았다."],
}
print("저장:", common.write_json(RESULT_DIR / "validation_comparison.json", out))
