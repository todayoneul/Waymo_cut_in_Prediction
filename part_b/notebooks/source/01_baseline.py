# %% [markdown]
# # 1. 기본 MLP의 진입 시간대별 검출률
# 과거 1초의 11개 시점에서 얻은 76개 특징으로 향후 3초 안의 끼어들기를 예측했다. 기준 모델은 은닉층 64개 뉴런에 ReLU를 적용하고 AdamW와 일반 BCE로 학습했다.

# %%
from pathlib import Path
from statistics import mean
import sys

from IPython.display import Image, display

root = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p / "common.py").exists() and (p / "results").is_dir())
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
from common import BLUE, NAVY, TEAL, axes, read_result, save_figure, table

cv = read_result("stage7_outer")
train_size = cv["data"]["train"]
positives = cv["data"]["positives"]
segments = cv["data"]["groups"]
model = cv["summary"]["B0"]
pooled_ap = model["ap"]
by_time = model["bins"]
fields = ["fold", "fit", "monitor", "outer", "average_precision",
          "true_positive", "false_positive", "false_negative"]
folds = [[f[field] for field in fields] for f in model["folds"]]

# %% [markdown]
# ## 1. 주행 구간으로 나눈 5-fold
# 같은 주행 구간은 각 fold의 Fit, Monitor, Outer 중 한 곳에만 포함된다. 결측치 대치와 표준화는 Fit에서 학습했다. Monitor AP로 가중치를 고르고 Monitor F1을 최대화하는 임계값을 해당 Outer에 적용했다.

# %%
print(f"Train {train_size:,}건 · 양성 {positives:,}건 ({positives/train_size:.2%}) · 주행 구간 {segments:,}개")
assert all(sum(f[1:4]) == train_size for f in folds)
assert sum(f[3] for f in folds) == train_size
table(["Fold", "Fit", "Monitor", "Outer", "AP", "TP", "FP", "FN"],
      [[*f[:4], f"{f[4]:.5f}", *f[5:]] for f in folds])

# %% [markdown]
# ## 2. 전체 순위와 시간대별 검출
# pooled AP는 모든 Outer 예측을 모아 계산한 저장값이다. 분할별 AP만으로 복원할 수 없다. 정밀도, 검출률, F1은 다섯 혼동행렬을 합쳐 다시 계산한다.

# %%
tp, fp, fn = (sum(f[i] for f in folds) for i in (5, 6, 7))
assert tp + fn == positives == sum(n for a,n in by_time)
assert tp == sum(a for a,n in by_time)
print(f"pooled AP {pooled_ap:.5f} · 분할 평균 AP {mean(f[4] for f in folds):.5f}")
print(f"정밀도 {tp/(tp+fp):.2%} · 검출률 {tp/positives:.2%} · F1 {2*tp/(2*tp+fp+fn):.4f}")
table(["진입까지", "검출", "미탐", "검출률"],
      [[f"{i}~{i+1}초", a, n-a, f"{a/n:.2%}"] for i,(a,n) in enumerate(by_time)])

# %%
ax = axes()
rates = [100*a/n for a,n in by_time]
ax.bar(["0-1 s", "1-2 s", "2-3 s"], rates, color=[BLUE,BLUE,TEAL], width=.55)
ax.set_ylim(0,105)
ax.set_ylabel("Recall (%)")
ax.set_title("Baseline MLP (76)   /   Recall by time to entry", loc="left", color=NAVY, weight="bold")
ax.grid(axis="y",color="#E3EAF2")
for i,v in enumerate(rates):
    ax.text(i,v-9,f"{v:.1f}%",ha="center",color="white",weight="bold")
path = save_figure(ax, "01_baseline")
display(Image(filename=str(path), width=850))

# %% [markdown]
# ## 해석
# 양성 1,600건 중 485건을 놓쳤고, 그중 364건이 진입 2~3초 전 사례였다. 3초 이내에 발생하는 사건을 모두 묶은 AP와 먼 시점의 검출률을 함께 봐야 하는 이유다. 이후 실험에서는 AP와 오탐 수, 2~3초 전 검출률을 같이 비교했다.
