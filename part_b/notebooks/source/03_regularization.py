# %% [markdown]
# # 3. 잔차 모델의 정규화
# 잔차 3층 모델에서 학습이 진행될수록 Fit과 Monitor의 AP가 어떻게 달라지는지 확인했다. 첫 분할에서 설정을 좁힌 뒤 다섯 Monitor에서 주요 후보를 비교했다.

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

results = read_result("stage6_5_recheck")["primary"]
regularization = {}
for key in ("R", "RBN", "R15", "R30", "R35", "Main"):
    row = results[key]
    regularization[key] = row["ap_by_fold"], row["gap"], row["early_recall"]

# %% [markdown]
# ## 1. 학습이 계속되면 Monitor AP도 오르는가?
# 첫 Monitor에서 초기값 1730~1734를 사용했다. 다섯 실행이 모두 남아 있는 epoch까지만 평균했다.

# %%
from report_figures import learning_curve, dropout_placement

curve = read_result("stage3_depth")["summary"]["skip"]["mean_curve"]
peak = max(range(len(curve)), key=lambda i: curve[i][0])
for i in (peak, len(curve)-1):
    monitor_ap, fit_ap = curve[i]
    print(f"Epoch {i+1:2d}   Fit {fit_ap:.5f}   Monitor {monitor_ap:.5f}")
display(Image(filename=str(learning_curve()), width=850))

# %% [markdown]
# 평균 Monitor AP가 정점을 지난 뒤에도 Fit AP는 상승했다. 이 차이를 줄이기 위해 가중치 감쇠,
# Batch Normalization과 Dropout을 비교했다. 개별 모델은 각 실행의 Monitor AP 최고점에서 복원했다.
#
# ## 2. 가중치 감쇠와 Batch Normalization
# 첫 Monitor에서 초기값 다섯 개의 결과를 평균했다. 학습률 0.001과 배치 256은 고정했다.
# Adam과 AdamW는 각각 기본 감쇠 계수 0.0001을 기준으로 비교한다.

# %%
deep = read_result("stage5_2_deep_reg")["summary"]
options = [("adam0","Adam",0), ("adam","Adam",.0001), ("adam1","Adam",.001),
           ("bn","Adam + BatchNorm",.0001), ("adamw","AdamW",.0001),
           ("adamw01","AdamW",.01)]
table(["설정", "Weight decay", "평균 AP", "조기 검출 / 131"],
      [[name, wd, f"{deep[k]['ap']:.5f}", f"{deep[k]['early']:.1f}"] for k,name,wd in options])

# %% [markdown]
# Adam에서 감쇠를 없애거나 0.001로 높이면 AP가 낮아졌다. AdamW의 0.01도 비교했지만
# 이 조건의 평균 AP는 Adam의 0.0001보다 낮았다. 이후 Adam에서 감쇠 0.0001을 유지했다.
#
# ## 3. Dropout 위치와 비율
# 마지막 출력층은 제외하고 세 은닉층 전체에 적용한 경우와 가운데 은닉층에만 적용한 경우를 비교했다.
# 0%는 공통 기준이다. 가운데 층만 적용한 실험은 30%까지 진행했다.

# %%
extra = read_result("stage5_2_extension")["summary"]
rates = [5, 10, 15, 20, 25, 30, 35, 40, 50]
sweep = deep | extra
table(["비율", "전체 은닉층 AP", "가운데만 AP"],
      [[f"{p}%", f"{sweep[f'all{p}']['ap']:.5f}",
        f"{deep[f'mid{p}']['ap']:.5f}" if f"mid{p}" in deep else "—"] for p in rates])
display(Image(filename=str(dropout_placement()), width=850))

# %% [markdown]
# ## 4. Dropout 30%에서 학습률 재탐색
# 전체 은닉층에 적용했을 때 첫 Monitor에서 35%가 가장 높았다. 별도로 30%에서
# 학습률을 바꿔 비교했다. 조기 검출은 오탐 56건에서 진입 2~3초 전 양성 131건 중 검출한 평균 건수다.

# %%
keys = ["lr05", "all30", "lr15", "lr30"]
table(["학습률", "평균 AP", "최고 epoch 평균", "조기 검출 / 131"],
      [[extra[k]["lr"], f"{extra[k]['ap']:.5f}", f"{extra[k]['best']:.1f}",
        f"{extra[k]['early']:.1f}"] for k in keys])

# %% [markdown]
# 학습률 0.0015에서 평균 AP가 가장 높았고, 0.001보다 최고점에 빨리 도달했다.
# 같은 오탐 수에서 조기 검출은 평균 72.6건에서 72.4건으로 소폭 줄었다.
#
# ## 5. Fit과 Monitor 사이의 차이
# 초기값 1730을 고정하고 다섯 Monitor에서 평균했다. 일부 표본이 여러 Monitor에 등장한다.
# 기본은 Adam, 학습률 0.001, 정규화 층과 Dropout 없음이다. Dropout은 각 은닉층에 적용했다. 마지막 행은 Dropout 30%에서 학습률만 0.0015로 높였다.

# %%
labels = {"R":"기본", "RBN":"BatchNorm", "R15":"Dropout 15%", "R30":"Dropout 30%",
          "R35":"Dropout 35%", "Main":"30% + 학습률 0.0015"}
table(["조건","평균 Monitor AP","Fit − Monitor","2~3초 검출률"],
      [[labels[k], f"{mean(v):.5f}", f"{gap:.5f}", f"{early:.2%}"]
       for k,(v,gap,early) in regularization.items()])

# %% [markdown]
# ## 6. 같은 분할끼리 비교
# 각 Monitor 안에서 기본 모델과 Dropout 30% 모델을 짝지었다. 분할별 난이도 차이가 결과를 가리는지 확인한다.

# %%
base, drop = (regularization[k][0] for k in ("R","R30"))
delta = [b-a for a,b in zip(base,drop)]
assert len(delta) == 5
table(["Monitor","기본 AP","Dropout 30% AP","차이"],
      [[i+1,f"{a:.5f}",f"{b:.5f}",f"{b-a:+.5f}"] for i,(a,b) in enumerate(zip(base,drop))])
print(f"AP가 오른 분할 {sum(v>0 for v in delta)}/5 · 평균 변화 {mean(delta):+.5f}")

# %%
ax = axes()
x = range(1,6)
ax.plot(x,base,"o-",label="No dropout",color=BLUE,linewidth=2)
ax.plot(x,drop,"o-",label="Dropout 30%",color=TEAL,linewidth=2)
ax.set_xticks(list(x),[f"M{i}" for i in x])
ax.set_ylabel("Monitor AP")
ax.grid(axis="y",color="#E3EAF2")
ax.legend(frameon=False,loc="lower left")
ax.set_title("Residual MLP (76)   /   Paired monitor scores",loc="left",color=NAVY,weight="bold")
path = save_figure(ax, "03_regularization")
display(Image(filename=str(path), width=850))

# %% [markdown]
# ## 해석
# Dropout 30%를 적용하면 다섯 분할 모두에서 AP가 높아졌다. 35%에서 평균 조기 검출률은
# 더 높았지만 주 지표인 평균 AP가 낮아 30%를 택했다. BatchNorm도 기본 모델보다 평균 AP가
# 높았으나 30% Dropout에는 미치지 못했다. 학습률 0.0015와 0.001의 순위는 분할에 따라 달랐다.
