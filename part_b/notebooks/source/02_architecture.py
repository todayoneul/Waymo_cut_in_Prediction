# %% [markdown]
# # 2. 은닉층 구조와 초기값 비교
# 첫 번째 Train Monitor에서 은닉층과 활성화 함수를 탐색하고, 같은 학습 순서에 초기값만 바꿔 구조별 변동을 비교했다. 표의 AP는 후보 탐색용이다.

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

runs = read_result("stage3_architecture")["rows"]
screen = [(str(row["hidden"]), row["activation"], row["capped"]["average_precision"])
          for row in runs]
models = read_result("stage3_depth")["summary"]
depth = [(m["label"], m["parameters"], m["ap_values"]) for m in models.values()]
settings = read_result("stage4_tuning")["summary"]["skip"]
tuning = {k: (v["ap"], v["early"]) for k, v in settings.items()}

# %% [markdown]
# ## 1. 너비와 활성화 함수
# 먼저 초기값 한 개에서 후보를 좁혔다. 너비를 고정해야 활성화 함수의 차이를 구분할 수 있다.

# %%
table(["은닉층", "활성화 함수", "Monitor AP"],
      [[width, act, f"{ap:.5f}"] for width, act, ap in screen])

# %% [markdown]
# ## 2. 초기값을 바꾼 다섯 번의 비교
# 아래 일곱 후보는 모두 GELU를 사용했다. 64×3의 두 후보는 파라미터 수가 같고 마지막 활성화 직전에 첫 번째 은닉층의 출력을 더하는지에 차이가 있다.

# %%
assert all(len(values) == 5 for _,_,values in depth)
table(["은닉층", "파라미터", "평균 AP", "최소", "최대"],
      [[label, f"{n:,}", f"{mean(v):.5f}", f"{min(v):.5f}", f"{max(v):.5f}"] for label,n,v in depth])
print(f"64×3에서 잔차 연결에 따른 평균 AP 차이 {mean(depth[-1][2])-mean(depth[3][2]):+.5f}")

# %%
ax = axes()
ticks = ["48","32 x 2","32/24/16","64 x 3","128/64/32","4 layers","64 x 3 + skip"]
for i,(_,_,v) in enumerate(depth):
    ax.scatter([i]*len(v),v,color=BLUE,s=32,alpha=.55)
    ax.plot([i-.23,i+.23],[mean(v)]*2,color=TEAL,linewidth=3)
ax.set_xticks(range(len(ticks)),ticks,fontsize=9)
ax.set_ylabel("Monitor AP")
ax.grid(axis="y",color="#E3EAF2")
ax.set_title("Five initializations per model   /   Green line = mean",loc="left",color=NAVY,weight="bold")
path = save_figure(ax, "02_architecture")
display(Image(filename=str(path), width=850))

# %% [markdown]
# ## 3. 잔차 모델의 학습 조건
# AdamW, 학습률 0.001, 배치 256을 기준으로 한 조건씩 바꿨다. 조기 검출은 오탐 56건에서 2~3초 전 양성 131건 중 검출한 건수의 평균이다.

# %%
labels = dict(base="기본 AdamW", slow="학습률 0.0005", fast="학습률 0.003",
              b128="배치 128", b512="배치 512", adam="Adam")
table(["변경한 조건", "평균 AP", "조기 검출 / 131"],
      [[labels[k],f"{ap:.5f}",f"{early:.1f}"] for k,(ap,early) in tuning.items()])

# %% [markdown]
# ## 4. 분할을 바꾸면 Optimizer 순위가 유지되는가?
# 첫 Monitor에서 초기값 5개로 비교할 때 배치 128과 512 모두 256보다 AP가 낮았다.
# Adam의 평균 AP가 AdamW보다 높아 Adam으로 정규화 조건을 탐색했다.
# 아래는 Dropout 없이 초기값 1730을 고정하고, 주행 구간을 달리한 다섯 Monitor의 결과다.

# %%
check = read_result("stage6_5_recheck")["primary"]
table(["Optimizer", "첫 Monitor · 초기값 5개", "Monitor 5개 · 초기값 1730"],
      [[name, f"{tuning[key][0]:.5f}", f"{check[repeat]['ap']:.5f}"]
       for name, key, repeat in [("AdamW", "base", "RW"), ("Adam", "adam", "R")]])

# %% [markdown]
# 잔차 3층의 첫 Monitor 평균 AP가 가장 높았지만 같은 너비의 일반 3층과 초기값별 범위가 겹쳤다.
# Optimizer의 순위도 두 비교에서 뒤집혔다. 최종 설정은 Adam과 Dropout 조합이며,
# 같은 Dropout 조건에서 Adam이 AdamW보다 우수한지는 이 비교로 알 수 없다.
