# %% [markdown]
# # 5. 진입 공간과 종방향 움직임
# 잔차 3층 모델의 학습 조건을 유지하고 입력을 변경했다. 다섯 Monitor에서 초기값 1730과 1731을 각각 평가했다. 각 조건의 10개 점수를 같은 비중으로 평균했다.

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

results = read_result("stage6_13_features")
features = {}
for k, row in results["summary"].items():
    size = len(results["design"]["features"][k])
    wins = results["vs_base"][k]["ap"]["wins"]
    features[k] = size, row["ap_seed"], wins, row["early_recall"], row["weak_recall"]
passed = results["eligible"]

# %% [markdown]
# ## 1. 비교한 입력
#
# | 기호 | 기존 76개에서 달라진 점 |
# |---|---|
# | A | 종가속도 변화, 상대속도 추세, 정렬 정도, 외삽한 예상 종간격을 추가했다. |
# | G | 앞뒤 여유 및 시간 환산값, 앞차 압박, 차로 간 여유 차이와 상호작용을 추가했다. |
# | T | 차폭을 반영한 차선 경계 접근도를 추가했다. |
# | R | 횡방향 특징 39개 중 12개를 유지하고 나머지 27개를 제외했다. |
#
# 각 기호의 조합도 함께 비교했다. 모든 입력은 예측 시점까지 관측한 11개 프레임과 현재 BEV에서 계산했다.

# %%
baseline = features["base"]
def eligible(row):
    size, scores, wins, early, weak = row
    return (all(a>b for a,b in zip(scores,baseline[1]))
            and wins>=3 and early>=baseline[3])

table(["조건", "입력 수", "평균 AP", "AP 상승 분할", "조기 검출률", "횡속도 작은 집단", "선별"],
      [[k,row[0],f"{mean(row[1]):.5f}", str(row[2])+"/5" if k!="base" else "기준",
        f"{row[3]:.2%}", f"{row[4]:.2%}", "통과" if eligible(row) else "—"]
       for k,row in features.items()])

# %% [markdown]
# ## 2. 후보 선별
# 두 초기값 모두 평균 AP가 상승하고, 다섯 분할 중 세 곳 이상에서 AP가 개선되며, 평균 조기 검출률이 유지되는 조건을 남겼다. 검출률은 각 Monitor에서 오탐 56건을 기준으로 계산했다.

# %%
chosen = [k for k,v in features.items() if eligible(v)]
assert chosen == passed
print("후보", chosen)
print("평균 AP 최고",max(features,key=lambda k:mean(features[k][1])))
print("조기 검출률 최고",max(features,key=lambda k:features[k][3]))

# %%
ax = axes()
for k,v in features.items():
    x = (mean(v[1])-mean(baseline[1]))*1000
    y = 100*(v[3]-baseline[3])
    ax.scatter(x,y,s=74,color=TEAL if eligible(v) else BLUE)
    offset = {"base":(-36,-12),"G":(7,-10),"A":(-12,9),"T":(5,-14),
              "AT":(-14,-16),"GT":(6,5)}
    ax.annotate(k,(x,y),xytext=offset.get(k,(6,4)),textcoords="offset points",color=NAVY)
ax.axvline(0,color="#ABBDCD",linewidth=1,zorder=0)
ax.axhline(0,color="#ABBDCD",linewidth=1,zorder=0)
ax.margins(x=.13,y=.2)
ax.set_xlabel("Change in AP (x 1,000)")
ax.set_ylabel("Early recall change (pp)")
ax.set_title("Input variants vs. 76 features   /   Green = selected",loc="left",weight="bold",color=NAVY)
path = save_figure(ax, "05_feature_engineering")
display(Image(filename=str(path), width=850))

# %% [markdown]
# ## 해석
# 평균 AP가 가장 높은 GT는 조기 검출률이 기준보다 약 0.06%p 낮아 선별 조건에서 빠졌다. 이 작은 차이로 GT가 열등하다고 판단할 수는 없다. 조건을 모두 충족한 Gap(83개)과 Gap + Dynamics(87개)를 기존 76개 모델들과 함께 외부 분할에서 평가했다.
