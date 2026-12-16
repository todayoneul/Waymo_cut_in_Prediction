# %% [markdown]
# # 4. 양성 가중치와 반복 미탐
# Train 양성 비율은 약 1.36%다. 양성에 더 큰 손실 가중치를 주면 같은 오탐 조건에서 더 많은 끼어들기를 검출하는지 비교했다.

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

weights = read_result("stage6_weights")["summary"]
weight_runs = {int(k): (v["ap_values"], v["tp"], v["early"]) for k, v in weights.items()}
models = read_result("stage6_5_recheck")["primary"]
recheck = [(w, models[k]["ap"], models[k]["early_recall"])
           for w, k in [(1, "Main"), (2, "W2"), (4, "W4")]]
missed = read_result("stage6_history")["stats"]["missed"]

# %% [markdown]
# ## 1. 전체 손실이 작으면 양성도 잘 맞히는가?
# 기본 MLP를 서로 다른 양성 가중치로 학습한 뒤 첫 Monitor 예측에 동일한 일반 BCE를 적용했다.
# 클래스별 평균을 표본 수로 가중하면 전체 손실이 된다. 학습 중 사용한 가중 손실과 구분한다.

# %%
losses = read_result("stage2_monitor_loss")["rows"]
rows = []
for r in losses:
    pos, neg = r["positive_n"], r["negative_n"]
    total = (pos*r["positive_bce"] + neg*r["negative_bce"]) / (pos + neg)
    assert abs(total - r["mean_bce"]) < 1e-8
    rows.append([int(r["pos_weight"]), f"{r['positive_bce']:.5f}",
                 f"{r['negative_bce']:.5f}", f"{total:.5f}"])
table(["학습 양성 가중치", "양성 BCE", "음성 BCE", "전체 BCE"], rows)

# %% [markdown]
# 양성 가중치를 키우면 양성 손실은 줄고 음성 손실은 늘었다. 실제 검출 개선은 잔차 모델에서
# 오탐 수를 맞춘 뒤 다시 확인했다. 아래 실험에서는 1·2·4배를 비교했다.

# %% [markdown]
# ## 2. 동일한 오탐 수에서 비교
# 첫 Monitor의 양성은 318건이고 이 중 131건이 2~3초 뒤에 진입했다. 오탐을 56건으로 맞춰 초기값 5개의 결과를 평균했다. 이때의 탐색용 임계값은 최종 평가에 사용하지 않았다.

# %%
assert all(len(r[0]) == 5 for r in weight_runs.values())
table(["양성 가중치", "평균 AP", "전체 검출 / 318", "조기 검출 / 131"],
      [[w,f"{mean(ap):.5f}",f"{tp:.1f}",f"{early:.1f}"] for w,(ap,tp,early) in weight_runs.items()])

# %% [markdown]
# ## 3. Monitor 다섯 곳에서 재확인
# 초기값 1730을 고정하고 다섯 Monitor에서 AP와 조기 검출률을 평균했다. 비교 기준은 일반 BCE인 1배다.

# %%
base_ap, base_early = recheck[0][1:]
table(["가중치", "평균 AP", "AP 차이", "조기 검출률", "변화 (%p)"],
      [[w,f"{a:.5f}", f"{a-base_ap:+.5f}", f"{r:.2%}",f"{100*(r-base_early):+.2f}"]
       for w,a,r in recheck])

# %%
ax = axes()
changes = [100*(r-base_early) for _,_,r in recheck]
ax.bar(["1x (BCE)", "2x", "4x"],changes,color=[NAVY,BLUE,TEAL],width=.5)
ax.axhline(0,color=NAVY,linewidth=1)
ax.set_ylim(-1.7,1)
ax.set_ylabel("Change in recall (pp)")
ax.set_title("Early recall at 56 false positives per monitor",loc="left",weight="bold",color=NAVY)
for i,c in enumerate(changes):
    ax.text(i,c+(.12 if c>=0 else -.22),f"{c:+.2f} pp",ha="center",color=NAVY,weight="bold")
path = save_figure(ax, "04_imbalance")
display(Image(filename=str(path), width=850))

# %% [markdown]
# ## 4. 반복 미탐과 횡이동
# 별도의 구조 탐색 35회에서 첫 Monitor의 조기 양성 131건 중 39건을 매번 놓쳤다. 이 39건의 차로 기준 횡속도를 0.1초 간격으로 살펴봤다. 횡속도 절댓값이 0.10m/s 이하라면 해당 시점의 움직임이 작다고 정의했다.

# %%
assert missed["already_toward"] + missed["already_away"] + missed["now"] == missed["n"]
assert missed["quiet"] + missed["now_over"] == missed["now"]
table(["관측 상태", "반복 미탐 건수"],
      [["현재 기준 차로 쪽으로 이동",missed["already_toward"]],
       ["현재 반대쪽으로 이동",missed["already_away"]],
       ["현재 작고 이전에 한 번 이상 초과",missed["now_over"]],
       ["11개 시점 모두 작음",missed["quiet"]]])
print("현재 횡속도가 작고 위치를 계산할 수 있던 사례 중 거리 변동폭 10cm 이내",
      missed["now_span10"],"/",missed["now"]-missed["now_span_missing"])

# %% [markdown]
# ## 해석
# 가중치 2배에서는 AP가 거의 같고 조기 검출률이 낮아졌다. 4배에서는 반대 방향이었다. 두 지표가 함께 개선되지 않아 일반 BCE를 유지했다. 반복 미탐 39건 중 19건은 이미 기준 차로 쪽으로 움직였다. 모든 미탐의 원인을 클래스 불균형이나 횡이동 부족 하나로 설명하기 어렵다.
