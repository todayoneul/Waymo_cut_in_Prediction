# %% [markdown]
# # 6. 5-fold 평가와 최종 모델 선택
# Train에서 후보를 좁히고 두 잔차 모델을 다시 학습했다. Train Monitor에서 가중치와 임계값을 확정한 후 Validation에 적용했다. Test는 평가하지 않았다.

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
val = read_result("stage8_validation")
final = read_result("final_model")
assert cv["data"] == val["data"] and val["run"] == final["run"]

names = cv["names"]
outer = {}
for k in names:
    row = cv["summary"][k]
    repeat = cv["summary"].get(k + "_1731", {}).get("ap")
    outer[k] = row["ap"], row["fold_mean"], row["f1"], row["bins"][2][0], repeat

fields = ["average_precision", "threshold", "true_positive", "false_positive",
          "false_negative", "true_negative", "bins"]
validation = {k: [v[field] for field in fields] for k, v in val["metrics"].items()}
split_sizes = {k: (val[k]["n"], val[k]["positive"]) for k in ("fit", "monitor", "validation")}
epochs = {k: v["best_epoch"] for k, v in val["models"].items()}
intervals = val["bootstrap"]["delta"]
selected = final["key"]

# %% [markdown]
# ## 1. 주행 구간을 분리한 Train 5-fold
# 각 표본의 Outer 예측을 한 번씩 모아 pooled AP를 계산했다. 기본 모델은 기존 초기값 1729+fold를 유지했다. 잔차 모델은 주 초기값 1730과 보조 초기값 1731을 따로 평가했다.

# %%
table(["모델","Pooled AP","평균 AP","F1","조기 검출 / 645","보조 AP"],
      [[names[k],f"{a:.5f}",f"{m:.5f}",f"{f:.4f}",e,f"{b:.5f}" if b else "—"]
       for k,(a,m,f,e,b) in outer.items()])

# %% [markdown]
# ## 2. 최종 학습과 Validation
# 두 모델은 GELU 64×3 잔차 구조, Dropout 30%, 일반 BCE, Adam, 학습률 0.0015, 배치 크기 256을 사용했다. Fit에서 전처리를 학습하고 Monitor AP 최고 가중치를 복원했다. 임계값은 해당 Monitor의 F1 최대 지점이다.

# %%
table(["분할","표본","양성"], [[k,f"{n:,}",f"{p:,}"] for k,(n,p) in split_sizes.items()])
rows = []
for k,(ap,t,tp,fp,fn,tn,bins) in validation.items():
    assert (tp+fp+fn+tn,tp+fn) == split_sizes["validation"]
    assert sum(a for a,n in bins)==tp and sum(n for a,n in bins)==tp+fn
    rows.append([names[k],epochs[k],f"{t:.6f}",f"{ap:.5f}",f"{tp/(tp+fp):.2%}",
                 f"{tp/(tp+fn):.2%}",f"{2*tp/(2*tp+fp+fn):.5f}",fp,fn])
table(["모델","Epoch","임계값","AP","정밀도","검출률","F1","오탐","미탐"],rows)
def rates(key):
    return [100*a/n for a,n in validation[key][-1]]
table(["진입까지","Gap (83)","Gap + Dynamics (87)"],
      [[f"{j}~{j+1}초",*[f"{validation[k][-1][j][0]}/{validation[k][-1][j][1]} ({rates(k)[j]:.2f}%)"
                        for k in ("G","AG")]] for j in range(3)])

# %% [markdown]
# ## 3. 성능 차이와 선택 기준
# 같은 2,307개 주행 구간을 두 모델에 맞춰 1,000회 재표집했다. 87개에서 83개를 뺀 차이의 2.5~97.5 백분위 범위다. 재학습 변동은 반영하지 않았다. AP 차이가 불분명하면 오탐 증가 없이 조기 검출률이 뚜렷하게 개선되는 경우에만 87개를 선택했다.

# %%
table(["지표","차이","하한","상한"],[[label,*[f"{v:+.5f}" for v in intervals[k]]]
      for k,label in [("ap","AP"),("f1","F1"),("early","2~3초 검출률")]])
_,lo,hi = intervals["ap"]
better_early = intervals["early"][1] > 0 and validation["AG"][3]<=validation["G"][3]
decision = "AG" if lo>0 or (lo<=0<=hi and better_early) else "G"
assert decision==selected
print("선택 모델",names[decision],"· 고정 임계값",validation[decision][1])

# %%
ax = axes()
for key,shift,color in [("G",-.19,BLUE),("AG",.19,TEAL)]:
    values = rates(key)
    bars = ax.bar([j+shift for j in range(3)],values,width=.36,color=color,label=names[key])
    ax.bar_label(bars,fmt="%.1f%%",padding=4,fontsize=10)
ax.set_xticks([0,1,2],["0-1 s","1-2 s","2-3 s"])
ax.set_ylim(0,113)
ax.set_ylabel("Recall (%)")
ax.grid(axis="y",color="#E3EAF2")
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.1),frameon=False,ncol=2,fontsize=9)
ax.set_title("Validation   /   Recall by time to entry",loc="left",weight="bold",color=NAVY)
path = save_figure(ax, "06_evaluation")
display(Image(filename=str(path), width=850))

# %% [markdown]
# ## 해석
# 87개 모델은 끼어들기 6건을 더 검출했으나 오탐도 11건 늘었다. AP와 조기 검출률 차이의 재표집 범위가 모두 0을 포함해 83개 모델을 선택했다. 이 모델이 놓친 100건 중 83건은 진입 2~3초 전이었다. 관측 구간 연장이나 BEV의 효과는 별도 검증이 필요하다.
