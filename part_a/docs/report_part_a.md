# 보고서 원고 · 파트 A (Tabular boosting)

팀 보고서 「Waymo Open Motion Dataset 기반 차량 끼어들기 사전 예측」에 붙여넣을 파트 A 원고다. 문체와 용어는 보고서 본문에 맞췄다. 수치는 모두 `results/*.json`에서 확인한 값이고, 그림은 `report_figures.py`가 같은 파일에서 그린다.

## 붙여넣는 방법

1. **A절**(3.3~3.6)을 보고서 3.2절 마지막 문단("Figure 7에서 SDC와 일반 차량을 …") 바로 앞에 넣는다. 그 문단은 B-3의 문장으로 바꿔 3절의 맺음으로 둔다.
2. **B절**은 다른 절에 더하거나 바꿀 문구다. 항목마다 위치를 적었다.
3. 3절에 그림 4장과 표 3개가 들어가므로 뒤쪽 번호가 밀린다. **C절**의 표대로 고친다.
4. Google Docs에서 표를 살리려면 이 파일을 Drive에 올려 Docs로 열거나, 도구 → 환경설정에서 Markdown을 켠 뒤 "Markdown에서 붙여넣기"를 쓴다.

Validation 수치는 표에만 넣었다. 그림 4장은 모두 Train 5-fold 결과다.

---

## A. 3절에 넣을 본문

### 3.3 Boosting library와 class weight에 따른 차이

3.2절의 tree boosting은 scikit-learn의 HGB 한 가지다. 같은 76개 feature에서 구현을 바꾸거나 양성 가중치를 조정하면 성능이 달라지는지 확인하기 위해 XGBoost [17]와 LightGBM [18]을 같은 조건에서 비교하였다. 기준은 Table 3의 weighted HGB다. 세 library 모두 learning rate 0.07, 반복 200회, leaf 15개, L2 계수 1로 맞추었다. XGBoost는 leaf 수를 기준으로 tree를 키우는 방식(`grow_policy="lossguide"`, `max_leaves=15`)을, LightGBM은 `num_leaves=15`와 leaf당 최소 60건을 적용하였다. 각 library에서는 양성 가중치만 1과 학습 fold의 음성/양성 비(약 73)로 바꾸었고, fold는 3.2절과 같은 분할을 사용하였다.

Weighted HGB의 fold별 AP는 0.797~0.855로 fold에 따른 변동이 모델 간 차이보다 크다. 따라서 평균 AP의 차이만으로 우열을 정하지 않았다. 다섯 fold 중 네 곳 이상에서 AP가 높고, 주행 구간을 1,000회 다시 뽑는 paired bootstrap에서 AP 차이의 95% CI가 0보다 클 때만 개선으로 판정하였다. CI 전체가 0보다 작으면 저하로, 그 밖의 경우는 차이를 확인하지 못한 것으로 적었다.

Table 4. 같은 설정에서 boosting library와 양성 가중치를 바꾼 Train 5-fold 결과. ΔAP는 weighted HGB 대비 값이다. 2~3초 검출은 Precision이 weighted HGB의 0.864 이상인 threshold 가운데 Recall이 가장 높은 지점에서 센 값이며, 학습 시간은 다섯 fold의 합이다(12-core CPU, 4 threads).

| 모델 | 양성 가중치 | Pooled AP | ΔAP (95% CI) | 개선 fold | 2~3초 검출 | 학습 시간 |
|---|---|---:|---|:---:|:---:|---:|
| Weighted HGB | balanced | 0.826 | — | — | 273 / 643 | 41.3초 |
| XGBoost | 1 | 0.816 | −0.010 (−0.015, −0.004) | 1/5 | 234 / 643 | 5.4초 |
| XGBoost | 음성/양성 비 | 0.823 | −0.003 (−0.006, +0.000) | 2/5 | 267 / 643 | 5.7초 |
| LightGBM | 1 | 0.817 | −0.008 (−0.015, −0.002) | 0/5 | 253 / 643 | 4.6초 |
| LightGBM | 음성/양성 비 | 0.812 | −0.013 (−0.019, −0.008) | 0/5 | 261 / 643 | 4.9초 |

네 조건 가운데 weighted HGB보다 높은 것은 없었다. 가중치를 준 XGBoost만 차이가 확인되지 않았고 나머지 세 조건은 CI 전체가 0보다 작았다. 양성 가중치의 효과는 library에 따라 달랐다. XGBoost에서는 가중치를 주자 AP가 0.007 높아졌으나(95% CI +0.001~+0.012, 4/5 fold), LightGBM에서는 0.005 낮아졌고 CI(−0.012~+0.003)가 0을 포함하였다. 같은 feature와 같은 크기의 tree에서는 library를 바꾸는 것만으로 성능이 오르지 않았다. 다만 다섯 fold의 학습 시간은 XGBoost와 LightGBM이 HGB의 1/7~1/9이었다.

선형 모델에서는 양성 가중치의 영향이 더 뚜렷하였다. Logistic Regression의 규제 강도 C(0.01~10), 결측 표시 열의 사용 여부, 양성 가중치(1, 8.5, 73)를 조합한 24개 조건을 fold 1의 학습 구간을 다시 나눈 내부 validation에서 비교하였다. 가중치가 1, 8.5, 73일 때 AP의 중앙값은 0.596, 0.547, 0.464로 낮아진 반면 ROC AUC는 0.959, 0.963, 0.967로 높아졌다. Precision 0.8을 유지하는 지점의 Recall은 0.495, 0.415, 0.000이었다. 가중치를 높이면 양성 전체의 순위는 조금 올라가지만 점수가 가장 높은 구간에 음성이 함께 올라와 높은 Precision을 유지하지 못한 것이다. 양성이 1.35%인 자료에서 AP는 이 상위 구간에 좌우되므로 4.2절의 AP 하락과 같은 현상으로 해석하였다. 같은 절차로 조정한 Logistic Regression과 Random Forest(tree 500개, leaf당 최소 5건)의 pooled AP는 0.625와 0.790으로 weighted HGB보다 0.200, 0.035 낮았다.

![Figure 8](../figures/report/01_boosting_comparison.png)

Figure 8. Boosting 설정별 pooled AP와 fold별 AP, weighted HGB 대비 AP 차이의 95% CI. 주황색은 3.4절의 탐색으로 고른 설정이다.

### 3.4 Hyperparameter 탐색과 ensemble

같은 설정에서는 차이가 없었으므로 library마다 설정을 따로 탐색하였다. Learning rate(0.015~0.15), leaf 수(15~127), leaf당 최소 표본(20~150), 행과 열의 sampling 비율(0.6~1.0, 0.5~1.0), L2 계수(0.1~20)에서 library별로 30개 조합을 무작위로 뽑았다. 평가 fold가 설정 선택에 쓰이지 않도록 각 fold의 학습 구간을 주행 구간 단위로 다시 나누어 전체의 60%를 내부 학습에, 20%를 내부 validation에 배정하였다. 30개 조합은 fold 1의 내부 분할에서 선별하고, 상위 3개를 다섯 fold의 내부 분할에서 다시 학습해 평균 AP가 가장 높은 하나를 정하였다.

반복 수는 내부 validation AP가 50회 동안 오르지 않으면 멈추는 early stopping(상한 1,500회)으로 구한 뒤 다섯 fold의 중앙값으로 고정하였다. HGB에 내장된 early stopping은 표본을 무작위로 나누어 같은 주행 구간이 양쪽에 섞이므로 사용하지 않았다. 양성 가중치는 3.3절에서 library별로 AP가 높았던 쪽(HGB balanced, XGBoost 음성/양성 비, LightGBM 1)으로 고정하였다.

Table 5. Library별로 정한 설정과 Train 5-fold 결과. ΔAP는 weighted HGB 대비 값이다. 설정 선택에 Train 전체가 쓰였으므로 이 값은 후보를 고르는 데만 사용하였다. XGBoost의 최소 표본 칸은 `min_child_weight`다.

| 설정 | Learning rate | Leaf 수 | Leaf당 최소 표본 | 행 / 열 sampling | L2 | 반복 수 | Pooled AP | ΔAP (95% CI) | 2~3초 검출 |
|---|---:|---:|---:|:---:|---:|---:|---:|---|:---:|
| Tuned HGB | 0.046 | 31 | 40 | — / 0.80 | 0.21 | 529 | 0.839 | +0.013 (+0.009, +0.018) | 282 / 643 |
| Tuned XGBoost | 0.015 | 127 | 1.39 | 0.76 / 0.61 | 16.9 | 1,379 | 0.842 | +0.017 (+0.013, +0.021) | 281 / 643 |
| Tuned LightGBM | 0.044 | 127 | 40 | 0.77 / 0.72 | 1.28 | 638 | 0.840 | +0.015 (+0.010, +0.020) | 291 / 643 |
| Ensemble | 세 모델의 logit 평균 | | | | | | 0.844 | — | — |

![Figure 9](../figures/report/02_search_history.png)

Figure 9. Library별 random search 30회의 내부 validation AP와 상위 3개를 다섯 fold에서 다시 확인한 결과.

선별 단계에서 library별 최고 AP는 0.838~0.840으로 서로 0.002 이내였다. 다시 확인한 상위 3개의 평균 AP 차이(0.0002~0.0017)도 fold 간 표준편차(0.011~0.013)보다 훨씬 작았다. 정한 설정 세 개의 pooled AP는 0.839~0.842로 모두 다섯 fold에서 weighted HGB보다 높았다. 그러나 한 fold의 내부 validation 표본은 다른 fold에서 평가 표본이 되므로 설정 선택에는 Train 전체가 관여한다 [12]. 이 차이를 개선으로 판정하지 않고 Validation에서 비교할 후보를 고르는 근거로만 사용한 이유다. 세 설정 사이의 차이(0.004 이내)는 fold 간 변동보다 작아 우열을 가릴 수 없었다. 이 가운데 같은 Precision에서 2~3초 전 검출이 가장 많고 학습이 tuned XGBoost보다 2.5배 빠른 tuned LightGBM을 첫 후보로 정하였다.

세 모델의 점수를 평균하는 ensemble도 구성하였다. 양성 가중치를 적용한 HGB와 XGBoost는 확률이 양성 쪽으로 치우치므로 logit에서 log(음성/양성 비)를 빼 원래 비율로 되돌린 뒤 세 logit을 평균하였다. 이 ensemble의 pooled AP는 0.844였다. 같은 LightGBM 설정을 seed만 바꿔 다섯 번 학습한 평균은 0.842였고 seed별 AP는 0.839~0.841이었다. 불균형을 직접 조정하는 방법도 비교하였다. 양성 가중치를 8.5와 73으로 높인 LightGBM(0.838, 0.839)과 음성을 양성의 10배, 30배로 줄여 학습한 LightGBM(0.825, 0.834)은 모두 가중치 1(0.840)보다 낮았다.

### 3.5 Validation 비교와 최종 tabular model

후보의 비교는 설정과 반복 수를 고정하고 Train 117,502건 전체로 한 번 학습한 뒤 Validation 29,274건(양성 402건, 주행 구간 2,307개)에서 수행하였다. 판정 기준은 결과를 확인하기 전에 정하였다. 주행 구간 단위 paired bootstrap 1,000회에서 AP 차이의 95% CI 하한이 0보다 클 때만 기존 모델을 교체하였다.

Table 6. 같은 Validation 표본 29,274건에서의 tabular model 성능. Threshold는 각 모델의 Validation 예측에서 F1이 최대인 값이므로 Precision, Recall과 F1은 낙관적이다. Ensemble의 구간별 지표는 기록하지 않았다.

| 평가 항목 | Weighted HGB | Tuned LightGBM | Ensemble |
|---|---|---|---|
| AP | 0.8610 | 0.8814 | 0.8847 |
| ROC AUC | 0.9915 | 0.9929 | 0.9927 |
| Threshold | 0.9140 | 0.1096 | 0.0358 |
| Precision / Recall | 83.9% / 79.1% | 85.7% / 77.6% | 85.6% / 78.4% |
| F1 | 0.814 | 0.815 | 0.818 |
| TP / FP / FN / TN | 318 / 61 / 84 / 28,811 | 312 / 52 / 90 / 28,820 | 315 / 53 / 87 / 28,819 |
| 0~1초 전 Recall | 96.6% (114/118) | 96.6% (114/118) | — |
| 1~2초 전 Recall | 94.7% (124/131) | 93.9% (123/131) | — |
| 2~3초 전 Recall | 52.3% (80/153) | 49.0% (75/153) | — |
| 구간별 AP (0~1 / 1~2 / 2~3초) | 0.943 / 0.899 / 0.495 | 0.962 / 0.933 / 0.559 | — |
| SDC / non-SDC AP | 0.923 / 0.842 | 0.950 / 0.861 | — |

Tuned LightGBM의 AP는 weighted HGB보다 0.020 높았고(95% CI +0.010~+0.031) 기준에 따라 후보를 교체하였다. Ensemble은 tuned LightGBM보다 0.003 높았다. 이 차이의 95% CI는 +0.00004~+0.0066으로 기준을 충족해 최종 모델로 정했지만, 하한이 0에 매우 가까워 이득은 작고 불확실하다. Seed 평균(AP 0.8851)은 ensemble과 차이가 확인되지 않았고(−0.003~+0.004), 음성을 30배로 줄인 LightGBM(0.8785)은 ensemble보다 낮았다(−0.011~−0.001). Validation 비교는 모두 네 번 수행하였다.

전체 AP는 높아졌지만 이른 시점의 검출이 늘지는 않았다. 두 모델을 같은 Precision에서 비교하기 위해 weighted HGB의 Validation Precision 0.839 이상에서 Recall이 가장 높은 지점을 각각 골랐다. 이 지점에서 weighted HGB는 2~3초 전 양성 153건 중 80건을, tuned LightGBM은 76건을 검출하였고 오탐은 61건과 59건이었다. Train OOF에서는 같은 조건에서 tuned LightGBM이 291건, weighted HGB가 273건을 검출했으나 이 차이는 Validation에서 재현되지 않았다. AP의 증가는 진입 1~2초 전과 2~3초 전 양성의 순위가 전반적으로 올라간 데서 나왔고(구간별 AP +0.034, +0.064), 한 가지 경보 기준에서의 조기 검출 수로 이어지지는 않았다.

Validation을 네 번 사용했으므로 Table 6의 수치에는 반복 선택에 따른 낙관적 편향이 포함된다 [12, 13]. Threshold도 같은 Validation에서 정하였다. 다만 Train OOF에서 F1이 최대인 threshold는 weighted HGB 0.948, tuned LightGBM 0.123으로 Validation에서 구한 0.914, 0.110과 가까웠다. Tabular model의 최종 성능은 ensemble과 threshold 0.0358을 고정한 채 Test에서 한 차례 평가해야 하며 현재 Test는 미평가 상태다.

### 3.6 진입 2~3초 전 누락의 특성과 모델이 의존한 feature

설정을 탐색한 뒤에도 가장 이른 구간의 검출은 거의 달라지지 않았다. Figure 10의 왼쪽은 두 모델을 같은 Precision(0.864)에 맞추고 time to entry를 0.5초 단위로 나눈 Train OOF Recall이다. Weighted HGB는 진입 2초 전까지 78~93%를 검출했으나 2~2.5초 전에는 53.3%, 2.5~3초 전에는 29.9%에 그쳤다. Tuned LightGBM에서는 두 구간이 58.0%와 30.5%였다. 2~3초 전 양성 643건 가운데 251건은 두 모델이 모두 검출했고 22건은 weighted HGB만, 40건은 tuned LightGBM만 검출하였다. 330건은 두 모델이 모두 놓쳤다.

![Figure 10](../figures/report/03_early_detection.png)

Figure 10. 같은 Precision에서의 time to entry별 Recall과, 진입 2~3초 전 양성을 검출한 사례와 놓친 사례의 구별 정도. ROC AUC는 한 feature 또는 모델 점수만으로 두 집단을 나눌 때의 값이며 방향은 고려하지 않았다.

놓친 사례가 어떤 표본인지 알아보기 위해 weighted HGB가 2~3초 전에 검출한 273건과 놓친 370건의 feature 분포를 비교하였다. 차로를 기준으로 한 횡속도의 중앙값은 검출한 사례가 −0.39 m/s, 놓친 사례가 −0.12 m/s, 음성이 0.00 m/s였다. 음수는 기준 차로 쪽으로의 이동을 뜻한다. 이 feature 하나로 검출한 사례와 놓친 사례를 나누면 ROC AUC는 0.82였고, 놓친 사례와 음성을 나누면 0.68이었다. 비교한 8개 feature 모두 후자는 0.63~0.69에 머물렀다. 즉 놓친 양성의 움직임은 검출한 양성보다 약하지만 음성보다는 강하며, 개별 feature로는 음성과 잘 구별되지 않았다.

반면 모델 점수로는 놓친 양성과 음성이 ROC AUC 0.961로 구별되었다. 놓친 370건 중 47.6%는 음성의 99번째 백분위 점수(0.643)보다 높았다. 놓친 양성의 상당수는 음성보다 높은 점수를 받았으나 Precision 0.864를 유지하는 threshold 0.948에는 이르지 못한 것이다. 진입까지 남은 시간의 중앙값은 검출한 사례가 2.40초, 놓친 사례가 2.60초였다. 이 분석은 관측한 feature로 두 집단이 구별되는지를 보여 줄 뿐이다. 놓친 사례에서 차로 변경이 아직 시작되지 않았는지는 해당 장면의 궤적을 직접 확인해야 판단할 수 있다.

기준 차량 유형에 따른 AP 차이도 같은 예측으로 다시 살펴보았다. Weighted HGB의 AP는 SDC 기준 0.873, 일반 차량 기준 0.810이었다. 두 집단은 양성의 time to entry 중앙값이 모두 1.80초였고 2~3초 전 양성의 비중도 41.2%와 40.4%로 비슷했으나 양성 비율은 3.79%와 1.11%로 달랐다. 일반 차량의 음성을 무작위로 줄여 양성 비율을 3.79%에 맞추자 일반 차량 기준 AP는 0.896(200회 평균)으로 SDC 기준보다 오히려 높았다. AP는 양성 비율에 따라 달라지므로 두 집단의 AP 차이는 대부분 양성 비율의 차이로 설명된다.

![Figure 11](../figures/report/04_contributions_calibration.png)

Figure 11. Tuned LightGBM과 tuned XGBoost의 TreeSHAP 평균 절대 기여도 상위 15개 feature와, ensemble의 예측 확률 대비 실제 양성 비율.

마지막으로 탐색한 모델이 어떤 feature에 의존하는지 평가 fold에서 TreeSHAP [19]으로 계산하였다. 두 모델 모두 2초 후 예상 전후 간격(`fwd_pred_2`)의 평균 절대 기여도가 가장 컸다. LightGBM에서는 0.90으로 2위의 4.1배였고 XGBoost에서는 1.59로 2위의 2.4배였다. 상위 15개 중 10개가 두 모델에서 겹쳤으며 차로 이탈량, 도로 경계까지의 거리, 선행 차량과의 간격이 포함되었다. 이는 Figure 6의 permutation importance와 같은 경향이다. XGBoost는 2초 후 예상 횡방향 위치와 차로 기준 횡속도에, LightGBM은 선행 차량 관련 feature에 더 의존하였다. 기여도는 모델이 의존한 정도를 나타내며 인과관계를 뜻하지 않는다.

Ensemble의 OOF 확률은 모든 구간에서 실제 양성 비율보다 낮았다. 평균 예측은 0.0084로 양성 비율 0.0135에 못 미쳤고, 예측 확률이 0.003~0.01인 구간의 실제 양성 비율은 15.5%였다. 가중치를 준 두 모델의 logit을 되돌리는 보정이 지나쳤을 가능성이 있다. 경보는 threshold로 결정하므로 AP와 검출 결과에는 영향이 없지만, 점수를 위험 확률로 해석하려면 별도의 calibration이 필요하다.

---

## B. 다른 절에 더하거나 바꿀 문구

### B-1. 1절 실행 환경 (Table 1과 그 아래 문단)

Table 1에 두 행을 더한다.

| 항목 | 버전 또는 장치 | 용도 |
|---|---|---|
| XGBoost / LightGBM | 3.4.1 / 4.7.0 | Boosting library 비교와 hyperparameter 탐색 |
| pandas | 3.1.1 | 결과 표 정리 |

Table 1 아래 문단 끝에 더한다.

> Boosting 비교와 탐색(3.3~3.6절)은 macOS의 12-core CPU에서 Python 3.12로 수행하였다. scikit-learn 1.9.1을 그대로 사용해 fold 구성이 baseline과 같도록 하였다.

### B-2. Abstract (첫 문단 끝에 한 문장, 선택)

> 같은 feature에서 boosting의 설정을 탐색하고 세 모델을 평균하자 Validation AP는 0.861에서 0.885로 높아졌으나, 같은 Precision에서 2~3초 전 검출은 늘지 않았다.

### B-3. 3절 맺음 문단 (기존 3.2절 마지막 문단을 대체)

기존: "Figure 7에서 SDC와 일반 차량을 기준으로 한 AP는 각각 0.869와 0.803이었다. … 비교 기준을 설정하였다."

> 분류기의 종류와 설정을 바꾸어 얻은 개선은 Validation AP 0.024였고, 그 과정에서도 2.5~3초 전 Recall은 30% 안팎에 머물렀다. 같은 feature를 사용하는 한 이른 구간의 누락은 분류기 조정만으로 줄이기 어려웠다. 이에 다음 두 절에서는 분류기만 신경망으로 바꾸는 경우와 입력의 시간 순서를 유지하는 경우를 구분해 비교 기준을 설정하였다.

Figure 7의 SDC·일반 차량 AP(0.869, 0.803)를 언급하던 문장은 3.6절의 양성 비율 분석으로 옮겨졌으므로, 3.2절에서는 "Figure 7에서 SDC와 일반 차량을 기준으로 한 AP는 각각 0.869와 0.803이었다. 두 집단의 양성 비율이 3.79%와 1.11%로 다르므로 이 차이는 3.6절에서 따로 살펴보았다."로 줄여 "이제 76개 feature로 …" 문단 뒤에 둔다.

### B-4. 7.1절 종합표 (기존 Table 11, 새 번호 Table 14)

"HGB (Selected 76)" 행 아래에 세 행을 더한다. Val F1은 Validation에서 고른 threshold 기준이라 BEV 행(Train monitor에서 정한 threshold)보다 낙관적이므로 표 설명에 한 문장을 더한다.

| 모델 | Pooled AP | F1 | 2~3초 검출 | Val AP | Val F1 |
|---|---:|---:|:---:|---:|---:|
| Weighted HGB (Selected 76) | 0.826 | 0.767 | 273 / 643 | 0.861 | 0.814 |
| Tuned LightGBM (Selected 76) | 0.840 | 0.782 | 323 / 643 | 0.881 | 0.815 |
| Boosting ensemble (Selected 76) | 0.844 | 0.782 | — | 0.885 | 0.818 |

표 설명에 더할 문장:

> Tabular boosting 세 행의 Val F1은 Validation 예측에서 F1이 최대인 threshold를 적용한 값이며, 탐색한 설정의 pooled AP는 설정 선택에 Train 전체가 쓰여 낙관적일 수 있다.

7.1절 첫 문단 뒤에 더할 문단:

> Tuned LightGBM은 OOF에서 F1이 최대인 threshold로 비가중 HGB와 같은 323건을 검출하면서 오탐을 336건에서 246건으로 줄였다. Validation AP도 weighted HGB의 0.861에서 ensemble의 0.885로 높아졌다. 그러나 같은 Precision에서 비교하면 2~3초 전 검출은 Validation에서 80건과 76건으로 늘지 않았다. 분류기를 조정해 얻은 이득은 순위 전반과 오탐 감소에 나타났고 경보 시점을 앞당기지는 못했다.

### B-5. 7.2절 (두 번째 문단 "BEV에서는 이 관계를 …" 앞에 한 문장)

> 반대로 feature를 그대로 두고 boosting library와 hyperparameter만 바꾸었을 때의 차이는 Train에서 0.013~0.017로, 지도와 주변 차량의 관계를 추가했을 때의 상승(0.122)의 7분의 1 이하였다.

(근거: 움직임 feature 추가 +0.191, 도로·주변 차량 추가 +0.122는 보고서 7.2절의 값이다. 탐색한 세 설정의 Train ΔAP는 Table 5의 +0.013~+0.017이다.)

### B-6. 구현과 재현 (3.6절 뒤에 소절로 넣거나 6.9절 형식에 맞춰 3절 끝에 한 문단)

> Tabular boosting 실험의 코드와 결과는 팀 저장소의 `part-a/tabular-ml` 브랜치 part_a 폴더에 있다. 공통 함수는 part_a/common.py에, 실험은 part_a/notebooks/source의 notebook 원본에 구현하였다. cpu_baselines.py는 library와 가중치 비교(3.3절), tuning.py는 참조 모델과 hyperparameter 탐색(3.3~3.4절), validation.py와 extras.py는 Validation 비교, ensemble, TreeSHAP과 calibration(3.4~3.6절), report.py는 입력 구성별 기준표와 누락 분석(3.6절)을 수행한다. 실행한 notebook은 part_a/notebooks에, 설정과 지표는 part_a/results의 JSON에 보존하였다. 최종 모델의 구성과 threshold는 part_a/results/final_model.json에 기록하였다. 원본 저장소는 https://github.com/sbinml/waymo-cutin 이다.

### B-7. References (끝에 추가)

> [17] Chen, T., & Guestrin, C. XGBoost: A Scalable Tree Boosting System. KDD, 785–794, 2016.
>
> [18] Ke, G., et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS, 2017.
>
> [19] Lundberg, S. M., et al. From Local Explanations to Global Understanding with Explainable AI for Trees. Nature Machine Intelligence, 2(1), 56–67, 2020.

---

## C. 번호 변경

3절에 Figure 8~11과 Table 4~6이 들어가므로 기존 번호를 아래처럼 고친다. 오른쪽은 본문에서 그 번호를 언급하는 절이다(캡션 포함).

| 기존 | 새 번호 | 언급하는 절 |
|---|---|---|
| Figure 8 | Figure 12 | 6.1 |
| Figure 9 | Figure 13 | 6.2 |
| Figure 10 | Figure 14 | 6.5 |
| Figure 11 | Figure 15 | 6.5.1 (2곳) |
| Figure 12 | Figure 16 | 6.5.2 |
| Figure 13 | Figure 17 | 6.5.3 |
| Figure 14 | Figure 18 | 6.6 |
| Figure 15 | Figure 19 | 6.7 |
| Figure 16 | Figure 20 | 6.7.1 |
| Figure 17 | Figure 21 | 6.8 |
| Figure 18 | Figure 22 | Appendix A (2곳) |
| Figure 19 | Figure 23 | Appendix A |
| Figure 20 | Figure 24 | Appendix A |
| Table 4 | Table 7 | 4.1 (2곳), 4.2 |
| Table 5 | Table 8 | 5.2 (2곳) |
| Table 6 | Table 9 | 6.4 (2곳) |
| Table 7 | Table 10 | 6.5 (2곳) |
| Table 8 | Table 11 | 6.6 (2곳) |
| Table 9 | Table 12 | 6.7 |
| Table 10 | Table 13 | 6.8 (3곳) |
| Table 11 | Table 14 | 7.1, 7.2 |

뒤 번호부터(Figure 20 → 24, Table 11 → 14) 거꾸로 바꾸면 같은 번호가 두 번 바뀌는 일이 없다.

## D. 기존 본문과 맞춰 볼 곳

- 보고서 Table 3의 "Selected 76 · Weighted HGB"(AP 0.826, Precision 0.864, Recall 0.690, F1 0.767)는 이 원고의 기준 모델과 같은 값이다(threshold 0.9477, 오탐 172건, 2~3초 전 273건).
- 보고서 4.2절은 Logistic Regression의 가중치 적용 전후 AP를 0.608 → 0.441로 적었다. 파트 A가 인용한 팀 baseline 저장값은 0.616 → 0.451로 조금 다르다. 이 원고에서는 그 수치를 직접 쓰지 않고 "4.2절의 AP 하락"으로만 가리켰다.
- 보고서 3.2절의 SDC·일반 차량 AP 0.869 / 0.803은 비가중 HGB의 값이고, 3.6절의 0.873 / 0.810은 weighted HGB의 값이다.
