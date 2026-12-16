# Part C. 시계열 모델을 이용한 차량 끼어들기 사전 예측

Waymo Open Motion Dataset 기반 차량 끼어들기 사전 예측 팀 프로젝트 · Part C 실험 결과 (2026-12-16)

## 1. 연구 목적 및 입력 구성

본 실험에서는 과거 1초부터 현재까지의 두 차량의 움직임을 시간 순서대로 입력하여 향후 3초 이내 상대 차량이 기준 차량 앞으로 끼어들지 여부를 예측하였다. Tabular 모델이 구간별 이동량, 변화율 및 요약 통계 등으로 궤적을 표현하는 것과 달리, 시계열 모델은 11개 frame의 관측 순서를 유지한다. GRU, LSTM, TCN을 비교하고 학습 설정에 따른 성능 변화를 확인하였다. 또한 두 차량의 운동을 요약한 Kinematic 64 기반 HGB를 입력 범위가 가까운 비교 대상으로 삼았다.

공통 데이터셋의 `X_sequence`는 표본당 (11, 2, 7) 형태이며, 10 Hz로 관측한 11개 시점의 기준 차량과 상대 차량의 상태를 포함한다. 기준 차량의 크기로 SDC 여부를 간접적으로 식별하는 지름길을 줄이기 위해 기준 차량의 길이와 너비를 제외하였다. 두 차량의 채널을 결합한 최종 입력은 (11, 12)이다.

| 구분 | 입력 변수 | 채널 수 |
|---|---|---:|
| 기준 차량 | x, y, vx, vy, yaw | 5 |
| 상대 차량 | x, y, vx, vy, yaw, length, width | 7 |
| 합계 | 11개 시점의 차량 상태 | 12 |

지도 및 주변 차량 정보는 입력하지 않았다. 미래 궤적과 진입 시점은 입력에 포함하지 않으며, `lead_time_s`는 학습 완료 후 양성 표본의 진입 시간별 검출 성능을 분석할 때만 사용하였다.

## 2. 모델 및 학습 방법

GRU와 LSTM은 단일 순환 계층으로 시계열의 은닉 상태를 갱신하고 마지막 시점의 출력을 dropout 및 선형 계층에 전달한다. TCN은 1차원 causal convolution으로 시간축의 특징을 추출한다. Kernel size 3, dilation 1·2·4인 residual block을 세 개 사용하며, 각 block에는 convolution 한 개와 ReLU, dropout, residual connection을 적용하였다. 첫 block의 채널 수가 다를 때는 1×1 convolution으로 residual 경로를 변환한다. 이 구조의 이론적 receptive field는 1 + (3−1)×(1+2+4) = 15 frame으로, 마지막 시점에서 전체 11개 관측 frame을 활용할 수 있다. 마지막 시점의 특징을 선형 계층에 전달하여 이진 분류 logit을 얻는다.

### 2.1 데이터 분할 및 정규화

2026년 11월 23일 구축본을 사용하였다. Train은 117,502건(양성 1,585건, 1.35%), Validation은 29,274건(양성 402건, 1.37%)이다. Test 24,404건에 대한 모델 평가 및 성능 산출은 수행하지 않았다.

Train에서 `segment_id` 기준 GroupKFold 5-fold 교차검증을 수행하였다. 각 fold에서 나머지 네 fold를 학습에 사용하고 남은 한 fold를 예측하였다. 정규화 평균과 표준편차는 학습 fold의 표본 및 시간축에서만 채널별로 계산하였다. 최종 모델에서는 전체 Train에서 정규화 통계량을 계산하여 Validation에 적용하였다. 모든 Train 표본의 holdout 예측을 합친 OOF(Out-of-Fold) 점수로 pooled AP를 산출하였다. Mean AP는 각 fold AP의 단순 평균으로 구분하였다.

저장된 C파트의 OOF 표본 순서와 fold 번호를 A파트의 해시 계산 방식(`sample_id:fold` + LF, 원래 Train 순서)으로 검증한 결과, A파트 `stage1_comparison.json`의 SHA-256과 일치하였다. 따라서 라이브러리 버전 차이에도 두 파트의 해당 Train fold 배정이 동일함을 확인하였다.

### 2.2 학습 설정 및 평가 지표

| 항목 | 기본 비교 | 최종 TCN |
|---|---|---|
| Epoch | 10 | 30 |
| Hidden size | 32 | 32 |
| Batch size | 512 | 512 |
| Learning rate | 0.001 | 0.001 |
| Positive weight | 학습 fold의 음성/양성 비율 | 20 |
| Optimizer | AdamW | AdamW |
| Weight decay | 0.0001 | 0.0001 |
| Dropout | 0.1 | 0.1 |
| Gradient clipping | 5.0 | 5.0 |
| Seed | 1729 + fold 번호 | CV: 1729 + fold 번호 / 전체 Train: 1729 |

양성 비율이 약 1.35%이므로 모든 표본을 음성으로 분류해도 Accuracy는 약 98.65%이다. 이에 양성의 손실에 가중치를 부여하는 `BCEWithLogitsLoss`로 학습하고, 점수 순위에 기반한 Average Precision(AP)을 주 비교 지표로 사용하였다. Precision, Recall, F1 및 ROC-AUC는 보조 지표로 사용하였다. Sigmoid 출력은 경보 순위 점수로 해석하며, 별도의 확률 보정은 수행하지 않았다.

## 3. 모델 비교 및 학습 설정 조정

| 실험 | 모델 | Epoch | Hidden | Positive weight | Mean AP | Pooled AP | F1 @ 0.5 |
|---|---|---:|---:|---|---:|---:|---:|
| C0 | GRU | 10 | 32 | Balanced | 0.4232 | 0.4107 | 0.1779 |
| C1 | LSTM | 10 | 32 | Balanced | 0.4343 | 0.4266 | 0.1955 |
| C2 | TCN | 10 | 32 | Balanced | 0.5499 | 0.5437 | 0.2131 |
| C3 | TCN | 30 | 32 | Balanced | 0.6105 | 0.5962 | 0.2408 |
| C4 | TCN | 30 | 64 | Balanced | 0.6005 | 0.5933 | 0.2743 |
| **C5** | **TCN** | **30** | **32** | **20** | **0.6340** | **0.6268** | **0.4292** |

표 1. Train 5-fold 비교. F1은 pooled OOF 점수에 임계값 0.5를 적용한 초기 비교용 수치이며, 최종 Train OOF 임계값을 적용한 F1과 구분한다.

![GRU, LSTM, TCN의 pooled AP 비교](../figures/01_model_comparison.png)

그림 1. 동일한 주요 학습 조건(Epoch 10, Hidden 32, Balanced)에서 모델 구조를 비교하였다. TCN의 pooled AP는 0.5437로 GRU(0.4107)와 LSTM(0.4266)보다 높았다.

![TCN 학습 설정 비교](../figures/02_tcn_experiments.png)

그림 2. TCN의 학습 설정별 pooled AP 비교.

TCN의 학습 횟수를 10에서 30으로 증가시키자 pooled AP가 0.5437에서 0.5962로 상승하였다. Hidden size를 32에서 64로 증가시킨 조건에서는 학습 손실이 낮아졌으나 AP는 0.5933으로 소폭 하락하였다. 학습 손실 감소가 평가 성능 개선을 보장하지 않으며, 별도의 검증 손실 곡선이 없어 이를 과적합으로 단정할 수는 없다.

Balanced 가중치(학습 fold별 약 73)를 20으로 낮춘 C5는 pooled AP 0.6268로 비교한 조건 중 가장 높았다. 임계값 0.5에서 Precision은 C3의 0.1396에서 0.2950으로, F1은 0.2408에서 0.4292로 증가하였고 Recall은 0.8757에서 0.7874로 감소하였다. 양성 가중치가 달라지면 점수 척도도 달라질 수 있으므로 고정 임계값에서의 지표 변화와 AP 개선을 구분하여 해석하였다.

최종 후보 C5는 기본 TCN 대비 pooled AP가 0.0831 증가하였다. C5를 전체 Train에서 재학습한 모델의 Validation AP는 0.7025였다. 동일 C5의 OOF 점수를 저장하기 위해 5-fold를 다시 실행하였으며, 기존 pooled AP(0.6267881441)와 Validation checkpoint AP(0.7024756119)를 각각 오차 없이 재현하였다.

![최종 TCN 학습 손실](../figures/03_training_loss.png)

그림 3. 전체 Train으로 학습한 최종 TCN의 weighted BCE 손실. 첫 epoch 0.44827에서 마지막 epoch 0.17353으로 감소하였다. Validation 손실은 기록하지 않았다.

## 4. 최종 평가: Train OOF에서 결정한 경보 기준

팀 공통 평가 방식에 맞추어 pooled Train OOF에서 F1을 최대화하는 임계값 **0.8814202547**을 선정하였다. 동률이면 더 높은 임계값을 선택하였다. 전체 Train으로 학습한 기존 최종 TCN의 Validation 점수에 동일 임계값을 적용하였다. 이 과정에서 Validation 정답을 임계값 선정에 사용하지 않았다.

| 지표 | Train OOF @ 0.5 | Train OOF @ 0.8814 | Validation @ 0.5 | Validation @ 0.8814 |
|---|---:|---:|---:|---:|
| AP | 0.6268 | 0.6268 | 0.7025 | 0.7025 |
| ROC-AUC | 0.9672 | 0.9672 | 0.9755 | 0.9755 |
| Precision | 0.2950 | 0.6527 | 0.2708 | 0.6553 |
| Recall | 0.7874 | 0.5691 | 0.8682 | 0.6667 |
| F1 | 0.4292 | 0.6080 | 0.4128 | 0.6609 |
| TP | 1,248 | 902 | 349 | 268 |
| FP | 2,982 | 480 | 940 | 141 |
| FN | 337 | 683 | 53 | 134 |
| TN | 112,935 | 115,437 | 27,932 | 28,731 |

표 2. 임계값 변경에 따른 성능. 공식 보고서에는 Train OOF에서 선정한 임계값을 적용한 열을 사용한다. 표의 0.8814는 표시용 반올림이며 실제 계산은 전체 정밀도의 값을 사용하였다.

![Train OOF 및 Validation PR curve](../figures/04_pr_curve.png)

그림 4. Precision–Recall curve. 점은 Train OOF에서 정한 임계값의 운용 지점을 나타낸다.

![Validation 임계값 변경 전후 성능](../figures/06_threshold_comparison.png)

그림 5. Validation에서 임계값 0.5와 Train OOF 선정 임계값의 Precision, Recall, F1 비교.

Validation의 오탐은 940건에서 141건으로 85.0% 감소하였으며, F1은 0.4128에서 0.6609로 증가하였다. 반면 미탐은 53건에서 134건으로 증가하였다. 따라서 임계값 선택은 조기 경보의 누락과 오탐 사이의 절충이며, 모든 평가 지표가 동시에 개선된 것은 아니다. 동일 점수의 임계값만 변경하였으므로 AP와 ROC-AUC는 변하지 않는다.

초기 실험에서 Validation 자체로 선정한 임계값 0.9357과 F1 0.6648은 별도의 탐색 기록으로 보존하였다. 이는 공식 비교에 사용하지 않는다. 기존 checkpoint에 저장된 threshold도 초기 Validation 선정값이므로, 공식 결과를 재현할 때는 `results/analysis/threshold_summary.json`의 Train OOF 임계값을 사용해야 한다. 후보 및 임계값 선정에 사용한 Train OOF의 F1은 독립 평가가 아니며, Validation도 개발 중 이미 확인한 자료이다. Test 평가 결과로 해석해서는 안 된다.

## 5. 진입 시간별 검출 성능

양성 표본을 끼어들기까지 남은 시간에 따라 (0,1], (1,2], (2,3]초로 나누었다. 10 Hz 관측의 부동소수점 오차로 인한 경계 분류 차이를 줄이기 위해 `lead_time_s`를 0.1초 단위로 반올림하였다. 유효한 진입 시간 정보가 없는 Train 양성 1건은 시간 구간별 집계에서만 제외하였다. 전체 AP와 F1에는 해당 표본을 포함하였다. 모든 구간에 동일한 Train OOF 임계값 0.8814202547을 적용하였다.

| 진입까지 남은 시간 | Train OOF 검출/양성 | Recall | Validation 검출/양성 | Recall |
|---|---:|---:|---:|---:|
| 0~1초 | 244/336 | 72.62% | 94/118 | 79.66% |
| 1~2초 | 426/605 | 70.41% | 109/131 | 83.21% |
| 2~3초 | 232/643 | 36.08% | 65/153 | 42.48% |
| 전체 (시간 정보 없는 표본 포함) | 902/1,585 | 56.91% | 268/402 | 66.67% |

표 3. 진입 시간 구간별 검출 수 및 Recall.

![진입 시간 구간별 Recall](../figures/05_lead_time_recall.png)

그림 6. Train OOF와 Validation의 진입 시간 구간별 Recall.

2초 이내에 진입하는 양성은 Train OOF에서 약 70~73%, Validation에서 약 80~83%를 검출하였다. 반면 진입 2~3초 전에는 각각 36.08%, 42.48%로 감소하였다. 특히 Validation에서 이 구간의 양성 153건 중 88건을 놓쳤다. 두 차량의 관측 궤적만으로는 진입 의도가 뚜렷해지기 전의 상황을 구분하기 어려울 가능성이 있다. 다만 이번 실험에서는 개별 누락 궤적이나 도로 정보의 추가 효과를 별도로 분석하지 않았으므로 원인을 확정할 수 없다.

## 6. Tabular 기준 모델과의 비교

팀 통합 보고서 초안의 Table 8에 C5 결과를 추가하면 다음과 같다. HGB의 두 행은 해당 초안의 집계값을 인용하였다.

| 입력 및 모델 | Train pooled AP | Train F1 | 0~1초 검출 | 1~2초 검출 | 2~3초 검출 |
|---|---:|---:|---:|---:|---:|
| Kinematic 64 · 비가중 HGB | 0.697 | 0.664 | 247/336 | 444/605 | 240/643 |
| Selected 76 · 비가중 HGB | 0.820 | 0.753 | 311/336 | 524/605 | 323/643 |
| Sequence (11,12) · TCN C5 | 0.627 | 0.608 | 244/336 | 426/605 | 232/643 |

표 4. Tabular 입력과 시계열 입력 비교. F1은 각 모델의 Train 평가에서 적용한 임계값 기준이며, 공통 임계값이나 동일 Precision을 강제한 비교는 아니다.

C5의 pooled AP는 운동 정보를 요약한 Kinematic 64 HGB보다 약 0.070 낮았으며, 2~3초 전 검출도 8건 적었다. 따라서 이번에 비교한 구조 및 학습 설정에서는 시간 순서를 그대로 유지한 입력이 운동학적 요약 변수보다 우수하다는 결과를 얻지 못하였다. Selected 76 HGB와의 AP 차이는 약 0.193이지만, Selected 76에는 차로와 주변 차량 관계 정보도 포함되어 있다. 입력 정보, 모델 구조, 학습 설정의 차이가 동시에 존재하므로 이를 시계열 학습 방식 자체의 한계로 일반화할 수 없다.

## 7. 결론 및 한계

GRU, LSTM, TCN 중 TCN이 가장 높은 AP를 기록하였고, 학습 횟수 증가 및 양성 가중치 조정으로 최종 pooled AP를 0.6268까지 개선하였다. 전체 Train으로 학습한 모델의 Validation AP는 0.7025, Train OOF에서 정한 임계값의 Validation F1은 0.6609였다. 동일한 기준에서 2~3초 전 양성 153건 중 65건을 검출하였다.

이번 실험에서는 수동으로 선정한 6개 설정만 비교하였고 nested CV, 반복 seed 실험, 통계적 유의성 검정, 동일 Precision 하한에서의 모델 비교, 확률 보정 및 stacking은 수행하지 않았다. Train OOF와 Validation의 AP 차이에는 평가 장면 구성 및 학습 표본 규모의 차이 등이 함께 영향을 줄 수 있으므로 직접적인 성능 향상으로 해석하지 않는다. 향후 운동학적 특성의 추가, 지도 및 주변 차량 정보 결합, 조기 구간의 누락 사례 분석 등을 검토할 수 있다. **Test는 평가하지 않았다.**

## 8. 재현 기록 및 산출물

실험 환경: Windows, Intel Core i7-1065G7 CPU, RAM 16GB급, Python 3.12(64-bit), PyTorch 2.15.0+cpu, NumPy 2.5.5, scikit-learn 1.10.0. CPU에서 실행하였다.

- [train_part_c.py](../train_part_c.py): 모델 구현 및 GroupKFold 학습
- [train_part_c_final.py](../train_part_c_final.py): 전체 Train 최종 학습 및 초기 Validation 평가
- [analyze_part_c.py](../analyze_part_c.py): 최종 후보 OOF 재현, Train OOF 임계값 선정, Validation 및 진입 시간별 평가
- [report_figures.py](../report_figures.py): 저장된 예측 및 집계값 검증, 그래프 6종 생성
- [threshold_summary.json](../results/analysis/threshold_summary.json): 공식 임계값 및 성능
- [lead_time_recall.csv](../results/analysis/lead_time_recall.csv): 진입 시간별 검출 수
- [fold_verification.json](../results/analysis/fold_verification.json): A파트와 동일한 fold 배정 확인 기록

A파트의 SHA-256: `254c96d3f7748cbd849ba05694f0596d741eb83cc69021ddee5970d4490001d9`. C파트의 별도 fingerprint는 sample_id 정렬 및 TAB 구분 형식을 사용하므로 문자열 자체는 다르다. 초기 `threshold_summary.json`의 `part_a_exact_fold_match`는 `not verified`로 보존되어 있으며, 이후 검증 결과는 `fold_verification.json`에 기록하였다.

표본별 예측값은 `data/part_c_analysis/`, checkpoint는 `data/part_c_checkpoints/tcn_model.pt`에 보관하며 Git에 포함하지 않는다. 공유는 Waymo Dataset License 및 팀 데이터 공유 방침을 따른다. 기존 결과를 보존하고 재현 시 별도 출력 경로를 사용한다.

---

## 통합 보고서 반영용 요약

기존 통합 보고서 5장의 시계열 모델 실험 결과를 본 문서 1~7절로 보완할 수 있다. Table 8에는 표 4의 TCN 행을 추가하고, Table 14의 Time-series model 행은 아래 수치로 채운다. Figure 21(b) 등 Validation 구간별 비교에는 94/118, 109/131, 65/153을 사용한다.

| 모델 | Pooled AP | F1 | 2~3초 검출 (Train OOF) | Val AP | Val F1 |
|---|---:|---:|---:|---:|---:|
| Time-series model (TCN C5) | 0.627 | 0.608 | 232/643 | 0.702 | 0.661 |

Validation: threshold 0.8814202547, Precision 0.6553, Recall 0.6667, TP 268, FP 141, FN 134, TN 28,731. 2~3초 전 Recall 42.48% (65/153). 공식 수치는 Train OOF에서 정한 임계값을 사용하며 Validation 자체에서 임계값을 최적화한 초기 F1 0.6648과 구분한다.
