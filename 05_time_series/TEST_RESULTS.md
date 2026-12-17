# Part C – 최종 TCN 모델 Test 평가 결과

## 1. 평가 방법 및 설정

기존 최종 TCN 모델의 저장된 가중치와 전체 Train 데이터에서 계산한 정규화 정보를 그대로 사용하였다. Train OOF 예측에서 F1을 최대화하는 threshold를 고정하고 Test 데이터에 대해 1회 평가하였다. 추가 학습 및 Test 기반 threshold 조정은 수행하지 않았다.

| 항목 | 설정 |
|---|---|
| Model | TCN |
| Epochs | 30 |
| Hidden Size | 32 |
| Positive Weight | 20 |
| Input Shape | (11, 12) |
| Threshold | 0.8814202547073364 |
| Threshold 선정 기준 | Train OOF F1 최대화 |
| Test 전체 표본 | 24,404 |
| 양성 표본 | 339 |
| 음성 표본 | 24,065 |
| 양성 비율 | 1.3891% |

## 2. 최종 Test 성능

| Metric | Test |
|---|---:|
| AP | 0.672756 |
| ROC-AUC | 0.974370 |
| Precision | 0.609756 |
| Recall | 0.663717 |
| F1 | 0.635593 |

## 3. Confusion Matrix

| 항목 | 표본 수 |
|---|---:|
| TP | 225 |
| FP | 144 |
| FN | 114 |
| TN | 23,921 |

## 4. 진입 시간별 검출 결과

| 진입까지 남은 시간 | 검출 / 전체 양성 | 미검출 | Recall |
|---|---:|---:|---:|
| (0, 1]초 | 55 / 73 | 18 | 75.34% |
| (1, 2]초 | 104 / 133 | 29 | 78.20% |
| (2, 3]초 | 66 / 133 | 67 | 49.62% |
| 전체 | 225 / 339 | 114 | 66.37% |

진입 시간은 0.1초 단위로 반올림하여 위 구간으로 분류하였다. 진입 시간 누락 또는 범위 초과로 제외된 Test 양성 표본은 없다.

## 5. 결과 분석

| Metric | Train OOF | Validation | Test |
|---|---:|---:|---:|
| AP | 0.6268 | 0.7025 | 0.6728 |
| ROC-AUC | 0.9672 | 0.9755 | 0.9744 |
| Precision | 0.6527 | 0.6553 | 0.6098 |
| Recall | 0.5691 | 0.6667 | 0.6637 |
| F1 | 0.6080 | 0.6609 | 0.6356 |

Precision, Recall 및 F1은 동일한 Train OOF 선정 threshold를 기준으로 산출하였다. Train OOF는 교차검증의 holdout 예측을 합친 결과이며, Validation과 Test는 전체 Train으로 학습한 최종 모델의 결과이다. Train OOF F1은 threshold 선정에 사용되었으므로 독립적인 평가 결과는 아니다.

Validation 대비 Test AP는 약 0.0297, F1은 약 0.0253 감소하였으나 Recall은 유사하게 유지되었다. 전체 양성 표본 339건 중 225건을 검출하였다. Train OOF 및 Validation과 마찬가지로 Test에서도 2~3초 전 구간의 Recall이 0~2초 구간보다 낮게 나타났다.

## 6. 평가 검증 및 관련 파일

- 기존 Validation 성능 및 혼동행렬 재현을 통한 체크포인트 검증: PASS
- Test 평가: 1회
- 추가 학습 및 Test 기반 threshold 조정: 없음
- 원본 데이터, TCN 모델 가중치 및 표본별 예측값: GitHub 업로드 제외

아래 링크는 저장소의 `05_time_series/` 폴더에 이 문서를 배치한 경우를 기준으로 한다.

- [Test 평가 코드](evaluate_part_c_test.py)
- [Test 평가 결과 JSON](results/test/test_summary.json)
- [진입 시간별 검출 결과 CSV](results/test/lead_time_recall.csv)
- [Train OOF threshold 선정 결과](results/analysis/threshold_summary.json)
