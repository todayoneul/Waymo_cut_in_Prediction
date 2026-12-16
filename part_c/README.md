# 파트 C · Time-Series Model

Waymo 차량 끼어들기 예측 팀 프로젝트에서 **파트 C(시계열 모델)** 가 수행한 실험의 코드와 결과이다. 과거 1초부터 현재까지의 차량 상태를 시간 순서를 유지한 형태로 입력하여 GRU·LSTM·TCN의 성능을 비교하고, 학습 횟수와 양성 가중치, 은닉층 크기의 조정이 예측 성능에 도움이 되는지를 확인하였다.

- 팀 저장소: <https://github.com/todayoneul/Waymo_cut_in_Prediction>
- 작업 브랜치: `feature/cpart-sequence`
- 학습 코드: `part_c/train_part_c.py`, `part_c/train_part_c_final.py`
- 실험 결과: `part_c/results/`
- 최종 보고서: [docs/report_part_c.md](docs/report_part_c.md)
- 그래프: [figures/](figures/)

## 결과 요약

입력은 두 차량의 과거 1초부터 현재까지의 11개 프레임이며, 기준 차량의 길이와 너비를 제외한 (11, 12) 형태이다. 교차검증은 `GroupKFold(n_splits=5)`(그룹 `segment_id`)를 사용하였다. Train 117,502건(양성 1,585건), Validation 29,274건(양성 402건)이다.

| 모델 | Epoch | Hidden | Positive Weight | Train Mean AP | Train Pooled AP | Validation AP |
|---|---:|---:|---|---:|---:|---:|
| C0 · GRU | 10 | 32 | Balanced | 0.4232 | 0.4107 | — |
| C1 · LSTM | 10 | 32 | Balanced | 0.4343 | 0.4266 | — |
| C2 · TCN | 10 | 32 | Balanced | 0.5499 | 0.5437 | — |
| C3 · TCN, Epoch 증가 | 30 | 32 | Balanced | 0.6105 | 0.5962 | — |
| C4 · TCN, Hidden 증가 | 30 | 64 | Balanced | 0.6005 | 0.5933 | — |
| **C5 · TCN, 양성 가중치 조정** | 30 | 32 | 20 | **0.6340** | **0.6268** | **0.7025** |

Mean AP는 5개 fold의 AP 평균이며, Pooled AP는 각 fold의 holdout 예측을 전체 Train 표본에 대해 합친 OOF(Out-of-Fold) 점수로 계산한 AP이다. 표의 —는 해당 설정의 Validation 평가를 수행하지 않았음을 뜻한다.

- C0~C2는 동일한 주요 학습 조건에서 모델 구조를 변경한 실험이다. TCN이 GRU와 LSTM보다 높은 AP를 기록하였다.
- C3은 기본 TCN의 학습 횟수를 10회에서 30회로 증가시킨 실험이다. Pooled AP가 0.5437에서 0.5962로 증가하였다.
- C4는 C3에서 은닉층의 크기를 32에서 64로 증가시킨 실험이다. 최종 학습 손실은 감소하였으나 Pooled AP는 소폭 감소하였다.
- C5는 C3에서 양성 가중치를 Balanced 방식에서 20으로 변경한 실험이다. Pooled AP는 0.6268로 증가하였으며, 고정 임계값 0.5에서 Pooled F1도 0.2408에서 0.4292로 증가하였다. Precision은 0.1396에서 0.2950으로 증가하고 Recall은 0.8757에서 0.7874로 감소하였다.
- **최종 모델은 C5이며, 전체 Train 데이터로 재학습한 결과 Validation AP는 0.7025이다. Train OOF에서 선정한 임계값 0.8814에서 Validation F1은 0.6609이다.**
- 위 교차검증 결과는 후보 모델 및 학습 설정의 선정에 사용하였다. 별도의 nested cross-validation은 수행하지 않았다.
- **Test는 아직 평가하지 않았다.**

## 입력 및 모델 구조

원본 `X_sequence`의 표본별 형태는 (11, 2, 7)이며, 각 차량의 위치, 속도, 방향 및 차량 크기를 포함한다. 기준 차량의 길이와 너비를 제외하고 두 차량의 정보를 결합하여 (11, 12) 형태의 입력을 구성하였다.

| 차량 | 입력 정보 | Feature 수 |
|---|---|---:|
| 기준 차량 | x, y, vx, vy, yaw | 5 |
| 상대 차량 | x, y, vx, vy, yaw, length, width | 7 |
| 합계 | 11개 시점 각각의 차량 상태 | 12 |

지도 정보 및 주변 차량 정보는 사용하지 않았다.

| 모델 | 구조 |
|---|---|
| GRU | 갱신 게이트와 리셋 게이트를 통해 과거 은닉 상태를 갱신하는 단일 순환 계층. 마지막 시점의 은닉 상태를 이용한 이진 분류 |
| LSTM | 입력·망각·출력 게이트와 셀 상태를 이용하여 시계열 정보를 유지하는 단일 순환 계층. 마지막 시점의 은닉 상태를 이용한 이진 분류 |
| TCN | Dilation 1, 2, 4의 causal convolution과 residual connection으로 여러 시간 범위의 특징을 추출하고 마지막 시점의 출력을 이용한 이진 분류 |

각 교차검증 fold의 정규화에 사용되는 평균과 표준편차는 해당 학습 fold에서만 계산하였다. 최종 모델의 정규화 통계량은 전체 Train 데이터에서 계산하였다.

클래스 불균형에 대응하기 위해 `BCEWithLogitsLoss`에 양성 가중치를 적용하였다. Balanced 설정은 각 학습 fold의 음성 표본 수를 양성 표본 수로 나눈 값을 사용한다. 모든 모델은 AdamW를 이용하여 학습하였다.

## 최종 모델 설정

| 항목 | 설정 |
|---|---|
| Model | TCN |
| Input Shape | (11, 12) |
| Hidden Size | 32 |
| Kernel Size | 3 |
| Dilation | 1, 2, 4 |
| Epoch | 30 |
| Batch Size | 512 |
| Learning Rate | 0.001 |
| Positive Weight | 20 |
| Optimizer | AdamW |
| Weight Decay | 0.0001 |
| Dropout | 0.1 |
| Gradient Clipping | 5.0 |
| Random Seed | 1729 |

## 최종 평가 · Train OOF 임계값

최종 후보 C5의 5-fold 교차검증을 동일한 설정으로 재실행하여 모든 Train 표본의 OOF 점수를 저장하였다. 기존 pooled AP 0.6267881441을 오차 없이 재현하였으며, 저장된 전체 Train 학습 모델을 불러와 기존 Validation AP 0.7024756119도 오차 없이 재현하였다. 전체 Train 모델을 추가로 학습하지 않았다.

팀의 공통 평가 방식에 따라 pooled Train OOF에서 F1을 최대화하는 임계값 **0.8814202547**을 선정하고, 이를 Validation에 그대로 적용하였다. 동일한 최대 F1이 여러 임계값에서 나오는 경우 더 높은 임계값을 선택하였다.

| 평가 지표 | Train OOF (0.5) | Train OOF (선정 임계값) | Validation (0.5) | Validation (선정 임계값) |
|---|---:|---:|---:|---:|
| Threshold | 0.5000 | 0.8814 | 0.5000 | 0.8814 |
| Average Precision | 0.6268 | 0.6268 | 0.7025 | 0.7025 |
| ROC-AUC | 0.9672 | 0.9672 | 0.9755 | 0.9755 |
| Precision | 0.2950 | 0.6527 | 0.2708 | 0.6553 |
| Recall | 0.7874 | 0.5691 | 0.8682 | 0.6667 |
| F1 | 0.4292 | 0.6080 | 0.4128 | 0.6609 |
| TP | 1,248 | 902 | 349 | 268 |
| FP | 2,982 | 480 | 940 | 141 |
| FN | 337 | 683 | 53 | 134 |
| TN | 112,935 | 115,437 | 27,932 | 28,731 |

Validation 오탐은 940건에서 141건으로 85% 감소하였고 Recall은 0.8682에서 0.6667로 감소하였다. AP는 점수 순위에 기반하므로 임계값 변경 전후 동일하다. Train OOF F1은 해당 OOF 점수에서 임계값을 최적화한 개발 지표이다.

초기 실험에서는 Validation 자체에서 F1을 최대화한 임계값 0.9357에서 F1 0.6648(Precision 0.7386, Recall 0.6045)을 기록하였다. 이는 임계값을 선정한 데이터에서 측정한 참고값이며 팀 통합 보고서에는 Train OOF 기반 수치를 사용한다. Validation을 이전에 확인한 적이 있으므로 완전히 독립적인 Test 결과와 구분한다. 별도의 확률 보정은 수행하지 않았다.

최종 전체 Train 학습 및 초기 Validation 평가에는 CPU에서 약 204초가 소요되었으며, 학습 손실은 0.44827에서 0.17353으로 감소하였다. Epoch별 Validation 손실은 기록하지 않았으므로 학습 손실만으로 과적합 여부를 판단할 수 없다.

상세 결과: [threshold_summary.json](results/analysis/threshold_summary.json), [공식 Validation 평가](results/analysis/validation_summary.json), [초기 Validation 평가](results/final_tcn/validation_summary.json), [학습 기록](results/final_tcn/training_history.json).

![임계값 비교](figures/06_threshold_comparison.png)

## 진입 시간별 Recall

Train OOF에서 선정한 임계값을 두 분할에 동일하게 적용하였다. `lead_time_s`를 10 Hz 관측 간격에 맞춰 0.1초 단위로 반올림한 뒤 구간을 구분하였다. 유효한 진입 시간이 없는 Train 양성 1건은 구간 분석에서만 제외하였다.

| 끼어들기까지 남은 시간 | Train OOF 검출 / 양성 | Train Recall | Validation 검출 / 양성 | Validation Recall |
|---|---:|---:|---:|---:|
| (0, 1]초 | 244/336 | 72.62% | 94/118 | 79.66% |
| (1, 2]초 | 426/605 | 70.41% | 109/131 | 83.21% |
| (2, 3]초 | 232/643 | 36.08% | 65/153 | 42.48% |

2~3초 전 구간에서 탐지율이 낮아지는 경향을 확인하였다. 두 차량의 운동 상태만으로 조기 의도를 파악하기 어려울 가능성이 있으나 원인을 직접 검증한 것은 아니다.

![진입 시간별 Recall](figures/05_lead_time_recall.png)

상세 결과: [lead_time_recall.csv](results/analysis/lead_time_recall.csv). 모델 비교, 학습 손실, PR Curve 등 전체 그림과 해석은 [최종 보고서](docs/report_part_c.md)에 정리하였다.

## 파일

| 경로 | 내용 |
|---|---|
| [train_part_c.py](train_part_c.py) | GRU·LSTM·TCN 구현 및 5-fold 교차검증 |
| [train_part_c_final.py](train_part_c_final.py) | 최종 TCN 학습, Validation 평가 및 모델 저장 |
| [gru_cv_summary.json](results/gru_cv_summary.json) | GRU 교차검증 요약 |
| [lstm_cv_summary.json](results/lstm_cv_summary.json) | LSTM 교차검증 요약 |
| [tcn_cv_summary.json](results/tcn_cv_summary.json) | 기본 TCN 교차검증 요약 |
| `*_cv_folds.csv` | 모델별 fold 단위 평가 결과 |
| [tcn_epoch30/](results/tcn_epoch30/) | Epoch 증가 실험 결과 |
| [tcn_epoch30_hidden64/](results/tcn_epoch30_hidden64/) | Hidden Size 증가 실험 결과 |
| [tcn_epoch30_weight20/](results/tcn_epoch30_weight20/) | 양성 가중치 조정 실험 결과 |
| [final_tcn/](results/final_tcn/) | 최종 모델의 초기 Validation 평가 및 학습 기록 |
| [analyze_part_c.py](analyze_part_c.py) | OOF 재현, Train OOF 임계값 선정 및 진입 시간별 평가 |
| [report_figures.py](report_figures.py) | 저장된 예측값 검증, A파트 fold 검증 및 그래프 생성 |
| [analysis/](results/analysis/) | 공식 임계값, 평가 지표, 진입 시간별 Recall 및 fold 검증 기록 |
| [figures/](figures/) | 보고서용 그래프 6종 |
| [docs/report_part_c.md](docs/report_part_c.md) | 최종 실험 보고서 |
| [requirements.txt](requirements.txt) | 실측 라이브러리 버전 |

최종 모델 checkpoint는 `data/part_c_checkpoints/tcn_model.pt`, 표본별 OOF 및 Validation 예측값은 `data/part_c_analysis/`에 보관한다. 둘 다 Git에 포함하지 않는다. checkpoint에 저장된 임계값은 초기 Validation 기준이므로 공식 평가에는 `results/analysis/threshold_summary.json`의 Train OOF 임계값을 사용한다.

## 실행

프로젝트 루트에서 실행한다. 실측 환경은 Windows, Intel Core i7-1065G7, RAM 16GB급, Python 3.12(64-bit), PyTorch 2.15.0+cpu이다. 모든 실험은 CPU에서 수행하였다.

데이터셋은 `data/dataset/`에 위치해야 한다. 데이터 로더 및 평가 함수는 팀 저장소의 `src.dataset`을 사용한다.

가상환경 구성(Windows PowerShell, 새 환경을 만드는 경우):

```powershell
uv venv --python cpython-3.12-windows-x86_64-none .venv
uv pip install --python .\.venv\Scripts\python.exe -r part_c/requirements.txt
```

실행 환경 점검:

```powershell
.\.venv\Scripts\python.exe -c "import sys, torch, numpy, sklearn; print('Python:', sys.version); print('PyTorch:', torch.__version__); print('NumPy:', numpy.__version__); print('scikit-learn:', sklearn.__version__)"
.\.venv\Scripts\python.exe part_c/train_part_c.py --model all --smoke --device cpu
```

기본 모델 비교:

```powershell
.\.venv\Scripts\python.exe part_c/train_part_c.py --model all --epochs 10 --device cpu --output-dir part_c/results/reproduce/base
```

TCN 추가 실험:

```powershell
.\.venv\Scripts\python.exe part_c/train_part_c.py --model tcn --epochs 30 --device cpu --output-dir part_c/results/reproduce/epoch30
.\.venv\Scripts\python.exe part_c/train_part_c.py --model tcn --epochs 30 --hidden 64 --device cpu --output-dir part_c/results/reproduce/hidden64
.\.venv\Scripts\python.exe part_c/train_part_c.py --model tcn --epochs 30 --pos-weight 20 --device cpu --output-dir part_c/results/reproduce/weight20
```

최종 모델 학습 및 평가:

```powershell
.\.venv\Scripts\python.exe part_c/train_part_c_final.py --smoke --device cpu
.\.venv\Scripts\python.exe part_c/train_part_c_final.py --device cpu --output-dir part_c/results/reproduce/final
```

기존 결과를 덮어쓰지 않도록 실행할 때마다 새로운 출력 경로를 사용한다. 최종 학습의 checkpoint는 해당 출력 경로에 생성되며 Git에 추가하지 않는다.

추가 분석 재현(기존 checkpoint를 사용하는 경우):

```powershell
.\.venv\Scripts\python.exe part_c/analyze_part_c.py --smoke
.\.venv\Scripts\python.exe part_c/analyze_part_c.py --output-dir part_c/results/reproduce/analysis --private-dir data/part_c_analysis_reproduce
```

기본 checkpoint 경로는 `data/part_c_checkpoints/tcn_model.pt`이며, 다른 경로에 있는 경우 `--checkpoint`로 지정한다. 분석 코드는 비어 있지 않은 출력 폴더에 덮어쓰지 않는다. 이미 완료한 분석은 다시 실행할 필요가 없다.

그래프 생성 및 검증(기존 기본 경로에 분석 결과와 표본별 예측값이 모두 있는 경우):

```powershell
.\.venv\Scripts\python.exe part_c/report_figures.py
```

그래프 코드는 `results/analysis/`와 `data/part_c_analysis/`의 결과를 읽는다. 위 재현 예시처럼 다른 출력 경로를 사용했다면 해당 경로에 맞춰 그래프 코드의 입력 경로를 조정해야 한다. Git에 포함된 집계 결과 및 PNG는 재학습 없이 열람할 수 있다.

## 재현할 때 확인할 것

- 결과는 2026-11-23 구축본(Train 117,502건 · 양성 1,585건)으로 만들었다. 검토 반영 전 구축본에서는 수치가 달라질 수 있다.
- 교차검증은 `segment_id`를 기준으로 수행하였다. A파트의 원래 Train 순서와 `sample_id:fold` 형식으로 계산한 SHA-256이 일치하여 동일한 fold 배정을 확인하였다. [fold_verification.json](results/analysis/fold_verification.json)에 검증 기록을 남겼다. 초기 `threshold_summary.json`의 `not verified`는 분석 당시 기록으로 보존하였다.
- 실측 버전은 PyTorch 2.15.0+cpu, NumPy 2.5.5, scikit-learn 1.10.0, Matplotlib 3.11.2이다. `requirements.txt`에 직접 사용한 라이브러리 버전을 기록하였다. 장비, 하위 의존성, 스레드 수에 따라 재현 결과에 차이가 발생할 수 있다.
- 최종 학습 코드에서는 Test 평가를 수행하지 않는다.
- `dataset_build` 노트북은 공유 데이터셋을 덮어쓸 수 있으므로 실행하지 않는다.
- 원본 데이터셋과 표본별 데이터는 Git에 올리지 않으며 Waymo Dataset License 및 팀의 데이터 공유 방침을 따른다.

## 한계 및 향후 연구

TCN이 비교한 시계열 모델 중 가장 높은 AP를 기록하였다. 여러 시간 범위의 움직임 특징을 추출하는 구조가 이번 문제에 적합했을 가능성이 있으나, 모델별 파라미터 수와 학습 특성이 다르므로 성능 차이의 원인을 특정 구조만으로 단정하기는 어렵다.

시계열 모델은 두 차량의 상태 정보만 사용하므로 지도와 주변 차량 정보를 포함한 모델과의 비교에서 입력 정보의 차이를 고려해야 한다. 또한 Train Pooled AP와 Validation AP는 서로 다른 평가 데이터에서 얻은 값이므로 직접적인 개선율로 해석하지 않는다.

진입 시간별 Recall 및 팀 공통 임계값 분석을 완료하였다. 이번에 비교한 6개 설정에서는 Kinematic 64 HGB보다 TCN의 pooled AP가 낮았다. 입력 정보와 학습 방식의 차이를 고려해야 하며, 향후 운동학적 특성 추가, 지도 및 주변 차량 정보 결합, 조기 구간의 누락 사례 분석 등을 검토할 수 있다. 별도의 nested CV, 반복 seed 실험 및 Test 평가는 수행하지 않았다.
