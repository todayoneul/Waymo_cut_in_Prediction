# 파트 C · Time-Series Model

Waymo 차량 끼어들기 예측 팀 프로젝트에서 **파트 C(시계열 모델)** 가 수행한 실험의 코드와 결과이다. 과거 1초부터 현재까지의 차량 상태를 시간 순서를 유지한 형태로 입력하여 GRU·LSTM·TCN의 성능을 비교하고, 학습 횟수와 양성 가중치, 은닉층 크기의 조정이 예측 성능에 도움이 되는지를 확인하였다.

- 팀 저장소: <https://github.com/todayoneul/Waymo_cut_in_Prediction>
- 작업 브랜치: `feature/cpart-sequence`
- 학습 코드: `scripts/train_part_c.py`, `scripts/train_part_c_final.py`
- 실험 결과: `results/part_c/`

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
- **현재 선정한 모델은 C5이며, 전체 Train 데이터로 재학습한 결과 Validation AP는 0.7025이다.**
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

## Validation 평가

전체 Train 데이터로 최종 TCN을 학습한 후 Validation 데이터에서 평가하였다.

| 평가 지표 | Threshold 0.5 | Validation F1 최대 Threshold |
|---|---:|---:|
| Threshold | 0.5000 | 0.9357 |
| Average Precision | 0.7025 | 0.7025 |
| ROC-AUC | 0.9755 | 0.9755 |
| Precision | 0.2708 | 0.7386 |
| Recall | 0.8682 | 0.6045 |
| F1 | 0.4128 | 0.6648 |
| TP | 349 | 243 |
| FP | 940 | 86 |
| FN | 53 | 159 |
| TN | 27,932 | 28,786 |

Validation에서 F1을 최대화하는 임계값을 탐색한 결과 0.9357이 선택되었다. 임계값을 증가시키면서 오탐은 940건에서 86건으로 감소하였으나 미탐은 53건에서 159건으로 증가하였다. AP는 점수의 순위에 기반하므로 임계값 변경 전후 동일하다.

임계값을 선정한 데이터에서 측정한 F1은 낙관적일 수 있으므로 독립적인 Test 평가 결과와 구분한다. 출력 점수에 대한 별도의 확률 보정은 수행하지 않았다.

최종 학습 및 Validation 평가에 CPU에서 약 204초가 소요되었으며, 학습 손실은 첫 Epoch의 0.44827에서 마지막 Epoch의 0.17353으로 감소하였다. Epoch별 Validation 손실은 기록하지 않았으므로 학습 손실만으로 과적합 여부를 판단할 수 없다.

상세 결과는 [final_tcn/validation_summary.json](final_tcn/validation_summary.json)과 [final_tcn/training_history.json](final_tcn/training_history.json)에 있다.

## 파일

| 경로 | 내용 |
|---|---|
| [scripts/train_part_c.py](../../scripts/train_part_c.py) | GRU·LSTM·TCN 구현 및 5-fold 교차검증 |
| [scripts/train_part_c_final.py](../../scripts/train_part_c_final.py) | 최종 TCN 학습, Validation 평가 및 모델 저장 |
| [gru_cv_summary.json](gru_cv_summary.json) | GRU 교차검증 요약 |
| [lstm_cv_summary.json](lstm_cv_summary.json) | LSTM 교차검증 요약 |
| [tcn_cv_summary.json](tcn_cv_summary.json) | 기본 TCN 교차검증 요약 |
| `*_cv_folds.csv` | 모델별 fold 단위 평가 결과 |
| [tcn_epoch30/](tcn_epoch30/) | Epoch 증가 실험 결과 |
| [tcn_epoch30_hidden64/](tcn_epoch30_hidden64/) | Hidden Size 증가 실험 결과 |
| [tcn_epoch30_weight20/](tcn_epoch30_weight20/) | 양성 가중치 조정 실험 결과 |
| [final_tcn/](final_tcn/) | 최종 모델의 Validation 평가 및 학습 기록 |

최종 학습 시 모델 가중치와 정규화 통계량, 임계값을 담은 `tcn_model.pt`도 생성되지만 현재 Git에는 포함하지 않았다.

## 실행

프로젝트 루트에서 실행한다. 실측 환경은 Windows, Intel Core i7-1065G7, RAM 16GB급, Python 3.12(64-bit), PyTorch 2.15.0+cpu이다. 모든 실험은 CPU에서 수행하였다.

데이터셋은 `data/dataset/`에 위치해야 한다. 데이터 로더 및 평가 함수는 팀 저장소의 `src.dataset`을 사용한다.

가상환경 구성(Windows PowerShell, 새 환경을 만드는 경우):

```powershell
uv venv --python cpython-3.12-windows-x86_64-none .venv
uv pip install --python .\.venv\Scripts\python.exe numpy scikit-learn
uv pip install --python .\.venv\Scripts\python.exe torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

실행 환경 점검:

```powershell
.\.venv\Scripts\python.exe -c "import sys, torch, numpy, sklearn; print('Python:', sys.version); print('PyTorch:', torch.__version__); print('NumPy:', numpy.__version__); print('scikit-learn:', sklearn.__version__)"
.\.venv\Scripts\python.exe scripts/train_part_c.py --model all --smoke --device cpu
```

기본 모델 비교:

```powershell
.\.venv\Scripts\python.exe scripts/train_part_c.py --model all --epochs 10 --device cpu --output-dir results/part_c/reproduce/base
```

TCN 추가 실험:

```powershell
.\.venv\Scripts\python.exe scripts/train_part_c.py --model tcn --epochs 30 --device cpu --output-dir results/part_c/reproduce/epoch30
.\.venv\Scripts\python.exe scripts/train_part_c.py --model tcn --epochs 30 --hidden 64 --device cpu --output-dir results/part_c/reproduce/hidden64
.\.venv\Scripts\python.exe scripts/train_part_c.py --model tcn --epochs 30 --pos-weight 20 --device cpu --output-dir results/part_c/reproduce/weight20
```

최종 모델 학습 및 평가:

```powershell
.\.venv\Scripts\python.exe scripts/train_part_c_final.py --smoke --device cpu
.\.venv\Scripts\python.exe scripts/train_part_c_final.py --device cpu --output-dir results/part_c/reproduce/final
```

기존 결과를 덮어쓰지 않도록 실행할 때마다 새로운 출력 경로를 사용한다.

## 재현할 때 확인할 것

- 결과는 2026-11-23 구축본(Train 117,502건 · 양성 1,585건)으로 만들었다. 검토 반영 전 구축본에서는 수치가 달라질 수 있다.
- 교차검증은 `segment_id`를 기준으로 수행하였다. 다른 파트와의 정확한 fold 배정 일치 여부는 추가 확인이 필요하다.
- NumPy 및 scikit-learn의 실측 세부 버전은 아직 문서에 기록하지 않았다. 위 환경 구성 명령은 실행 환경을 만드는 방법이며 완전한 버전 고정 환경은 아니다. 장비, 라이브러리 버전, 스레드 수에 따라 재현 결과에 차이가 발생할 수 있다.
- 최종 학습 코드에서는 Test 평가를 수행하지 않는다.
- `dataset_build` 노트북은 공유 데이터셋을 덮어쓸 수 있으므로 실행하지 않는다.
- 원본 데이터셋과 표본별 데이터는 Git에 올리지 않으며 Waymo Dataset License 및 팀의 데이터 공유 방침을 따른다.

## 한계 및 추가 분석

TCN이 비교한 시계열 모델 중 가장 높은 AP를 기록하였다. 여러 시간 범위의 움직임 특징을 추출하는 구조가 이번 문제에 적합했을 가능성이 있으나, 모델별 파라미터 수와 학습 특성이 다르므로 성능 차이의 원인을 특정 구조만으로 단정하기는 어렵다.

시계열 모델은 두 차량의 상태 정보만 사용하므로 지도와 주변 차량 정보를 포함한 모델과의 비교에서 입력 정보의 차이를 고려해야 한다. 또한 Train Pooled AP와 Validation AP는 서로 다른 평가 데이터에서 얻은 값이므로 직접적인 개선율로 해석하지 않는다.

향후 진입까지 남은 시간에 따른 Recall 분석과 팀의 공통 평가 기준에 맞춘 임계값 분석을 진행할 예정이다.
