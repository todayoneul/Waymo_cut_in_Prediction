# 파트 B · MLP / DNN

과거 1초의 주행 정보를 바탕으로 옆 차량이 향후 3초 안에 기준차 앞으로 끼어들지 예측했다. 기본 MLP와 잔차 신경망을 비교한 뒤, 기준 차로의 빈 공간과 상대차의 속도 변화를 입력에 추가해 효과를 확인했다.

[보고서 원고](docs/report_part_b.md) · [최종 평가 노트북](notebooks/06_evaluation.ipynb) · [모델 설정과 임계값](results/final_model.json)

## 결과 요약

최종 모델은 **Residual MLP + Gap (83)**이다. Validation AP는 **0.84141**이었다. Train 내부에서 정한 임계값 0.268513을 적용했을 때 실제 끼어들기 402건 중 302건을 검출했고 오탐은 87건이었다. Test는 평가하지 않았다.

| 모델 | Train 5-fold AP | Validation AP | Validation F1 |
|---|---:|---:|---:|
| Baseline MLP (76) | 0.79711 | — | — |
| Residual MLP (76) | 0.79652 | — | — |
| **Residual MLP + Gap (83)** | 0.80163 | **0.84141** | **0.76359** |
| Residual MLP + Gap + Dynamics (87) | 0.80254 | 0.83963 | 0.76238 |

Train AP는 다섯 평가 분할의 예측을 모아 계산한 pooled AP다. Validation에서는 Train에서 추린 두 후보만 비교했다. 파트 B는 11월 20일 구축본을 사용해 파트 A의 11월 23일 구축본과 Train 표본 및 라벨이 다르다.

- **입력 특징**　같은 76개 입력에서는 잔차 모델이 기본 MLP를 앞서지 못했다. 잔차 모델에 진입 공간을 나타내는 특징 7개(Gap)를 더하자 Train AP가 0.00510 올랐다. 종방향 속도 변화 등 4개(Dynamics)를 더했을 때는 0.00091 올랐다.
- **최종 선택**　Validation에서 87개 모델은 83개 모델보다 6건을 더 검출했고 오탐은 11건 늘었다. AP 차이와 2~3초 전 검출률 차이의 주행 구간별 bootstrap 95% 구간에 모두 0이 포함돼 입력이 적은 83개 모델을 선택했다.

### 언제 끼어들기를 놓쳤나

진입까지 1초 이내인 경우에는 118건 중 111건을, 2~3초가 남은 경우에는 153건 중 70건을 검출했다. 최종 모델이 놓친 100건 중 83건이 2~3초 구간에 집중됐다.

![진입까지 남은 시간별 두 후보의 Validation 검출률](figures/06_evaluation.png)

[Train 5-fold 결과](results/stage7_outer.csv) · [Validation 결과](results/stage8_validation.csv) · [정밀도와 재현율 곡선](figures/report/validation_pr.png)

### 관측 시간과 입력 표현의 한계

파트 B의 MLP와 파트 D의 최종 BEV 모델은 모두 **과거 1초를 보고 향후 3초 이내의 끼어들기**를 예측한다. 관측 길이를 바꾼 실험은 하지 않아 1초라는 길이가 조기 미탐에 얼마나 영향을 줬는지는 알 수 없다.

주변 차량의 배치를 표현하는 방식은 다르다. MLP는 현재 시점의 앞뒤 여유 거리와 시간 등을 수치로 요약하고, BEV 모델은 11개 시점의 차량 배치를 격자로 표현한다. BEV가 MLP의 조기 미탐을 얼마나 보완하는지는 같은 데이터 구축본과 분할에서 추가 검출과 오탐을 함께 비교해야 알 수 있다.

## 파일

| 경로 | 내용 |
|---|---|
| [common.py](common.py) | 결과 JSON 읽기, 표 출력, 그림 저장 |
| [mlp/](mlp/) | 입력과 분할, MLP와 잔차 모델, 학습과 평가 |
| [notebooks/source/](notebooks/source/) | `# %%`로 셀을 구분한 노트북 원본 |
| [notebooks/](notebooks/) | 표와 그림을 포함한 실행본 |
| [results/](results/) | 실험별 설정과 집계 결과, 최종 모델 명세 |
| [figures/](figures/) | 노트북에서 저장한 그림 6장과 [보고서용 그림](figures/report/) 5장 |
| [tests/](tests/) | 전처리, 분할, 모델 초기화, 임계값 및 집계 검사 |
| `runs/` | 실행별 가중치, 전처리 통계와 예측값을 저장하는 로컬 폴더 |

## 실험별 노트북

학습과 평가는 [mlp/](mlp/)의 Python 코드로 실행했다. 각 노트북은 원하는 순서로 열어 볼 수 있다.

| 노트북 | 비교한 내용 | 그림 |
|---|---|---|
| [01_baseline](notebooks/01_baseline.ipynb) | 은닉층 하나인 기본 MLP의 5-fold 평가 | [진입 시간대별 검출률](figures/01_baseline.png) |
| [02_architecture](notebooks/02_architecture.ipynb) | 깊이, 활성화 함수, 최적화 알고리즘과 배치 크기 | [초기값별 AP](figures/02_architecture.png) |
| [03_regularization](notebooks/03_regularization.ipynb) | 과적합, 가중치 감쇠, BatchNorm, Dropout 위치·비율과 학습률 | [학습 곡선](figures/report/learning_curve.png) · [분할별 AP](figures/03_regularization.png) |
| [04_imbalance](notebooks/04_imbalance.ipynb) | 클래스별 BCE, 양성 가중치와 반복해서 놓친 39건 | [같은 오탐 수에서의 검출률 변화](figures/04_imbalance.png) |
| [05_feature_engineering](notebooks/05_feature_engineering.ipynb) | 주변 공간, 종방향 움직임, 횡방향 특징 축소 | [입력 조합별 변화](figures/05_feature_engineering.png) |
| [06_evaluation](notebooks/06_evaluation.ipynb) | Train 후보 4개와 Validation 후보 2개 | [Validation 검출률](figures/06_evaluation.png) |

## 실행

macOS에서 Python 3.12.13, PyTorch 2.9.1, NumPy 2.5.5, scikit-learn 1.9.1을 사용했다. 모든 모델은 CPU에서 학습했고 PyTorch 연산 스레드는 1개로 고정했다. GPU는 필요하지 않다.

팀 저장소의 `part_b/`에서 Python 3.12 환경을 준비한다.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
```

### 실험 재현

학습에는 팀 저장소의 `src/`와 `data/dataset/`이 필요하다. 교차검증과 최종 후보 학습은 독립적으로 실행할 수 있다.

| 실험 | 명령 |
|---|---|
| 네 모델의 Train 5-fold 교차검증 | `uv run python -m mlp.outer_cv` |
| 최종 후보 학습(입력 83개, 87개) | `uv run python -m mlp.final_fit` |
| 두 후보의 Validation 평가 | `uv run python -m mlp.final_validation RUN_ID` |

Validation을 재현할 때는 `RUN_ID`를 `final_fit` 마지막 줄의 `frozen` 뒤에 출력된 실행 ID로 바꾼다. 학습 시 Train 내부에서 정한 임계값을 그대로 적용한다.

새 실행의 가중치와 전처리 통계, 예측값은 `runs/<실행 ID>/`에 저장하며 Git에서 제외한다. Test는 팀의 모든 모델을 확정한 뒤 한 번만 평가한다.

### 노트북

`uv run jupyter lab`으로 [노트북](notebooks/)을 연다. 노트북은 제출한 `results/`의 집계값을 읽으므로 새로 학습한 결과가 자동으로 반영되지는 않는다.

## 재현할 때 확인할 것

- 2026년 11월 20일 구축본을 사용했다. Train은 117,508건(양성 1,600건), Validation은 29,274건(양성 402건)이다.
- 팀 저장소나 데이터셋 위치가 다르면 `WAYMO_TEAM_REPO`에 저장소 루트 경로를, `WAYMO_DATA_DIR`에 `inputs.npz`가 있는 폴더 경로를 지정한다.
- 주행 구간(`segment_id`)별로 Train을 나누고 각 fold의 Fit에서 전처리와 학습을 수행했다. Monitor에서 가중치와 임계값을 정하고 Outer에서 평가했다.
