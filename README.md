# Waymo 차량 끼어들기 예측

옆 차로의 상대 차량이 **앞으로 3초 안에 기준 차량 앞으로 끼어들지**를 과거 1초와 현재 정보만으로 예측한다. 데이터는 Waymo Open Motion Dataset v1.3.1 원본을 Colab에서 내려받지 않고 읽어 만들고, 정답은 미래 3초의 움직임을 보는 규칙으로 붙인 뒤 일부를 사람이 애니메이션으로 검토한다.

## 최종 결과

Validation에서 네 계열을 비교한 뒤, Windows에서 기존 Validation AP와 검출·오탐 수를 재현한 두 모델을 동일한 Test 24,404건에서 각각 한 번 평가했다. Test 점수로 모델이나 임계값을 변경하지 않았다.

| 구분 | 모델 | Validation AP | Test AP | Test F1 | Test 진입 2~3초 전 검출 |
|---|---|---:|---:|---:|---:|
| [A](part_a/README.md) | Boosting ensemble | 0.8842 | 0.8847 | 0.8042 | 80 / 133 |
| [B](part_b/README.md) | Residual MLP + Gap | 0.8414 | 미평가 | — | — |
| [C](part_c/README.md) | TCN | 0.7025 | 미평가 | — | — |
| [D](scripts/bev/) | 결합 BEV | 0.7332 | 0.7236 | 0.7105 | 55 / 133 |

A와 D가 함께 검출한 조기 진입은 47건이었다. A만 33건, D만 8건을 검출했고 45건은 두 모델 모두 놓쳤다. [평가 절차와 환경](Final_evaluation.md) 및 [집계 결과](results/final_evaluation/)에서 임계값, 혼동행렬과 주행 구간 단위 비교를 확인할 수 있다.

### 데이터와 실행 환경

A·C·D는 11월 23일 구축본을 사용했다. Train 320건을 검토해 314건에 사람 판정을 적용하고 보류 6건을 제외했다. 별도의 추가 검토 112건은 label 신뢰성 분석에만 사용했다.

| 분할 | 표본 | 양성 |
|---|---:|---:|
| Train | 117,502 | 1,585 |
| Validation | 29,274 | 402 |
| Test | 24,404 | 339 |

B는 검토 전 11월 20일 구축본의 Train 117,508건을 사용했다. B와 C의 수치는 각 팀원이 기록한 Validation 결과다. A·D 평가에는 [requirements-eval.txt](requirements-eval.txt)를, B와 C에는 각 폴더의 requirements.txt를 별도 가상환경에서 사용한다.

## 전체 흐름

```text
Waymo 원본 64개 파일 (GCS, 내려받지 않고 읽기)
  └─ dataset_build.ipynb (Colab)
       1. 분할 계획 고정: 원본 파일 번호로 train 40 · validation 12 · test 12
       2. 장면 해석 + Map Matching → 후보 차량 쌍 → 미래 3초 규칙으로 라벨 (1 / 0 / 보류)
       3. 모델 입력: X_basic 8개 · X_sequence 11×2×7 · X_bev 5×48×96
       4. Feature engineering 99개 → train 교차검증으로 feature 선택
       5. 사람 판정 반영 → waymo_dataset.zip (Google Drive)
  └─ dataset_review.ipynb (Colab): 원본 파일 하나씩 배치로 애니메이션 검토, 판정은 Drive에 즉시 저장
  └─ 로컬 (이 폴더): ZIP을 data/dataset/에 풀고 baseline·분석·그림
```

| 노트북 | 하는 일 |
|---|---|
| [dataset_build.ipynb](https://colab.research.google.com/drive/1690KK8uss6rPZL9GmYPZOO7XTMK-d9ZM) | 원본 처리부터 ZIP까지. 끊기면 다시 **모두 실행**하면 처리한 파일은 건너뛴다 |
| [dataset_review.ipynb](https://colab.research.google.com/drive/1ThjYG8R907jxM7XgZNT7ZMgmSPyRjGRa) | 배치 검토. 검토자마다 이름표를 정하고, 버튼을 누를 때마다 판정 1건이 저장된다 |

## 초기 데이터셋 (11월 20일 구축본, Part B 및 초기 실험)

아래 표와 기본 ML 결과는 사람 판정을 반영하기 전 기록이다. 최종 비교에는 위 표의 모델별 구축본을 적용했다.

| 분할 | 원본 파일 | 표본 | 양성 | 비고 |
|---|---:|---:|---:|---|
| train | 40개 (00000~00039) | 117,508 | 1,600 (1.36%) | 클래스 가중치 기준값 72.44 |
| validation | 12개 (00900~00911) | 29,274 | 초기 분석에서 제외 | train과 같은 주행 구간 6,961건·같은 입력 124건 제외 |
| test | 12개 (00950~00961) | 24,404 | 초기 분석에서 제외 | 앞 분할과 같은 주행 구간 10,751건·같은 입력 218건 제외 |

- 원본 장면 31,371개 → 같은 주행 구간 26,986개로 묶음(장면 2개 이상인 구간 3,885개, 두 분할에 걸친 구간 2,237개)
- 같은 분할 안에서 입력이 완전히 같은 표본 2,487건을 제외해 분할 내부 중복 0건
- 양성은 같은 끼어들기에서 진입 직전 가장 가까운 기준 차량을 고르고, 그 차량의 기준 시점 중 하나를 고정 해시로 고르게 뽑는다. train 양성의 진입까지 남은 시간은 0~1초 344건(21.5%) · 1~2초 611건(38.2%) · 2~3초 645건(40.3%)
- Waymo 차량은 길이 5.29 m로 항상 같아서 기준 차량 길이를 보고 Waymo 차량을 알아보는 지름길이 생긴다. engineering feature에서는 기준 차량 길이를 빼고 차량 간격 계산에 표준 크기(4.7 m × 2.0 m)를 쓴다. `X_sequence`의 기준 차량 길이·너비(채널 5·6)는 원본 값 그대로이므로 시계열 모델에서는 이 두 채널을 빼고 쓴다
- 방향 각도는 ±π 경계에서 튀지 않게 이어 붙인 뒤 feature를 계산한다
- Feature: engineering 99개(움직임 64 + 도로·주변 차량 35) → 상관 필터 81개 → train 교차검증으로 고른 **76개**(`feature_names.json`의 `selected_engineered`)
- train 주행 구간 5-fold 교차검증 AP: 99개 0.824 · 상관 필터 81개 0.826 · 선택 76개 0.826
- 사람 검토 배치 64개(512건: train 320 · validation 96 · test 96), 이 구축 시점에는 판정 반영 전
- 원본 ZIP: Google Drive `waymo_dataset/waymo_dataset.zip` (200 MB), 로컬 `data/waymo_dataset.zip`

## 초기 ML 베이스라인 (train 주행 구간 5-fold 교차검증)

`scripts/train_baseline.py`의 `MODE = "train_cv"` 결과다. validation·test는 쓰지 않았다. F1은 같은 교차검증 예측에서 F1이 가장 높은 임계값을 고른 값이라 실제보다 약간 높게 나온다.

| 모델 | 기본 8개 | 움직임 64개 | 선택 76개 | 전체 99개 |
|---|---:|---:|---:|---:|
| 로지스틱 회귀 | AP 0.067 · F1 0.152 | 0.414 · 0.492 | 0.608 · 0.629 | 0.613 · 0.630 |
| 랜덤 포레스트 | 0.495 · 0.509 | 0.680 · 0.640 | 0.778 · 0.721 | 0.777 · 0.714 |
| 트리 부스팅 | 0.510 · 0.520 | 0.696 · 0.657 | 0.826 · 0.763 | 0.824 · 0.758 |
| 트리 부스팅 (클래스 가중치) | 0.506 · 0.517 | 0.707 · 0.665 | **0.828 · 0.768** | 0.827 · 0.770 |

- 양성 비율 기준선 AP는 0.014다
- 클래스 가중치 트리 부스팅 · 전체 99개의 진입까지 남은 시간별 재현율은 0~1초 91.3%(314/344) · 1~2초 85.3%(521/611) · 2~3초 45.1%(291/645)
- 같은 모델의 기준 차량 종류별 AP는 Waymo 차량 0.876 · 일반 차량 0.811이다. 기준 차량 길이를 빼도 앞차 간격 등에서 차이가 남으므로 두 값을 함께 보고한다

## 지키는 원칙

1. **분할은 데이터를 읽기 전에 원본 파일 번호로 정했다.** 같은 파일의 장면은 한 분할에만 들어가고, 원본 파일이 달라도 같은 주행 구간(Waymo 차량 위치가 겹치는 장면)은 앞 분할에만 남긴다. 교차검증도 주행 구간(`segment_id`) 단위로 나눈다.
2. Feature 선택과 교차검증에는 Train만 사용했다. Validation은 후보 비교에 사용했다.
3. 최종 평가에서는 A와 C의 Train OOF, B와 D의 Train monitor에서 고른 임계값을 사용했다. Test는 A와 D에 한정했다. 기존 baseline의 final_test 모드는 최종 보고서의 평가 절차에 포함되지 않는다.

## 데이터셋 파일 (`data/dataset/`)

| 파일 | 내용 |
|---|---|
| `labels.csv` | sample_id, split, label, label_source(rule/human), review_status |
| `samples.csv` | 원본 파일, 장면·차량 번호, 기준 시점, 미래 정보(입력 금지) |
| `inputs.npz` | sample_id, X_basic, X_sequence, X_bev_packed, X_engineered — labels.csv와 같은 순서 |
| `features_basic.csv` | 기본 숫자 8개를 표로 본 것 |
| `feature_names.json` | 입력별 이름, engineering 99개(움직임·도로 목록 포함), train 기준 선택 목록 |
| `feature_selection.json` | 선택 근거 (결측·상관 필터, 주행 구간 단위 교차검증 순열 중요도) |
| `dataset_info.json`, `split_plan.json` | 표본 수, 처리 통계, 라벨 규칙, 분할 계획 |
| `excluded.csv`, `review_queue.csv` | 제외한 표본과 이유, 사람 검토 배치 |

## 폴더 구조

```text
data/                   GitHub에 올리지 않는다. 데이터셋은 Drive에서 받는다
  dataset/              Colab에서 받은 waymo_dataset.zip을 푼 폴더
  reviews/              검토 Colab에서 내려받은 판정 CSV (로컬 반영용)
  raw_samples/          로컬 확인·그림용 Waymo 원본 장면 7개
  predictions/          train_baseline.py가 저장하는 train CV 예측값 (결과 그림용)
notebooks/
  dataset_build.ipynb   데이터셋 만들기 (GitHub에 없음, Drive의 Colab과 같음)
  dataset_review.ipynb  배치 검토 (GitHub에 없음, Drive의 Colab과 같음)
  source/               두 노트북의 원본 (# %% 셀 구분 .py). 수정은 여기서 하고 build_notebooks.py로 변환
src/
  paths.py              데이터·결과·그림 폴더 경로
  dataset.py            데이터셋 읽기·정합성 검사·평가 지표·분할 내부 중복 확인
  features.py           engineering feature 99개 (노트북도 이 파일의 수식을 그대로 사용)
  models.py             트리 부스팅 설정 후보, 주행 구간 단위 bootstrap
  raw_scenario.py       Waymo 원본 읽기와 좌표 변환
  bev_sequence.py       과거 1초 BEV ZIP 만들기·읽기 (build_bev Colab과 로컬 검사가 함께 사용)
  plots/                그림 공통 스타일(style), 도로 장면(scene), 구축 과정(pipeline), 데이터 분석(analysis), 성능(results)
scripts/
  bev/                  Part D BEV 학습·평가 도구 (아래 Part D · BEV 학습과 기록)
  check_bev_sequence.py BEV ZIP 하나를 표와 대조하고 양성·음성 비교 GIF 저장
  train_baseline.py     로지스틱 회귀·랜덤 포레스트·트리 부스팅 × 기본 8개·움직임 64개·선택 76개·전체 99개
  plot_results.py       train CV 결과 그림 4장 → figures/model_results/ (train_baseline.py 다음에 실행)
  analyze_data.py       train만으로 라벨 구성, feature 분포·상관·선택, PCA 비교 그림 5장 → figures/data_analysis/
  plot_pipeline.py      원본 장면 → 학습 표본 구축 과정 그림 9장 → figures/data_pipeline/
  apply_reviews.py      data/reviews/의 판정 CSV를 data/waymo_dataset.zip 기준으로 data/dataset/에 다시 반영
  build_notebooks.py    notebooks/source/*.py → .ipynb
  check_notebook_locally.py  raw_samples로 데이터셋 노트북을 로컬에서 끝까지 실행
results/, figures/      스크립트 결과
part_a/                 Part A 전통 ML 실험: 코드·노트북·결과·그림·기록을 한 폴더에 둔다 (아래 Part A · Tabular boosting)
```

## 실행

프로젝트 폴더에서 실행한다. 설정은 각 스크립트 위쪽의 상수로 바꾼다.

```bash
uv run --python 3.12 scripts/train_baseline.py
uv run --python 3.12 scripts/plot_results.py
uv run --python 3.12 scripts/analyze_data.py
uv run --python 3.12 scripts/plot_pipeline.py
uv run --python 3.12 scripts/apply_reviews.py      # 판정 CSV를 data/reviews/에 넣은 뒤
```

## 팀원 시작하기

코드는 GitHub, 데이터셋과 Colab 노트북은 Google Drive의 `waymo_dataset` 폴더로 나눠 공유한다. `data/` 폴더와 `.ipynb` 파일은 GitHub에 올리지 않는다.

1. Colab에서 쓸 Google 계정으로 [Waymo Open Dataset](https://waymo.com/open/)에 이용 등록을 한다. 검토 노트북이 Waymo 원본을 직접 읽기 때문에 필요하다.
2. 공유받은 Drive `waymo_dataset` 폴더를 **내 드라이브에 바로가기로 추가**한다. 바로가기 이름은 `waymo_dataset` 그대로 둔다.
3. 파이썬 실행 도구 [uv](https://docs.astral.sh/uv/getting-started/installation/)를 설치한다. 필요한 라이브러리는 스크립트를 처음 실행할 때 자동으로 설치된다.
4. 이 저장소를 내려받고, Drive의 `waymo_dataset.zip`을 `data/waymo_dataset.zip`에 둔 뒤 `data/dataset/`에 푼다. 압축을 풀면 `data/dataset/` 바로 아래에 `labels.csv`, `inputs.npz` 등 파일 11개가 보여야 한다.
5. 베이스라인을 실행해 준비가 됐는지 확인한다. 첫 줄에 `logistic`, `basic_8`, `CV AP 0.067`이 함께 나오면 데이터가 제대로 들어간 것이다. 전체 20개 조합은 시간이 걸리므로 확인만 할 때는 여기서 멈춰도 된다.

```bash
git clone https://github.com/todayoneul/Waymo_cut_in_Prediction.git
cd Waymo_cut_in_Prediction
mkdir -p data/dataset
cp ~/Downloads/waymo_dataset.zip data/                 # Drive에서 받은 ZIP 위치에 맞게 바꾼다
unzip data/waymo_dataset.zip -d data/dataset
uv run --python 3.12 scripts/train_baseline.py
```

6. 검토는 `dataset_review.ipynb`만 쓴다. 1번 준비 셀의 `REVIEWER_ID`에 내 이름표를 넣어야 실행된다. `dataset_build.ipynb`는 공유 데이터셋을 새로 만들어 덮어쓰므로 정해진 담당자만 실행한다.

## 사람 검토

1. 팀원은 공유받은 Drive의 `waymo_dataset` 폴더를 **내 드라이브에 바로가기로 추가**하고 `dataset_review.ipynb`를 연다.
2. `REVIEWER_ID`를 각자 다르게 정하고, `MY_BATCHES`에 맡은 배치 번호 범위(예: `10-19`)를 적은 뒤 모두 실행한다. 배치 하나는 원본 파일 하나에서 자동 양성·음성을 무작위로 최대 4건씩 뽑은 8건이다.
3. 판정은 `waymo_dataset/reviews/votes/<검토자>/`에 바로 저장된다. 의견이 갈리거나 보류인 표본은 데이터셋에서 빠진다.
4. 반영은 `dataset_build.ipynb`를 다시 모두 실행하거나, 판정 CSV를 내려받아 `scripts/apply_reviews.py`를 실행한다.

## 데이터 공유

`data/`의 파일은 Waymo Dataset License(비상업적 이용)를 따른다. Waymo 이용 약관에 동의하고 등록한 팀원과만 공유한다.

### Part A · Tabular boosting

선택 76개 feature와 baseline과 같은 주행 구간 5-fold에서 XGBoost·LightGBM을 HistGradientBoosting과 비교하고, 라이브러리별 hyperparameter를 탐색한 뒤 Validation에서 최종 모델을 정했다. **최종 모델은 탐색한 세 부스팅 모델의 logit 평균(E_boost3)이며 Validation AP는 0.885다(같은 설정의 baseline 0.861).** 이 표는 macOS의 초기 기록이다. Windows 재현 결과와 Test 평가는 상단 표에 정리했다. 코드, 실행한 노트북, 결과, 그림, 실험 계획과 기록은 모두 [part_a/](part_a/README.md)에 있다. 원본은 [sbinml/waymo-cutin](https://github.com/sbinml/waymo-cutin)이다.

| 모델 (선택 76개) | Train 5-fold AP | Validation AP |
|---|---:|---:|
| HGB, 클래스 가중치 (baseline 설정) | 0.826 | 0.861 |
| 탐색한 LightGBM | 0.840 | 0.881 |
| 탐색한 세 부스팅 모델의 logit 평균 | 0.844 | 0.885 |

결과는 사람 검토를 반영한 구축본(train 117,502건 · 양성 1,585건)에서 만들었다. `part_a/`에서 실행한다.

~~~sh
cd part_a
uv venv --python 3.12
uv pip install -r requirements.txt
uv run jupyter lab                   # notebooks/ 의 노트북을 cpu_baselines → tuning → report → validation → extras 순서로 실행
uv run python report_figures.py      # 결과 JSON에서 보고서용 그림을 다시 그린다
~~~

### Part B · Tabular neural network

선택한 76개 변수에 차로 진입 공간을 나타내는 7개 변수를 추가한 Residual MLP를 선정했다. Train monitor에서 정한 임계값 0.268513으로 Validation 양성 402건 중 302건을 검출했고 오탐은 87건이었다. [실험 및 재현 방법](part_b/README.md)과 [모델 설정](part_b/results/final_model.json)을 참조한다.

### Part C · Time-Series Model

과거 1초부터 현재까지의 두 차량 상태를 시간 순서를 유지한 (11, 12) 형태로 입력하여 향후 3초 이내 Cut-in 발생 여부를 예측하였다. 기준 차량의 길이와 너비는 제외하였으며, 지도 및 주변 차량 정보는 사용하지 않았다. 주행 구간(`segment_id`) 기준 5-fold 교차검증에서 GRU·LSTM·TCN을 비교하고, TCN의 학습 횟수, 은닉층 크기 및 양성 가중치를 조정하였다.

| 모델 | 학습 방식 |
|---|---|
| GRU | 갱신·리셋 게이트로 이전 시점의 은닉 상태를 갱신하며 시간 순서에 따른 차량의 움직임을 학습한다. |
| LSTM | 입력·망각·출력 게이트와 셀 상태를 이용하여 이전 시점의 정보를 유지하고 시계열의 의존성을 학습한다. |
| TCN | Causal convolution과 dilation(1, 2, 4)을 이용하여 여러 시간 범위의 움직임 특징을 추출한다. Residual connection을 적용하였다. |

모든 모델은 AdamW와 양성 가중치를 적용한 `BCEWithLogitsLoss`로 학습하였다. 기본 비교는 Epoch 10, Hidden Size 32로 진행했으며, Balanced 양성 가중치는 각 학습 fold의 음성/양성 표본 수 비율을 사용하였다. 정규화 통계량은 각 학습 fold에서만 계산하였다.

| 모델 | Train 5-fold Pooled AP | Validation AP |
|---|---:|---:|
| GRU | 0.4107 | — |
| LSTM | 0.4266 | — |
| TCN | 0.5437 | — |
| TCN · Epoch 30 | 0.5962 | — |
| TCN · Epoch 30, Hidden 64 | 0.5933 | — |
| **TCN · Epoch 30, Weight 20** | **0.6268** | **0.7025** |

기본 비교에서는 TCN이 가장 높은 AP를 기록하였다. 여러 시간 범위의 움직임 변화를 추출하는 방식이 이번 예측 문제에 적합했을 가능성이 있다. TCN의 Epoch를 10에서 30으로 늘리자 Pooled AP가 0.5437에서 0.5962로 증가하였으며, 양성 가중치를 Balanced에서 20으로 낮추자 0.6268까지 증가하였다. 이때 고정 임계값 0.5에서 Pooled F1도 0.2408에서 0.4292로 증가하였으나 Recall은 감소하였다. 반면 Hidden Size를 64로 늘린 실험에서는 AP가 소폭 감소하여 모델 크기 증가에 따른 개선은 확인하지 못했다.

**최종 모델은 Epoch 30, Hidden Size 32, Positive Weight 20을 적용한 TCN이다.** Train pooled AP는 0.6268이며, 전체 Train 데이터로 학습한 모델의 Validation AP는 0.7025이다. 최종 후보의 OOF 재현 및 checkpoint 검증에서 기존 AP가 정확히 재현되었다. Train OOF에서 F1을 최대화한 임계값 0.8814202547을 Validation에 그대로 적용하였다.

| 평가 항목 | Train OOF | Validation |
|---|---:|---:|
| AP | 0.6268 | 0.7025 |
| ROC-AUC | 0.9672 | 0.9755 |
| Precision | 0.6527 | 0.6553 |
| Recall | 0.5691 | 0.6667 |
| F1 | 0.6080 | 0.6609 |
| 2~3초 전 검출 | 232/643 (36.08%) | 65/153 (42.48%) |

Validation 오탐은 임계값 0.5에서 940건, Train OOF 임계값에서 141건으로 감소하였다. 초기 Validation 자체에서 최적화한 F1 0.6648은 참고값이며 위 표에는 팀 공통 기준의 결과를 사용하였다. 2~3초 전 구간에서 Recall이 낮아지는 경향을 확인하였다. **Test는 평가하지 않았다.**

결과는 사람 검토를 반영한 구축본(Train 117,502건 · 양성 1,585건, Validation 29,274건 · 양성 402건)에서 만들었다. A파트와의 정확한 fold 배정 일치는 SHA-256으로 검증하였다. 모델별 구조와 파라미터 수가 다르므로 성능 차이의 원인을 모델 구조만으로 단정하지 않는다.

학습 코드 및 재현 방법은 [part_c/README.md](part_c/README.md), 상세 분석은 [최종 보고서](part_c/docs/report_part_c.md), 집계 결과는 [analysis/](part_c/results/analysis/), 그래프는 [figures/](part_c/figures/)에 정리하였다. 원본 데이터셋, checkpoint, 표본별 예측값은 Git에 올리지 않는다.

```powershell
.\.venv\Scripts\python.exe part_c/train_part_c.py --model tcn --epochs 30 --pos-weight 20 --device cpu --output-dir part_c/results/reproduce/weight20
.\.venv\Scripts\python.exe part_c/train_part_c_final.py --device cpu --output-dir part_c/results/reproduce/final
```

위 명령은 Windows PowerShell의 가상환경 구성 후 실행한다. 기존 결과를 보존하려면 새 출력 경로를 사용한다.

### Part D · 과거 1초 BEV

[build_bev.ipynb](https://colab.research.google.com/drive/1_MLlpAHVqvZlnhrvdeK2YSlpVwveU-aD)는 검토를 반영한 기존 표본을 원본 장면에 다시 연결한다. 기본 범위는 Train 00000번이다. 결과는 내 드라이브의 `bev_sequences/train_00000.zip`에 저장한다. 다른 Train 파일을 변환할 때는 첫 준비 셀의 `FILE_NUMBERS`에 해당 번호를 넣는다. 완료 파일은 저장된 표본과 라벨이 일치할 때 재사용한다.

로컬에서는 ZIP을 `data/bev_sequences/`에 놓고 프로젝트 루트에서 실행한다.

```sh
uv run --python 3.12 scripts/check_bev_sequence.py data/bev_sequences/train_00000.zip
```

검사기는 전체 ID·최종 라벨·회귀 정답을 대조하고, 두 차량의 11개 위치를 기존 `X_sequence` 및 두 해상도의 차량 마스크와 비교한다. ZIP 옆에 양성·음성 비교 GIF를 저장한다. 왼쪽은 1m, 오른쪽은 0.2m 격자다.

로컬 모델은 ZIP의 `manifest.json`에서 표본의 `member`를 찾아 그 NPZ를 읽고, `src.bev_sequence.read_frames(arrays, "20cm")`로 (11, 5, 240, 480) 입력을 복원한다. 다섯 채널은 차로 중심선, 차선·도로 경계, 기준 차량, 상대 차량, 주변 차량 순이다. 기준 차량 차체는 두 해상도 모두 4.7 × 2.0m로 통일했다. 모든 시점은 현재 기준 차량의 좌표계를 사용한다. 분류 정답은 `label`, 진입 시간 정답은 `time_target_s`이며 값이 없는 사례는 회귀 손실에서 제외한다.

### Part D · BEV 학습과 기록

**Validation 비교로 선택한 모델은 20 cm · 11프레임 ResNet + 상대 차량 crop + 독립 시간 출력에 현재 속도 평면, 전역 평균 풀링, 폭 64를 더한 결합 모델이다.** 기존 모델(속도 평면 없음, 평균+최대 풀링, 폭 48)의 결과도 함께 보관한다. [설계와 결과](results/bev/README.md)에서 비교표, 평가 기준과 한계를 확인할 수 있다. Windows와 Mac에서 동일한 저장소의 main을 기준으로 한다. 인자 없이 실행하면 비교용 CNN이 선택되므로 아래 명령을 사용한다.

실측 환경은 Windows 11, Python 3.13.11, RTX 5070, CUDA 13.0, PyTorch 2.9.1+cu130, NumPy 2.5.5, scikit-learn 1.9.1, Matplotlib 3.10.9이다. 저장소 루트에서 실행한다. 데이터는 data/bev_sequences에 둔다. 새 출력 경로를 사용하며 기존 결과가 있으면 중단한다.

~~~sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r scripts/bev/requirements.txt
python scripts/bev/train.py --resolution 20cm --frames 11 --channels all --shards 40 --model resnet --target-crop --time-weight 1 --time-detach --width 48 --dropout 0.2 --lr 0.003 --clip 1 --weight-decay 0.0001 --batch 64 --workers 8 --device cuda --seed 1729 --fold 0 --out data/training_runs/reproduce-cv
python scripts/bev/report.py data/training_runs/reproduce-cv
~~~

최종 모델의 설계를 사후 검증한 실험과 개선 사항을 함께 적용한 결합 실험의 결과와 해석은 [results/bev/experiments](results/bev/experiments/README.md)에 있다. 아래 OPTS는 위 학습 명령에서 --out을 뺀 옵션이다. 모든 실험은 Train만 사용한다.

~~~sh
python scripts/bev/train.py OPTS --mask-others --out data/training_runs/ab01-mask-others
python scripts/bev/train_velocity.py OPTS --out data/training_runs/ab02-velocity
python scripts/bev/train_pool.py OPTS --pool avg --out data/training_runs/ab03-avg
python scripts/bev/train.py OPTS --width 64 --out data/training_runs/ab04-w64
python scripts/bev/train_combo.py OPTS --width 64 --out data/training_runs/ab06-combo
python scripts/bev/report.py data/training_runs/ab02-velocity
python scripts/bev/compare_cv.py data/training_runs/ab02-velocity
python scripts/bev/compare_cv.py data/training_runs/ab06-combo --against data/training_runs/ab02-velocity
python scripts/bev/combine_tree.py
~~~

compare_cv.py는 기준 실행 cv-20cm-11f-resnet-crop과 표본, fold, 라벨이 같은지 확인한 뒤 fold별 AP 차이와 주행 구간 단위 bootstrap 구간을 출력한다. combine_tree.py는 기준 실행의 fold별 가중치(best.pt)가 필요하다. 중단된 실행은 resume_cv.py로 끝난 fold를 유지한 채 재개한다.

결합 모델의 최종 학습은 python scripts/bev/train_combo.py OPTS --width 64 --final --out data/training_runs/reproduce-final로 재현한다. 결정 임계값은 Train monitor 구간에서 정한다. 기존 모델의 최종 학습은 위 train.py 명령에서 --fold 0을 --final로 바꾼다. 이 명령은 Validation 12개 샤드까지 평가한다. 단순히 결과를 확인할 때에는 저장된 요약표를 사용한다. 이 학습 명령에는 Test 평가가 포함되지 않는다. 최종 Test 평가에는 scripts/frozen_eval.py를 사용했다. Mac에서는 결과 파일을 그대로 열 수 있다. CUDA 실행 수치의 재현은 위 환경을 기준으로 한다.
