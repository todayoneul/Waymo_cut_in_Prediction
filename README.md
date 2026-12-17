# Waymo 차량 끼어들기 사전 예측

과거 1초 동안의 관측으로 인접 차량이 3초 안에 기준 차량의 전방 40 m 이내로 진입할지 예측한다. Waymo Open Motion Dataset v1.3.1의 원본 장면에서 표본을 직접 구축했고, 같은 분할에서 Tabular boosting, Tabular neural network, Time-Series model, BEV를 비교했다. 이 저장소에는 전처리 노트북, 학습과 평가 코드, 집계 결과, 보고서 그림을 만든 코드가 있다. 원본 데이터, 표본별 예측과 모델 가중치는 포함하지 않는다.

## 최종 결과

Validation에서 네 계열을 비교한 뒤, Windows에서 기존 Validation AP와 검출·오탐 수를 재현한 두 모델을 동일한 Test 24,404건에서 각각 한 번 평가했다. Test 점수로 모델이나 임계값을 변경하지 않았다.

| 구분 | 모델 | Validation AP | Test AP | Test F1 | Test 진입 2~3초 전 검출 |
|---|---|---:|---:|---:|---:|
| [A](part_a/README.md) | Boosting ensemble | 0.8842 | 0.8847 | 0.8042 | 80 / 133 |
| [B](part_b/README.md) | Residual MLP + Gap | 0.8414 | 미평가 | — | — |
| [C](part_c/README.md) | TCN | 0.7025 | 미평가 | — | — |
| [D](results/bev/README.md) | 결합 BEV | 0.7332 | 0.7236 | 0.7105 | 55 / 133 |

A와 D가 함께 검출한 조기 진입은 47건이었다. A만 33건, D만 8건을 검출했고 45건은 두 모델 모두 놓쳤다. [평가 절차](Final_evaluation.md)와 [집계 결과](results/final_evaluation/)에 임계값, 혼동행렬, 주행 구간 단위 비교가 있다.

A·C·D는 11월 23일 구축본을 사용했다. Train 320건을 사람이 검토해 314건에 판정을 반영하고 보류 6건을 제외했다. 추가 검토 112건은 label 신뢰성 분석에만 사용했다.

| 분할 | 원본 파일 | 표본 | 양성 |
|---|---|---:|---:|
| Train | 40개 (00000~00039) | 117,502 | 1,585 |
| Validation | 12개 (00900~00911) | 29,274 | 402 |
| Test | 12개 (00950~00961) | 24,404 | 339 |

B는 사람 판정을 반영하기 전인 11월 20일 구축본(Train 117,508건, 양성 1,600건)을 사용했다. B와 C의 수치는 각 담당자가 기록한 Validation 결과다.

## 보고서와 폴더의 대응

| 보고서 | 폴더 | 주요 파일 |
|---|---|---|
| 2장 데이터 구축 | 01_Preprocessing/, src/ | Colab 노트북 4개, 표본 읽기와 feature 계산 |
| 3장 Tabular boosting | scripts/, part_a/ | train_baseline.py, analyze_data.py, retrain_windows.py |
| 4장 Tabular NN | part_b/ | mlp/, notebooks/ |
| 5장 Time-Series | part_c/ | train_part_c.py, train_part_c_final.py, analyze_part_c.py |
| 6장 BEV | scripts/bev/, results/bev/ | train.py, train_combo.py, verify_validation.py |
| 7장 최종 평가 | scripts/, results/final_evaluation/ | frozen_eval.py, paired_test.py |
| 보고서 그림 | scripts/analysis/, results/diagnostics/ | report_charts.py |

[Verification.md](Verification.md)는 Windows에서 다시 실행한 범위와 기존 기록과의 차이를, [Diagnostics.md](Diagnostics.md)는 저장된 결과로 수행한 추가 분석을 정리한다.

## 실행 환경

A·D의 검증과 보고서 그림에는 Windows 11, Python 3.12.16, RTX 5070, PyTorch 2.9.1+cu130을 사용했다. BEV 학습은 Python 3.13.11에서 수행했다. B와 C는 각 폴더의 requirements.txt를 별도 가상환경에 설치한다.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
~~~

windows-lock.txt는 검증에 사용한 전체 패키지 목록이다. 같은 버전으로 고정하려면 requirements.txt 대신 windows-lock.txt를 설치한다. Windows에서 scripts/의 한글 그림을 다시 그리려면 NanumGothic 글꼴이 필요하다. macOS에서는 AppleSDGothicNeo를 사용한다.

## 데이터

Waymo Open Dataset 이용 약관에 동의하고 등록한 계정만 원본과 가공 데이터를 받을 수 있다. 데이터는 GitHub에 올리지 않는다. 고정본은 dataset 폴더 11개 파일과 BEV ZIP 64개로 구성된다.

| 파일 | 내용 |
|---|---|
| labels.csv | sample_id, split, label, label_source(rule/human), review_status |
| samples.csv | 원본 파일, 장면·차량 번호, 기준 시점, 평가에만 쓰는 미래 정보 |
| inputs.npz | X_basic, X_sequence, X_bev_packed, X_engineered (labels.csv와 같은 순서) |
| feature_names.json, feature_selection.json | feature 목록, 상관 필터와 선택 기록 |
| dataset_info.json, split_plan.json | 표본 수, 라벨 규칙, 분할 계획 |
| excluded.csv, review_queue.csv, features_basic.csv | 제외 표본, 검토 배치, 기본 입력 표 |

통합본의 행 순서는 Train, Validation, Test다. 검증용 사본은 다음 명령으로 만든다. Train과 Validation 146,776건, Train ZIP 40개와 Validation ZIP 12개만 복사하며 기존 data/dataset 또는 data/bev_sequences가 있으면 중단한다. Tabular만 확인할 때는 --bev를 생략한다.

~~~powershell
$python = ".\.venv\Scripts\python.exe"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
& $python scripts/prepare_inputs.py "D:\Waymo\dataset" --bev "D:\Waymo\bev_sequences"
~~~

## 전처리

노트북은 Google Colab에서 연다. Waymo 접근 승인을 받은 계정으로 Drive와 GCS에 로그인해야 한다. 원본 전처리를 다시 실행하면 모든 분할의 데이터가 새로 생성되므로, 기존 결과를 확인할 때는 실행하지 않는다. 같은 Drive 경로를 쓰면 기존 파일이나 판정이 바뀔 수 있어 별도 공간에서 실행한다.

1. 01_dataset_build.ipynb에서 원본을 처리하고 검토 목록을 만든다.
2. 02_dataset_review.ipynb에서 검토자 ID와 담당 배치를 지정해 판정한다. 기본 ID를 그대로 쓰면 해당 검토자의 기록이 바뀔 수 있다. Train 검토는 320건이다.
3. 판정을 저장한 뒤 01을 다시 실행해 데이터셋에 반영한다. 로컬에서는 최초 ZIP과 검토 CSV를 각각 data/waymo_dataset.zip과 data/reviews/에 두고 scripts/apply_reviews.py를 실행한다.
4. 03_build_bev.ipynb에서 검토가 반영된 표본으로 11프레임 BEV ZIP을 만든다. scripts/check_bev_sequence.py로 ZIP 하나를 표본 표와 대조할 수 있다.
5. 04_additional_review.ipynb는 4명에게 28건씩 배정한 독립 검토용이다. 학습 데이터 생성에는 필요하지 않으며 1차 판정을 덮어쓰지 않는다.

notebooks/source/의 .py는 앞의 세 노트북을 개발할 때 사용한 원본이며, scripts/build_notebooks.py가 .ipynb로 변환한다.

## 결과 재현

모든 명령은 저장소 루트에서 실행한다. 출력 경로가 이미 있으면 덮어쓰지 않도록 새 경로를 지정한다.

### 기본 모델과 PCA (3.1~3.2절)

~~~powershell
& $python scripts/train_baseline.py
& $python scripts/analyze_data.py
& $python scripts/analysis/pca_full_components.py
& $python scripts/analysis/selection_recheck.py
~~~

train_baseline.py는 Train 주행 구간 5-fold에서 5개 모델과 4개 입력을 비교해 results/baseline/metrics_train_cv.json을 만든다. 아래 표는 Windows에서 11월 29일과 12월 16일에 각각 실행해 같은 값을 얻은 결과이며 보고서의 기준이다. F1은 OOF 점수에서 F1이 가장 높은 임계값을 고른 값이다.

| 모델 (AP / F1) | Basic 8 | Kinematic 64 | Selected 76 | All 99 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.063 / 0.145 | 0.416 / 0.493 | 0.608 / 0.628 | 0.617 / 0.633 |
| Logistic Regression (class weight) | 0.040 / 0.085 | 0.286 / 0.425 | 0.441 / 0.531 | 0.451 / 0.542 |
| Random Forest | 0.487 / 0.510 | 0.677 / 0.637 | 0.775 / 0.720 | 0.772 / 0.713 |
| HGB | 0.506 / 0.513 | 0.697 / 0.664 | 0.820 / 0.752 | 0.819 / 0.752 |
| HGB (class weight) | 0.500 / 0.521 | 0.706 / 0.669 | 0.826 / 0.767 | 0.826 / 0.769 |

analyze_data.py는 같은 fold에서 원본, 표준화, 상관 필터, PCA 90%와 95%를 비교한다. pca_full_components.py는 Fold 1에서 주성분 99개를 모두 유지한 조건을 평가한다. selection_recheck.py는 Colab에서 정한 상관 필터 81개와 선택 76개를 같은 fold에서 다시 평가한다. 두 결과는 results/data_analysis/에 있으며 Windows에서 다시 실행해 fold별 AP까지 같았다. scripts/plot_results.py는 Train OOF 점수로 figures/model_results/의 그림을 만든다.

### Boosting (3.3~3.6절)

Windows에서 저장한 OOF와 Validation 점수가 있으면 part_a/runs/windows/에 oof_scores.npz와 validation_scores.npz를 두고 마지막 명령만 실행한다. 점수가 없으면 아래 순서로 실행한다. 첫 명령은 24회 학습하며 기존 캐시를 재사용한다.

~~~powershell
& $python part_a/retrain_windows.py
& $python part_a/collect_windows.py
& $python part_a/verify_validation.py
~~~

마지막 명령은 세 모델의 점수를 결합하고 Train OOF에서 임계값을 다시 구한다. Windows 기준 임계값은 0.049382, Validation AP는 0.884230, F1은 0.811671이다. part_a/results/final_model.json은 최초 macOS 실험의 기록이다. 탐색 과정은 part_a/notebooks/의 cpu_baselines, tuning, report, validation, extras 순서로 확인한다.

### Tabular NN과 Time-Series (4~5장)

B는 [part_b/README.md](part_b/README.md)의 구축본과 실행 순서를 따른다. C는 [part_c/README.md](part_c/README.md)를 따른다. C의 analyze_part_c.py는 원본 checkpoint(data/part_c_checkpoints/tcn_model.pt)의 Validation AP가 기존 기록과 0.0001 이내일 때만 진행한다. 이 checkpoint는 저장소에 없다. Windows CPU에서 같은 설정으로 다시 학습한 AP는 0.6927(AVX2로 제한하면 0.6954)로 팀 기록 0.7025와 달랐으므로, 재학습한 가중치로는 이 검사를 통과하지 않는다.

### BEV (6장)

저장한 결합 BEV로 Validation을 추론한다. 제출 ZIP의 checkpoints/bev/ 폴더를 저장소 루트에 둔다.

~~~powershell
& $python scripts/bev/verify_validation.py --workers 0
~~~

가중치, 속도 표준화 통계, prior correction, Train monitor 임계값을 사용해 AP 0.733158, F1 0.679943을 재현한다. 결과는 results/bev_validation.json에 저장된다.

6.7.2절의 격자 정보 복원 실험은 다음 두 명령으로 재현한다. Train ZIP 40개의 11개 시점에서 위치와 주변 정보를 계산하고 같은 GroupKFold로 balanced HGB를 평가한다. 운영체제별 기록은 results/bev/raster/에 있다. 두 명령을 동시에 실행하지 않는 편이 메모리 사용량을 줄인다.

~~~powershell
& $python scripts/bev/raster_features.py
& $python scripts/bev/raster_groups_main.py
~~~

교차검증과 stacking을 처음부터 다시 실행할 때는 아래 명령을 차례로 실행한다. 오래 걸리며 결과 확인만 할 때는 실행하지 않는다. fold별 가중치와 표본별 예측은 data/training_runs/에 생성된다.

~~~powershell
$common = @("--resolution","20cm","--frames","11","--channels","all","--model","resnet","--target-crop","--time-weight","1","--time-detach","--lr","0.003","--clip","1","--dropout","0.2","--weight-decay","0.0001","--batch","64","--workers","4","--device","cuda","--seed","1729","--fold","0")
& $python scripts/bev/train.py @common --width 48 --out data/training_runs/cv-20cm-11f-resnet-crop
& $python scripts/bev/train_combo.py @common --width 64 --out data/training_runs/ab06-combo
& $python scripts/bev/compare_cv.py data/training_runs/ab06-combo
& $python scripts/bev/combine_tree.py --device cuda
& $python scripts/bev/stack_tree_combo.py --device cuda
~~~

설계 비교 실험(ab01~ab04)은 train.py, train_velocity.py, train_pool.py에 같은 옵션을 주어 실행한다. 실험별 설정과 결과는 [results/bev/experiments](results/bev/experiments/README.md)에 있다. 최종 모델은 train_combo.py에서 --fold 0 대신 --final을 지정해 학습하며 Validation 12개 ZIP까지 평가한다.

### 최종 Test 평가 (7.2절)

[Final_evaluation.md](Final_evaluation.md)의 절차를 따른다. 저장한 가중치와 Train에서 정한 임계값을 그대로 사용하고, Validation 기록이 재현될 때만 Test로 넘어간다.

### 보고서 그림

~~~powershell
& $python scripts/analysis/report_charts.py
~~~

저장된 집계 결과만으로 results/diagnostics/figures/의 그림을 다시 만든다. 원본 데이터와 GPU가 필요하지 않다.

## 결과 파일

| 보고서 | 결과 파일 |
|---|---|
| 3.1~3.2절 기본 모델, PCA | results/baseline/metrics_train_cv.json, results/data_analysis/ |
| 3.3~3.6절 Boosting | part_a/results/ (macOS 최초 실험), results/windows/boosting_comparison.json (Windows 재현) |
| 4장 MLP | part_b/results/ |
| 5장 TCN | part_c/results/ |
| 6장 BEV 교차검증 | results/bev/cv/, results/bev/experiments/ |
| 6.7.1절 Stacking | results/bev/experiments/ab05-tree-bev/, ab07-tree-combo/ |
| 6.7.2절 격자 복원 | results/bev/raster/ |
| 6.8절 Validation | results/bev/validation/monitor_threshold.json, results/bev/validation-combo/summary.json |
| 7장 Test | results/final_evaluation/ |

Windows 비교 파일의 fixed 항목은 Train OOF 임계값을 적용한 결과이고, validation 항목은 Validation에서 임계값을 탐색한 참고값이다. 기존 BEV의 summary.json에는 초기 Validation 기준이 남아 있어 표의 재현에는 monitor_threshold.json을 사용한다.

## 분할과 평가 원칙

1. 데이터를 읽기 전에 원본 파일 번호로 분할을 정했다. 같은 파일의 장면은 한 분할에만 들어가고, 원본 파일이 달라도 같은 주행 구간은 앞 분할에만 남겼다. 교차검증도 주행 구간(segment_id) 단위로 나눈다.
2. Feature 선택과 설정 탐색에는 Train만 사용했다. Validation은 후보 비교에 사용했다.
3. 임계값은 A와 C는 Train OOF에서, B와 D는 Train monitor에서 정했다. Test는 모델과 임계값을 확정한 A와 D에만 적용했다. scripts/train_baseline.py의 final_test 모드는 최종 평가에 사용하지 않았다.

## 데이터 이용 조건

data/의 파일과 Waymo 원본에서 만든 데이터는 Waymo Dataset License(비상업적 이용)를 따른다. 이용 약관에 동의하고 등록한 사람과만 공유한다. 표본별 예측이나 검토자 정보가 포함된 파일은 저장소에 올리지 않는다.
