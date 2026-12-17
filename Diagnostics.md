# 보고서 추가 분석 재현 안내

학습 절차는 README.md에 있다. 아래는 저장된 예측과 원본 장면을 대조한 후속 분석이다. 학습, 모델 선택, threshold 갱신은 수행하지 않는다. 2절 이후의 분석은 Test를 사용하지 않는다. 명령은 저장소 루트에서 실행한다.

## 1. 그림과 집계 결과 확인

README의 Windows 제출 환경(Python 3.12.16)을 활성화한 상태에서 다음 명령으로 보고서 그림 8개를 다시 생성한다. 원본 데이터와 GPU가 없어도 된다.

```powershell
python scripts/analysis/report_charts.py
```

그림은 results/diagnostics/figures에 저장한다. Fig03의 Test 표본과 양성 수는 results/final_evaluation/A_test.json에서 읽는다. Fig03c는 4명 112건의 완료 집계다. Fig21b는 Windows Boosting과 BEV 결과에 4장 Table 7(h)의 MLP 집계값(mlp_table7h.json)을 별도 행으로 표시했다. MLP 예측 파일을 재평가하지 않았다. Fig06의 (a)는 전처리 산출물 feature_selection.json의 permutation importance를 feature_sources.json으로 옮긴 값이다. (b)는 scripts/analysis/selection_recheck.py가 같은 선택 목록을 Figure 5와 같은 fold에서 다시 평가한 결과(results/data_analysis/selection_recheck.json)이다. Colab에서 선택할 때 기록한 fold별 AP도 같은 파일의 colab_record에 남겼다. Fig10은 part_a/results의 실험 기록과 기존 도식 구성을 사용했다. Fig19의 두 패널은 동일한 모델을 사용한다. 기존 BEV는 results/bev/cv, 나머지 3개는 results/bev/experiments/ab07-tree-combo/paired.json에 근거한다. Fig20의 (a)는 같은 fit 구간으로 학습한 HGB와 결합 BEV의 검출 중복이고, (b)는 기존 BEV와 결합 BEV의 stacking을 두 기준 HGB와 비교한 AP 차이다(ab05-tree-bev, ab07-tree-combo). Fig05_tcn은 part_c/results의 fold별 기록, 경보 기준과 시간대별 Recall을 그린다.

## 2. 저장 점수 재집계

README에서 scripts/prepare_inputs.py로 만든 Train과 Validation 전용 사본 146,776건을 사용한다. 통합 원본을 직접 넣지 않는다. 개별 예측 파일은 제출물에 포함하지 않았다. 기본 HGB의 Train OOF 파일은 scripts/train_baseline.py의 train_cv 실행 산출물이다. Validation 점수와 threshold는 part_a/collect_windows.py의 validation_scores.npz 및 comparison.json에서 읽는다. 이미 해당 파일을 갖고 있으면 재학습할 필요가 없다. 별도 저장 위치는 --data, --oof, --val로 지정한다.

```powershell
python scripts/analysis/score_checks.py
# 두 BEV 실험의 fold별 predictions.csv와 점유 면적 캐시까지 있는 경우
python scripts/analysis/score_checks.py --runs data/training_runs
```

- hgb_train.json은 76개 feature를 사용한 HGB 결과다. gap은 비가중 HGB 점수를 유지한 채 0 < fwd_pred_2 ≤ 40 m로 평가 대상을 제한한 비교다. at_floor에서는 각 모델이 공통 Precision 하한을 충족하면서 Recall이 최대가 되는 threshold를 사용했다. 저장 OOF의 부동소수점 자릿수 차이로 threshold 끝자리가 다를 수 있다.
- ensemble_vs_lightgbm.json에서 차이는 Ensemble에서 LightGBM을 뺀 값이다. early_hits는 각 모델의 Train OOF F1 기준을 적용한 Validation 2~3초 전 양성 검출 중복이다.
- mask_by_occupancy.json은 cv-20cm-11f-resnet-crop과 ab01-mask-others를 비교한다. scripts/bev/occupancy.py가 만든 ab01-mask-others/occupancy_train.json의 마지막 frame 점유 픽셀 수에 0.04 m²를 곱했다. 기준은 Train 중앙값이며 같은 값은 하위에 포함한다. 차이는 가림 후 AP에서 가리기 전 AP를 뺀 값이다. 구간별 CI는 해당 구간 안에서 주행 구간을 재표집했다. 두 변화량의 차이는 전체 주행 구간을 한 번에 재표집해 두 구간에 같은 가중치를 적용했다.
- AP의 paired bootstrap은 주행 구간 단위 1,000회, seed 1729, percentile 95% CI다. 저장된 모델의 표본 변동만 추정하며 학습 seed 변동과 사후 분석의 다중 비교를 반영하지 않는다.

## 3. Train 검토 기록 대조

권한이 있는 검토 기록만 사용한다. --first에는 최초 320건의 CSV, --votes에는 검토자별 폴더가 있는 추가 검토 상위 디렉터리를 지정한다. 배정은 04_additional_review.ipynb를 기준으로 대조한다. 제출본에는 추가 검토자의 개별 응답을 넣지 않았다.

```powershell
python scripts/analysis/review_progress.py --first "D:\reviews\reviews_20261123_train320.csv" --votes "D:\reviews\independent_review_02"
python scripts/analysis/report_charts.py
```

review_progress.json의 A 키는 최초 판정과 독립 재판정, B 키는 자동 판정과 추가 검토 판정 순서다. 1은 양성, 0은 음성, ?는 보류다. κ 계산에서는 보류를 제외했다. 완료 시 sklearn의 Cohen κ와 교차검증한다. --scores data/training_runs/ab07-tree-combo/scores.npz를 추가하면 동일 fit HGB 및 결합 BEV 점수로 B 선정 64건과 대표 사례 점수를 대조한다. A_auto_first_second는 자동, 최초, 재검토 순서이다.

## 4. 선택 사항인 Waymo 원본 대조

다음 명령에는 별도의 Waymo 접근 권한, 전처리에 쓴 schema와 Train 원본 40개가 필요하다. 본 작업은 Python 3.13.11, NumPy 2.5.5, SciPy 1.16.3, protobuf 7.37.0, google-crc32c 1.9.1, requests 2.34.2에서 검증했다. 모델 실행 환경과 분리했다. 원본 다운로드는 Google Cloud CLI의 인증과 접근 권한을 사용한다. 이미 로컬에 있으면 --local로 40개 training.tfrecord 파일이 있는 디렉터리를 지정한다.

01_dataset_build.ipynb에서 compile_scenario_schema 함수와 SCHEMA_REV가 정의된 뒤 별도 셀에 아래 코드를 실행하여 descriptor를 저장하고 로컬로 가져온다.

```python
from pathlib import Path
Path("scenario.desc").write_bytes(compile_scenario_schema(SCHEMA_REV))
```

```powershell
python scripts/analysis/train_source.py --descriptor scenario.desc
python scripts/analysis/source_checks.py --descriptor scenario.desc
```

train_generations.json에 기록한 training 00000~00039 원본 버전으로 TFRecord CRC를 확인한다. 장면별 SDC ID와 검토 장면을 data/audit_cache에 남긴다. 캐시는 원본 데이터이므로 공유하지 않는다. source_checks.json에는 집계만 기록한다. 참조 차량 유형을 전처리 기록과 대조한 뒤 대상 ID를 동일 장면의 SDC ID와 비교했다. 폭과 길이는 현재 frame에서 소수 셋째 자리까지 비교했다.

차로 교차점은 서로 다른 주행 차로 중심선에서 교차각이 30° 이상이고 두 선의 높이 차와 차량 중심 기준 높이 차가 각각 2 m 이내인 지점이다. 자동 진입 frame의 대상 중심에서 반경 10, 20, 30 m 이내의 교차점 유무를 확인했다. 행은 자동 양성 중 음성으로 수정된 사례와 양성 유지 사례, 열은 교차점 있음과 없음 순서다. Fisher 검정은 사례 독립성을 가정한 탐색용이다. 공식 교차로 분류나 오류 원인 판정에 사용하지 않았다.
