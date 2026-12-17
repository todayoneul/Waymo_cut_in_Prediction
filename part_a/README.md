# 파트 A · Tabular boosting

Waymo 차량 끼어들기 예측 팀 프로젝트에서 **파트 A(전통 ML)** 가 한 실험의 코드, 실행한 노트북, 결과, 그림이다. 같은 feature와 같은 주행 구간 분할에서 XGBoost·LightGBM이 baseline의 HistGradientBoosting보다 나은지, 양성 가중치와 hyperparameter 조정이 도움이 되는지, 진입 2~3초 전 누락을 모델로 줄일 수 있는지를 확인했다.

- 원본 저장소: <https://github.com/sbinml/waymo-cutin>
- 팀 저장소: <https://github.com/todayoneul/Waymo_cut_in_Prediction> 의 `part-a/tabular-ml` 브랜치, `part_a/` 폴더. 두 곳의 파일은 같다.
- 실험 계획은 [docs/plan.md](docs/plan.md), 실행 기록과 결정은 [docs/log.md](docs/log.md)에 있다.

## 결과 요약

입력은 선택 76개 feature, 교차검증은 `GroupKFold(n_splits=5)`(그룹 `segment_id`)다. train 117,502건(양성 1,585건), validation 29,274건(양성 402건).

| 모델 | Train 5-fold AP | A0 대비 차이 (95% 구간) | Validation AP |
|---|---:|---|---:|
| A0 · HGB, 클래스 가중치 (baseline 설정) | 0.8256 | — | 0.8610 |
| A1 · XGBoost | 0.8160 | −0.0095 (−0.0151, −0.0039) | |
| A2 · XGBoost, 가중치 | 0.8228 | −0.0027 (−0.0058, +0.0005) | |
| A3 · LightGBM | 0.8173 | −0.0082 (−0.0148, −0.0018) | |
| A4 · LightGBM, 가중치 | 0.8123 | −0.0132 (−0.0187, −0.0081) | |
| S_hgb · 탐색한 HGB | 0.8385 | +0.0130 (+0.0087, +0.0175) | 0.8778 |
| S_xgboost · 탐색한 XGBoost | 0.8424 | +0.0168 (+0.0125, +0.0213) | 0.8831 |
| S_lightgbm · 탐색한 LightGBM | 0.8403 | +0.0147 (+0.0098, +0.0199) | 0.8814 |
| **E_boost3 · 위 세 모델의 logit 평균** | 0.8443 | | **0.8847** |

- A1~A4는 A0와 같은 설정(학습률 0.07, 200회, 잎 15개, L2 1.0)에서 라이브러리와 양성 가중치만 바꾼 것이다. A0를 넘은 조합은 없다.
- S_*는 라이브러리별 무작위 탐색 30회로 고른 설정이다. 설정을 고를 때 train 전체가 쓰였으므로 교차검증 차이는 후보 선별에만 쓰고, 모델 교체는 validation에서 주행 구간 bootstrap의 95% 구간 하한이 0보다 클 때만 했다.
- **최종 모델은 E_boost3**이다([results/final_model.json](results/final_model.json)). 이 파일의 임계값 0.035808은 validation에서 F1이 가장 높은 값이어서 validation F1 0.818(precision 0.856, recall 0.784)은 낙관적이다. 팀 보고서의 validation과 test 평가에서는 Windows 재현의 train OOF에서 정한 임계값 0.049382를 고정했다. test 결과(AP 0.8847, F1 0.8042)는 [../Final_evaluation.md](../Final_evaluation.md)에 있다.
- validation AP는 A0보다 0.024 높아졌지만, 같은 precision에서 진입 2~3초 전 검출은 늘지 않았다(validation에서 A0 80/153, S_lightgbm 76/153). train 교차검증에서도 2.5~3초 전 재현율은 30% 안팎에 머물렀다.
- 로지스틱 회귀와 랜덤 포레스트는 조정 뒤에도 AP 0.625, 0.790으로 A0보다 낮다.

입력 4종(기본 8 · 움직임 64 · 선택 76 · 전체 99) 기준표는 [results/stage2_input_table.csv](results/stage2_input_table.csv)에 있다.

## 파일

| 경로 | 내용 |
|---|---|
| `common.py` | 노트북이 함께 쓰는 함수: 데이터 읽기, fold, 실험 실행과 재개, 평가, 짝 비교, bootstrap, 탐색 |
| `notebooks/source/*.py` | 노트북 원본(`# %%` 셀 구분). 고친 뒤 `build_notebooks.py`로 노트북을 만든다 |
| `notebooks/*.ipynb` | 실행한 노트북(출력 포함) |
| `results/` | 실험별 설정·지표·fold별 AP·AP 차이 구간·학습 시간 |
| `figures/` | 노트북이 만든 그림 5장, `figures/report/`는 보고서용 그림 4장(`report_figures.py`) |
| `docs/` | 계획(`plan.md`), 기록(`log.md`), 보고서 원고(`report_part_a.md`) |
| `runs/` | 표본별 fold와 fold별 예측 캐시. Git에 올리지 않는다 |

| 노트북 | 하는 일 | 결과 |
|---|---|---|
| `cpu_baselines` | A0 재현, A0~A4 비교 | `stage1_comparison.json` |
| `report` | 입력 4종 기준표, 진입 2~3초 전 누락과 차량 종류별 분석 | `stage2_3_report.json`, `stage2_input_table.csv`, 그림 01·03 |
| `tuning` | 로지스틱 회귀·랜덤 포레스트 점검, 부스팅 3종 탐색 | `stage4_reference_models.json`, `stage5_search.json`, 그림 02 |
| `validation` | A0 대 S_lightgbm validation 비교 | `validation_comparison.json` |
| `extras` | 양성 가중치, 앙상블, TreeSHAP 기여도, undersampling, 확률 보정, validation 비교 2~4번째 | `extras.json`, `final_model.json`, 그림 04·05 |

`report`는 `cpu_baselines`와 `tuning`의 결과를, `validation`과 `extras`는 `tuning`의 결과를 읽으므로 위 표의 순서(`cpu_baselines` → `tuning` → `report` → `validation` → `extras`)로 실행한다.

## 실행

이 폴더에서 실행한다. 가상환경은 uv로 만든다.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
uv run python build_notebooks.py     # notebooks/source/*.py → notebooks/*.ipynb (출력이 지워진다)
uv run jupyter lab
uv run python report_figures.py      # results/*.json → figures/report/*.png
```

- 데이터 로더(`src.dataset`), baseline 모델(`src.models`), 그림 스타일(`src.plots.style`)은 팀 저장소의 코드를 import해 쓴다. 이 폴더가 팀 저장소의 `part_a/`에 있으면 그 저장소를 쓰고, 따로 있으면 이 폴더 아래의 `Waymo_cut_in_Prediction/`을 찾는다. 다른 위치는 환경 변수 `WAYMO_TEAM_REPO`로 지정한다.
- 데이터셋은 `waymo_dataset/dataset/` 또는 팀 저장소의 `data/dataset/`에서 찾는다. 다른 위치는 `WAYMO_DATA_DIR`로 지정한다.
- scikit-learn 1.9.1을 써야 fold가 baseline과 같아진다.

## 재현할 때 확인할 것

- 결과는 **2026-11-23 구축본**(사람 검토 314건 반영, train 117,502건 · 양성 1,585건)으로 만들었다. 검토 반영 전 구축본(train 117,508건)에서는 수치가 달라진다. 노트북은 fold 배정 해시를 출력한다. 저장된 결과의 값은 `254c96d3…001d9`다(`results/stage1_comparison.json`의 `fold_hash`).
- 저장된 수치는 macOS arm64(12코어)에서 실행한 값이다. 장비와 스레드 수는 각 결과 JSON의 `machine`에 있다.
- `load_split`은 train과 validation만 읽는다. test 평가는 저장소의 `scripts/frozen_eval.py`에서 모델과 임계값을 고정한 뒤 한 번만 수행했다.
- `dataset_build` 노트북은 공유 데이터셋을 덮어쓰므로 실행하지 않는다.
