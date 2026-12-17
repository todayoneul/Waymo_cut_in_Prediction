# Waymo Open Motion Dataset 기반 차량 끼어들기 사전 예측

이 저장소에는 최종 보고서에서 사용한 실험 코드와 집계 결과가 들어 있다. 폴더 번호는 보고서의 장 번호와 같으며, 1장에 기술한 실행 환경은 루트의 `requirements.txt`와 `windows-lock.txt`에 기록하였다. 단계별 실행 명령과 데이터 접근 방법은 보고서 Appendix D에 정리하였다.

```text
.
├─ requirements.txt         제출 검증 환경(Python 3.12.16)의 주요 라이브러리 버전
├─ windows-lock.txt         같은 환경의 전체 설치 목록
├─ 02_preprocessing/        2장  데이터 구축과 label 검토
├─ 03_tabular_model/        3장  Feature Engineering, Feature Selection, Boosting
├─ 04_tabular_nn/           4장  Tabular Neural Network(MLP)
├─ 05_time_series/          5장  GRU, LSTM, TCN
├─ 06_bev/                  6장  BEV 입력과 CNN
├─ 07_evaluation/           7장  고정 모델의 Validation·Test 평가와 보고서 그림
├─ src/                     여러 장에서 함께 사용하는 데이터 로더, feature 계산, 평가 함수
├─ results/                 2·3·6·7장의 집계 결과
├─ figures/                 데이터 구축과 기본 분류기의 그림
└─ checkpoints/bev/         결합 BEV의 최종 가중치(제출 ZIP에만 포함)
```

02_preprocessing에는 Waymo 원본에서 표본과 label을 만드는 Colab 노트북 4개(01 데이터셋 구축, 02 1차 검토, 03 BEV 생성, 04 추가 검토)와 사람 판정 반영, 입력 준비, label 진단 스크립트가 있다. 03_tabular_model은 기본 분류기와 PCA·Feature Selection 비교를 수행하는 스크립트, XGBoost와 LightGBM을 비교·탐색한 노트북 5개, Windows 재학습 코드를 포함한다. 04_tabular_nn의 `mlp/`는 MLP의 분할, 모델, 교차검증, 최종 학습을 담당하고 `notebooks/`는 저장된 결과로 실험별 표와 그림을 다시 구성한다. `prepare_data.py`는 4장의 76개 변수 목록으로 MLP 학습용 데이터 폴더를 만든다. 05_time_series는 세 시계열 모델의 교차검증, 선정한 TCN의 전체 Train 학습, 경보 기준 분석으로 구성된다. 06_bev는 BEV 모델의 학습과 요인별 비교, 결합 BEV, Validation 재평가, 격자 복원 분석을 수행한다. 07_evaluation은 확정한 모델을 Validation과 Test에서 평가하고 표본 단위 진단과 보고서 그림을 생성한다.

03~06 폴더의 `requirements.txt`는 각 장의 학습 환경을 기록한 것이며, 각 폴더의 `results/`와 `figures/`에는 해당 장의 집계 결과와 그림이 있다. Waymo 원본과 가공 데이터는 이용 약관에 따라 저장소에 포함하지 않았으며, 코드는 저장소 루트의 `data/` 아래에 데이터가 있다고 가정한다.
