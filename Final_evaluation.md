# 최종 평가 재현

보고서 7.2절의 Table 15는 11월 23일 구축본에서 평가한 Boosting ensemble(A)과 결합 BEV(D)를 비교한다. 결과 확인에는 데이터나 GPU가 필요 없다. [Boosting](results/final_evaluation/A_test.json), [BEV](results/final_evaluation/D_test.json), [검출 중복과 AP 차이](results/final_evaluation/pair_test.json)에 집계값을 저장했다. 표본별 예측 및 원본 데이터는 배포하지 않는다.

|모델|고정한 threshold|Validation AP|Test AP|Test F1|TP / FP / FN / TN|진입 2~3초 전 검출|
|---|---:|---:|---:|---:|---|---:|
|Boosting ensemble|0.04938201205627707|0.884230|0.884706|0.804217|267 / 58 / 72 / 24,007|80 / 133|
|결합 BEV|0.30487456917762756|0.733158|0.723578|0.710526|216 / 53 / 123 / 24,012|55 / 133|

## 입력과 실행

저장소 루트의 새 작업 사본에서 실행한다. Windows의 Python 3.12.16 환경을 사용했으며 D에는 CUDA GPU와 PyTorch 2.9.1+cu130이 필요하다.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
~~~

GitHub에서 받은 저장소로 D를 재현할 때는 제출 ZIP의 checkpoints/bev 폴더를 저장소 루트의 같은 경로에 복사한다. 필요한 파일은 best.pt, summary.json, scaler-final.json이다. best.pt의 SHA-256은 D_test.json의 training_or_weight_hash와 같아야 한다. Git에는 가중치를 포함하지 않았다.

다음 예시는 접근 승인을 받아 확보한 고정본의 상위 폴더를 D:\WaymoFull로 가정한다.

- D:\WaymoFull\data\dataset에 171,180건의 labels.csv, samples.csv, inputs.npz 및 관련 파일을 준비한다. 행 순서는 Train, Validation, Test 순이다.
- D:\WaymoFull\data\bev_sequences에 64개 ZIP을 그대로 둔다. Test는 test_00950.zip부터 test_00961.zip까지이다.
- prepare_inputs.py는 저장소 아래에 Train과 Validation 사본만 만든다. Train·Validation 전용 사본을 이미 준비했다면 이 단계는 생략한다. Test는 별도 경로에서만 참조한다.

~~~powershell
$python = ".\.venv\Scripts\python.exe"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
$full = "D:\WaymoFull"
& $python scripts/prepare_inputs.py "$full\data\dataset" --bev "$full\data\bev_sequences"
~~~

Validation만 재현하려면 다음을 실행한다. Test까지 재현할 경우에는 바로 다음 절의 명령을 실행하면 Validation 대조도 함께 수행한다.

~~~powershell
& $python scripts/frozen_eval.py A --dev . --out data/validation_only
& $python scripts/frozen_eval.py D --dev . --out data/validation_only
~~~

## 확정한 모델의 Test 평가

~~~powershell
& $python scripts/frozen_eval.py A --dev . --test-root $full --out data/frozen
& $python scripts/frozen_eval.py D --dev . --test-root $full --out data/frozen
& $python scripts/paired_test.py --out data/frozen --test-root $full
~~~

A는 stage5_search.json의 설정과 Train 해시를 확인하여 HGB, XGBoost, LightGBM을 전체 Train으로 학습한다. 가중치를 보정한 뒤 세 logit의 평균에 sigmoid를 적용한다. D는 CUDA에서 checkpoints/bev/best.pt와 scaler-final.json을 불러오고 저장된 prior 보정을 적용한다. 각 모델의 Validation AP 차이가 0.000001 미만이고 TP와 FP가 기록과 같을 때에만 Test 평가로 넘어간다. 검사가 작동하도록 Python의 -O 옵션은 사용하지 않는다. 이미 해당 모델의 Test JSON이 있는 출력 폴더에는 다시 평가하지 않는다.

A의 threshold는 Train OOF에서, D의 threshold는 Train monitor에서 고정하였다. Test로는 threshold나 모델을 조정하지 않았다. 각 시간대의 분모는 해당 구간의 전체 양성이다. 10 Hz 표본의 시간을 0.1초로 반올림해 (0, 1], (1, 2], (2, 3]초로 집계했다. 최초 추론 후 경계에 걸친 부동소수점 오차는 저장된 점수에서 재집계했다.

paired_test.py는 표본 ID와 정답, 진입 시각이 일치하는지 확인한 뒤 주행 구간 2,203개를 단위로 paired bootstrap을 1,000회 수행한다. 두 AP의 관측 차이는 0.1611이고 95% 구간은 0.1279~0.1946이다. pair_test.json의 mean은 재표집 차이의 평균이다. 생성한 NPZ는 로컬 대조용이며 공개하지 않는다.

## 신경망 결과의 범위

- [Residual MLP + Gap](part_b/README.md)은 11월 20일 구축본(Train 117,508건)의 결과다. 원래 가중치와 전처리 통계가 없어 Validation까지 인용했다.
- [TCN](part_c/README.md)은 별도 환경에 part_c/requirements.txt를 설치한다. 팀 기록은 Validation AP 0.702476이다. 동일한 fold를 확인했으나 Windows CPU에서 다시 학습한 AP는 0.692650이었고 AVX2로 제한한 실행에서는 0.695414였다. 원본 가중치를 확보하지 못해 Test를 평가하지 않았다. 이들 실행은 팀의 Validation 결과를 대체하지 않는다.
- 두 계열의 코드, 학습 설정과 실험 집계는 각각 part_b 및 part_c에 있다. 각 폴더의 README를 따른다. 위 재현 명령은 A와 D 전용이다.
