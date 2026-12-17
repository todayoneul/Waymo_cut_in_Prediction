# 학습된 Boosting ensemble(3장), TCN(5장), 결합 BEV(6장)를 불러와 예시 Validation 표본을 예측한다.
# 전체 데이터 없이 checkpoints/와 demo/sample/만으로 실행되며, 원래 예측 점수와 같은지 확인한다.
# 실행: python demo/predict_demo.py            (GPU가 없으면 자동으로 CPU를 사용)
#       python demo/predict_demo.py --models A  (Boosting만 실행)
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "demo/sample"
THRESHOLD_D = 0.30487456917762756
TOLERANCE = {"A": 1e-9, "C": 1e-4, "D": 1e-3}


def logit(p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def predict_boosting(folder, x):
    # 세 모델의 logit을 평균한다. 양성 가중치로 학습한 HGB와 XGBoost는 log(음성/양성 비)만큼 logit을 되돌린다(3.4절).
    import joblib
    import lightgbm
    from xgboost import XGBClassifier

    meta = json.loads((folder / "meta.json").read_text("utf8"))
    if x.shape[1] != len(meta["features"]):
        raise ValueError("입력 feature 수가 모델과 다릅니다.")
    hgb = joblib.load(folder / "hgb.joblib")
    xgb = XGBClassifier()
    xgb.load_model(folder / "xgboost.json")
    # LightGBM 파일 함수는 한글 경로를 처리하지 못해 문자열로 불러온다.
    lgb = lightgbm.Booster(model_str=(folder / "lightgbm.txt").read_text(encoding="utf8"))
    shift = np.log(meta["positive_weight_ratio"])
    z = (logit(hgb.predict_proba(x)[:, 1]) - shift
         + logit(xgb.predict_proba(x)[:, 1]) - shift
         + logit(lgb.predict(x)))
    return sigmoid(z / 3)


def predict_tcn(folder, x):
    # 저장한 TCN 가중치와 전체 Train에서 구한 channel별 평균·표준편차로 CPU에서 예측한다.
    import torch
    sys.path.insert(0, str(ROOT / "05_time_series"))
    from train_part_c import TCN

    state = torch.load(folder / "tcn_model.pt", map_location="cpu", weights_only=True)
    model = TCN(state["config"]["hidden"])
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    z = (x - state["mean"].numpy()) / state["std"].numpy()
    scores = []
    with torch.inference_mode():
        for i in range(0, len(z), 512):
            scores.append(torch.sigmoid(model(torch.from_numpy(z[i:i + 512]))).numpy().ravel())
    return np.concatenate(scores).astype(np.float64)


def predict_bev(sample_zip, sample_ids, velocity, device):
    # 저장한 결합 BEV 가중치와 속도 표준화 통계로 예시 BEV 입력을 예측한다.
    import torch
    sys.path.insert(0, str(ROOT / "06_bev"))
    import train
    import train_velocity
    from train_pool import configure

    ck = ROOT / "checkpoints/bev"
    summary = json.loads((ck / "summary.json").read_text("utf8"))
    scaler = json.loads((ck / "scaler-final.json").read_text("utf8"))

    class Sample(train.Sequences):
        # 6장 학습과 같은 BEV 처리에 현재 속도 4개 성분을 더한다(train_velocity.Motion과 같은 출력).
        def __init__(self):
            super().__init__(None, 0, "20cm", 11, "all", return_time=True, target_crop=True,
                             paths=[sample_zip], expected_split="validation")
            if [r["sample_id"] for r in self.rows] != list(sample_ids):
                raise ValueError("BEV 표본 순서가 예시 입력과 다릅니다.")
            self.v = torch.from_numpy(velocity)
            self.in_channels += 4

        def __getitem__(self, idx):
            views, *targets = super().__getitem__(idx)
            return (*views, self.v[idx]), *targets

    data = Sample()
    net = configure(train.network(data.in_channels, "20cm", 64, 0.2, True, "relu", model_type="resnet",
                                  time_head=True, target_crop=True, time_detach=True), "avg").to(device)
    net.load_state_dict(torch.load(ck / "best.pt", map_location=device, weights_only=True))
    mean, std = torch.tensor(scaler["mean"]), torch.tensor(scaler["std"])

    def forward(model, images, target):
        full, crop, v = images
        z = ((v - mean) / std).to(target)
        def view(x):
            return train_velocity.augment(x.to(target, dtype=torch.float32), z)
        return model(view(full), view(crop))

    train.forward_batch = forward
    loader = train.make_loader(data, 64, 0, str(device))
    score, _, time = train.predict(net, loader, np.arange(len(data)), device, summary["prior_shift_logit"], True)
    return score.astype(np.float64), time


def report(name, y, lead, score, reference, threshold):
    hit = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, hit, labels=[0, 1]).ravel()
    t = np.round(lead, 1)
    early = (y == 1) & (t > 2) & (t <= 3)
    diff = float(np.abs(score - reference).max())
    changed = int((hit != (reference >= threshold)).sum())
    print(f"[{name}] 표본 {len(y)}건(양성 {int(y.sum())}건), threshold {threshold:.6f}")
    print(f"  AP {average_precision_score(y, score):.4f}, TP {tp} / FP {fp} / FN {fn} / TN {tn}, "
          f"2~3초 전 검출 {int(hit[early].sum())}/{int(early.sum())}")
    print(f"  원래 Validation 점수와의 최대 차이 {diff:.2e}, 판정이 바뀐 표본 {changed}건")
    return diff, changed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=["A", "C", "D"], default=["A", "C", "D"])
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    a = p.parse_args()
    with np.load(SAMPLE / "validation_sample.npz") as s:
        s = {k: s[k] for k in s.files}
    y, lead = s["label"], s["lead_time_s"]
    ok = True
    print("예시 표본은 Validation에서 진입 시점별 양성 40건씩과 무작위 음성 280건을 뽑은 것이다.")
    print("무작위 음성은 대부분 구분하기 쉬워 AP가 전체 Validation보다 높게 나오므로, 성능은 보고서 Table 6과 Table 23을 기준으로 한다.")
    if "A" in a.models:
        meta = json.loads((ROOT / "checkpoints/boosting/meta.json").read_text("utf8"))
        score = predict_boosting(ROOT / "checkpoints/boosting", s["X_selected"])
        diff, changed = report("A. Boosting ensemble", y, lead, score, s["reference_A"], meta["threshold"])
        ok &= diff <= TOLERANCE["A"] and changed == 0
    if "C" in a.models:
        meta = json.loads((ROOT / "checkpoints/tcn/meta.json").read_text("utf8"))
        score = predict_tcn(ROOT / "checkpoints/tcn", s["tcn_input"])
        diff, changed = report("C. TCN (cpu)", y, lead, score, s["reference_C"], meta["threshold"])
        ok &= diff <= TOLERANCE["C"] and changed == 0
    if "D" in a.models:
        import torch
        device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else
                              ("cpu" if a.device == "auto" else a.device))
        score, time = predict_bev(SAMPLE / "bev_validation_sample.zip", s["sample_id"], s["bev_velocity"], device)
        diff, changed = report(f"D. 결합 BEV ({device.type})", y, lead, score, s["reference_D"], THRESHOLD_D)
        print(f"  진입 시간 예측의 최대 차이 {float(np.abs(time - s['reference_D_time']).max()):.2e}초")
        ok &= diff <= TOLERANCE["D"] and changed == 0
    print("결과: 원래 예측과 일치" if ok else "결과: 원래 예측과 다름")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
