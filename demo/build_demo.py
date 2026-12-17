# 제출용 데모 자료를 만든다. 전체 Train과 Validation 데이터가 있는 환경에서 한 번만 실행한다.
# 1. 3장의 최종 설정으로 Boosting 세 모델을 전체 Train에서 학습해 checkpoints/boosting에 저장한다.
# 2. 저장한 파일을 다시 불러와 Validation 전체를 예측하고 기록된 AP와 TP·FP가 같은지 확인한다.
# 3. Validation에서 예시 표본을 뽑아 정형 입력, BEV 입력과 두 모델의 원래 점수를 demo/sample에 저장한다.
# Test 데이터는 읽지 않는다.
import argparse
import csv
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "03_tabular_model"))
import common as c  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

THRESHOLD_A = 0.04938201205627707
EXPECTED_A = (0.8842302461523264, 306, 46)
EXPECTED_C = (0.7024756118775755, 268, 141)
THREADS = 10


def rows(path, split):
    with path.open(encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def load_split(data, split, ix):
    labels = rows(data / "labels.csv", split)
    info = {r["sample_id"]: r for r in rows(data / "samples.csv", split)}
    ids = np.array([r["sample_id"] for r in labels])
    y = np.array([int(r["label"]) for r in labels])
    lead = np.array([float(info[k]["lead_time_s"] or "nan") for k in ids])
    seg = np.array([info[k]["segment_id"] for k in ids])
    with np.load(data / "inputs.npz") as z:
        index = {str(k): i for i, k in enumerate(z["sample_id"])}
        pos = np.array([index[k] for k in ids])
        x = np.ascontiguousarray(z["X_engineered"][pos][:, ix], dtype=np.float64)
        velocity = z["X_sequence"][pos][:, -1, :, 2:4].reshape(len(ids), 4).astype(np.float32)
    return ids, y, lead, seg, x, velocity


def tcn_inputs(data, ids):
    # 5장과 같이 기준 차량의 길이·폭을 뺀 11 frame × 12 channel 입력을 만든다.
    with np.load(data / "inputs.npz") as z:
        index = {str(k): i for i, k in enumerate(z["sample_id"])}
        seq = z["X_sequence"][np.array([index[k] for k in ids])]
    return np.concatenate((seq[:, :, 0, :5], seq[:, :, 1, :]), axis=-1).astype(np.float32)


def add_tcn(data, demo):
    # 5장 최종 TCN 가중치로 Validation 전체를 예측해 기록과 같은지 확인한 뒤 예시 표본에 입력과 점수를 더한다.
    labels = rows(data / "labels.csv", "validation")
    ids = np.array([r["sample_id"] for r in labels])
    y = np.array([int(r["label"]) for r in labels])
    ck = ROOT / "checkpoints/tcn"
    meta = json.loads((ck / "meta.json").read_text("utf8"))
    score = demo.predict_tcn(ck, tcn_inputs(data, ids))
    tn, fp, fn, tp = confusion_matrix(y, score >= meta["threshold"]).ravel()
    ap = average_precision_score(y, score)
    print("Validation C", ap, tp, fp, flush=True)
    assert abs(ap - EXPECTED_C[0]) < 1e-4 and (tp, fp) == EXPECTED_C[1:], "TCN 가중치가 기록과 다릅니다."
    path = ROOT / "demo/sample/validation_sample.npz"
    with np.load(path) as s:
        s = {k: s[k] for k in s.files}
    pos = {k: i for i, k in enumerate(ids)}
    o = np.array([pos[k] for k in s["sample_id"]])
    s["tcn_input"] = tcn_inputs(data, s["sample_id"])
    s["reference_C"] = score[o]
    np.savez_compressed(path, **s)
    print("sample updated with TCN", len(o))


def train_boosting(data, out):
    cfg = json.loads((ROOT / "03_tabular_model/results/stage5_search.json").read_text("utf8"))
    assert c.versions() == cfg["versions"], "requirements.txt의 버전과 다릅니다."
    names = json.loads((data / "feature_names.json").read_text("utf8"))
    selected = names["selected_engineered"]
    ix = [names["X_engineered"].index(k) for k in selected]
    ids, y, _, seg, x, _ = load_split(data, "train", ix)
    _, fold = c.make_folds(y, seg)
    assert c.data_hash(x, selected, y, ids, fold) == cfg["data_hash"], "Train 구축본이 다릅니다."
    ratio = float((y == 0).sum() / y.sum())
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=THREADS):
        for lib in ["hgb", "xgboost", "lightgbm"]:
            h = cfg["chosen"][lib]
            model = c.make_search_model(lib, h["config"], h["rounds"], ratio if lib == "xgboost" else 1.0, THREADS)
            model.fit(x, y)
            if lib == "hgb":
                joblib.dump(model, out / "hgb.joblib")
            elif lib == "xgboost":
                model.save_model(out / "xgboost.json")
            else:
                # LightGBM 파일 함수는 한글 경로를 처리하지 못해 문자열로 저장한다.
                (out / "lightgbm.txt").write_text(model.booster_.model_to_string(), encoding="utf8")
            print(lib, "saved", flush=True)
    meta = dict(features=selected, positive_weight_ratio=ratio, threshold=THRESHOLD_A,
                threshold_source="Train OOF F1 최대값(3.5절)", versions=c.versions(),
                train_data_hash=cfg["data_hash"])
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
    return ix


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "data/dataset")
    p.add_argument("--bev", type=Path, default=ROOT / "data/bev_sequences")
    p.add_argument("--bev-reference", type=Path, required=True,
                   help="결합 BEV의 원래 Validation 예측(predictions_validation.csv)")
    p.add_argument("--per-bin", type=int, default=40)
    p.add_argument("--negatives", type=int, default=280)
    p.add_argument("--add-tcn", action="store_true", help="이미 만든 예시 표본에 TCN 입력과 점수만 추가한다.")
    a = p.parse_args()
    sys.path.insert(0, str(ROOT / "demo"))
    import predict_demo as demo

    if a.add_tcn:
        add_tcn(a.data, demo)
        return
    ix = train_boosting(a.data, ROOT / "checkpoints/boosting")
    ids, y, lead, _, x, velocity = load_split(a.data, "validation", ix)
    score_a = demo.predict_boosting(ROOT / "checkpoints/boosting", x)
    tn, fp, fn, tp = confusion_matrix(y, score_a >= THRESHOLD_A).ravel()
    ap = average_precision_score(y, score_a)
    print("Validation A", ap, tp, fp, flush=True)
    assert abs(ap - EXPECTED_A[0]) < 1e-9 and (tp, fp) == EXPECTED_A[1:], "저장한 모델이 기록과 다릅니다."

    with a.bev_reference.open(encoding="utf-8-sig") as f:
        ref_d = {r["sample_id"]: (float(r["score"]), float(r["time_pred_s"])) for r in csv.DictReader(f)}
    assert set(ref_d) == set(ids)

    rng = np.random.default_rng(1729)
    t = np.round(lead, 1)
    pick = []
    for i in range(3):
        pool = np.flatnonzero((y == 1) & (t > i) & (t <= i + 1))
        pick += rng.choice(pool, a.per_bin, replace=False).tolist()
    pick += rng.choice(np.flatnonzero(y == 0), a.negatives, replace=False).tolist()
    pick = np.array(sorted(pick))
    chosen = set(ids[pick])

    sample = ROOT / "demo/sample"
    sample.mkdir(parents=True, exist_ok=True)
    members = {}
    manifest = None
    with ZipFile(sample / "bev_validation_sample.zip", "w", ZIP_DEFLATED) as zout:
        for n in range(900, 912):
            with ZipFile(a.bev / f"validation_{n:05d}.zip") as zin:
                m = json.loads(zin.read("manifest.json"))
                if manifest is None:
                    manifest = {k: v for k, v in m.items() if k not in ("samples", "source")}
                    manifest["source"] = "validation_00900~00911 excerpt"
                    manifest["samples"] = []
                for r in m["samples"]:
                    if r["sample_id"] in chosen:
                        name = f"{len(members):06d}.npz"
                        zout.writestr(name, zin.read(r["member"]))
                        members[r["sample_id"]] = name
                        manifest["samples"].append({**r, "member": name})
        assert set(members) == chosen
        zout.writestr("manifest.json", json.dumps(manifest))
    order = [r["sample_id"] for r in manifest["samples"]]
    pos = {k: i for i, k in enumerate(ids)}
    o = np.array([pos[k] for k in order])
    names = json.loads((a.data / "feature_names.json").read_text("utf8"))["selected_engineered"]
    np.savez_compressed(sample / "validation_sample.npz", sample_id=np.array(order), label=y[o], lead_time_s=lead[o],
                        X_selected=x[o], feature_names=np.array(names), bev_velocity=velocity[o],
                        reference_A=score_a[o], reference_D=np.array([ref_d[k][0] for k in order]),
                        reference_D_time=np.array([ref_d[k][1] for k in order]))
    print("sample", len(order), "positives", int(y[o].sum()))


if __name__ == "__main__":
    main()
