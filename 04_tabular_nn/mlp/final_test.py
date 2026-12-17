"""고정한 Residual MLP + Gap을 검증한다. --test를 지정한 경우에만 Test를 평가한다."""
import argparse
import csv
import hashlib
from importlib import import_module
import json
from pathlib import Path

import numpy as np
import torch

from . import ROOT, team
from .dataset import TrainData
from .feature_sets import make_extra, variant
from .final_fit import load_json, scores, sha

metrics = import_module("07_evaluation.frozen_eval").metrics
RESULTS = team / "results" / "final_evaluation"


def sample_hash(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def sample_index(data):
    groups = {"train": {}, "validation": {}, "test": {}}
    with (data / "samples.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            part = groups[row["split"]]
            key = row["sample_id"]
            if key in part or not row["segment_id"]:
                raise ValueError("표본 ID 중복 또는 주행 구간 누락")
            part[key] = row["segment_id"]

    test = groups["test"]
    for split in ("train", "validation"):
        dev = groups[split]
        if test.keys() & dev.keys() or set(test.values()) & set(dev.values()):
            raise ValueError(f"{split}과 Test가 겹칩니다.")
    digest = sample_hash(test)
    for key in ("A", "D"):
        ref = load_json(RESULTS / f"{key}_test.json")
        if (len(test), digest) != (ref["n"], ref["sample_hash"]):
            raise ValueError(f"{key}와 Test 표본이 다릅니다.")
    return groups


def inputs(data, split, groups, model):
    names = load_json(data / "feature_names.json")
    selected = names["selected_engineered"]
    fields = [names["X_engineered"].index(k) for k in selected]
    with (data / "labels.csv").open(encoding="utf-8-sig") as f:
        ids = [r["sample_id"] for r in csv.DictReader(f) if r["split"] == split]
    if len(ids) != len(groups) or set(ids) != groups.keys():
        raise ValueError("표본 목록과 분할이 일치하지 않습니다.")
    with np.load(data / "inputs.npz") as z:
        keys = z["sample_id"]
        index = {k: i for i, k in enumerate(keys)}
        if len(index) != len(keys):
            raise ValueError("입력 표본 ID가 중복되었습니다.")
        rows = np.array([index[k] for k in ids])
        x = z["X_engineered"][np.ix_(rows, fields)].astype(float)
        seq, bev = z["X_sequence"][rows], z["X_bev_packed"][rows]
    d = TrainData(x, None, np.array(ids), np.array([groups[k] for k in ids]),
                  selected, model["created_utc"])
    features = variant(d, make_extra(d, seq, bev), "G")
    if features.names != model["names"] or features.X.shape != (len(ids), 83):
        raise ValueError("최종 모델의 입력과 다릅니다.")
    return features


def evaluate(data, split, groups, run, model):
    d = inputs(data, split, groups, model)
    with torch.inference_mode():
        pred = scores(run / "G", model, d.X, d.names)
    if pred.shape != d.ids.shape or not np.isfinite(pred).all():
        raise ValueError("예측값을 확인하세요.")
    if split == "validation":
        with np.load(run / "validation.npz") as saved:
            np.testing.assert_array_equal(d.ids, saved["ids"])
            np.testing.assert_array_equal(pred, saved["G"])
    else:
        with (run / "B_test_scores.npz").open("xb") as f:
            np.savez_compressed(f, ids=d.ids, scores=pred)

    # 정답과 진입 시각은 추론이 끝난 다음에만 평가에 사용한다.
    with (data / "labels.csv").open(encoding="utf-8-sig") as f:
        labels = {r["sample_id"]: int(r["label"]) for r in csv.DictReader(f)
                  if r["split"] == split}
    with (data / "samples.csv").open(encoding="utf-8-sig") as f:
        times = {r["sample_id"]: float(r["lead_time_s"] or "nan")
                 for r in csv.DictReader(f) if r["split"] == split}
    y = np.array([labels[k] for k in d.ids])
    lead = np.array([times[k] for k in d.ids])
    result = metrics(d.ids.tolist(), y, lead, pred, model["threshold"])
    result.update(model="B", model_name=model["model"], features=len(d.names),
                  split=split, training_or_weight_hash=model["checksums"]["best.pt"],
                  positives=int(y.sum()), segments=len(set(d.groups)))
    result["missing_lead"] = result["positives"] - sum(n for _, n in result["bins"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=team / "data" / "dataset")
    parser.add_argument("--run", type=Path, help="최종 학습 기록과 G 가중치를 저장한 폴더")
    parser.add_argument("--test", action="store_true", help="검증을 통과한 뒤 Test 1회 평가")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_json(ROOT / "results" / "final_model.json")
    run = args.run or ROOT / "runs" / model["run"]
    frozen = load_json(run / "frozen.json")
    record = frozen["models"]["G"]
    if model != load_json(run / "final_model.json") or model["key"] != "G":
        raise ValueError("선정한 모델이 아닙니다.")
    if any(record[k] != model[k] for k in ("threshold", "config", "names", "checksums")):
        raise ValueError("학습 당시 고정한 설정과 다릅니다.")
    if load_json(args.data / "dataset_info.json")["created_utc"] != model["created_utc"]:
        raise ValueError("학습에 사용한 데이터 구축본을 확인하세요.")
    groups = sample_index(args.data)
    val = evaluate(args.data, "validation", groups["validation"], run, model)
    ref = load_json(ROOT / "results" / "stage8_validation.json")["metrics"]["G"]
    keys = {"ap": "average_precision", "auc": "roc_auc", "tp": "true_positive",
            "fp": "false_positive", "tn": "true_negative", "fn": "false_negative"}
    for k in (*keys, "precision", "recall", "f1", "threshold", "bins"):
        np.testing.assert_allclose(val[k], ref[keys.get(k, k)], rtol=0, atol=1e-12)
    print(json.dumps(val, ensure_ascii=False, indent=2, allow_nan=False))
    if not args.test:
        return

    output = RESULTS / "B_test.json"
    if output.exists() or (run / "B_test_scores.npz").exists() or model["test_evaluated"]:
        raise FileExistsError("기존 Test 평가가 있습니다.")
    with (run / "B_test.lock").open("x") as lock:
        lock.write(sha(run / "frozen.json"))
    result = evaluate(args.data, "test", groups["test"], run, model)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    with output.open("x", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
