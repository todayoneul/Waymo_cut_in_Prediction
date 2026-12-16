"""Train 분할 검증, 실행 기록과 예측 후 분석."""
import csv
import hashlib
import os
import platform
from datetime import datetime
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score

from src.dataset import FUTURE_FIELDS
from src.paths import DATASET_DIR
from .dataset import SEED, describe, load_train, partitions
from .train import HOME, save_json

BASE = dict(features=76, hidden=64, activation="relu", dropout=0., batch_norm=False,
            optimizer="adamw", lr=.001, weight_decay=.0001, batch=256, pos_weight=1.,
            seed=SEED, epochs=100, patience=8, min_delta=.001, clip=1.,
            device="cpu", loss="BCEWithLogitsLoss", diagnose_fit=True, quiet=True)


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def prepare():
    torch.set_num_threads(1)
    d = load_train()
    if len(set(d.ids)) != len(d.y) or set(d.names) & set(FUTURE_FIELDS) or len(set(d.names)) != 76:
        raise ValueError("표본 ID 또는 입력 열 확인 필요")
    splits = list(partitions(d))
    info = describe(d, splits)
    info.update(inputs=digest(d.names, d.X), labels=digest(d.ids, d.y, d.groups),
                split_ids=digest(*(idx for split in splits for idx in split)),
                names=list(d.names))
    return d, splits, info


def metadata(ids, split="train"):
    """예측 후 sample_id로 진입 시간과 기준차 유형을 연결한다."""
    path = Path(os.environ.get("WAYMO_DATA_DIR") or DATASET_DIR).expanduser()/"samples.csv"
    wanted = set(ids)
    matched = {}
    with path.open(encoding="utf-8-sig") as fp:
        for row in csv.DictReader(fp):
            key = row["sample_id"]
            if row["split"] == split and key in wanted:
                if key in matched:
                    raise ValueError("표본 중복")
                matched[key] = (float(row["lead_time_s"] or "nan"), row["reference_type"])
    if len(matched) != len(ids):
        raise ValueError("예측 ID와 표본 불일치")
    lead, types = zip(*(matched[key] for key in ids))
    return np.array(lead), np.array(types)


def cap_threshold(y, scores, limit):
    """오탐 한도 안에서 가장 많은 표본을 포함한다. 동점은 쪼개지 않는다."""
    if limit < 0 or not np.isfinite(scores).all():
        raise ValueError("오탐 한도 또는 점수 확인 필요")
    negatives = np.sort(scores[y == 0])[::-1]
    if len(negatives) <= limit:
        return float(scores.min())
    permitted = scores[scores > negatives[limit]]
    return float(permitted.min()) if permitted.size else float(np.nextafter(scores.max(), np.inf, dtype=np.float64))


def details(y, scores, decision, meta):
    lead, types = meta
    times = {}
    for name, lo, hi in [("0-1",0,1.005), ("1-2",1.005,2.005), ("2-3",2.005,9)]:
        mask = (y == 1) & (lead > lo) & (lead <= hi)
        times[name] = [int(decision[mask].sum()), int(mask.sum())]
    by_type = {}
    for name in np.unique(types):
        m = types == name
        ap = float(average_precision_score(y[m], scores[m])) if len(np.unique(y[m]))==2 else None
        by_type[str(name)] = dict(n=int(m.sum()), prevalence=float(y[m].mean()), ap=ap)
    return dict(times=times, by_type=by_type, missing_lead=int(((y==1)&~np.isfinite(lead)).sum()))


def create_run(mode, info):
    key = datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-" + mode
    path = HOME/"runs"/key
    path.mkdir(parents=True)
    result = dict(mode=mode, run=key, data=info, rows=[], versions=dict(
        python=platform.python_version(), torch=str(torch.__version__),
        sklearn=sklearn.__version__, numpy=np.__version__))
    save_json(path/"run.json", result)
    print(key, flush=True)
    return path, result
