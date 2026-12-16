"""공통 데이터에서 Train 행만 선택하고 주행 구간 단위로 나눈다."""
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.dataset import BASIC_FEATURES, load_dataset
from src.paths import DATASET_DIR

SEED = 1729
FEATURES = {8: "basic", 64: "motion", 76: "selected", 99: "engineered"}


@dataclass
class TrainData:
    X: np.ndarray
    y: np.ndarray
    ids: np.ndarray
    groups: np.ndarray
    names: list
    created: str


def load_train(features=76):
    root = Path(os.environ.get("WAYMO_DATA_DIR") or DATASET_DIR).expanduser()
    if not (root / "inputs.npz").is_file():
        raise FileNotFoundError(f"{root}에 inputs.npz가 없습니다. WAYMO_DATA_DIR을 확인하세요.")
    data = load_dataset(root)
    mask = data.mask("train")
    names = {8: BASIC_FEATURES, 64: data.motion_names, 76: data.selected_names,
             99: data.engineered_names}[features]
    X = getattr(data, FEATURES[features])[mask]
    if X.shape[1] != features or np.isinf(X).any():
        raise ValueError("입력 열 개수 또는 무한대 값을 확인하세요.")
    groups = np.array([row["segment_id"] for row, keep in zip(data.rows, mask) if keep])
    return TrainData(X, data.y[mask], data.ids[mask], groups, list(names),
                     data.info.get("created_utc", "unknown"))


def partitions(data):
    """Train 기준 인덱스를 반환한다. 외부 5분할, 내부 4분할."""
    y, groups = data.y, data.groups
    outer_cv = GroupKFold(5)
    for fold, (pool, outer) in enumerate(outer_cv.split(data.X, y, groups), 1):
        inner = StratifiedGroupKFold(4, shuffle=True, random_state=SEED + fold)
        a, b = next(inner.split(pool, y[pool], groups[pool]))
        fit, monitor = pool[a], pool[b]
        parts = [fit, monitor, outer]
        if sum(len(np.unique(groups[p])) for p in parts) != len(np.unique(groups)):
            raise ValueError("분할 간 주행 구간 중복")
        if any(len(np.unique(y[p])) != 2 for p in parts):
            raise ValueError("각 구간에 양성과 음성이 모두 필요합니다.")
        yield fit, monitor, outer


def describe(data, splits):
    # Part A와 분할을 대조할 수 있도록 같은 순서로 해싱한다.
    fold_ids = np.zeros(len(data.y), dtype=int)
    for i, (_, _, outer) in enumerate(splits, 1):
        if fold_ids[outer].any():
            raise ValueError("Outer 중복")
        fold_ids[outer] = i
    if not fold_ids.all():
        raise ValueError("Outer 누락")
    digest = hashlib.sha256()
    for sample, fold in zip(data.ids, fold_ids):
        digest.update(f"{sample}:{fold}\n".encode())
    return dict(created_utc=data.created, train=len(data.y), positives=int(data.y.sum()),
                features=data.X.shape[1], missing=int(np.isnan(data.X).sum()),
                groups=len(np.unique(data.groups)), fold_hash=digest.hexdigest())


def preprocess(X, fit):
    # Fit에서만 중앙값과 표준화 계수를 추정한다.
    pipeline = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             StandardScaler())
    pipeline.fit(X[fit])
    return pipeline
