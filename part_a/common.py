"""노트북이 함께 쓰는 함수: train 입력, 공통 fold, 실험 실행·재개, 평가, 짝 비교, bootstrap.

기준 문서는 docs/plan.md다. validation·test는 다루지 않는다.
팀 저장소(Waymo_cut_in_Prediction)는 고치지 않고 데이터 로더(src.dataset)와 baseline 모델(src.models)만 읽어 쓴다.
"""
import hashlib
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GroupKFold

# 경로. 다른 위치면 환경 변수 WAYMO_TEAM_REPO, WAYMO_DATA_DIR로 지정한다.
ROOT = Path(__file__).resolve().parent                    # 이 폴더: 코드·노트북·결과·그림
# 팀 저장소: 이 폴더가 팀 저장소 안(part_a/)에 있으면 그 저장소, 아니면 이 폴더 아래의 Waymo_cut_in_Prediction
TEAM = Path(os.environ.get("WAYMO_TEAM_REPO") or (
    ROOT.parent if (ROOT.parent / "src/dataset.py").is_file() else ROOT / "Waymo_cut_in_Prediction"))
DATA_DIR = Path(os.environ.get("WAYMO_DATA_DIR") or next(
    (p for p in (ROOT / "waymo_dataset/dataset", TEAM / "data/dataset") if (p / "inputs.npz").is_file()),
    ROOT / "waymo_dataset/dataset"))
RUN_DIR = ROOT / "runs"          # fold별 예측 캐시 (Git 제외)
RESULT_DIR = ROOT / "results"
FIGURE_DIR = ROOT / "figures"
BASELINE_METRICS = TEAM / "results/baseline/metrics_train_cv.json"
if not (TEAM / "src/dataset.py").is_file():
    raise FileNotFoundError(f"팀 저장소를 찾지 못했다: {TEAM}. WAYMO_TEAM_REPO로 지정한다.")
if str(TEAM) not in sys.path:
    sys.path.insert(0, str(TEAM))

from src.dataset import BASIC_FEATURES, evaluate, load_dataset, validation_threshold  # noqa: E402

SEED = 1729
FEATURE_SETS = ("basic_8", "motion_64", "selected_76", "engineered_99")
PACKAGES = ("numpy", "scikit-learn", "pandas", "xgboost", "lightgbm")
# 진입까지 남은 시간 구간. 경계는 scripts/train_baseline.py와 같이 0.005초 여유를 둔다.
LEAD_1S = (("0-1s", 0.0, 1.005), ("1-2s", 1.005, 2.005), ("2-3s", 2.005, 9.0))
LEAD_HALF = (("0-0.5s", 0.0, 0.505), ("0.5-1s", 0.505, 1.005), ("1-1.5s", 1.005, 1.505),
             ("1.5-2s", 1.505, 2.005), ("2-2.5s", 2.005, 2.505), ("2.5-3s", 2.505, 9.0))


def versions():
    return {p: version(p) for p in PACKAGES}


@dataclass
class TrainData:
    X: dict              # 입력 이름 -> train 행렬
    names: dict          # 입력 이름 -> feature 이름 목록
    y: np.ndarray
    ids: np.ndarray
    groups: np.ndarray   # segment_id
    lead: np.ndarray     # 진입까지 남은 시간. 평가용으로만 쓴다
    ref_type: np.ndarray  # 기준 차량 종류. 평가용으로만 쓴다


def load_train(data_dir=None, feature_sets=FEATURE_SETS):
    """train만 남긴다. 입력은 X_basic 또는 X_engineered의 열이고 samples.csv의 미래 정보는 입력에 넣지 않는다."""
    return load_split("train", data_dir, feature_sets)


def load_split(split, data_dir=None, feature_sets=FEATURE_SETS):
    """한 분할만 남긴다. test는 최종 평가 전까지 읽지 않으므로 막는다."""
    if split not in ("train", "validation"):
        raise ValueError(f"{split}은 이 저장소에서 읽지 않는다 (train·validation만 허용).")
    data = load_dataset(Path(data_dir or DATA_DIR))
    keep = data.mask(split)
    lists = {"basic_8": None, f"motion_{len(data.motion_names)}": data.motion_names,
             f"selected_{len(data.selected_names)}": data.selected_names,
             f"engineered_{len(data.engineered_names)}": data.engineered_names}
    X, names = {}, {}
    for key in feature_sets:
        if key not in lists:
            raise ValueError(f"입력 {key}가 이 데이터셋에 없다. 가능한 값: {list(lists)}")
        if lists[key] is None:
            X[key] = np.ascontiguousarray(data.basic[keep])
            names[key] = list(BASIC_FEATURES)
        else:
            cols = [data.engineered_names.index(n) for n in lists[key]]
            X[key] = np.ascontiguousarray(data.engineered[np.ix_(keep, cols)])
            names[key] = list(lists[key])
    rows = [row for row, k in zip(data.rows, keep) if k]
    out = TrainData(X=X, names=names, y=data.y[keep], ids=data.ids[keep],
                    groups=np.array([r["segment_id"] for r in rows]),
                    lead=np.array([float(r["lead_time_s"]) if r["lead_time_s"] else np.nan for r in rows]),
                    ref_type=np.array([r["reference_type"] for r in rows]))
    return out


def make_folds(y, groups):
    """baseline과 같은 GroupKFold(5) 분할. 표본별 fold 번호(1~5)와 해시를 함께 돌려준다."""
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups))
    fold_id = np.zeros(len(y), dtype=np.int8)
    for i, (fit, held) in enumerate(folds, 1):
        assert not np.intersect1d(groups[fit], groups[held]).size
        fold_id[held] = i
    return folds, fold_id


def fold_hash(ids, fold_id):
    digest = hashlib.sha256()
    for sample, fold in zip(ids, fold_id):
        digest.update(f"{sample}:{fold}\n".encode())
    return digest.hexdigest()


def data_hash(X, names, y, ids, fold_id):
    digest = hashlib.sha256(json.dumps(names).encode())
    for array in (X, y, fold_id):
        digest.update(np.ascontiguousarray(array).view(np.uint8))
    digest.update("\n".join(ids).encode())
    return digest.hexdigest()


def save_folds(path, ids, fold_id, groups):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        with np.load(path) as saved:
            assert np.array_equal(saved["sample_id"], ids) and np.array_equal(saved["fold"], fold_id), \
                f"저장된 fold 배정({path})과 지금 fold가 다르다."
        return path
    np.savez_compressed(path, sample_id=ids, fold=fold_id, segment_id=groups)
    return path


# 1단계 설정(plan.md 5절). 학습률 0.07 · 200회 · L2 1.0 · seed 1729 · 잎 15개.
EXPERIMENTS = {  # 설정 이름: (모델, 학습 fold의 음성/양성 비를 양성 가중치로 쓰는가)
    "A0": ("hgb", False),       # class_weight="balanced"가 모델 안에서 가중치를 정한다
    "A1": ("xgboost", False),
    "A2": ("xgboost", True),
    "A3": ("lightgbm", False),
    "A4": ("lightgbm", True),
}


def make_model(name, weight=1.0, threads=4):
    """1단계 모델. A0는 baseline과 같은 src.models.boosting을 쓴다."""
    if name == "hgb":
        from src.models import boosting
        return boosting(0.07, 15, 60, 200, "balanced")
    common = dict(n_estimators=200, learning_rate=0.07, reg_lambda=1.0, random_state=SEED,
                  n_jobs=threads, scale_pos_weight=weight)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(tree_method="hist", device="cpu", grow_policy="lossguide", max_leaves=15,
                             max_depth=0, **common)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(device_type="cpu", num_leaves=15, min_child_samples=60, verbosity=-1, **common)
    raise ValueError(name)


def run_setting(label, X, data, feature_set, folds, fold_hash_value, root, threads, log=print):
    """EXPERIMENTS의 한 설정을 한 입력에서 교차검증한다. 설정이 같으면 저장 폴더도 같아 다시 학습하지 않는다."""
    name, balanced = EXPERIMENTS[label]
    fold_id = np.zeros(len(data.y), dtype=np.int8)
    for i, (_, held) in enumerate(folds, 1):
        fold_id[held] = i
    settings = dict(label=label, feature_set=feature_set, folds=fold_hash_value,
                    data=data_hash(X, data.names[feature_set], data.y, data.ids, fold_id),
                    model=make_model(name, 1.0, threads).get_params(), balanced=balanced,
                    versions=versions(), threads=threads)
    return run_cv(label, lambda w: make_model(name, w, threads), X, data.y, data.ids, folds,
                  Path(root) / feature_set, settings, threads, balanced=balanced, log=log)


def run_cv(label, build, X, y, ids, folds, root, settings, threads, balanced=False, log=print):
    """5-fold 교차검증 예측을 만든다. fold마다 예측을 저장하고, 다시 실행하면 끝난 fold는 읽기만 한다.

    build(weight)는 양성 가중치 weight를 받아 학습 전 모델을 돌려준다. balanced이면 학습 fold의 음성/양성 비를 넣는다.
    settings에는 데이터 해시·모델 설정·버전·스레드 수를 담는다. 이 값의 해시로 저장 폴더를 나눈다.
    """
    from threadpoolctl import threadpool_limits
    key = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:16]
    folder = Path(root) / label / key
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(json.dumps(settings, indent=2, sort_keys=True, default=str))
    oof = np.full(len(y), np.nan)
    seconds = []
    for i, (fit, held) in enumerate(folds, 1):
        path = folder / f"fold_{i}.npz"
        if path.is_file():
            with np.load(path) as saved:
                assert np.array_equal(saved["sample_id"], ids[held]), f"{path}의 표본 순서가 다르다."
                scores, elapsed = saved["scores"], saved["seconds"].item()
            status = "저장값"
        else:
            npos = y[fit].sum()
            weight = (len(fit) - npos) / npos if balanced else 1.0
            model = build(weight)
            start = time.perf_counter()
            with threadpool_limits(limits=threads):
                model.fit(X[fit], y[fit])
                scores = model.predict_proba(X[held])[:, 1]
            elapsed = time.perf_counter() - start
            with tempfile.NamedTemporaryFile(dir=folder, suffix=".npz", delete=False) as tmp:
                np.savez_compressed(tmp, sample_id=ids[held], scores=scores, seconds=elapsed)
            Path(tmp.name).replace(path)
            status = "학습"
        oof[held] = scores
        seconds.append(float(elapsed))
        log(f"{label} fold {i}/5 · {status} · {elapsed:.1f}초")
    assert np.isfinite(oof).all()
    return oof, seconds, folder


# ---------- 평가 ----------

def lead_masks(y, lead, bins):
    return {name: (y == 1) & (lead > lo) & (lead <= hi) for name, lo, hi in bins}


def recall_by_lead(y, scores, lead, threshold, bins=LEAD_HALF):
    out = {}
    for name, pick in lead_masks(y, lead, bins).items():
        found = int((scores[pick] >= threshold).sum())
        out[name] = {"found": found, "total": int(pick.sum()), "recall": found / pick.sum() if pick.any() else None}
    return out


def ap_by_lead(y, scores, lead, bins=LEAD_1S):
    """해당 구간의 양성과 전체 음성만으로 계산한 AP."""
    out = {}
    for name, pick in lead_masks(y, lead, bins).items():
        sub = pick | (y == 0)
        out[name] = float(average_precision_score(y[sub], scores[sub]))
    return out


def ap_by_ref(y, scores, ref_type):
    return {t: float(average_precision_score(y[ref_type == t], scores[ref_type == t]))
            for t in ("waymo_sdc", "other_vehicle")}


def fold_ap(y, scores, folds):
    return [float(average_precision_score(y[h], scores[h])) for _, h in folds]


def summarize(y, scores, lead, ref_type, folds):
    """AP(모은 OOF), fold별 AP, OOF F1 최대 임계값 기준 지표, 나눠 보기."""
    threshold = validation_threshold(y, scores)
    out = evaluate(y, scores, threshold)
    out["fold_ap"] = fold_ap(y, scores, folds)
    out["recall_by_lead_1s"] = recall_by_lead(y, scores, lead, threshold, LEAD_1S)
    out["recall_by_lead_half"] = recall_by_lead(y, scores, lead, threshold, LEAD_HALF)
    out["ap_by_lead_1s"] = ap_by_lead(y, scores, lead)
    out["ap_by_reference_type"] = ap_by_ref(y, scores, ref_type)
    return out


def at_precision(y, scores, lead, target):
    """precision이 target 이상인 지점 중 재현율이 가장 높은 지점(plan.md 4절 조기 탐지).

    target은 반올림하지 않은 재현 A0 precision을 넣는다. 지점이 없으면 None.
    """
    precision, recall, cut = precision_recall_curve(y, scores)
    eligible = np.flatnonzero(precision[:-1] >= target)
    if not eligible.size:
        return None
    i = eligible[np.argmax(recall[eligible])]
    if np.sum(recall[eligible] == recall[i]) > 1:  # 재현율이 같으면 더 높은 임계값
        i = eligible[recall[eligible] == recall[i]].max()
    threshold = float(cut[i])
    pred = scores >= threshold
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    early = recall_by_lead(y, scores, lead, threshold, LEAD_1S)["2-3s"]
    return {"threshold": threshold, "precision": tp / (tp + fp), "recall": tp / int(y.sum()),
            "true_positive": tp, "false_positive": fp,
            "early_2_3s_found": early["found"], "early_2_3s_total": early["total"],
            "recall_by_lead_half": recall_by_lead(y, scores, lead, threshold, LEAD_HALF)}


# ---------- 짝 비교와 bootstrap ----------

class _SortedAP:
    """한 모델의 점수 순서를 한 번 정렬해 두고, 표본 가중치만 바꿔 AP를 빠르게 계산한다.

    sklearn.metrics.average_precision_score와 같은 정의다(같은 점수는 한 지점으로 묶는다).
    """

    def __init__(self, y, scores):
        order = np.argsort(-scores, kind="mergesort")
        s = scores[order]
        self.order, self.y = order, y[order].astype(float)
        self.last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]  # 같은 점수 묶음의 끝

    def __call__(self, weights):
        """weights: (반복 수, 표본 수) 또는 (표본 수,)."""
        w = np.atleast_2d(weights)[:, self.order]
        tp = np.cumsum(w * self.y, axis=1)[:, self.last]
        allp = np.cumsum(w, axis=1)[:, self.last]
        precision = np.divide(tp, allp, out=np.zeros_like(tp), where=allp > 0)
        recall = tp / tp[:, -1:]
        dr = np.diff(recall, axis=1, prepend=0.0)
        return (dr * precision).sum(axis=1)


def check_ap_function(y, scores, groups, repeats=3):
    """직접 만든 AP가 scikit-learn과 같은지 가중치 없이·있이 확인한다. 최대 절대 차이를 돌려준다."""
    ap = _SortedAP(y, scores)
    diffs = [abs(ap(np.ones(len(y)))[0] - average_precision_score(y, scores))]
    _, g = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(0)
    for _ in range(repeats):
        w = np.bincount(rng.integers(g.max() + 1, size=g.max() + 1), minlength=g.max() + 1)[g].astype(float)
        diffs.append(abs(ap(w)[0] - average_precision_score(y, scores, sample_weight=w)))
    return max(diffs)


def bootstrap_ap_diff(y, new, ref, groups, repeats=1000, seed=SEED, chunk=25):
    """주행 구간 단위 bootstrap. 매 반복 같은 표본(가중치)으로 두 모델의 AP를 계산해 차이(new - ref)를 모은다."""
    _, g = np.unique(groups, return_inverse=True)
    n_groups = g.max() + 1
    rng = np.random.default_rng(seed)
    ap_new, ap_ref = _SortedAP(y, new), _SortedAP(y, ref)
    diffs = []
    for start in range(0, repeats, chunk):
        k = min(chunk, repeats - start)
        counts = np.stack([np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups) for _ in range(k)])
        w = counts[:, g].astype(float)
        diffs.append(ap_new(w) - ap_ref(w))
    diffs = np.concatenate(diffs)
    return {"mean": float(diffs.mean()), "ci95": np.percentile(diffs, [2.5, 97.5]).tolist(),
            "repeats": repeats, "seed": seed}


def verdict(fold_new, fold_ref, ci):
    """plan.md 4절: 미리 정한 설정끼리 비교할 때의 판정."""
    wins = int(sum(a > b for a, b in zip(fold_new, fold_ref)))
    if wins >= 4 and ci[0] > 0:
        return wins, "개선"
    if ci[1] < 0:
        return wins, "나빠짐"
    return wins, "개선 확인 안 됨"


def compare(y, new, ref, groups, folds, repeats=1000):
    """A0(ref) 대비 비교 한 줄: AP 차이, fold별 승수, bootstrap 구간, 판정."""
    fn, fr = fold_ap(y, new, folds), fold_ap(y, ref, folds)
    boot = bootstrap_ap_diff(y, new, ref, groups, repeats=repeats)
    wins, result = verdict(fn, fr, boot["ci95"])
    return {"delta_ap": float(average_precision_score(y, new) - average_precision_score(y, ref)),
            "fold_delta": [a - b for a, b in zip(fn, fr)], "fold_wins": wins,
            "bootstrap": boot, "verdict": result}


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    return path


# ---------- 탐색용 내부 분할과 한 번 학습 결과 저장 ----------

def inner_split(y, groups, folds, fold):
    """plan.md 6절: 바깥 fold(1~5)의 학습 구간을 주행 구간 단위로 내부 학습(60%)·내부 검증(20%)으로 나눈다.

    StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=1729 + fold)의 첫 분할을 쓴다.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    fit, _ = folds[fold - 1]
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED + fold)
    tr, va = next(splitter.split(np.zeros(len(fit)), y[fit], groups[fit]))
    inner_fit, inner_val = fit[tr], fit[va]
    assert not np.intersect1d(groups[inner_fit], groups[inner_val]).size
    return inner_fit, inner_val


def run_once(root, settings, compute, log=print, name=""):
    """한 번의 학습·예측 결과(점수, 시간, 덧붙일 정보)를 설정 해시 폴더에 저장한다. 있으면 읽기만 한다.

    compute()는 (scores, seconds, extra_dict)를 돌려준다.
    """
    key = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:16]
    folder = Path(root) / key
    path = folder / "scores.npz"
    if path.is_file():
        with np.load(path) as saved:
            scores, seconds = saved["scores"], saved["seconds"].item()
        extra = json.loads((folder / "extra.json").read_text())
        log(f"{name} · 저장값 · {seconds:.1f}초")
        return scores, seconds, extra
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(json.dumps(settings, indent=2, sort_keys=True, default=str))
    scores, seconds, extra = compute()
    (folder / "extra.json").write_text(json.dumps(extra, default=float))
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".npz", delete=False) as tmp:
        np.savez_compressed(tmp, scores=scores, seconds=seconds)
    Path(tmp.name).replace(path)
    log(f"{name} · 학습 · {seconds:.1f}초")
    return scores, float(seconds), extra


# ---------- 5단계 부스팅 탐색 (plan.md 5·6절) ----------

SEARCH_LIBS = ("hgb", "xgboost", "lightgbm")
MAX_ROUNDS, PATIENCE = 1500, 50
# 1단계 결과로 고정한 양성 가중치: HGB balanced(A0), XGBoost 음성/양성(A2), LightGBM 1(A3)
SEARCH_BALANCED = {"hgb": True, "xgboost": True, "lightgbm": False}


def sample_configs(lib, n=30, seed=SEED):
    """라이브러리별 무작위 설정 n개. seed가 같으면 같은 번호의 시도는 항상 같은 설정이다."""
    rng = np.random.default_rng([seed, SEARCH_LIBS.index(lib)])
    log_uniform = lambda lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    configs = []
    for trial in range(n):
        c = {"trial": trial, "learning_rate": log_uniform(0.015, 0.15),
             "colsample": float(rng.uniform(0.5, 1.0)), "l2": log_uniform(0.1, 20.0)}
        if lib == "xgboost":
            size = [("leaves", 15), ("leaves", 31), ("leaves", 63), ("leaves", 127),
                    ("depth", 4), ("depth", 6), ("depth", 8)][rng.integers(7)]
            c.update(tree=size[0], size=size[1], min_child_weight=log_uniform(1.0, 50.0),
                     subsample=float(rng.uniform(0.6, 1.0)))
        else:
            c.update(tree="leaves", size=int(rng.choice([15, 31, 63, 127])),
                     min_leaf=int(rng.choice([20, 40, 80, 150])))
            if lib == "lightgbm":
                c["subsample"] = float(rng.uniform(0.6, 1.0))
        configs.append(c)
    return configs


def make_search_model(lib, c, rounds, weight=1.0, threads=8, seed=SEED):
    if lib == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            learning_rate=c["learning_rate"], max_leaf_nodes=c["size"], min_samples_leaf=c["min_leaf"],
            max_features=c["colsample"], l2_regularization=c["l2"], max_iter=rounds,
            class_weight="balanced", early_stopping=False, random_state=seed)
    if lib == "xgboost":
        from xgboost import XGBClassifier
        tree = (dict(grow_policy="lossguide", max_leaves=c["size"], max_depth=0) if c["tree"] == "leaves"
                else dict(grow_policy="depthwise", max_depth=c["size"], max_leaves=0))
        return XGBClassifier(tree_method="hist", device="cpu", n_estimators=rounds, learning_rate=c["learning_rate"],
                             min_child_weight=c["min_child_weight"], subsample=c["subsample"],
                             colsample_bytree=c["colsample"], reg_lambda=c["l2"], scale_pos_weight=weight,
                             eval_metric="aucpr", random_state=seed, n_jobs=threads, **tree)
    if lib == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(device_type="cpu", n_estimators=rounds, learning_rate=c["learning_rate"],
                              num_leaves=c["size"], min_child_samples=c["min_leaf"], subsample=c["subsample"],
                              subsample_freq=1, colsample_bytree=c["colsample"], reg_lambda=c["l2"],
                              scale_pos_weight=weight, random_state=seed, n_jobs=threads, verbosity=-1)
    raise ValueError(lib)


def positive_weight(lib, y_fit):
    if SEARCH_BALANCED[lib] and lib != "hgb":   # HGB는 class_weight="balanced"가 처리한다
        return float((len(y_fit) - y_fit.sum()) / y_fit.sum())
    return 1.0


def fit_early_stopping(lib, c, X_fit, y_fit, X_val, y_val, threads=8):
    """내부 검증 AP로 반복 수를 정한다. (내부 검증 점수, 최적 반복 수, 실제 학습한 반복 수)를 돌려준다."""
    from threadpoolctl import threadpool_limits
    weight = positive_weight(lib, y_fit)
    with threadpool_limits(limits=threads):
        if lib == "xgboost":
            model = make_search_model(lib, c, MAX_ROUNDS, weight, threads)
            model.set_params(early_stopping_rounds=PATIENCE)
            model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
            best = int(model.best_iteration) + 1
            scores = model.predict_proba(X_val, iteration_range=(0, best))[:, 1]
            return scores, best, int(model.get_booster().num_boosted_rounds())
        if lib == "lightgbm":
            import lightgbm
            model = make_search_model(lib, c, MAX_ROUNDS, weight, threads)
            model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], eval_metric="average_precision",
                      callbacks=[lightgbm.early_stopping(PATIENCE, first_metric_only=True, verbose=False)])
            best = int(model.best_iteration_)
            scores = model.predict_proba(X_val, num_iteration=best)[:, 1]
            return scores, best, len(model.evals_result_["valid_0"]["average_precision"])  # 조기 종료 뒤 모델은 best에서 잘린다
        # HGB: early_stopping=True는 주행 구간을 섞으므로 쓰지 않는다. warm_start로 50회씩 늘리며 단계별 AP를 본다.
        model = make_search_model(lib, c, PATIENCE, weight, threads)
        model.set_params(warm_start=True)
        aps, best_scores = [], None
        while True:
            model.fit(X_fit, y_fit)
            for i, raw in enumerate(model.staged_decision_function(X_val)):
                if i < len(aps):
                    continue
                aps.append(average_precision_score(y_val, raw))
                if aps[-1] >= max(aps):
                    best_scores = raw.copy()
            best = int(np.argmax(aps)) + 1
            if len(aps) >= MAX_ROUNDS or len(aps) - best >= PATIENCE:
                break
            model.set_params(max_iter=min(len(aps) + PATIENCE, MAX_ROUNDS))
        return 1 / (1 + np.exp(-best_scores)), best, len(aps)


def run_chosen(lib, chosen, X, data, feature_set, folds, fold_hash_value, root, threads=10, log=print):
    """5단계에서 확정한 설정(chosen: results/stage5_search.json의 chosen[lib])을 한 입력에서 바깥 5-fold로 돌린다.

    저장 설정은 tuning 노트북의 본평가와 같아, 선택 76개에서는 5단계 예측을 그대로 읽는다.
    """
    fold_id = np.zeros(len(data.y), dtype=np.int8)
    for i, (_, held) in enumerate(folds, 1):
        fold_id[held] = i
    label = f"S_{lib}"
    build = lambda w: make_search_model(lib, chosen["config"], chosen["rounds"], w, threads)
    settings = dict(label=label, feature_set=feature_set, folds=fold_hash_value,
                    data=data_hash(X, data.names[feature_set], data.y, data.ids, fold_id),
                    model=build(1.0).get_params(), balanced=SEARCH_BALANCED[lib], versions=versions(), threads=threads)
    return run_cv(label, build, X, data.y, data.ids, folds, Path(root) / feature_set, settings, threads,
                  balanced=(lib == "xgboost"), log=log)   # HGB는 class_weight="balanced"가 처리한다


# ---------- 선택 항목 (plan.md 5절) ----------

def logit(p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def undo_weight(p, factor):
    """양성 가중치나 음성 undersampling으로 양성 odds가 factor배 커진 확률을 되돌린다: logit − log(factor)."""
    return sigmoid(logit(p) - np.log(factor))


class UnderSampled:
    """학습 fold의 음성을 양성:음성 = 1:ratio로 줄여 base를 학습하고, 예측 확률은 줄인 배수만큼 되돌린다."""

    def __init__(self, base, ratio, seed=SEED):
        self.base, self.ratio, self.seed = base, ratio, seed

    def get_params(self, deep=True):
        return {"ratio": self.ratio, "seed": self.seed, "base": self.base.get_params()}

    def fit(self, X, y):
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        keep = min(len(neg), int(round(self.ratio * len(pos))))
        chosen = np.random.default_rng(self.seed).choice(neg, keep, replace=False)
        rows = np.sort(np.r_[pos, chosen])
        self.factor_ = len(neg) / keep
        self.base.fit(X[rows], y[rows])
        return self

    def predict_proba(self, X):
        p = undo_weight(self.base.predict_proba(X)[:, 1], self.factor_)
        return np.column_stack([1 - p, p])
