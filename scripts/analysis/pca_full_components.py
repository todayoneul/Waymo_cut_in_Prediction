# 보고서 3.2절: 주성분을 모두 유지했을 때의 Fold 1 AP를 확인한다.
# scripts/analyze_data.py와 같은 fold, 전처리, HGB 설정을 사용하고 Train만 읽는다.
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dataset import load_dataset
from src.models import boosting
from src.paths import DATASET_DIR, RESULTS_DIR

TREE_SETTINGS = (0.07, 15, 60, 200)


def main():
    data = load_dataset(DATASET_DIR)
    train = data.mask("train")
    x, y = data.engineered[train], data.y[train]
    drives = np.array([row["segment_id"] for row in data.rows])[train]
    fit, held = next(GroupKFold(n_splits=5).split(x, y, groups=drives))
    prep = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    a, b = prep.fit_transform(x[fit]), prep.transform(x[held])
    pca = PCA(svd_solver="full").fit(a)
    pa, pb = pca.transform(a), pca.transform(b)

    def score(left, right):
        model = boosting(*TREE_SETTINGS).fit(left, y[fit])
        return float(average_precision_score(y[held], model.predict_proba(right)[:, 1]))

    result = {
        "fold": 1,
        "fit_samples": int(len(fit)),
        "held_samples": int(len(held)),
        "held_positives": int(y[held].sum()),
        "original_99": score(x[fit], x[held]),
        "standardized_99": score(a, b),
        "all_99_components": score(pa, pb),
        "explained_variance_all": float(pca.explained_variance_ratio_.sum()),
    }
    out = RESULTS_DIR / "data_analysis" / "pca_full_components.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
