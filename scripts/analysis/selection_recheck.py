# 보고서 3.2절: Feature Selection 단계별 AP를 Figure 8과 같은 fold와 환경에서 다시 계산한다.
# 선택 목록은 Colab 전처리의 feature_selection.json을 그대로 사용하고 Train만 읽는다.
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dataset import load_dataset
from src.models import boosting
from src.paths import DATASET_DIR, RESULTS_DIR

TREE_SETTINGS = (0.07, 15, 60, 200)


def main():
    data = load_dataset(DATASET_DIR)
    record = json.loads((DATASET_DIR / "feature_selection.json").read_text(encoding="utf-8"))
    names = data.engineered_names
    dropped = set(record["dropped_missing_or_constant"]) | set(record["dropped_by_correlation"])
    sets = {"all": names, "correlation_filtered": [n for n in names if n not in dropped],
            "selected": record["selected"]}
    train = data.mask("train")
    x, y = data.engineered[train], data.y[train]
    drives = np.array([row["segment_id"] for row in data.rows])[train]
    folds = list(GroupKFold(n_splits=5).split(x, y, groups=drives))
    result = {"columns": {}, "fold_ap": {}, "mean_fold_ap": {}, "colab_record": record["train_cv_average_precision"]}
    for key, cols in sets.items():
        idx = [names.index(n) for n in cols]
        aps = []
        for fit, held in folds:
            model = boosting(*TREE_SETTINGS).fit(x[fit][:, idx], y[fit])
            aps.append(float(average_precision_score(y[held], model.predict_proba(x[held][:, idx])[:, 1])))
        result["columns"][key] = len(idx)
        result["fold_ap"][key] = aps
        result["mean_fold_ap"][key] = float(np.mean(aps))
        print(key, len(idx), round(result["mean_fold_ap"][key], 4), flush=True)
    out = RESULTS_DIR / "data_analysis" / "selection_recheck.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
