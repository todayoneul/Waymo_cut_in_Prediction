# 차로 관계와 전방 점유 간격을 각각 또는 함께 추가한다.
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, ".")
sys.path.insert(0, "scripts/bev")
from raster_features import motion, raster_features, scene_columns
from src.dataset import load_dataset
from src.models import boosting
from src.paths import DATASET_DIR


def main():
    start = time.time()
    data = load_dataset(DATASET_DIR)
    train = np.flatnonzero(data.mask("train"))
    y = data.y[train]
    groups = np.array([data.rows[i]["segment_id"] for i in train])
    lead = np.array([float(data.rows[i]["lead_time_s"]) if data.rows[i]["lead_time_s"] else np.nan for i in train])
    order = {sid: k for k, sid in enumerate(data.ids[train])}
    ids, raster_pos, scene = raster_features()
    take = np.array([order[s] for s in ids])
    pos_r = np.full((len(y), 11, 2, 2), np.nan)
    pos_r[take] = raster_pos
    scene_r = np.full((len(y), scene.shape[1]), np.nan)
    scene_r[take] = scene
    np.savez_compressed("data/raster_features.npz", pos=pos_r, scene=scene_r)
    missing = np.isnan(pos_r).any((1, 2, 3))
    print(f"read {time.time() - start:.0f}s; samples with a vehicle outside the raster in some frame: "
          f"all {missing.mean():.2%}, positives {missing[y == 1].mean():.2%}", flush=True)

    _, raster_motion, side = motion(pos_r)
    cols = scene_columns(scene_r, side)
    lanes, gaps = cols[:, :6], cols[:, 6:]
    folds = list(GroupKFold(5).split(y, y, groups))
    for name, x in {"raster motion + lanes": np.column_stack([raster_motion, lanes]),
                    "raster motion + lead gaps": np.column_stack([raster_motion, gaps]),
                    "raster motion + lanes + lead gaps": np.column_stack([raster_motion, cols])}.items():
        scores = np.empty(len(y))
        for fit, held in folds:
            scores[held] = boosting(0.07, 15, 60, 200, "balanced").fit(x[fit], y[fit]).predict_proba(x[held])[:, 1]
        bins = []
        for lo in (0, 1, 2):
            in_bin = (y == 1) & (lead > lo + .005) & (lead <= lo + 1.005)
            keep = in_bin | (y == 0)
            bins.append(average_precision_score(y[keep], scores[keep]))
        print(f"{name:36} pooled AP {average_precision_score(y, scores):.3f}   bin AP 0-1s {bins[0]:.3f}  1-2s {bins[1]:.3f}  2-3s {bins[2]:.3f}", flush=True)
    print(f"seconds {time.time() - start:.0f}")


if __name__ == "__main__":
    main()
