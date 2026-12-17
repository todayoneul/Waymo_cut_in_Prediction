# 20 cm BEV에서 복원한 위치와 원본 좌표를 같은 HGB로 비교한다.
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, ".")
sys.path.insert(0, "scripts/bev")
from src.dataset import load_dataset
from src.models import boosting
from src.paths import DATASET_DIR
from train import Sequences, make_loader

STEP = 0.2
TIMES = np.arange(-10, 1) / 10


def nearest_offset(profile, row):
    # 가장 가까운 차로 중심선까지의 부호 있는 횡방향 거리(m).
    rows = torch.arange(profile.shape[1], dtype=torch.float64)
    d = rows[None] - row[:, None]
    far = torch.full_like(d, 1e6)
    pick = torch.where(profile > 0, d.abs(), far).argmin(1)
    value = -d.gather(1, pick[:, None])[:, 0] * STEP
    return torch.where(profile.amax(1) > 0, value, torch.full_like(value, float("nan")))


def one_side(profile, row, downward):
    # 지정한 방향의 가장 가까운 도로 표시선까지의 거리(m).
    rows = torch.arange(profile.shape[1], dtype=torch.float64)
    d = rows[None] - row[:, None]
    d = torch.where(downward[:, None], d, -d)
    valid = (profile > 0) & (d > 0)
    best = torch.where(valid, d, torch.full_like(d, 1e6)).amin(1)
    return torch.where(best < 1e6, best * STEP, torch.full_like(best, float("nan")))


def column(image, col):
    index = col.long().clamp(0, image.shape[-1] - 1).view(-1, 1, 1).expand(-1, image.shape[1], 1)
    return image.gather(2, index)[..., 0]


def lead_gap(others, row, col):
    rows = torch.arange(others.shape[1], dtype=torch.float64)
    cols = torch.arange(others.shape[2], dtype=torch.float64)
    band = (rows[None] - row[:, None]).abs() <= 5
    occupied = (others & band[:, :, None]).any(1)
    ahead = occupied & (cols[None] > col[:, None] + 12)
    first = torch.where(ahead, cols[None].expand_as(ahead), torch.full_like(ahead, 1e6, dtype=torch.float64)).amin(1)
    return torch.where(first < 1e6, (first - col) * STEP, torch.full_like(first, float("nan")))


def raster_features():
    data = Sequences(Path("data/bev_sequences"), 40, "20cm", 11, "all")
    loader = make_loader(data, 64, 8, "cpu")
    loader.sampler.indices = list(range(len(data)))
    positions, scene = [], []
    for x, _ in loader:
        b, _, h, w = x.shape
        maps = x[:, :2].double()
        cars = x[:, 2:].view(b, 11, 3, h, w)
        pair = cars[:, :, :2]
        row_mass = pair.sum(-1, dtype=torch.int32).double()
        col_mass = pair.sum(-2, dtype=torch.int32).double()
        mass = row_mass.sum(-1)
        rows = (row_mass * torch.arange(h)).sum(-1) / mass.clamp(min=1)
        cols = (col_mass * torch.arange(w)).sum(-1) / mass.clamp(min=1)
        xy = torch.stack([cols * STEP - 24, 24 - rows * STEP], -1)
        xy[mass == 0] = float("nan")
        positions.append(xy.numpy())

        lane = F.max_pool2d(maps[:, :1], (1, 5), 1, (0, 2))[:, 0]
        lines = F.max_pool2d(maps[:, 1:], (1, 5), 1, (0, 2))[:, 0]
        target_left = rows[:, -1, 1] <= h / 2
        features = [
            nearest_offset(column(lane, cols[:, -1, 1]), rows[:, -1, 1]),
            nearest_offset(column(lane, cols[:, 0, 1]), rows[:, 0, 1]),
            one_side(column(lines, cols[:, -1, 1]), rows[:, -1, 1], target_left),
            one_side(column(lines, cols[:, -1, 1]), rows[:, -1, 1], ~target_left),
            nearest_offset(column(lane, cols[:, -1, 0]), rows[:, -1, 0]),
            lead_gap(cars[:, -1, 2].bool(), rows[:, -1, 1], cols[:, -1, 1]),
            lead_gap(cars[:, -1, 2].bool(), rows[:, -1, 0], cols[:, -1, 0]),
        ]
        scene.append(torch.stack(features, 1).numpy())
    return [r["sample_id"] for r in data.rows], np.concatenate(positions), np.concatenate(scene)


def motion(pos):
    # 좌우를 통일하고 1초간의 속도와 2초 뒤 예상 간격을 구한다.
    side = np.where(pos[:, -1, 1, 1] >= 0, 1.0, -1.0)
    pos = pos.copy()
    pos[..., 1] *= side[:, None, None]
    t = TIMES - TIMES.mean()
    vel = np.einsum("t,ntvc->nvc", t, pos - np.nanmean(pos, 1, keepdims=True)) / (t ** 2).sum()
    gap_now = pos[:, -1, 1] - pos[:, -1, 0]
    rel_vel = vel[:, 1] - vel[:, 0]
    extra = np.column_stack([vel.reshape(len(pos), -1), rel_vel, gap_now, gap_now + 2 * rel_vel])
    return pos.reshape(len(pos), -1), np.column_stack([pos.reshape(len(pos), -1), extra]), side


def scene_columns(scene, side):
    tgt_now, tgt_before, toward_ref, away, ref_lane, tgt_lead, ref_lead = scene.T
    return np.column_stack([tgt_now * side, tgt_before * side, (tgt_now - tgt_before) * side,
                            toward_ref, away, ref_lane * side, tgt_lead, ref_lead])


def main():
    start = time.time()
    data = load_dataset(DATASET_DIR)
    train = np.flatnonzero(data.mask("train"))
    y = data.y[train]
    groups = np.array([data.rows[i]["segment_id"] for i in train])
    order = {sid: k for k, sid in enumerate(data.ids[train])}

    ids, raster_pos, scene = raster_features()
    take = np.array([order[s] for s in ids])
    pos_r = np.full((len(y), 11, 2, 2), np.nan)
    pos_r[take] = raster_pos
    scene_r = np.full((len(y), scene.shape[1]), np.nan)
    scene_r[take] = scene
    print(f"raster read in {time.time() - start:.0f}s; vehicles missing from raster: {np.isnan(pos_r).any((1, 2, 3)).mean():.2%}", flush=True)

    exact_pos, exact_motion, _ = motion(data.sequence[train][..., :2].astype(np.float64))
    raster_only_pos, raster_motion, side_r = motion(pos_r)
    error = np.abs(np.nanmean(pos_r, 1) - data.sequence[train][..., :2].mean(1))
    print(f"raster centroid error (m): median {np.nanmedian(error):.3f}", flush=True)
    sets = {
        "exact positions": exact_pos,
        "raster positions": raster_only_pos,
        "exact positions + motion": exact_motion,
        "raster positions + motion": raster_motion,
        "raster motion + lanes + lead gaps": np.column_stack([raster_motion, scene_columns(scene_r, side_r)]),
        "selected_76 (vector map)": data.selected[train],
    }
    folds = list(GroupKFold(5).split(y, y, groups))
    for name, x in sets.items():
        scores = np.empty(len(y))
        for fit, held in folds:
            scores[held] = boosting(0.07, 15, 60, 200, "balanced").fit(x[fit], y[fit]).predict_proba(x[held])[:, 1]
        fold_ap = [average_precision_score(y[h], scores[h]) for _, h in folds]
        print(f"{name:36} cols {x.shape[1]:3}  pooled AP {average_precision_score(y, scores):.3f}  "
              f"fold mean {np.mean(fold_ap):.3f}  fold 1 {fold_ap[0]:.3f}", flush=True)
    print(f"seconds {time.time() - start:.0f}")


if __name__ == "__main__":
    main()
