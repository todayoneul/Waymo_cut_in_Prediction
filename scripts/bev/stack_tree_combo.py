# 결합 BEV와 HGB의 점수를 같은 fold에서 결합한다.
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path("scripts/bev").resolve()))
sys.path.insert(1, str(Path.cwd()))
import train  # noqa: E402
import train_velocity  # noqa: E402
import compare_cv  # noqa: E402
import combine_tree as ct  # noqa: E402
from train_pool import configure  # noqa: E402

BASE = compare_cv.ROOT / "ab06-combo"


def velocity_forward(scaler_path):
    s = json.loads(Path(scaler_path).read_text())
    mean, std = torch.tensor(s["mean"]), torch.tensor(s["std"])

    def forward(model, images, device):
        full, crop, v = images
        z = ((v - mean) / std).to(device, non_blocking=True)
        view = lambda x: train_velocity.augment(x.to(device, dtype=torch.float32, non_blocking=True), z)
        return model(view(full), view(crop))
    return forward


def bev_scores(data, folds, device, limit=None, workers=4):
    args = ct.read(BASE / "run.json")["args"]
    model = configure(train.network(data.in_channels, "20cm", args["width"], args["dropout"], True, model_type="resnet",
                                    time_head=True, target_crop=True, time_detach=True), "avg").to(device)
    loader = train.make_loader(data, args["batch"], workers, device)
    scores = {"monitor": {}, "outer": np.full(len(data), np.nan)}
    check = []
    for k, fit, monitor, outer in folds:
        summary = ct.read(BASE / f"fold-{k}" / "summary.json")
        model.load_state_dict(torch.load(BASE / f"fold-{k}" / "best.pt", map_location=device, weights_only=True))
        train.forward_batch = velocity_forward(BASE / f"scaler-{k}.json")
        mon = monitor[:limit] if limit else monitor
        scores["monitor"][k] = np.full(len(data), np.nan)
        scores["monitor"][k][mon] = train.predict(model, loader, mon, device, summary["prior_shift_logit"], True)[0]
        idx = outer[:limit] if limit else outer
        scores["outer"][idx] = train.predict(model, loader, idx, device, summary["prior_shift_logit"], True)[0]
        mon_gap = abs(average_precision_score(data.y[mon], scores["monitor"][k][mon]) - summary["best_monitor_ap"])
        ct.require(limit or mon_gap < 1e-4, f"fold {k}: monitor AP differs by {mon_gap}")
        stored = ct.records(BASE / f"fold-{k}" / "predictions.csv")
        n = limit or len(stored)
        ct.require([r["sample_id"] for r in stored[:n]] == [data.rows[i]["sample_id"] for i in outer[:n]], f"fold {k}: outer order")
        saved = np.array([float(r["score"]) for r in stored[:n]])
        diff = float(np.abs(saved - scores["outer"][outer[:n]]).max())
        labels = data.y[outer[:n]]
        ap_gap = abs(average_precision_score(labels, saved) - average_precision_score(labels, scores["outer"][outer[:n]]))
        check.append(dict(fold=k, max_abs_prob_diff=diff, ap_diff=float(ap_gap), monitor_ap_diff=float(mon_gap)))
        ct.require(diff < 1e-3 and ap_gap < 1e-4, f"fold {k}: rescored outer differs ({diff}, AP {ap_gap})")
        print(f"fold {k}: combined BEV rescored, max |diff| {diff:.2e}, AP diff {ap_gap:.2e}", flush=True)
    return scores, check


if __name__ == "__main__":
    ct.BASE = BASE
    ct.OUT = compare_cv.ROOT / "ab07-tree-combo"
    ct.train.Sequences = train_velocity.Motion
    ct.bev_scores = bev_scores
    ct.main()
