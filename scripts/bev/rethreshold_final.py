"""Recompute a finished --final run's Validation F1 with the threshold chosen on its Train monitor partition.

Runs before threshold_source="train_monitor" chose the threshold on Validation itself. This rescoring keeps the
saved weights and Validation scores and replaces only the threshold. Usage: python scripts/bev/rethreshold_final.py <run>
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    cli = parser.parse_args()
    meta = json.loads((cli.run / "run.json").read_text(encoding="utf8"))
    summary = json.loads((cli.run / "summary.json").read_text(encoding="utf8"))
    a = argparse.Namespace(**meta["args"])
    if not a.final or summary.get("threshold_source") == "train_monitor" or meta.get("velocity_planes"):
        parser.error("expects an older plain --final run")
    data = train.Sequences(Path("data/bev_sequences"), a.shards, a.resolution, a.frames, a.channels, a.mirror,
                           return_time=a.time_weight > 0, target_crop=a.target_crop)
    if data.digests != meta["manifests_sha256"]:
        raise RuntimeError("Train manifests changed")
    fit, monitor = next(StratifiedGroupKFold(5, shuffle=True, random_state=a.seed).split(data.y, data.y, data.groups))
    saved = {}
    with (cli.run / "groups.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            saved.setdefault(row["partition"], set()).add(row["segment_id"])
    if set(data.groups[monitor]) != saved["monitor"]:
        raise RuntimeError("monitor partition differs from the run")
    device = train.pick_device(a.device)
    model = train.network(data.in_channels, a.resolution, a.width, a.dropout, not a.no_batchnorm, a.activation,
                          model_type=a.model, time_head=a.time_weight > 0, target_crop=a.target_crop,
                          time_detach=a.time_detach).to(device)
    model.load_state_dict(torch.load(cli.run / "best.pt", map_location=device, weights_only=True))
    loader = train.make_loader(data, a.batch, cli.workers, device)
    scores = train.predict(model, loader, monitor, device, summary["prior_shift_logit"], a.time_weight > 0)[0]
    gap = abs(average_precision_score(data.y[monitor], scores) - summary["best_monitor_ap"])
    if gap > 1e-4:
        raise RuntimeError(f"monitor AP differs from the run by {gap}")
    sys.path.insert(0, str(Path.cwd()))
    from src.dataset import evaluate, validation_threshold
    threshold = validation_threshold(data.y[monitor], scores)
    with (cli.run / "predictions_validation.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(r["label"]) for r in rows])
    s = np.array([float(r["score"]) for r in rows])
    lead = np.array([float(r["lead_time_s"]) if r["lead_time_s"] else np.nan for r in rows])
    metrics = evaluate(y, s, threshold)
    if abs(metrics["average_precision"] - summary["metrics"]["average_precision"]) > 1e-9:
        raise RuntimeError("Validation scores differ from the run summary")
    hit = s >= threshold
    by_lead = {}
    for lo in (0, 1, 2):
        m = (y == 1) & (lead > lo + .005) & (lead <= lo + 1.005)
        by_lead[f"{lo}-{lo + 1}s"] = dict(found=int(hit[m].sum()), total=int(m.sum()))
    out = dict(threshold_source="train_monitor", threshold=float(threshold), monitor_ap_diff=float(gap),
               validation_selected_threshold=summary["threshold"], metrics=metrics, recall_by_lead_time=by_lead)
    (cli.run / "monitor_threshold.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
