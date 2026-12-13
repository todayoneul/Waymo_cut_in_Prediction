"""Experiment 5 (Train only): does the BEV score add information to the tabular tree?

For each outer fold the tree is refit on the same fit partition as the BEV model. The stacker sees only the
monitor partition, so no outer label enters any fitted parameter. Run from the repository root.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path.cwd()))
import train
from compare_cv import BASE, ROOT, paired_ci, read, records, require
from train_inputs import aligned
from src.dataset import validation_threshold
from src.models import boosting

OUT = ROOT / "ab05-tree-bev"
TREE = (0.07, 15, 60, 200)  # team's best Train-CV setting, class_weight="balanced"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def partitions(data):
    folds = list(train.fold_partitions(data.y, data.groups, 1729))
    for k, fit, monitor, outer in folds:
        saved = {}
        for r in records(BASE / f"fold-{k}" / "groups.csv"):
            saved.setdefault(r["partition"], set()).add(r["segment_id"])
        for name, idx in (("fit", fit), ("monitor", monitor), ("outer", outer)):
            require(set(data.groups[idx]) == saved[name], f"fold {k}: {name} differs from the base run")
    return folds


def bev_scores(data, folds, device, limit=None, workers=4):
    """Rescore monitor and outer with the base checkpoints; outer must reproduce predictions.csv."""
    args = read(BASE / "run.json")["args"]
    model = train.network(data.in_channels, "20cm", args["width"], args["dropout"], True, model_type="resnet",
                          time_head=True, target_crop=True, time_detach=True).to(device)
    loader = train.make_loader(data, args["batch"], workers, device)
    # Monitor partitions overlap across folds, so monitor scores are kept per fold. Outer partitions are disjoint.
    scores = {"monitor": {}, "outer": np.full(len(data), np.nan)}
    check = []
    for k, fit, monitor, outer in folds:
        summary = read(BASE / f"fold-{k}" / "summary.json")
        state = torch.load(BASE / f"fold-{k}" / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)
        mon = monitor[:limit] if limit else monitor
        scores["monitor"][k] = np.full(len(data), np.nan)
        scores["monitor"][k][mon] = train.predict(model, loader, mon, device, summary["prior_shift_logit"], True)[0]
        idx = outer[:limit] if limit else outer
        scores["outer"][idx] = train.predict(model, loader, idx, device, summary["prior_shift_logit"], True)[0]
        mon_gap = abs(average_precision_score(data.y[mon], scores["monitor"][k][mon]) - summary["best_monitor_ap"])
        require(limit or mon_gap < 1e-4, f"fold {k}: monitor AP differs from training by {mon_gap}")
        stored = records(BASE / f"fold-{k}" / "predictions.csv")
        n = limit or len(stored)
        require([r["sample_id"] for r in stored[:n]] == [data.rows[i]["sample_id"] for i in outer[:n]],
                f"fold {k}: outer order")
        saved = np.array([float(r["score"]) for r in stored[:n]])
        diff = float(np.abs(saved - scores["outer"][outer[:n]]).max())
        labels = data.y[outer[:n]]
        ap_gap = abs(average_precision_score(labels, saved) - average_precision_score(labels, scores["outer"][outer[:n]]))
        check.append(dict(fold=k, max_abs_prob_diff=diff, ap_diff=float(ap_gap), monitor_ap_diff=float(mon_gap)))
        # cuDNN kernels are not bitwise deterministic. Require numerically equivalent scores and AP.
        require(diff < 1e-3 and ap_gap < 1e-4, f"fold {k}: rescored outer differs ({diff}, AP {ap_gap})")
        print(f"fold {k}: BEV rescored, max |diff| {diff:.2e}, AP diff {ap_gap:.2e}", flush=True)
    return scores, check


def f1_at(y, scores, threshold):
    hit = scores >= threshold
    tp = int((hit & (y == 1)).sum())
    fp = int((hit & (y == 0)).sum())
    fn = int((~hit & (y == 1)).sum())
    return dict(precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), f1=2 * tp / max(2 * tp + fp + fn, 1),
                tp=tp, fp=fp, fn=fn), hit


def rank(x):
    return (np.argsort(np.argsort(x)) + 1) / len(x)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, help="Smoke test on the first N samples per partition")
    p.add_argument("--threads", type=int)
    p.add_argument("--workers", type=int, default=4, help="DataLoader workers for rescoring (loading only)")
    args = p.parse_args()
    if args.threads:
        from threadpoolctl import threadpool_limits
        threadpool_limits(args.threads)
    data = train.Sequences(Path("data/bev_sequences"), 40, "20cm", 11, "all", return_time=True, target_crop=True)
    require(data.digests == read(BASE / "run.json")["manifests_sha256"], "Train manifests differ")
    y, groups = data.y, data.groups
    ids = [r["sample_id"] for r in data.rows]
    lead = np.array([float(r["time_target_s"]) if r["time_target_s"] not in (None, "") else np.nan for r in data.rows])
    names = json.loads(Path("data/dataset/feature_names.json").read_text(encoding="utf8"))
    x99 = aligned(ids, "X_engineered").astype(np.float64)
    require(x99.shape[1] == len(names["X_engineered"]) == 99, "feature width")
    x76 = x99[:, [names["X_engineered"].index(n) for n in names["selected_engineered"]]]
    folds = partitions(data)
    bev, check = bev_scores(data, folds, train.pick_device(args.device), args.limit, args.workers)

    s = {key: np.full(len(y), np.nan) for key in ("tree_fit", "tree_pool99", "tree_pool76", "bev", "rank", "stack")}
    mon_tree = np.full(len(y), np.nan)
    hits, per_fold, weights = {}, [], []
    for name in ("tree_fit", "bev", "stack"):
        hits[name] = np.zeros(len(y), bool)
    used = []
    for k, fit, monitor, outer in folds:
        if args.limit:
            fit, monitor, outer = fit[: 4 * args.limit], monitor[: args.limit], outer[: args.limit]
        used.append(outer)
        tree = boosting(*TREE, class_weight="balanced").fit(x99[fit], y[fit])
        mon_tree[monitor] = tree.predict_proba(x99[monitor])[:, 1]
        s["tree_fit"][outer] = tree.predict_proba(x99[outer])[:, 1]
        pool = np.concatenate((fit, monitor))
        s["tree_pool99"][outer] = boosting(*TREE, class_weight="balanced").fit(x99[pool], y[pool]).predict_proba(x99[outer])[:, 1]
        s["tree_pool76"][outer] = boosting(*TREE, class_weight="balanced").fit(x76[pool], y[pool]).predict_proba(x76[outer])[:, 1]
        s["bev"][outer] = bev["outer"][outer]
        s["rank"][outer] = (rank(s["tree_fit"][outer]) + rank(s["bev"][outer])) / 2
        z_mon = np.column_stack((logit(mon_tree[monitor]), logit(bev["monitor"][k][monitor])))
        z_out = np.column_stack((logit(s["tree_fit"][outer]), logit(s["bev"][outer])))
        stacker = make_pipeline(StandardScaler(), LogisticRegression()).fit(z_mon, y[monitor])
        s["stack"][outer] = stacker.predict_proba(z_out)[:, 1]
        lr = stacker[-1]
        weights.append(dict(fold=k, coef_tree=float(lr.coef_[0, 0]), coef_bev=float(lr.coef_[0, 1]),
                            intercept=float(lr.intercept_[0])))
        mon = {"tree_fit": mon_tree[monitor], "bev": bev["monitor"][k][monitor], "stack": stacker.predict_proba(z_mon)[:, 1]}
        row = dict(fold=k)
        for name in s:
            row[name] = float(average_precision_score(y[outer], s[name][outer]))
        for name, m in mon.items():
            _, hit = f1_at(y[outer], s[name][outer], validation_threshold(y[monitor], m))
            hits[name][outer] = hit
        per_fold.append(row)
        print(json.dumps(row), flush=True)

    idx = np.sort(np.concatenate(used))
    yy, gg = y[idx], groups[idx]
    result = dict(n=int(len(idx)), positives=int(yy.sum()), tree=dict(params=TREE, class_weight="balanced"),
                  bev_rescore_max_abs_diff=check, folds=per_fold, stacker=weights, models={})
    for name in s:
        result["models"][name] = dict(pooled_ap=float(average_precision_score(yy, s[name][idx])),
                                      mean_fold_ap=float(np.mean([f[name] for f in per_fold])))
    for name in hits:
        hit = hits[name][idx]
        tp, fp, fn = int((hit & (yy == 1)).sum()), int((hit & (yy == 0)).sum()), int((~hit & (yy == 1)).sum())
        result["models"][name].update(precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                                      f1=2 * tp / max(2 * tp + fp + fn, 1), tp=tp, fp=fp, fn=fn)
    pos = yy == 1
    t, b = hits["tree_fit"][idx], hits["bev"][idx]
    overlap = dict(both=int((t & b & pos).sum()), tree_only=int((t & ~b & pos).sum()),
                   bev_only=int((~t & b & pos).sum()), neither=int((~t & ~b & pos).sum()),
                   false_positive_both=int((t & b & ~pos).sum()), false_positive_tree=int((t & ~pos).sum()),
                   false_positive_bev=int((b & ~pos).sum()), by_lead_time={})
    for lo in (0, 1, 2):
        m = pos & (lead[idx] > lo + .005) & (lead[idx] <= lo + 1.005)
        overlap["by_lead_time"][f"{lo}-{lo + 1}s"] = dict(total=int(m.sum()), tree=int((t & m).sum()),
                                                        bev=int((b & m).sum()), bev_only=int((~t & b & m).sum()),
                                                        stack=int((hits["stack"][idx] & m).sum()))
    result["overlap_at_monitor_thresholds"] = overlap
    result["pooled_ap_diff_ci95"] = {
        f"{a}-{c}": dict(diff=result["models"][a]["pooled_ap"] - result["models"][c]["pooled_ap"],
                         ci95=paired_ci(yy, gg, s[c][idx], s[a][idx]),
                         folds_up=sum(f[a] > f[c] for f in per_fold))
        for a, c in (("stack", "tree_fit"), ("rank", "tree_fit"), ("stack", "tree_pool99"), ("tree_pool99", "tree_pool76"))}
    if args.limit:
        print(json.dumps(result, indent=2))
        return
    OUT.mkdir(exist_ok=False)
    with (OUT / "paired.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    np.savez_compressed(OUT / "scores.npz", sample_id=np.array(ids), **s,
                        **{f"monitor_bev_{k}": v for k, v in bev["monitor"].items()})
    print(json.dumps(result["models"], indent=2))


if __name__ == "__main__":
    main()
