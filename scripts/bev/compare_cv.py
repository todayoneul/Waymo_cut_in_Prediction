"""Paired comparisons on Train outer folds only. Run from repository root."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix

ROOT = Path("data/training_runs")
BASE = ROOT / "cv-20cm-11f-resnet-crop"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(run):
    meta = read(run / "run.json")
    args = meta["args"]
    require(not args.get("final") and not args["tune"] and args["fold"] == 0, "Train CV only")
    require(meta["manifests_sha256"] == read(BASE / "run.json")["manifests_sha256"], "Train manifests differ")
    rows, folds, seen, segments = [], [], set(), set()
    for i in range(1, 6):
        name = f"fold-{i}"
        d = run / name
        s = read(d / "summary.json")
        require((d / "groups.csv").read_bytes().splitlines() ==
                (BASE / name / "groups.csv").read_bytes().splitlines(), f"{name}: partitions differ")
        data = sorted(records(d / "predictions.csv"), key=lambda r: r["sample_id"])
        ids = {r["sample_id"] for r in data}
        groups = {r["segment_id"] for r in data}
        require(len(ids) == len(data) == s["outer_n"] and not ids & seen and not segments & groups,
                f"{name}: missing or repeated samples / segments")
        seen.update(ids)
        segments.update(groups)
        ap = average_precision_score([int(r["label"]) for r in data], [float(r["score"]) for r in data])
        require(np.isclose(ap, s["metrics"]["average_precision"], atol=1e-8), "AP mismatch")
        folds.append(dict(fold=i, ap=float(ap), best=s["best_epoch"], end=s["end_epoch"],
                          stop=s["stop_reason"], monitor=s["best_monitor_ap"],
                          seconds=sum(float(r["elapsed_s"]) for r in records(d / "history.csv"))))
        rows.extend(data)
    y = np.array([int(r["label"]) for r in rows])
    require(len(y) == 117502 and y.sum() == 1585, "unexpected Train counts")
    scores, threshold, lead, pred = [
        np.array([float(r[k] or "nan") for r in rows])
        for k in ("score", "threshold", "lead_time_s", "time_pred_s")]
    hit = scores >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(y, hit).ravel())
    valid = (y == 1) & np.isfinite(lead)
    require(valid.sum() == 1584 and np.isfinite(pred[valid]).all() and np.isfinite(threshold).all(),
            "missing predictions")
    bins = {}
    for i in range(3):
        mask = valid & (lead > i + .005) & (lead <= i + 1.005)
        bins[f"{i}-{i+1}s"] = dict(found=int(hit[mask].sum()), total=int(mask.sum()),
                                   recall=float(hit[mask].mean()), mae=float(abs(pred[mask]-lead[mask]).mean()))
    result = dict(parameters=meta["parameters"], script_sha256=meta["script_sha256"], folds=folds,
                  pooled_ap=float(average_precision_score(y, scores)),
                  mean_ap=float(np.mean([f["ap"] for f in folds])),
                  precision=tp/max(tp+fp, 1), recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn),
                  tn=tn, fp=fp, fn=fn, tp=tp, lead_bins=bins,
                  mae=float(abs(pred[valid]-lead[valid]).mean()))
    keys = [(r["sample_id"], r["segment_id"], r["label"], r["lead_time_s"]) for r in rows]
    return keys, y, scores, result


def paired_ci(y, groups, base, candidate, repeats=1000):
    # Resample whole segments jointly. Sort once, accumulate TP at distinct score boundaries.
    _, group = np.unique(groups, return_inverse=True)
    n = group.max()+1
    rng = np.random.default_rng(1729)

    def prepare(score):
        order = np.argsort(-score)
        end = np.flatnonzero(np.r_[np.diff(score[order]) != 0, True])
        labels = y[order]
        positive = np.flatnonzero(labels)
        stops = end[np.searchsorted(end, positive)]
        def ap(count):
            w = count[group[order]]
            pos_w = w[positive]
            cum = np.cumsum(pos_w)
            last = np.r_[stops[1:] != stops[:-1], True]
            prec = cum[last] / np.maximum(1, np.cumsum(w)[stops[last]])
            return np.dot(prec, np.diff(np.r_[0, cum[last]])) / cum[-1]
        return ap
    a, b = prepare(base), prepare(candidate)
    delta = []
    for _ in range(repeats):
        count = np.bincount(rng.integers(n, size=n), minlength=n)
        delta.append(b(count)-a(count))
    return np.quantile(delta, [.025, .975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--against", type=Path, default=BASE, help="Reference run (default: the final model's CV)")
    args = parser.parse_args()
    require(args.run.resolve().parent == ROOT.resolve() and args.run.name.startswith("ab"), "ablation runs only")
    require(args.against.resolve().parent == ROOT.resolve(), "reference must be under data/training_runs")
    keys, y, base, ref = load(args.against)
    other, _, candidate, result = load(args.run)
    require(keys == other, "fold/sample/segment/label/time mismatch")
    diff = [a["ap"]-b["ap"] for a,b in zip(result["folds"], ref["folds"])]
    changes = dict(fold_ap=diff, improved=sum(v > 0 for v in diff),
                   mean_ap=float(np.mean(diff)), pooled_ap=result["pooled_ap"]-ref["pooled_ap"],
                   pooled_ap_ci95=paired_ci(y, [k[1] for k in keys], base, candidate))
    print(json.dumps(dict(baseline=ref, experiment=result, candidate_minus_baseline=changes),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
