# 저장된 예측으로 표본 정합성, 구간 구성비와 진입 시간 오차를 확인한다.
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "data" / "training_runs"
OUT = REPO / "data" / "analysis" / "diagnostics"
BINS = [("0-1s", 0.0, 1.005), ("1-2s", 1.005, 2.005), ("2-3s", 2.005, 9.0)]


def lead_bin(t):
    out = np.full(len(t), "neg", dtype=object)
    for name, lo, hi in BINS:
        out[(t > lo) & (t <= hi)] = name
    return out


def load_oof(run):
    parts = []
    for k in range(1, 6):
        p = pd.read_csv(RUNS / run / f"fold-{k}" / "predictions.csv")
        p["fold"] = k
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    samples = pd.read_csv(REPO / "data" / "dataset" / "samples.csv", usecols=["sample_id", "split", "reference_type", "segment_id", "lead_time_s"])
    labels = pd.read_csv(REPO / "data" / "dataset" / "labels.csv", usecols=["sample_id", "split", "label"])
    tr = labels[labels.split == "train"].merge(samples[samples.split == "train"].drop(columns="split"), on="sample_id")
    res = {}

    # 표본과 fold 배정 확인
    oof = load_oof("ab06-combo")
    base = load_oof("cv-20cm-11f-resnet-crop")
    gkf = GroupKFold(5)
    tab_fold = np.empty(len(tr), dtype=int)
    for k, (_, te) in enumerate(gkf.split(tr, tr.label, tr.segment_id), 1):
        tab_fold[te] = k
    tab = pd.Series(tab_fold, index=tr.sample_id)
    joined = oof.set_index("sample_id").join(tab.rename("tab_fold"), how="outer")
    res["alignment"] = dict(
        train_labels=int(len(tr)), bev_oof_rows=int(len(oof)), bev_unique=int(oof.sample_id.nunique()),
        same_sample_set=bool(set(oof.sample_id) == set(tr.sample_id)),
        label_mismatch=int((oof.set_index("sample_id").label != tr.set_index("sample_id").label.reindex(oof.sample_id)).sum()),
        same_outer_fold=bool((joined.fold == joined.tab_fold).all()),
        fold_agreement=float((joined.fold == joined.tab_fold).mean()),
        same_fold_as_previous_bev=bool((oof.set_index("sample_id").fold == base.set_index("sample_id").fold.reindex(oof.sample_id)).all()),
    )

    # Train OOF와 Validation 비교
    val = pd.read_csv(RUNS / "final-combo" / "predictions_validation.csv")
    ref = samples.set_index("sample_id").reference_type
    for d in (oof, val):
        d["ref"] = ref.reindex(d.sample_id).to_numpy()
        d["bin"] = np.where(d.label == 1, lead_bin(d.lead_time_s.to_numpy()), "neg")
        d.loc[(d.label == 1) & (d.bin == "neg"), "bin"] = "no_time"

    def comp(d):
        pos = d[d.label == 1]
        return dict(n=int(len(d)), positives=int(len(pos)), positive_rate=float(d.label.mean()),
                    pos_share_by_bin={b: float((pos.bin == b).mean()) for b, *_ in BINS},
                    sdc_share_samples=float((d.ref == "waymo_sdc").mean()),
                    sdc_share_positives=float((pos.ref == "waymo_sdc").mean()),
                    ap=float(average_precision_score(d.label, d.score)))

    def bin_ap(d):
        neg = d.label == 0
        return {b: float(average_precision_score(d.label[neg | (d.bin == b)], d.score[neg | (d.bin == b)])) for b, *_ in BINS}

    res["oof"], res["val"] = comp(oof), comp(val)
    res["oof"]["ap_by_bin_vs_all_negatives"], res["val"]["ap_by_bin_vs_all_negatives"] = bin_ap(oof), bin_ap(val)
    res["oof"]["fold_ap"] = [float(average_precision_score(g.label, g.score)) for _, g in oof.groupby("fold")]
    for name, d in (("oof", oof), ("val", val)):
        res[name]["ap_by_reference"] = {r: float(average_precision_score(g.label, g.score)) for r, g in d.groupby("ref")}

    # 기준 차량 유형과 시간 구간의 구성비를 맞춘다.
    def strata(d):
        return d.ref.astype(str) + "|" + d.bin.astype(str)
    so, sv = strata(oof), strata(val)
    share_v = sv.value_counts(normalize=True)
    share_o = so.value_counts(normalize=True)
    w = (share_v.reindex(so).to_numpy() / share_o.reindex(so).to_numpy())
    w = np.nan_to_num(w, nan=0.0)
    res["oof_standardised_to_val_ap"] = float(average_precision_score(oof.label, oof.score, sample_weight=w))
    # 양성의 시간 구간 비율만 보정한다.
    pb_v = val[val.label == 1].bin.value_counts(normalize=True)
    pb_o = oof[oof.label == 1].bin.value_counts(normalize=True)
    w2 = np.where(oof.label == 1, (pb_v.reindex(oof.bin).to_numpy() / pb_o.reindex(oof.bin).to_numpy()), 1.0)
    w2 = np.nan_to_num(w2, nan=0.0)
    res["oof_leadtime_mix_of_val_ap"] = float(average_precision_score(oof.label, oof.score, sample_weight=w2))
    fit_sizes = {k: json.loads((RUNS / "ab06-combo" / f"fold-{k}" / "summary.json").read_text())["fit_n"] for k in range(1, 6)}
    res["fit_n_cv"] = fit_sizes
    res["fit_n_final"] = json.loads((RUNS / "final-combo" / "summary.json").read_text())["fit_n"]

    # 진입 시점이 기록된 양성의 OOF 시간 오차
    pos = oof[(oof.label == 1) & oof.lead_time_s.notna()].copy()
    pos["err"] = pos.time_pred_s - pos.lead_time_s
    med = {}
    for k in range(1, 6):
        med[k] = float(pos[pos.fold != k].lead_time_s.median())  # approximation of the fold-train median
    pos["median_pred"] = pos.fold.map(med)
    rows = {}
    for b, lo, hi in [("all", 0, 9)] + BINS:
        g = pos[(pos.lead_time_s > lo) & (pos.lead_time_s <= hi)]
        rows[b] = dict(n=int(len(g)), mae=float(g.err.abs().mean()), mean_signed_error=float(g.err.mean()),
                       pred_median=float(g.time_pred_s.median()), pred_p10=float(g.time_pred_s.quantile(.1)),
                       pred_p90=float(g.time_pred_s.quantile(.9)), median_baseline_mae=float((g.median_pred - g.lead_time_s).abs().mean()))
        det = g[g.score >= g.threshold]
        rows[b]["mae_detected_only"] = float(det.err.abs().mean()) if len(det) else None
        rows[b]["detected"] = int(len(det))
    res["time_head_oof"] = rows
    res["time_head_corr"] = float(np.corrcoef(pos.time_pred_s, pos.lead_time_s)[0, 1])
    (OUT / "partd_diagnostics.json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for name, d, c in (("Train OOF", oof, "#4C72B0"), ("Validation", val, "#C44E52")):
        p = d[d.label == 1]
        shares = [(p.bin == b).mean() for b, *_ in BINS]
        off = -0.2 if name == "Train OOF" else 0.2
        ax[0].bar(np.arange(3) + off, shares, 0.4, label=name, color=c)
        ax[1].bar(np.arange(3) + off, [res["oof" if name == "Train OOF" else "val"]["ap_by_bin_vs_all_negatives"][b] for b, *_ in BINS], 0.4, label=name, color=c)
    for a, t in ((ax[0], "(a) Share of positives by time to entry"), (ax[1], "(b) AP per bin (bin positives vs all negatives)")):
        a.set_xticks(range(3), [b for b, *_ in BINS]); a.set_title(t, fontsize=10); a.legend(frameon=False, fontsize=8)
    ax[2].scatter(pos.lead_time_s, pos.time_pred_s, s=6, alpha=0.35, color="#4C72B0", label="OOF positives")
    ax[2].plot([0, 3], [0, 3], color="0.4", lw=1, ls="--", label="Perfect prediction")
    ax[2].axhline(pos.lead_time_s.median(), color="#DD8452", lw=1, label="Train median")
    ax[2].set_xlabel("True time to entry (s)"); ax[2].set_ylabel("Predicted (s)"); ax[2].set_xlim(0, 3.1); ax[2].set_ylim(0, 3.1)
    ax[2].set_title("(c) Time-to-entry head on Train OOF", fontsize=10); ax[2].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "partd_diagnostics.png", dpi=200)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
