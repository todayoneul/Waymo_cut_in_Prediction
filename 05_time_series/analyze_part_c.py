"""Reproduce the selected TCN CV, save OOF scores and evaluate a train-only threshold.
Place in 05_time_series/ beside train_part_c.py and train_part_c_final.py.
No test predictions, no changes to previous results or checkpoint.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sklearn
import torch
from sklearn.model_selection import GroupKFold

from train_part_c import ROOT, TCN, train_fold, make_loader
from train_part_c_final import split_arrays, best_f1_threshold, predict
from src.dataset import load_dataset, evaluate

CONFIG = dict(model='tcn', epochs=30, hidden=32, pos_weight=20.0,
              batch_size=512, lr=0.001, seed=1729)
EXPECTED = {'train': (117502, 1585), 'validation': (29274, 402)}
BINS = [(0, 1), (1, 2), (2, 3)]


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False,
                               default=lambda x: x.item()), encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def metadata(data, name, y):
    rows = [r for r, keep in zip(data.rows, data.mask(name)) if keep]
    ids = np.asarray([r['sample_id'] for r in rows], dtype=str)
    groups = np.asarray([r['segment_id'] for r in rows], dtype=str)
    lead = np.full(len(rows), np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        # Future metadata is used ONLY for post-hoc analysis, never as input.
        if y[i] == 1:
            raw = str(r['lead_time_s']).strip()
            if raw:
                lead[i] = float(raw)
    if len(rows) != len(y) or len(set(ids)) != len(y):
        raise ValueError(f'{name}: sample metadata mismatch or duplicate IDs')
    if any(not g.strip() for g in groups):
        raise ValueError(f'{name}: missing segment_id')
    return ids, groups, lead


def bin_counts(y, lead):
    # Waymo is sampled at 10 Hz. Round timestamp jitter to the nearest frame
    # before binning; retain raw lead_time_s in the private predictions.
    lead = np.round(lead, 1)
    return [int(((y == 1) & (lead > lo) & (lead <= hi)).sum())
            for lo, hi in BINS]


def lead_rows(name, y, lead, scores, threshold):
    lead = np.round(lead, 1)
    result = []
    for lo, hi in BINS:
        mask = (y == 1) & (lead > lo) & (lead <= hi)
        n = int(mask.sum())
        tp = int((mask & (scores >= threshold)).sum())
        result.append(dict(split=name, lead_time_bin=f'({lo},{hi}]',
                           threshold=threshold, positives=n, detected=tp,
                           missed=n-tp, recall=tp/n if n else None))
    return result


def prediction_rows(ids, groups, y, lead, scores, threshold, fold=None):
    for i in range(len(y)):
        yield dict(sample_id=ids[i], segment_id=groups[i],
                   fold=int(fold[i]) if fold is not None else '', label=int(y[i]),
                   lead_time_s=float(lead[i]) if np.isfinite(lead[i]) else '',
                   score=float(scores[i]), predicted=int(scores[i] >= threshold))


def save_predictions(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['sample_id', 'segment_id', 'fold',
                                          'label', 'lead_time_s', 'score', 'predicted'])
        w.writeheader()
        w.writerows(rows)


def check_checkpoint(path, xv, yv, device):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    for key, expected in CONFIG.items():
        if ckpt['config'].get(key) != expected:
            raise ValueError(f'Checkpoint config mismatch: {key}')
    mean, std = (ckpt[k].cpu().numpy().astype(np.float32) for k in ('mean', 'std'))
    if (mean.shape != (12,) or std.shape != (12,) or
            not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any()):
        raise ValueError('Invalid saved scaler')
    model = TCN(CONFIG['hidden']).to(device)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    loader = make_loader((xv - mean) / std, yv, CONFIG['batch_size'], False, CONFIG['seed'])
    scores = predict(model, loader, device)
    if scores.shape != yv.shape:
        raise ValueError('Incomplete validation predictions')
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=ROOT/'data'/'dataset')
    p.add_argument('--checkpoint', type=Path, default=ROOT/'data'/'part_c_checkpoints'/'tcn_model.pt')
    p.add_argument('--output-dir', type=Path, default=ROOT/'05_time_series'/'results'/'analysis')
    p.add_argument('--private-dir', type=Path, default=ROOT/'data'/'part_c_analysis')
    p.add_argument('--smoke', action='store_true', help='Check checkpoint and folds; 3 training batches; save nothing')
    args = p.parse_args()
    if not args.private_dir.resolve().is_relative_to((ROOT/'data').resolve()):
        p.error('Keep sample-level predictions under the ignored data/ directory.')
    if args.output_dir.resolve() == args.private_dir.resolve():
        p.error('Use separate aggregate and private output directories.')
    if not args.smoke:
        for path in (args.output_dir, args.private_dir):
            if path.exists() and (not path.is_dir() or any(path.iterdir())):
                p.error(f'Output already exists: {path}. Choose new directories to preserve results.')
    device = torch.device('cpu')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f'Device: cpu; torch={torch.__version__}; numpy={np.__version__}; sklearn={sklearn.__version__}', flush=True)
    print('Loading dataset (train and validation only for analysis)...', flush=True)
    data = load_dataset(args.data_dir)
    x, y = split_arrays(data, 'train')
    xv, yv = split_arrays(data, 'validation')
    ids, groups, lead = metadata(data, 'train', y)
    vids, vgroups, vlead = metadata(data, 'validation', yv)
    del data
    for name, labels in [('train', y), ('validation', yv)]:
        actual = (len(labels), int(labels.sum()))
        if actual != EXPECTED[name]:
            raise ValueError(f'{name}: expected {EXPECTED[name]}, got {actual}; check dataset version')
        print(f'{name}: samples={actual[0]}, positives={actual[1]}', flush=True)
    if set(groups) & set(vgroups) or set(ids) & set(vids):
        raise ValueError('Train/validation overlap')
    print(f'Train lead-time counts: {bin_counts(y, lead)}', flush=True)
    print(f'Validation lead-time counts: {bin_counts(yv, vlead)}', flush=True)

    # Recreate the exact split call in train_part_c.py. Compare previous C fold counts.
    folds = list(GroupKFold(n_splits=5).split(x, y, groups))
    fold_id = np.zeros(len(y), dtype=np.int8)
    fold_info = []
    old_dir = ROOT/'05_time_series'/'results'/'tcn_epoch30_weight20'
    with (old_dir/'tcn_cv_folds.csv').open(encoding='utf-8-sig', newline='') as f:
        old_folds = {int(r['fold']): r for r in csv.DictReader(f)}
    for k, (tr, va) in enumerate(folds, 1):
        if set(groups[tr]) & set(groups[va]) or np.any(fold_id[va]):
            raise ValueError('Group leakage or duplicate OOF assignment')
        fold_id[va] = k
        row = dict(fold=k, train_samples=len(tr), holdout_samples=len(va),
                   train_positives=int(y[tr].sum()), holdout_positives=int(y[va].sum()))
        for key in ('train_samples', 'holdout_samples', 'train_positives', 'holdout_positives'):
            if int(old_folds[k][key]) != row[key]:
                raise ValueError(f'Previous Part C fold {k} differs in {key}; check sklearn version')
        fold_info.append(row)
        print(f'Fold {k}: train={len(tr)}, holdout={len(va)}, holdout positives={row["holdout_positives"]} (previous C counts match)', flush=True)
    if not np.all(fold_id > 0):
        raise ValueError('Incomplete fold assignment')
    # A documented fingerprint for this run; not assumed to use Part A's hash format.
    h = hashlib.sha256()
    for i in np.argsort(ids):
        h.update(f'{ids[i]}\t{int(fold_id[i])}\n'.encode('utf-8'))
    fold_hash = h.hexdigest()
    print(f'Fold fingerprint (sorted sample_id TAB fold LF, 1-based): {fold_hash}', flush=True)
    print('Part A exact fold agreement: not yet verified.', flush=True)

    # Verify the saved full-train model BEFORE the expensive CV run.
    vscores = check_checkpoint(args.checkpoint, xv, yv, device)
    del xv
    val_fixed = evaluate(yv.astype(int), vscores, 0.5)
    old_val = json.loads((ROOT/'05_time_series'/'results'/'final_tcn'/'validation_summary.json').read_text(encoding='utf-8'))
    previous_val_ap = float(old_val['validation_at_0_5']['average_precision'])
    val_delta = float(val_fixed['average_precision']) - previous_val_ap
    print(f'Checkpoint validation AP: {val_fixed["average_precision"]:.8f}; previous: {previous_val_ap:.8f}', flush=True)
    if abs(val_delta) > 0.0001:
        raise ValueError('Checkpoint validation AP differs from previous result by more than 0.0001; investigate before CV')
    train_args = SimpleNamespace(**CONFIG, smoke=args.smoke)
    if args.smoke:
        tr, va = folds[0]
        train_fold('tcn', 1, x, y, groups, tr, va, train_args, device)
        print('ANALYSIS SMOKE OK: checkpoint and CV path checked; no files saved.', flush=True)
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.private_dir.mkdir(parents=True, exist_ok=True)
    scores = np.full(len(y), np.nan, dtype=np.float32)
    records = []
    for k, (tr, va) in enumerate(folds, 1):
        metrics, pred = train_fold('tcn', k, x, y, groups, tr, va, train_args, device)
        if pred.shape != (len(va),) or not np.isfinite(pred).all():
            raise ValueError(f'Fold {k}: invalid predictions')
        scores[va] = pred
        records.append(metrics)
        # Preserve each finished fold locally in case the long run is interrupted.
        np.savez_compressed(args.private_dir/f'fold_{k}_scores.npz', sample_id=ids[va],
                            fold=fold_id[va], label=y[va], score=pred)
        write_csv(args.output_dir/'tcn_cv_folds.csv', records)
    if not np.isfinite(scores).all():
        raise ValueError('Incomplete OOF scores')

    # Threshold uses ONLY train OOF labels/scores. Validation labels do not tune it.
    threshold = best_f1_threshold(y.astype(int), scores)
    train_fixed = evaluate(y.astype(int), scores, 0.5)
    train_selected = evaluate(y.astype(int), scores, threshold)
    val_selected = evaluate(yv.astype(int), vscores, threshold)
    save_predictions(args.private_dir/'train_oof_predictions.csv',
                     prediction_rows(ids, groups, y, lead, scores, threshold, fold_id))
    save_predictions(args.private_dir/'validation_predictions.csv',
                     prediction_rows(vids, vgroups, yv, vlead, vscores, threshold))
    old_cv = json.loads((old_dir/'tcn_cv_summary.json').read_text(encoding='utf-8'))
    old_ap = float(old_cv['average_precision_oof'])
    delta = float(train_fixed['average_precision']) - old_ap
    summary = dict(config=CONFIG, device='cpu', torch_version=str(torch.__version__),
                   numpy_version=np.__version__, sklearn_version=sklearn.__version__,
                   fold_assignment_sha256=fold_hash,
                   fold_hash_format='sorted sample_id TAB 1-based fold LF, UTF-8',
                   previous_c_fold_counts_match=True, part_a_exact_fold_match='not verified',
                   previous_c_oof_ap=old_ap, reproduced_oof_ap_delta=delta,
                   previous_validation_ap=previous_val_ap, checkpoint_validation_ap_delta=val_delta,
                   threshold_selection='Maximize F1 on pooled train OOF; higher threshold breaks exact ties',
                   selected_threshold=threshold, train_oof_at_0_5=train_fixed,
                   train_oof_at_selected_threshold=train_selected,
                   validation_at_0_5=val_fixed, validation_at_train_oof_threshold=val_selected,
                   lead_time_bin_rule='Round lead_time_s to 0.1 s (10 Hz); bins (0,1], (1,2], (2,3]; exclude missing/out-of-range positives only from bin analysis',
                   train_positive_missing_or_out_of_range_lead_time=int(y.sum())-sum(bin_counts(y, lead)),
                   validation_positive_missing_or_out_of_range_lead_time=int(yv.sum())-sum(bin_counts(yv, vlead)),
                   note='OOF F1 is tuned on pooled OOF. Validation was previously inspected for model development; threshold is now train-only. Test not evaluated.',
                   test_evaluated=False)
    write_csv(args.output_dir/'fold_summary.csv', fold_info)
    write_csv(args.output_dir/'lead_time_recall.csv',
              lead_rows('train_oof', y, lead, scores, threshold) +
              lead_rows('validation', yv, vlead, vscores, threshold))
    write_json(args.output_dir/'threshold_summary.json', summary)
    write_json(args.output_dir/'validation_summary.json',
               dict(selected_threshold=threshold, threshold_source='train_oof',
                    validation_at_0_5=val_fixed, validation_at_train_oof_threshold=val_selected,
                    test_evaluated=False))
    print(json.dumps(summary, indent=2, allow_nan=False, default=lambda x: x.item()), flush=True)
    if abs(delta) > 0.0001:
        print('WARNING: reproduced OOF AP differs from previous run by >0.0001; review before reporting.', flush=True)
    print(f'ANALYSIS COMPLETE: {args.output_dir}', flush=True)
    print(f'Private predictions: {args.private_dir} (do not upload)', flush=True)


if __name__ == '__main__':
    main()
