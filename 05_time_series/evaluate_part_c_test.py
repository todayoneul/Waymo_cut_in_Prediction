"""Final Part C test evaluation: frozen checkpoint, scaler and Train OOF threshold.
Run from the repository root, after the team authorizes final Test evaluation.
No training, threshold search, or changes to previous results.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import sklearn
import torch

from train_part_c import ROOT, TCN, make_loader
from train_part_c_final import split_arrays, predict
from analyze_part_c import (CONFIG, metadata, lead_rows, prediction_rows,
                            save_predictions, write_json, write_csv)
from src.dataset import load_dataset, evaluate

THRESHOLD = 0.8814202547073364
EXPECTED_VAL = (29274, 402)
EXPECTED_TEST = 24404
EXPECTED_VAL_AP = 0.7024756118775755
EXPECTED_VAL_COUNTS = dict(true_positive=268, false_positive=141,
                           false_negative=134, true_negative=28731)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    checkpoint = ROOT / 'data' / 'part_c_checkpoints' / 'tcn_model.pt'
    analysis = Path(__file__).resolve().parent / 'results' / 'analysis' / 'threshold_summary.json'
    out = ROOT / 'data' / 'part_c_test_final'
    if out.exists():
        raise SystemExit(f'Output already exists: {out}. Do not repeat Test evaluation; inspect existing results.')
    summary = json.loads(analysis.read_text(encoding='utf-8-sig'))
    if (summary['selected_threshold'] != THRESHOLD or
            'pooled train OOF' not in summary['threshold_selection'] or
            summary['config'] != CONFIG):
        raise ValueError('Frozen Train OOF threshold/configuration mismatch.')
    if abs(float(summary['validation_at_train_oof_threshold']['average_precision']) - EXPECTED_VAL_AP) > 1e-8:
        raise ValueError('Unexpected prior validation AP.')
    if any(summary['validation_at_train_oof_threshold'][k] != v for k, v in EXPECTED_VAL_COUNTS.items()):
        raise ValueError('Unexpected prior validation confusion counts.')

    device = torch.device('cpu')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint_hash = sha256(checkpoint)
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
    for key, value in CONFIG.items():
        if ckpt['config'].get(key) != value:
            raise ValueError(f'Checkpoint config mismatch: {key}')
    mean, std = (ckpt[k].cpu().numpy().astype(np.float32) for k in ('mean', 'std'))
    if (mean.shape != (12,) or std.shape != (12,) or
            not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any()):
        raise ValueError('Invalid saved training scaler.')
    model = TCN(CONFIG['hidden']).to(device)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()
    print(f'Frozen threshold: {THRESHOLD:.16f} (Train OOF)', flush=True)
    print(f'Checkpoint SHA-256: {checkpoint_hash}', flush=True)
    print('Loading shared dataset...', flush=True)
    data = load_dataset(ROOT / 'data' / 'dataset')

    def infer(x, y):
        normalized = (x - mean) / std
        if not np.isfinite(normalized).all():
            raise ValueError('Non-finite normalized inputs.')
        loader = make_loader(normalized, y, CONFIG['batch_size'], False, CONFIG['seed'])
        scores = predict(model, loader, device)
        if scores.shape != y.shape or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError('Invalid or incomplete predictions.')
        return scores

    # Check the original model on the already evaluated Validation split first.
    # No Test predictions are made unless this check passes.
    xv, yv = split_arrays(data, 'validation')
    if (len(yv), int(yv.sum())) != EXPECTED_VAL:
        raise ValueError('Validation dataset version mismatch.')
    vscores = infer(xv, yv)
    val = evaluate(yv.astype(int), vscores, THRESHOLD)
    if (abs(float(val['average_precision']) - EXPECTED_VAL_AP) > 0.0001 or
            any(val[k] != v for k, v in EXPECTED_VAL_COUNTS.items())):
        raise ValueError('Checkpoint validation verification failed; no Test inference performed.')
    print('Validation checkpoint verification: PASS', flush=True)
    del xv, yv, vscores

    xt, yt = split_arrays(data, 'test')
    if len(yt) != EXPECTED_TEST:
        raise ValueError(f'Expected {EXPECTED_TEST} Test samples, got {len(yt)}.')
    ids, groups, lead = metadata(data, 'test', yt)
    del data
    # Create the output directory before inference as a guard against accidental reruns.
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'evaluation_started.json', dict(checkpoint_sha256=checkpoint_hash,
               threshold=THRESHOLD, threshold_source='train_oof', test_samples=len(yt)))
    print(f'Evaluating Test once: {len(yt)} samples', flush=True)
    scores = infer(xt, yt)
    del xt
    y = yt.astype(int)
    metrics = evaluate(y, scores, THRESHOLD)
    bins = lead_rows('test', y, lead, scores, THRESHOLD)
    tp, fp, fn, tn = (int(metrics[k]) for k in ('true_positive', 'false_positive', 'false_negative', 'true_negative'))
    positives = int(y.sum())
    if tp + fn != positives or tp + fp + fn + tn != len(y):
        raise ValueError('Confusion counts do not reconcile.')
    missing = positives - sum(r['positives'] for r in bins)
    missing_detected = tp - sum(r['detected'] for r in bins)
    if not 0 <= missing_detected <= missing:
        raise ValueError('Lead-time counts do not reconcile.')
    result = dict(model='tcn', config=ckpt['config'], checkpoint_sha256=checkpoint_hash,
                  threshold=THRESHOLD, threshold_source='Max F1 on pooled Train OOF; fixed before Test',
                  scaler_source='Saved full-Train mean/std in checkpoint',
                  test_samples=len(y), test_positives=positives, test_negatives=len(y)-positives,
                  metrics=metrics, lead_time_recall=bins,
                  lead_time_bin_rule=summary['lead_time_bin_rule'],
                  test_positive_missing_or_out_of_range_lead_time=missing,
                  detected_missing_or_out_of_range_lead_time=missing_detected,
                  validation_checkpoint_verification='passed',
                  test_evaluated=True, training_performed=False, threshold_tuned_on_test=False,
                  torch_version=str(torch.__version__), numpy_version=np.__version__,
                  sklearn_version=sklearn.__version__)
    # Save aggregate results first, then private scores for any later reporting
    # without rerunning inference. All files are under ignored data/.
    write_json(out / 'test_summary.json', result)
    write_csv(out / 'lead_time_recall.csv', bins)
    save_predictions(out / 'test_predictions.csv', prediction_rows(ids, groups, y, lead, scores, THRESHOLD))
    print(json.dumps(result, indent=2, allow_nan=False, default=lambda x: x.item()), flush=True)
    print(f'TEST EVALUATION COMPLETE: {out}', flush=True)
    print('Share only aggregate test_summary.json and lead_time_recall.csv with the team leader.', flush=True)
    print('No training or threshold tuning performed. Do not rerun to improve Test results.', flush=True)


if __name__ == '__main__':
    main()
