"""Part C: train-only GroupKFold comparison of GRU, LSTM and causal TCN.
Place this file in 05_time_series/ in the team's repository.
No validation/test evaluation or dataset modification is performed here.
"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import load_dataset, evaluate


class SequenceRNN(nn.Module):
    def __init__(self, kind, hidden):
        super().__init__()
        rnn = nn.GRU if kind == 'gru' else nn.LSTM
        self.rnn = rnn(12, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)


class CausalBlock(nn.Module):
    def __init__(self, in_channels, hidden, dilation):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(in_channels, hidden, 3, dilation=dilation)
        self.skip = nn.Identity() if in_channels == hidden else nn.Conv1d(in_channels, hidden, 1)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        out = self.conv(nn.functional.pad(x, (self.pad, 0)))
        return torch.relu(self.skip(x) + self.dropout(torch.relu(out)))


class TCN(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.blocks = nn.Sequential(CausalBlock(12, hidden, 1),
                                    CausalBlock(hidden, hidden, 2),
                                    CausalBlock(hidden, hidden, 4))
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out = self.blocks(x.transpose(1, 2))
        return self.head(out[:, :, -1]).squeeze(-1)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(x, y, batch, shuffle, seed):
    return DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                      batch_size=batch, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


def train_fold(kind, fold, x, y, groups, tr, va, args, device):
    seed_all(args.seed + fold)
    assert not set(groups[tr]) & set(groups[va]), 'Group leakage'
    if len(np.unique(y[tr])) != 2 or len(np.unique(y[va])) != 2:
        raise ValueError('Both classes are required in each fold.')
    # Fit normalization only on this fold's training samples and time steps.
    xtr = x[tr]
    mean = xtr.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = xtr.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    train = make_loader((xtr - mean) / std, y[tr], args.batch_size, True, args.seed + fold)
    valid = make_loader((x[va] - mean) / std, y[va], args.batch_size, False, args.seed + fold)
    pos = int(y[tr].sum())
    weight = (len(tr) - pos) / pos if args.pos_weight == 'balanced' else float(args.pos_weight)
    model = (TCN(args.hidden) if kind == 'tcn' else SequenceRNN(kind, args.hidden)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    start = time.perf_counter()
    print(f'{kind.upper()} fold {fold}: train={len(tr)} holdout={len(va)} pos_weight={weight:.3f}', flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, count = 0.0, 0
        epoch_start = time.perf_counter()
        for step, (xb, yb) in enumerate(train, 1):
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += loss.item() * len(yb)
            count += len(yb)
            if args.smoke and step >= 3:
                break
        print(f'  epoch {epoch}/{args.epochs} loss={loss_sum/count:.5f} seconds={time.perf_counter()-epoch_start:.1f}', flush=True)
        if args.smoke:
            break
    model.eval()
    scores = []
    with torch.no_grad():
        for xb, _ in valid:
            p = torch.sigmoid(model(xb.to(device))).cpu().numpy()
            if not np.isfinite(p).all():
                raise RuntimeError('Non-finite predictions')
            scores.append(p)
            if args.smoke:
                print(f'  SMOKE OK: prediction shape={p.shape}', flush=True)
                return None, None
    scores = np.concatenate(scores)
    # Fixed threshold for CV diagnostics only; no threshold selection in CV.
    metrics = evaluate(y[va].astype(int), scores, 0.5)
    metrics.update(model=kind, fold=fold, train_samples=len(tr), holdout_samples=len(va),
                   train_positives=pos, holdout_positives=int(y[va].sum()), pos_weight=weight,
                   seconds=round(time.perf_counter()-start, 2))
    print(f"  AP={metrics['average_precision']:.5f} F1@0.5={metrics['f1']:.5f} Recall@0.5={metrics['recall']:.5f}", flush=True)
    return metrics, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=ROOT / 'data' / 'dataset')
    p.add_argument('--output-dir', type=Path, default=ROOT / "05_time_series" / "results")
    p.add_argument('--model', choices=['gru', 'lstm', 'tcn', 'all'], default='gru')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--hidden', type=int, default=32)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--pos-weight', default='balanced', help='balanced (fold neg/pos) or positive number')
    p.add_argument('--seed', type=int, default=1729)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--smoke', action='store_true', help='3 batches and one prediction batch, no saved metrics')
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.hidden) < 1 or args.lr <= 0:
        p.error('epochs, batch-size, hidden and lr must be positive')
    if args.pos_weight != 'balanced' and (not np.isfinite(float(args.pos_weight)) or float(args.pos_weight) <= 0):
        p.error('pos-weight must be positive')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA not available')
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f'Device: {device}; PyTorch: {torch.__version__}', flush=True)
    print('Loading dataset...', flush=True)
    data = load_dataset(args.data_dir)
    mask = data.mask('train')
    seq = data.sequence[mask]
    # feature_names.json: vehicle 0 reference, vehicle 1 target;
    # fields 5/6 are length/width. Keep target dimensions.
    x = np.concatenate([seq[:, :, 0, :5], seq[:, :, 1, :]], axis=-1).astype(np.float32)
    y = data.y[mask].astype(np.float32)
    groups = np.array([r['segment_id'] for r, keep in zip(data.rows, mask) if keep])
    del seq, data
    assert x.shape == (len(y), 11, 12)
    assert np.isfinite(x).all() and set(np.unique(y)) == {0.0, 1.0}
    if any(not str(g).strip() for g in groups):
        raise ValueError('Missing segment_id')
    print(f'Train shape: {x.shape}; positives: {int(y.sum())}; groups: {len(np.unique(groups))}', flush=True)
    folds = list(GroupKFold(n_splits=5).split(x, y, groups))
    kinds = ['gru', 'lstm', 'tcn'] if args.model == 'all' else [args.model]
    if not args.smoke:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        records = []
        oof_scores = np.full(len(y), np.nan, dtype=np.float32)
        for fold, (tr, va) in enumerate(folds, 1):
            result, fold_scores = train_fold(kind, fold, x, y, groups, tr, va, args, device)
            if args.smoke:
                break
            records.append(result)
            oof_scores[va] = fold_scores
            # Use a distinct --output-dir for each run to avoid overwriting prior results.
            path = args.output_dir / f'{kind}_cv_folds.csv'
            with path.open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        if args.smoke:
            continue
        if not np.isfinite(oof_scores).all():
            raise RuntimeError('OOF predictions are incomplete or non-finite.')
        pooled_metrics = evaluate(y.astype(int), oof_scores, 0.5)
        summary = {'model': kind, 'folds_completed': len(records), 'device': str(device),
                   'torch_version': str(torch.__version__), 'seed': args.seed, 'epochs': args.epochs,
                   'batch_size': args.batch_size, 'hidden': args.hidden, 'lr': args.lr,
                   'pos_weight_setting': args.pos_weight, 'cv_threshold': 0.5,
                   'cv_threshold_note': 'Fixed diagnostic threshold, not selected on validation.',
                   'metric_aggregation': 'OOF predictions pooled across all folds.',
                   'train_samples': len(y), 'train_positives': int(y.sum())}
        for metric in ['average_precision', 'roc_auc', 'f1', 'precision', 'recall']:
            values = [r[metric] for r in records]
            summary[metric + '_mean'] = float(np.mean(values))
            summary[metric + '_std'] = float(np.std(values))
            summary[metric + '_oof'] = pooled_metrics[metric]
        path = args.output_dir / f'{kind}_cv_summary.json'
        path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(json.dumps(summary, indent=2), flush=True)
    print('SMOKE TEST COMPLETE (not an experiment result)' if args.smoke else 'CV COMPLETE', flush=True)


if __name__ == '__main__':
    main()
