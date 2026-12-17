"""Train the selected Part C TCN on all train data; evaluate validation only.
Place next to the existing train_part_c.py in 05_time_series/. No test evaluation.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.metrics import precision_recall_curve

# Reuse the exact model architecture and loader used for the CV experiments.
from train_part_c import ROOT, TCN, seed_all, make_loader
from src.dataset import load_dataset, evaluate


def split_arrays(data, name):
    mask = data.mask(name)
    seq = data.sequence[mask]
    # Same 12 channels as CV: remove only reference length/width.
    x = np.concatenate([seq[:, :, 0, :5], seq[:, :, 1, :]], axis=-1).astype(np.float32)
    y = data.y[mask].astype(np.float32)
    if x.shape != (len(y), 11, 12) or not np.isfinite(x).all():
        raise ValueError(f'Invalid {name} sequence')
    if set(np.unique(y)) != {0.0, 1.0}:
        raise ValueError(f'{name} must contain both classes')
    return x, y


def best_f1_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    # The final PR point has no corresponding threshold.
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    # Prefer the higher threshold when F1 is tied.
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def predict(model, loader, device, smoke=False):
    model.eval()
    scores = []
    with torch.no_grad():
        for xb, _ in loader:
            p = torch.sigmoid(model(xb.to(device))).cpu().numpy()
            if not np.isfinite(p).all():
                raise RuntimeError('Non-finite predictions')
            scores.append(p)
            if smoke:
                break
    return np.concatenate(scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=ROOT / 'data' / 'dataset')
    p.add_argument('--output-dir', type=Path, default=ROOT / "05_time_series" / "results" / "final_tcn")
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--hidden', type=int, default=32)
    p.add_argument('--pos-weight', type=float, default=20.0)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--seed', type=int, default=1729)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--smoke', action='store_true', help='Three training batches and one prediction batch; no metrics or files')
    args = p.parse_args()
    if min(args.epochs, args.hidden, args.batch_size) < 1 or not np.isfinite([args.lr, args.pos_weight]).all() or min(args.lr, args.pos_weight) <= 0:
        p.error('Training settings must be positive and finite')
    if not args.smoke and args.output_dir.exists() and any(args.output_dir.iterdir()):
        p.error('Output directory is not empty. Choose a new --output-dir to preserve results.')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA not available')
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_all(args.seed)
    print(f'Device: {device}; PyTorch: {torch.__version__}', flush=True)
    print('Loading dataset...', flush=True)
    data = load_dataset(args.data_dir)
    xtr, ytr = split_arrays(data, 'train')
    xv, yv = split_arrays(data, 'validation')
    del data
    print(f'Train: {xtr.shape}; positives={int(ytr.sum())}', flush=True)
    print(f'Validation: {xv.shape}; test evaluation disabled', flush=True)
    # Fit scaler only on the full training split, then reuse it for validation.
    mean = xtr.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = xtr.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    train = make_loader((xtr - mean) / std, ytr, args.batch_size, True, args.seed)
    valid = make_loader((xv - mean) / std, yv, args.batch_size, False, args.seed)
    del xtr, xv
    model = TCN(args.hidden).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(args.pos_weight, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    start = time.perf_counter()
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
        elapsed = time.perf_counter() - epoch_start
        history.append({'epoch': epoch, 'train_loss': loss_sum / count, 'seconds': round(elapsed, 3)})
        print(f'  epoch {epoch}/{args.epochs} loss={loss_sum/count:.5f} seconds={elapsed:.1f}', flush=True)
        if args.smoke:
            break
    scores = predict(model, valid, device, args.smoke)
    if args.smoke:
        print(f'SMOKE OK: prediction shape={scores.shape}; no metrics or files saved', flush=True)
        return
    if len(scores) != len(yv):
        raise RuntimeError('Incomplete validation predictions')
    y = yv.astype(int)
    threshold = best_f1_threshold(y, scores)
    fixed = evaluate(y, scores, 0.5)
    tuned = evaluate(y, scores, threshold)
    config = {'model': 'tcn', 'hidden': args.hidden, 'epochs': args.epochs,
              'batch_size': args.batch_size, 'lr': args.lr, 'pos_weight': args.pos_weight,
              'seed': args.seed, 'device': str(device), 'torch_version': str(torch.__version__),
              'input_shape': [11, 12], 'dilations': [1, 2, 4], 'dropout': 0.1,
              'optimizer': 'AdamW', 'weight_decay': 1e-4, 'gradient_clip': 5.0}
    summary = {'config': config, 'train_samples': len(ytr), 'train_positives': int(ytr.sum()),
               'validation_samples': len(y), 'validation_positives': int(y.sum()),
               'threshold_selection': 'Maximize F1 on validation; higher threshold breaks exact ties',
               'selected_threshold': threshold, 'validation_at_0_5': fixed,
               'validation_at_selected_threshold': tuned,
               'validation_note': 'Tuned F1 is measured on the threshold-selection split, not an independent test.',
               'test_evaluated': False, 'seconds': round(time.perf_counter()-start, 2)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Tensors and primitive values only, compatible with weights_only loading.
    checkpoint = {'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                  'mean': torch.from_numpy(mean), 'std': torch.from_numpy(std),
                  'threshold': threshold, 'config': config}
    torch.save(checkpoint, args.output_dir / 'tcn_model.pt')
    (args.output_dir / 'validation_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    (args.output_dir / 'training_history.json').write_text(json.dumps(history, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    print(f'FINAL TRAINING AND VALIDATION COMPLETE: {args.output_dir}', flush=True)


if __name__ == '__main__':
    main()
