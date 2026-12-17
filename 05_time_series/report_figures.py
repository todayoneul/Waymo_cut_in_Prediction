"""Generate Part C report figures from saved results; no training or test access.
Place in 05_time_series/. Sample-level predictions remain under ignored data/.
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
PART_A_HASH = '254c96d3f7748cbd849ba05694f0596d741eb83cc69021ddee5970d4490001d9'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_predictions(path, expected, threshold):
    rows = read_csv(path)
    ids = [r['sample_id'] for r in rows]
    y = np.array([int(r['label']) for r in rows])
    scores = np.array([float(r['score']) for r in rows])
    if len(set(ids)) != len(ids) or set(np.unique(y)) != {0, 1}:
        raise ValueError(f'Invalid IDs or labels: {path}')
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError(f'Invalid scores: {path}')
    predicted = scores >= threshold
    if not np.array_equal(predicted, [int(r['predicted']) for r in rows]):
        raise ValueError(f'Threshold mismatch: {path}')
    actual = dict(true_positive=int((predicted & (y == 1)).sum()),
                  false_positive=int((predicted & (y == 0)).sum()),
                  false_negative=int((~predicted & (y == 1)).sum()),
                  true_negative=int((~predicted & (y == 0)).sum()))
    if any(actual[k] != expected[k] for k in actual):
        raise ValueError(f'Confusion counts mismatch: {path}')
    if not np.isclose(average_precision_score(y, scores), expected['average_precision'], atol=1e-8, rtol=0):
        raise ValueError(f'AP mismatch: {path}')
    return rows, y, scores


def verify_folds(rows, summary):
    # Part A hashes original train order as sample_id:fold followed by LF.
    # Part C's analysis fingerprint sorts by sample_id and uses a TAB.
    if any(int(r['fold']) not in range(1, 6) for r in rows):
        raise ValueError('Invalid fold IDs')
    h = hashlib.sha256()
    for r in rows:
        h.update(f"{r['sample_id']}:{int(r['fold'])}\n".encode('utf-8'))
    a_hash = h.hexdigest()
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r['sample_id']):
        h.update(f"{r['sample_id']}\t{int(r['fold'])}\n".encode('utf-8'))
    c_hash = h.hexdigest()
    if c_hash != summary['fold_assignment_sha256']:
        raise ValueError('Saved predictions differ from Part C fold fingerprint')
    if a_hash != PART_A_HASH:
        raise ValueError(f'Part A fold hash mismatch: {a_hash}')
    return dict(part_a_exact_fold_match=True,
                expected_part_a_hash=PART_A_HASH, computed_part_a_hash=a_hash,
                part_c_fold_fingerprint=c_hash,
                part_a_hash_source='origin/main:part_a/results/stage1_comparison.json',
                part_a_hash_format='original train order, sample_id:1-based fold LF, UTF-8',
                source='data/part_c_analysis/train_oof_predictions.csv',
                samples=len(rows))


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved: {path.name}')


def metric_bars(ax, labels, values, ylabel='Average precision'):
    bars = ax.bar(labels, values)
    ax.bar_label(bars, fmt='%.3f', padding=3)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)


def grouped_bars(ax, labels, first, second, names, ylabel):
    x = np.arange(len(labels))
    a = ax.bar(x-.19, first, .38, label=names[0])
    b = ax.bar(x+.19, second, .38, label=names[1])
    ax.bar_label(a, fmt='%.3f', padding=3, fontsize=9)
    ax.bar_label(b, fmt='%.3f', padding=3, fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(loc='upper right')


def main():
    results = ROOT/'05_time_series'/'results'
    analysis = results/'analysis'
    private = ROOT/'data'/'part_c_analysis'
    out = ROOT/'05_time_series'/'figures'
    summary = read_json(analysis/'threshold_summary.json')
    threshold = float(summary['selected_threshold'])
    train = summary['train_oof_at_selected_threshold']
    valid = summary['validation_at_train_oof_threshold']
    rows, yt, st = read_predictions(private/'train_oof_predictions.csv', train, threshold)
    vrows, yv, sv = read_predictions(private/'validation_predictions.csv', valid, threshold)
    verification = verify_folds(rows, summary)
    if set(r['sample_id'] for r in rows) & set(r['sample_id'] for r in vrows):
        raise ValueError('Train/validation ID overlap')
    print('Part A exact fold agreement: True')
    print('Verified prediction AP and confusion counts for both splits.')
    basic = [read_json(results/f'{m}_cv_summary.json') for m in ('gru','lstm','tcn')]
    configs = [basic[-1]] + [read_json(results/d/'tcn_cv_summary.json') for d in
                            ('tcn_epoch30','tcn_epoch30_hidden64','tcn_epoch30_weight20')]
    history = read_json(results/'final_tcn'/'training_history.json')
    lead = read_csv(analysis/'lead_time_recall.csv')
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})

    fig, ax = plt.subplots(figsize=(7.4,4.4))
    metric_bars(ax, ['GRU','LSTM','TCN'], [s['average_precision_oof'] for s in basic])
    ax.set_title('Sequence model comparison: pooled Train OOF AP')
    ax.set_xlabel('10 epochs, hidden 32, balanced positive weight')
    save(fig, out/'01_model_comparison.png')

    fig, ax = plt.subplots(figsize=(8.5,4.8))
    metric_bars(ax, ['10 epochs\nH32 / balanced','30 epochs\nH32 / balanced',
                     '30 epochs\nH64 / balanced','30 epochs\nH32 / weight 20'],
                [s['average_precision_oof'] for s in configs])
    ax.set_title('TCN hyperparameter experiments: pooled Train OOF AP')
    save(fig, out/'02_tcn_experiments.png')

    fig, ax = plt.subplots(figsize=(7.4,4.4))
    ax.plot([r['epoch'] for r in history], [r['train_loss'] for r in history], marker='.', label='Train loss')
    ax.set(xlabel='Epoch', ylabel='Weighted BCE loss', title='Final TCN: full-train learning curve')
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.2)
    ax.legend()
    save(fig, out/'03_training_loss.png')

    fig, ax = plt.subplots(figsize=(7.4,5.0))
    for name,y,s,m in [('Train OOF',yt,st,train),('Validation',yv,sv,valid)]:
        p,r,_ = precision_recall_curve(y,s)
        line, = ax.step(r,p,where='post',label=f"{name} (AP={m['average_precision']:.4f})")
        ax.scatter(m['recall'],m['precision'],color=line.get_color(),marker='o',zorder=5)
    ax.axhline(yt.mean(),linestyle=':',label=f'Train positive rate ({yt.mean():.3%})')
    ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='Recall',ylabel='Precision',
           title=f'Precision-recall curves (dots: threshold {threshold:.4f})')
    ax.grid(alpha=.2)
    ax.legend(loc='lower left')
    save(fig, out/'04_pr_curve.png')

    fig, ax = plt.subplots(figsize=(7.8,4.8))
    bins = ['(0,1]','(1,2]','(2,3]']
    def recall_values(split):
        by_bin = {r['lead_time_bin']: r for r in lead if r['split']==split}
        return [float(by_bin[b]['recall']) for b in bins]
    grouped_bars(ax, ['0–1 s','1–2 s','2–3 s'],recall_values('train_oof'),recall_values('validation'),
                 ['Train OOF','Validation'],'Recall')
    ax.set(xlabel='Time until cut-in',title=f'Lead-time recall (threshold {threshold:.4f})')
    save(fig, out/'05_lead_time_recall.png')

    fig, ax = plt.subplots(figsize=(7.8,4.8))
    keys = ['precision','recall','f1']
    fixed = summary['validation_at_0_5']
    grouped_bars(ax,['Precision','Recall','F1'],[fixed[k] for k in keys],[valid[k] for k in keys],
                 ['Threshold 0.5',f'Train OOF threshold {threshold:.4f}'],'Score')
    ax.set_title('Validation: effect of train-selected threshold')
    save(fig, out/'06_threshold_comparison.png')

    # Keep original analysis JSON intact. Save a separate verification record.
    (analysis/'fold_verification.json').write_text(json.dumps(verification,indent=2)+'\n',encoding='utf-8')
    print('Saved: fold_verification.json')
    print(f'FIGURES COMPLETE: {out}')
    print('No model training or test evaluation performed.')


if __name__ == '__main__':
    main()
