"""Train 5-fold에서 네 후보의 성능을 비교한다."""
import argparse
import csv

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.dataset import validation_threshold
from .candidates import NAMES, SEEDS, batch_order, residual_options, settings
from .evaluate import evaluate_fold
from .experiments import prepare, metadata, cap_threshold, create_run
from .feature_sets import train_extra, variant
from .evaluate import weighted_ap
from .train import HOME, save_json, predict, fit_monitor

KEY = 'stage7_outer'


def assign_folds(n, splits):
    fold = np.zeros(n, dtype=int)
    for i, (fit, mon, outer) in enumerate(splits, 1):
        np.testing.assert_array_equal(np.sort(np.r_[fit, mon, outer]), np.arange(n))
        if fold[outer].any():
            raise ValueError('중복 Outer')
        fold[outer] = i
    if len(splits) != 5 or not fold.all():
        raise ValueError('Outer가 누락됐다.')
    return fold


def fit_candidate(d, split, key, seed, fold, folder, original, batches):
    fit, mon, outer = split
    cfg = settings(key, fold, seed)
    if len(d.names) != cfg['features'] or not np.isfinite(d.X[fit]).any(axis=0).all():
        raise ValueError('Fit 입력 열 또는 결측치를 확인하세요.')
    # 기본 MLP는 DataLoader를 쓰고 잔차 모델끼리는 배치 순서를 맞춘다.
    options = {} if key == 'B0' else residual_options(d.names, original, batches)
    net, pipe, pm, rec = fit_monitor(d, fit, mon, fold, folder, cfg, **options)
    history = np.loadtxt(folder/'history.csv', delimiter=',', skiprows=1)
    best = rec['best_epoch']
    if not np.isfinite(history).all() or best != history[:, 2].argmax()+1:
        raise ValueError('저장한 학습 이력을 확인하세요.')

    def score(idx):
        x = torch.tensor(pipe.transform(d.X[idx]), dtype=torch.float32)
        return predict(net, x).astype(float)

    fit_ap = rec['fit_ap'] if 'fit_ap' in rec else float(average_precision_score(d.y[fit], score(fit)))
    pm = pm.astype(float)
    threshold = validation_threshold(d.y[mon], pm)
    capped = cap_threshold(d.y[mon], pm, 56)
    po = score(outer)
    ev = evaluate_fold(d.y[mon], pm, d.y[outer], po)
    assert ev['threshold'] == threshold
    ev.update(fold=fold, fit=len(fit), monitor=len(mon), outer=len(outer),
              seed=cfg['seed']+fold, fit_ap=fit_ap, monitor_ap=rec['best_monitor_ap'],
              best=best, end=len(history), cap_threshold=capped,
              folder=str(folder.relative_to(HOME/'runs')),
              config=cfg, history=history.tolist())
    save_json(folder/'summary.json', ev)
    return ev, po


def counts(y, hit, lead):
    pos = y==1
    tp = int(hit[pos].sum())
    fp = int(hit[~pos].sum())
    fn = int(pos.sum())-tp
    bins = []
    for low in range(3):
        mask = pos & (lead>low+.005) & (lead<=low+1.005)
        bins.append([int(hit[mask].sum()),int(mask.sum())])
    return dict(tp=tp,fp=fp,fn=fn,tn=int((~pos).sum())-fp,precision=tp/max(tp+fp,1),
                recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1),bins=bins,
                missing_lead=int(pos.sum())-sum(n for _,n in bins))


def summarize(d,p,hit,limited,lead,rows):
    stats = counts(d.y,hit,lead)
    for short,long in [('tp','true_positive'),('fp','false_positive'),
                       ('fn','false_negative'),('tn','true_negative')]:
        assert stats[short]==sum(r[long] for r in rows)
    precision,recall,_ = precision_recall_curve(d.y,p)
    # PR 곡선만 축약한다. AP는 전체 예측 점수로 계산한다.
    changes = np.flatnonzero(np.diff(recall))
    keep = np.unique(np.r_[0,changes,changes+1,len(recall)-1])
    stats.update(ap=float(average_precision_score(d.y,p)),
                 fold_mean=float(np.mean([r['average_precision'] for r in rows])),
                 capped=counts(d.y,limited,lead),pr=np.c_[recall[keep],precision[keep]].tolist(),
                 folds=rows)
    return stats


def bootstrap(d, lead, predictions, stats, repeats=1000):
    groups, idx = np.unique(d.groups,return_inverse=True)
    n = len(groups)
    rng = np.random.default_rng(71729)
    weights = rng.multinomial(n,np.full(n,1/n),size=repeats).astype(np.int32)
    weights = np.vstack([np.ones((1,n),np.int32),weights])
    early = (d.y==1)&(lead>2.005)&(lead<=3.005)
    w = weights[:,idx[early]]
    estimates = {}
    for k,(p,h,_) in predictions.items():
        ap = weighted_ap(d.y,p,idx,weights)
        er = w[:,h[early]].sum(1)/w.sum(1)
        a,b = stats[k]['bins'][2]
        np.testing.assert_allclose([ap[0],er[0]],[stats[k]['ap'],a/b],atol=1e-12,rtol=0)
        estimates[k] = np.array([ap,er])
    result = {}
    for key,ref in [('Main','B0'),('G','B0'),('AG','B0'),('G','Main'),('AG','Main'),('AG','G')]:
        delta = estimates[key]-estimates[ref]
        result[key+'-'+ref] = {name:[float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]
                               for name,v in zip(('ap','early'),delta)}
    return dict(repeats=repeats,seed=71729,groups=n,delta=result)


def run():
    d, splits, info = prepare()
    fold_id = assign_folds(len(d.ids), splits)
    extra, hashes = train_extra(d)
    path, result = create_run(KEY, info)
    result.update(names=NAMES, input_hashes=hashes, primary=SEEDS[0], secondary=SEEDS[1])
    predictions, records = {}, {}
    variants = dict(B0=d, Main=d, G=variant(d, extra, 'G'), AG=variant(d, extra, 'AG'))
    for new in variants.values():
        np.testing.assert_array_equal(new.X[:, :76], d.X)
    for fold, split in enumerate(splits, 1):
        fit, _, outer = split
        parent = path / f'fold-{fold}'
        parent.mkdir()
        _, batches = batch_order(len(fit), 100)
        for key, new in variants.items():
            for seed in ([None] if key == 'B0' else SEEDS):
                label = key if seed != SEEDS[1] else key + '_1731'
                if label not in predictions:
                    predictions[label] = (np.full(len(d.ids), np.nan),
                                          np.zeros(len(d.ids), bool), np.zeros(len(d.ids), bool))
                    records[label] = []
                p, hit, limited = predictions[label]
                row, scores = fit_candidate(new, split, key, seed, fold, parent/label, d.names, batches)
                p[outer] = scores
                hit[outer] = scores >= row['threshold']
                limited[outer] = scores >= row['cap_threshold']
                records[label].append(row)
                print(fold, label, row['average_precision'], flush=True)
    for label, (p, hit, limited) in predictions.items():
        if not np.isfinite(p).all():
            raise ValueError('Outer 예측 누락 또는 비유한 점수')
        np.savez_compressed(path/(label+'.npz'), ids=d.ids, y=d.y, fold=fold_id,
                            score=p, hit=hit, limited=limited)
    # lead_time_s는 예측 후 시간대별 집계에만 사용한다.
    lead = metadata(d.ids)[0]
    summary = {}
    for label,pack in predictions.items():
        stat = summarize(d,*pack,lead,records[label])
        for r in stat['folds']:
            m = fold_id==r['fold']
            r['bins'] = counts(d.y[m],pack[1][m],lead[m])['bins']
        summary[label] = stat
        print(label,{k:stat[k] for k in ['ap','fp','fn','bins']},flush=True)
    result.pop('rows')
    result.update(summary=summary, features={k: v.names for k, v in variants.items()})
    result['bootstrap'] = bootstrap(d,lead,{k:predictions[k] for k in NAMES},summary)
    save_json(path/'summary.json',result)
    out = path/KEY
    save_json(out.with_suffix('.json'),result)
    with out.with_suffix('.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        writer=csv.writer(fp)
        writer.writerow(['model','seed','fold','AP','threshold','precision','recall','F1',
                         'TP','FP','FN','TN','0-1s','1-2s','2-3s','best_epoch','end_epoch'])
        for label,s in summary.items():
            name = NAMES[label.split('_')[0]]
            for r in s['folds']:
                writer.writerow([name,r['seed'],r['fold'],r['average_precision'],r['threshold'],
                                 r['precision'],r['recall'],r['f1'],r['true_positive'],r['false_positive'],
                                 r['false_negative'],r['true_negative'],*[a/b for a,b in r['bins']],r['best'],r['end']])
            writer.writerow([name,'1729+fold' if label=='B0' else s['folds'][0]['seed'],'pooled',
                             s['ap'],'per fold',s['precision'],s['recall'],s['f1'],s['tp'],s['fp'],
                             s['fn'],s['tn'],*[a/b for a,b in s['bins']],'',''])
    print('결과', path, flush=True)
    return result


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
