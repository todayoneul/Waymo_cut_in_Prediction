# 학습 없이 저장한 Train OOF 및 Validation 점수를 같은 표본 순서로 대조한다.
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score as ap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'03_tabular_model'))
import common as c


def read_rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def read_data(data):
    labels = read_rows(data/'labels.csv')
    samples = read_rows(data/'samples.csv')
    rows = {r['sample_id']:r for r in samples}
    assert len(labels)==len(rows)==len(samples)==146776
    assert all(r['split'] in ('train','validation') for r in labels+samples)
    ids = np.array([r['sample_id'] for r in labels])
    assert len(set(ids))==len(ids)
    rows = [rows[s] for s in ids]
    assert all(a['split']==b['split'] for a,b in zip(labels,rows))
    for a,b in zip(labels,rows):
        b.update(a)
    return rows


def pack(rows):
    ids = np.array([r['sample_id'] for r in rows])
    y = np.array([int(r['label']) for r in rows])
    g = np.array([r['segment_id'] for r in rows])
    t = np.array([float(r['lead_time_s'] or 'nan') for r in rows])
    return ids,y,g,t


def align(z,ids):
    if len(z['sample_id'])!=len(ids) or set(z['sample_id'])!=set(ids):
        raise ValueError('예측 표본 불일치')
    idx = {x:i for i,x in enumerate(z['sample_id'])}
    return np.array([idx[x] for x in ids])


def compare(y,a,b,g):
    # 동일한 주행 구간을 복원추출하고 양쪽의 AP 차이를 구한다.
    for s in (a,b):
        assert c.check_ap_function(y,s,g)<1e-10
    return dict(n=len(y),positives=int(y.sum()),segments=len(set(g)),base_ap=ap(y,a),
                candidate_ap=ap(y,b),delta=ap(y,b)-ap(y,a),
                bootstrap=c.bootstrap_ap_diff(y,b,a,g,repeats=1000,seed=1729,chunk=12))


def baseline(args,rows):
    ids,y,group,t=pack(rows)
    assert (len(y),y.sum())==(117502,1585)
    with np.load(args.oof) as z:
        ix=align(z,ids)
        assert np.array_equal(z['label'][ix],y)
        plain=z['boosting__selected_76'][ix].astype(float)
        weighted=z['boosting_balanced__selected_76'][ix].astype(float)
        all99=z['boosting__engineered_99'][ix].astype(float)
    names=json.loads((args.data/'feature_names.json').read_text('utf8'))['X_engineered']
    with np.load(args.data/'inputs.npz') as z:
        assert np.array_equal(z['sample_id'][:len(y)],ids) and len(z['sample_id'])==146776
        x=z['X_engineered'][:len(y)]
    gap=x[:,names.index('fwd_pred_2')]
    assert np.isfinite(gap).all()
    m=(gap>0)&(gap<=40)
    early=(t>2.005)&(t<=3.005)&(y==1)
    assert early.sum()==643
    def stat(mask):
        return dict(n=int(mask.sum()),positive=int(y[mask].sum()),prevalence=y[mask].mean(),
                    early=int(early[mask].sum()),ap=ap(y[mask],plain[mask]))
    met=json.loads((ROOT/'results/baseline/metrics_train_cv.json').read_text('utf8'))['models']
    floor=met['boosting_balanced · selected_76']['train_cv_oof']['precision']
    results={}
    for name,s in [('plain',plain),('weighted',weighted)]:
        p=c.at_precision(y,s,t,floor)
        results[name]={k:v for k,v in p.items() if k!='recall_by_lead_half'}
    folds=c.make_folds(y,group)[0]
    fa=c.fold_ap(y,all99,folds)
    diffs=np.asarray(c.fold_ap(y,plain,folds))-np.asarray(c.fold_ap(y,weighted,folds))
    return dict(plain_minus_weighted_folds=diffs.tolist(),gap=dict(all=stat(np.ones_like(m)),inside=stat(m),outside=stat(~m),
                         binary_rule_ap=ap(y,m.astype(float))),floor=floor,at_floor=results,
                all99=dict(pooled=ap(y,all99),fold_ap=fa,mean=np.mean(fa)),
                weighted_minus_plain=compare(y,plain,weighted,group))


def validation(args,rows):
    ids,y,g,t=pack(rows)
    assert (len(y),y.sum())==(29274,402)
    with np.load(args.val) as z:
        ix=align(z,ids)
        a=z['S_lightgbm'][ix]
        b=z['E_boost3'][ix]
    models=json.loads((args.val.parent/'comparison.json').read_text('utf8'))['models']
    m=(y==1)&(t>2.005)&(t<=3.005)
    assert m.sum()==153
    u=a[m]>=models['S_lightgbm']['oof']['threshold']
    v=b[m]>=models['E_boost3']['oof']['threshold']
    out=compare(y,a,b,g)
    out['early_hits']={'both':int((u&v).sum()),'lightgbm_only':int((u&~v).sum()),
                       'ensemble_only':int((~u&v).sum()),'neither':int((~u&~v).sum())}
    return out


def occupancy(path,rows):
    ids,y,g,t=pack(rows)
    def scores(name):
        pred=[r for i in range(1,6) for r in read_rows(path/name/f'fold-{i}'/'predictions.csv')]
        d={r['sample_id']:r for r in pred}
        assert len(ids)==len(d)==len(pred) and set(d)==set(ids)
        assert all(int(d[k]['label'])==v and d[k]['segment_id']==grp for k,v,grp in zip(ids,y,g))
        return np.array([float(d[k]['score']) for k in ids])
    a=scores('cv-20cm-11f-resnet-crop')
    b=scores('ab01-mask-others')
    counts=json.loads((path/'ab01-mask-others/occupancy_train.json').read_text('utf8'))
    assert set(counts)==set(ids)
    area=np.array([counts[k] for k in ids])*.04
    high=area>np.median(area)
    result={'median_m2':np.median(area)}
    for label,m in [('low',~high),('high',high)]:
        result[label]=compare(y[m],a[m],b[m],g[m])
    # 두 구간에 같은 주행 구간이 포함될 수 있어 전체에서 한 번만 복원추출한다.
    _,idx=np.unique(g,return_inverse=True)
    n=idx.max()+1
    rng=np.random.default_rng(1729)
    calc=[(m,c._SortedAP(y[m],b[m]),c._SortedAP(y[m],a[m])) for m in (high,~high)]
    diffs=[]
    for _ in range(100):
        count=np.stack([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(10)])
        changes=[]
        for m,new,old in calc:
            w=count[:,idx[m]].astype(float)
            changes.append(new(w)-old(w))
        diffs.extend(changes[0]-changes[1])
    result['high_minus_low_change']=dict(delta=result['high']['delta']-result['low']['delta'],
        ci95=np.percentile(diffs,[2.5,97.5]).tolist(),repeats=len(diffs),seed=1729)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('data/dataset'))
    p.add_argument('--oof',type=Path,default=Path('data/predictions/oof_train_cv.npz'))
    p.add_argument('--val',type=Path,default=Path('03_tabular_model/runs/windows/validation_scores.npz'))
    p.add_argument('--runs',type=Path)
    p.add_argument('--out',type=Path,default=Path('results/diagnostics'))
    args=p.parse_args()
    rows=read_data(args.data)
    train=[r for r in rows if r['split']=='train']
    val=[r for r in rows if r['split']=='validation']
    args.out.mkdir(exist_ok=True,parents=True)
    jobs=[('ensemble_vs_lightgbm',validation,args,val),('hgb_train',baseline,args,train)]
    if args.runs:
        jobs.append(('mask_by_occupancy',occupancy,args.runs,train))
    for name,fn,source,subset in jobs:
        obj=fn(source,subset)
        (args.out/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
        print(name,'ok',flush=True)
