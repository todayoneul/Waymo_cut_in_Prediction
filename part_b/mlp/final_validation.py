"""학습이 끝난 두 모델을 고정한 채 Validation에서 비교한다."""
import csv
import os
from pathlib import Path
import argparse
import numpy as np
import torch
from sklearn.metrics import precision_recall_curve

from src.dataset import evaluate, FUTURE_FIELDS
from src.paths import DATASET_DIR
from .dataset import TrainData
from .experiments import digest, metadata
from .feature_sets import make_extra, variant
from .final_fit import KEY, KEYS, RUNS, load_json, scores, sha
from .outer_cv import counts
from .evaluate import weighted_ap
from .train import save_json


def validation_inputs(path, frozen):
    root=Path(os.environ.get('WAYMO_DATA_DIR') or DATASET_DIR).expanduser()
    names=load_json(root/'feature_names.json')
    selected=names['selected_engineered']
    created=load_json(root/'dataset_info.json')['created_utc']
    assert created==frozen['data']['created_utc'] and selected==frozen['data']['names']
    fields=[names['X_engineered'].index(x) for x in selected]
    with (root/'labels.csv').open(encoding='utf-8-sig') as f:
        rows=[(i,r['sample_id'],int(r['label'])) for i,r in enumerate(csv.DictReader(f))
              if r['split']=='validation']
    idx,ids,y=map(np.array,zip(*rows))
    with (root/'samples.csv').open(encoding='utf-8-sig') as f:
        groups={r['sample_id']:r['segment_id'] for r in csv.DictReader(f) if r['split']=='validation'}
    assert len(set(ids))==len(ids)==len(groups)
    g=np.array([groups[k] for k in ids])
    with np.load(path/'partitions.npz') as z:
        assert not set(g).intersection(z['groups'])
        assert not set(ids).intersection(z['fit']) and not set(ids).intersection(z['monitor'])
    with np.load(root/'inputs.npz') as z:
        np.testing.assert_array_equal(z['sample_id'][idx],ids)
        X=z['X_engineered'][np.ix_(idx,fields)].astype(float)
        seq=z['X_sequence'][idx]
        packed=z['X_bev_packed'][idx]
    d=TrainData(X,y,ids,g,selected,created)
    return d,make_extra(d,seq,packed)


def predict_validation(path, frozen):
    if set(frozen['models'])!=set(KEYS):
        raise ValueError('두 모델과 임계값을 먼저 저장해야 합니다.')
    d,extra=validation_inputs(path,frozen)
    variants={k:variant(d,extra,k) for k in KEYS}
    for key,new in variants.items():
        assert not set(new.names).intersection(FUTURE_FIELDS)
        assert new.names==frozen['models'][key]['names']
        np.testing.assert_array_equal(new.X[:,:76],d.X)
    shared=[variants['AG'].names.index(n) for n in variants['G'].names]
    np.testing.assert_array_equal(variants['AG'].X[:,shared],variants['G'].X)
    pred={k:scores(path/k,frozen['models'][k],v.X,v.names) for k,v in variants.items()}
    lead=metadata(d.ids,'validation')[0]
    np.savez_compressed(path/'validation.npz',ids=d.ids,groups=d.groups,y=d.y,lead=lead,
                        frozen_sha=sha(path/'frozen.json'),**pred)


def compare_intervals(y,groups,early,preds,hits,repeats=1000):
    g,idx=np.unique(groups,return_inverse=True)
    n=len(g)
    w=np.random.default_rng(81729).multinomial(n,np.full(n,1/n),size=repeats).astype(np.int32)
    w=np.vstack([np.ones((1,n),np.int32),w])
    def interval(values):
        return [float(values[0]),*np.quantile(values[1:],[.025,.975]).tolist()]
    values={}
    for k in KEYS:
        hit=hits[k]
        tp=w[:,idx[hit & (y==1)]].sum(1)
        fp=w[:,idx[hit & (y==0)]].sum(1)
        total=w[:,idx[y==1]].sum(1)
        values[k]=dict(ap=weighted_ap(y,preds[k],idx,w), f1=2*tp/(total+tp+fp),
                       early=w[:,idx[hit & early]].sum(1)/w[:,idx[early]].sum(1))
    delta={t:interval(values['AG'][t]-values['G'][t]) for t in values['G']}
    return dict(repeats=repeats,seed=81729,delta=delta,**{
        k:{t:interval(a) for t,a in v.items()} for k,v in values.items()})


def choose(delta,fp_g,fp_ag):
    if delta['ap'][1]>0:
        return 'AG','ap_gain'
    if delta['ap'][2]<0:
        return 'G','ap_gain'
    if fp_ag<=fp_g and delta['early'][1]>0:
        return 'AG','earlier_without_more_fp'
    return 'G','simpler'


def report(tag):
    path=RUNS/tag
    if Path(tag).name != tag or not tag.endswith('-stage8_fit') or not (path/'frozen.json').is_file():
        raise ValueError('fit이 완료된 실행 ID를 지정하세요. 점검용 모델은 사용할 수 없습니다.')
    frozen=load_json(path/'frozen.json')
    if frozen['run'] != tag or frozen['mode'] != 'stage8_fit' or set(frozen['models']) != set(KEYS):
        raise ValueError('고정한 두 모델의 실행 기록이 일치하지 않습니다.')
    if (path/'summary.json').is_file() and (path/'final_model.json').is_file():
        previous = load_json(path/'summary.json')
        if any(previous.get(k) != value for k, value in frozen.items()):
            raise ValueError('저장 결과와 고정 모델이 다릅니다.')
        print('저장된 Validation 결과', path/'summary.json', flush=True)
        return previous
    torch.set_num_threads(1)
    if not (path/'validation.npz').exists():
        predict_validation(path,frozen)
    with np.load(path/'validation.npz') as z:
        assert z['frozen_sha'].item()==sha(path/'frozen.json')
        ids,y,lead,groups=[z[n] for n in ('ids','y','lead','groups')]
        preds={k:z[k] for k in KEYS}
    stats,hits={},{}
    early=(y==1)&(lead>2.005)&(lead<=3.005)
    for k,p in preds.items():
        rec=frozen['models'][k]
        threshold=rec['threshold']
        assert rec['monitor_metrics']['threshold']==threshold
        hits[k]=p>=threshold
        r=evaluate(y,p,threshold)
        c=counts(y,hits[k],lead)
        assert (c['tp'],c['fp'],c['fn'],c['tn'])==tuple(r[t] for t in
                ('true_positive','false_positive','false_negative','true_negative'))
        precision,recall,_=precision_recall_curve(y,p)
        steps=np.flatnonzero(np.diff(recall))
        keep=np.unique(np.r_[0,steps,steps+1,len(recall)-1])
        r.update(bins=c['bins'],missing_lead=c['missing_lead'],pr=np.c_[recall[keep],precision[keep]].tolist())
        stats[k]=r
        print(k,{t:v for t,v in r.items() if t!='pr'},flush=True)
    ci=compare_intervals(y,groups,early,preds,hits)
    for k,r in stats.items():
        np.testing.assert_allclose([ci[k][t][0] for t in ('ap','f1','early')],
                                   [r['average_precision'],r['f1'],hits[k][early].mean()],rtol=0,atol=1e-12)
    key,reason=choose(ci['delta'],stats['G']['false_positive'],stats['AG']['false_positive'])
    print(ci, key,reason,flush=True)
    switches={}
    for label,mask in [('pos',y==1),('negative',y==0),('early',early)]:
        switches[label]=[int((mask & hits['G'] & ~hits['AG']).sum()),
                         int((mask & hits['AG'] & ~hits['G']).sum())]
    out=dict(**frozen,validation=dict(n=len(ids),positive=int(y.sum()),segments=len(set(groups)),
             labels_hash=digest(ids,y,groups)),metrics=stats,bootstrap=ci,selected=key,
             reason=reason,only_g_then_only_ag=switches)
    save_json(path/(KEY+'.json'),out)
    rec=frozen['models'][key]
    final=dict(run=tag,model=rec['model'],key=key,created_utc=frozen['data']['created_utc'],
               threshold=rec['threshold'],threshold_source='Train Monitor maximum F1',
               checkpoint=f'runs/{tag}/{key}/best.pt',preprocessing=f'runs/{tag}/{key}/scaler.npz',
               architecture='SkipNet',config=rec['config'],initialization=frozen['model_seed'],
               epoch=rec['best_epoch'],names=rec['names'],checksums=rec['checksums'],
               validation_ap=stats[key]['average_precision'],selection=reason,test_evaluated=False)
    save_json(path/'final_model.json',final)
    with (path/(KEY+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        fields=['threshold','average_precision','roc_auc','precision','recall','f1',
                'true_positive','false_positive','false_negative','true_negative']
        w.writerow(['model','selected','best_epoch','monitor_ap',*fields,
                    '0-1s_hits','0-1s_total','1-2s_hits','1-2s_total','2-3s_hits','2-3s_total'])
        for k,r in stats.items():
            a=frozen['models'][k]
            w.writerow([a['model'],k==key,a['best_epoch'],a['best_monitor_ap'],
                        *[r[t] for t in fields],*[n for pair in r['bins'] for n in pair]])
    save_json(path/'summary.json',out)
    print('결과', path, flush=True)
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag', help='Train 학습을 마친 stage8_fit 실행 ID')
    report(parser.parse_args().tag)
