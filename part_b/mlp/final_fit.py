"""Train에서 두 후보를 학습하고 가중치와 임계값을 저장한다."""
import argparse
import hashlib
import json
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold

from src.dataset import evaluate, validation_threshold
from .dataset import SEED
from .models import SkipNet
from .experiments import create_run, digest, prepare
from .candidates import NAMES, SEEDS, batch_order, residual_options, settings
from .feature_sets import train_extra, variant
from . import ROOT
from .train import fit_monitor, predict, save_json

KEY = 'stage8_validation'
KEYS = ('G','AG')
RUNS = ROOT/'runs'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def partition(d):
    cv = StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    fit,mon = next(cv.split(d.X,d.y,d.groups))
    np.testing.assert_array_equal(np.sort(np.r_[fit,mon]),np.arange(len(d.ids)))
    if set(d.groups[fit]) & set(d.groups[mon]):
        raise ValueError('주행 구간 중복')
    return fit,mon


def scores(path,record,features,names):
    """Fit에서 저장한 전처리 통계와 가중치로 예측 점수를 복원한다."""
    c=record['config']
    for name,checksum in record['checksums'].items():
        if sha(path/name)!=checksum:
            raise ValueError('저장 파일 변경 '+name)
    with np.load(path/'scaler.npz') as z:
        np.testing.assert_array_equal(z['names'],names)
        X=(np.where(np.isnan(features),z['median'],features)-z['mean'])/z['scale']
    if not np.isfinite(X).all():
        raise ValueError('전처리 결과 확인 필요')
    net=SkipNet(len(names),c['hidden'],c['dropout'],c['activation'],c['batch_norm'],placement=c['placement'])
    net.load_state_dict(torch.load(path/'best.pt',map_location='cpu',weights_only=True))
    return predict(net,torch.as_tensor(X,dtype=torch.float32)).astype(float)


def train(*, smoke_only=False):
    d,_,info=prepare()
    extra, hashes = train_extra(d)
    fit,mon=partition(d)
    path,out=create_run('stage8_smoke' if smoke_only else 'stage8_fit',info)
    out.pop('rows')
    batch_idx,batches=batch_order(len(fit), 2 if smoke_only else 100)
    def sizes(idx):
        return dict(n=len(idx),positive=int(d.y[idx].sum()),segments=len(set(d.groups[idx])))
    out.update(input_hashes=hashes,split_seed=SEED,model_seed=SEEDS[0],
               split_hash=digest(fit,mon),order_hash=digest(batch_idx.numpy()),
               fit=sizes(fit),monitor=sizes(mon),models={})
    print(out['fit'],out['monitor'],flush=True)
    np.savez_compressed(path/'partitions.npz',fit=d.ids[fit],monitor=d.ids[mon],groups=d.groups)
    save_json(path/'design.json',out)
    for smoke in ([True] if smoke_only else [True, False]):
        for key in KEYS:
            new=variant(d,extra,key)
            cfg = settings(key, 1, SEEDS[0], smoke=smoke)
            if len(new.names) != cfg['features'] or not np.isfinite(new.X[fit]).any(axis=0).all():
                raise ValueError('Fit 입력 열 또는 결측치를 확인하세요.')
            folder=path/(('smoke-' if smoke else '')+key)
            net,pipe,p,stats=fit_monitor(new,fit,mon,1,folder,cfg,
                                         **residual_options(new.names,d.names,batches))
            h=np.loadtxt(folder/'history.csv',delimiter=',',skiprows=1)
            assert np.isfinite(h).all() and h[:,2].argmax()+1==stats['best_epoch']
            if not smoke:
                prev=np.loadtxt(path/('smoke-'+key)/'history.csv',delimiter=',',skiprows=1)
                np.testing.assert_array_equal(prev,h[:2])
            threshold=validation_threshold(d.y[mon],p)
            rec=dict(model=NAMES[key],config=cfg,names=new.names,threshold=threshold,
                     parameters=sum(a.numel() for a in net.parameters()),history=h.tolist(),
                     checksums={n:sha(folder/n) for n in ('scaler.npz','best.pt')},**stats)
            restored=scores(folder,rec,new.X[mon],new.names)
            np.testing.assert_array_equal(p,restored)
            rec['monitor_metrics']=evaluate(d.y[mon],restored,threshold)
            assert rec['monitor_metrics']['average_precision']==stats['best_monitor_ap']
            np.savez_compressed(folder/'monitor.npz',ids=d.ids[mon],score=restored,y=d.y[mon])
            save_json(folder/'summary.json',rec)
            print(folder.name,stats,threshold,flush=True)
            if not smoke:
                out['models'][key]=rec
    if smoke_only:
        print('Train 점검 완료', path.name, flush=True)
        return path.name
    save_json(path/'frozen.json',out)
    print('frozen',path.name,flush=True)
    return path.name


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke-only', action='store_true', help='두 후보의 2 epoch 점검만 수행')
    train(**vars(parser.parse_args()))
