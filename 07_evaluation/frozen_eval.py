# 확정한 모델을 Validation에서 대조한 뒤 같은 설정으로 Test를 한 번 평가한다.
import os, sys, argparse, json, csv, hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('03_tabular_model','05_time_series','06_bev','.')]

def read(path):
    return json.loads(path.read_text('utf8'))

def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def split_rows(path,split):
    with path.open(encoding='utf-8-sig') as f:
        return [r for r in csv.DictReader(f) if r['split']==split]

def metrics(ids,labels,times,scores,t):
    y=np.array(labels,dtype=int)
    s=np.asarray(scores,dtype=float)
    assert len(ids)==len(set(ids))==len(s)==len(y) and np.isfinite(s).all()
    hit=s>=t
    tn,fp,fn,tp=map(int,confusion_matrix(y,hit).ravel())
    # 10 Hz 시각의 부동소수점 경계 오차를 제거한다.
    times=np.round(times,1)
    bins=[]
    for i in range(3):
        m=(y==1)&(times>i)&(times<=i+1)
        bins.append([int(hit[m].sum()),int(m.sum())])
    return dict(n=len(ids),ap=float(average_precision_score(y,s)),auc=float(roc_auc_score(y,s)),
        threshold=t,precision=tp/(tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),
        tp=tp,fp=fp,fn=fn,tn=tn,bins=bins,
        sample_hash=hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest())

def model_a(train):
    import common as c
    from threadpoolctl import threadpool_limits
    cfg=read(ROOT/'03_tabular_model/results/stage5_search.json')
    assert c.versions()==cfg['versions']
    cols=read(train/'feature_names.json')
    sel=cols['selected_engineered']
    ix=[cols['X_engineered'].index(k) for k in sel]
    rows=split_rows(train/'labels.csv','train')
    y=np.array([int(r['label']) for r in rows])
    ids=np.array([r['sample_id'] for r in rows])
    seg={r['sample_id']:r['segment_id'] for r in split_rows(train/'samples.csv','train')}
    with np.load(train/'inputs.npz') as z:
        assert np.array_equal(z['sample_id'][:len(y)],ids)
        x=np.ascontiguousarray(z['X_engineered'][:len(y),ix],dtype=np.float64)
    _,fold=c.make_folds(y,np.array([seg[k] for k in ids]))
    assert c.data_hash(x,sel,y,ids,fold)==cfg['data_hash']
    ratio=float((y==0).sum()/y.sum())
    models=[]
    with threadpool_limits(limits=10):
        for lib in ['hgb','xgboost','lightgbm']:
            h=cfg['chosen'][lib]
            model=c.make_search_model(lib,h['config'],h['rounds'],ratio if lib=='xgboost' else 1.,10)
            models.append(model.fit(x,y))
    def predict(z,selrows):
        x=np.ascontiguousarray(z['X_engineered'][selrows][:,ix],dtype=np.float64)
        with threadpool_limits(limits=10):
            a,b,d=[m.predict_proba(x)[:,1] for m in models]
        return c.sigmoid((c.logit(c.undo_weight(a,ratio))+c.logit(c.undo_weight(b,ratio))+c.logit(d))/3)
    return predict,cfg['data_hash']

def model_c(ck):
    import torch
    from train_part_c import TCN,make_loader
    from train_part_c_final import predict
    torch.set_num_threads(4)
    state=torch.load(ck,map_location='cpu',weights_only=True)
    model=TCN(32)
    model.load_state_dict(state['model_state_dict'])
    def run(z,selrows):
        x=z['X_sequence'][selrows]
        x=np.concatenate((x[:,:,0,:5],x[:,:,1,:]),axis=-1).astype(np.float32)
        x=(x-state['mean'].numpy())/state['std'].numpy()
        return predict(model,make_loader(x,np.zeros(len(x),np.float32),512,False,1729),torch.device('cpu'))
    return run,filehash(ck)

def model_d(root):
    import torch,train,train_velocity,train_inputs
    from train_pool import configure
    ck=ROOT/'checkpoints/bev'
    params=read(ck/'summary.json')
    sc=read(ck/'scaler-final.json')
    dev=torch.device('cuda')
    train_velocity.SHARDS['test']=12
    train_inputs.SPLITS['test']=(146776,24404)
    net=configure(train.network(39,'20cm',64,0.2,True,'relu',model_type='resnet',
        time_head=True,target_crop=True,time_detach=True),'avg').to(dev)
    net.load_state_dict(torch.load(ck/'best.pt',map_location=dev,weights_only=True))
    def forward(net,images,target):
        full,crop,v=images
        velocity=((v-torch.tensor(sc['mean']))/torch.tensor(sc['std'])).to(target)
        def view(x):
            return train_velocity.augment(x.to(target,dtype=torch.float32),velocity)
        return net(view(full),view(crop))
    train.forward_batch=forward
    def run(folder,split,ids,y,times):
        os.chdir(folder)
        base=Path('data/bev_sequences')
        start=900 if split=='validation' else 950
        paths=[base/f'{split}_{i:05d}.zip' for i in range(start,start+12)]
        data=train_velocity.Motion(base,12,'20cm',11,'all',return_time=True,target_crop=True,paths=paths,expected_split=split)
        pos={r['sample_id']:i for i,r in enumerate(data.rows)}
        assert set(pos)==set(ids) and data.in_channels==39
        order=np.array([pos[k] for k in ids])
        assert np.array_equal(data.y[order],y)
        np.testing.assert_allclose(data.time_targets[order],times,atol=1e-5,equal_nan=True)
        loader=train.make_loader(data,64,4,dev)
        with torch.inference_mode():
            pred,_,time=train.predict(net,loader,np.arange(len(data)),dev,params['prior_shift_logit'],True)
        return pred[order],time[order]
    return run,filehash(ck/'best.pt')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['A','C','D'])
    p.add_argument('--dev',type=Path,required=True)
    p.add_argument('--test-root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--tcn',type=Path)
    a=p.parse_args()
    m=a.model
    a.out=a.out.resolve()
    a.out.mkdir(parents=True,exist_ok=True)
    dev=a.dev.resolve()
    test=a.test_root.resolve() if a.test_root else None
    if test and (a.out/f'{m}_test.json').exists():
        raise FileExistsError('기존 평가 기록이 있습니다.')
    t,ap,tp,fp={'A':(.04938201205627707,.8842302461523264,306,46),
                'C':(.8814202547073364,.7024756118775755,268,141),
                'D':(.30487456917762756,.733158,239,62)}[m]
    if m=='A':run,ref=model_a(dev/'data/dataset')
    elif m=='C':run,ref=model_c(a.tcn)
    else:run,ref=model_d(dev)
    for split,folder in [('validation',dev),('test',test)]:
        if not folder:break
        base=folder/'data/dataset'
        rows=split_rows(base/'labels.csv',split)
        info={r['sample_id']:r for r in split_rows(base/'samples.csv',split)}
        ids=[r['sample_id'] for r in rows]
        y=np.array([int(r['label']) for r in rows])
        times=np.array([float(info[k]['lead_time_s'] or 'nan') for k in ids])
        assert len(ids)==len(info)==(29274 if split=='validation' else 24404)
        if split=='test':
            used={r['segment_id'] for s in ('train','validation') for r in split_rows(dev/'data/dataset/samples.csv',s)}
            assert not used.intersection(r['segment_id'] for r in info.values())
        if m=='D':
            s,tt=run(folder,split,ids,y,times)
        else:
            with np.load(base/'inputs.npz') as z:
                index={str(k):i for i,k in enumerate(z['sample_id'])}
                s=run(z,np.array([index[k] for k in ids]))
        result=metrics(ids,y,times,s,t)
        result.update(model=m,split=split,training_or_weight_hash=ref)
        if m=='D':
            mask=(y==1)&np.isfinite(times)
            result['time_mae']=float(np.mean(np.abs(times[mask]-tt[mask])))
        print(result,flush=True)
        if split=='validation':
            assert abs(result['ap']-ap)<1e-6 and (result['tp'],result['fp'])==(tp,fp)
        (a.out/f'{m}_{split}.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
        np.savez_compressed(a.out/f'{m}_{split}.npz',ids=ids,scores=s,y=y,times=times)

if __name__=='__main__':
    main()
