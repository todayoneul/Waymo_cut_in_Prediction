import sys,os,csv,json,zipfile,time,platform,hashlib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
D=Path(__file__).resolve().parent
R=D.parent
D=D/'runs/windows'
D.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(R/'03_tabular_model'))
import common as c
from src.models import boosting
from src.dataset import evaluate,validation_threshold
def mac(name):return json.loads((R/'03_tabular_model/results'/f'{name}.json').read_text('utf8'))
saved=mac('stage5_search')
assert c.versions()==saved['versions'],(c.versions(),saved['versions'])
def read():
 base=R/'data/dataset'
 names=json.loads((base/'feature_names.json').read_text('utf8'))
 sel=names['selected_engineered'];cols=[names['X_engineered'].index(x) for x in sel]
 keys=('train','validation')
 def lines(name):
  with (base/name).open(encoding='utf-8-sig') as f:
   fields=next(csv.reader([next(f)]))
   for i,line in enumerate(f):
    if line.split(',',2)[1] in keys:yield i,dict(zip(fields,next(csv.reader([line]))))
 info={r['sample_id']:r for _,r in lines('samples.csv')}
 labs=list(lines('labels.csv'))
 def subset(name):
  with zipfile.ZipFile(base/'inputs.npz') as z,z.open(name+'.npy') as f:
   ver=np.lib.format.read_magic(f)
   shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
   assert not fortran and not dtype.hasobject
   size=int(np.prod(shape[1:]))*dtype.itemsize
   out=np.empty((len(labs),*shape[1:]),dtype)
   for j,(i,_) in enumerate(labs):
    if not j:start=f.tell()
    pos=start+size*i
    if f.tell()!=pos:f.seek(pos)
    out[j:j+1]=np.frombuffer(f.read(size),dtype=dtype).reshape(1,*shape[1:])
   return out
 ids=subset('sample_id')
 assert ids.tolist()==[r['sample_id'] for _,r in labs]
 X=subset('X_engineered')[:,cols].astype(np.float64)
 result=[]
 for key in keys:
  idx=np.array([j for j,(_,r) in enumerate(labs) if r['split']==key])
  rows=[info[k] for k in ids[idx]]
  y=np.array([int(labs[i][1]['label']) for i in idx],dtype=np.int64)
  result.append(c.TrainData({'selected_76':np.ascontiguousarray(X[idx])},{'selected_76':sel},y,ids[idx],np.array([r['segment_id'] for r in rows]),np.array([float(r['lead_time_s'] or 'nan') for r in rows]),np.array([r['reference_type'] for r in rows])))
 return result
tr,va=read()
X,y,ids=tr.X['selected_76'],tr.y,tr.ids
folds,f=c.make_folds(y,tr.groups)
assert not set(tr.groups)&set(va.groups)
assert c.fold_hash(ids,f)==saved['fold_hash']
dh=c.data_hash(X,tr.names['selected_76'],y,ids,f)
print(sys.version,len(y),len(va.y),c.versions(),dh)
assert dh==saved['data_hash']
def fit():
 for lib in ['A0','hgb','xgboost','lightgbm']:
  label=lib if lib=='A0' else 'S_'+lib
  for k,(i,j) in enumerate(folds+[(np.arange(len(y)),None)],1):
   path=D/f'{label}_{k}.npz'
   if path.exists():continue
   ratio=float((y[i]==0).sum()/y[i].sum())
   threads=4 if label=='A0' and k<6 else 10
   if lib=='A0':model=boosting(.07,15,60,200,'balanced')
   else:
    cfg=saved['chosen'][lib]
    model=c.make_search_model(lib,cfg['config'],cfg['rounds'],ratio if lib=='xgboost' else 1.,threads)
   start=time.time()
   with threadpool_limits(limits=threads):
    model.fit(X[i],y[i])
    score=model.predict_proba(va.X['selected_76'] if j is None else X[j])[:,1]
   ap=c.average_precision_score(va.y if j is None else y[j],score)
   print(label,k,ap,round(time.time()-start,2),flush=True)
   np.savez_compressed(D/'partial.npz',scores=score,sample_id=va.ids if j is None else ids[j],ratio=ratio,ap=ap)
   os.replace(D/'partial.npz',path)
if __name__=='__main__':fit()
