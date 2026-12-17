import sys,os,csv,json,zipfile,time,platform,hashlib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
D=Path(__file__).resolve().parent
R=Path(os.environ.get('WAYMO_TEAM_REPO',D.parent))
sys.path.insert(0,str(D.parent))
import common as c
from src.models import boosting
from src.dataset import evaluate,validation_threshold
def mac(name):return json.loads((D/'results'/f'{name}.json').read_text('utf8'))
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
# 저장된 모델 점수를 쓰고 threshold는 Validation에서 고르지 않는다.
scores_dir=Path(os.environ.get("WAYMO_SCORES",D/"runs/windows"))
def ensemble(split,d):
 with np.load(scores_dir/(split+"_scores.npz")) as f:
  assert np.array_equal(d.ids,f['sample_id'])
  h,x,l=(f[name] for name in ('S_hgb','S_xgboost','S_lightgbm'))
  if split=='oof':
   ratio=np.zeros(len(y))
   for train,held in folds:
    ratio[held]=(y[train]==0).sum()/y[train].sum()
  else:
   ratio=(y==0).sum()/y.sum()
  z=c.sigmoid((c.logit(c.undo_weight(h,ratio))+c.logit(c.undo_weight(x,ratio))+c.logit(l))/3)
  assert np.allclose(z,f['E_boost3'],atol=1e-12,rtol=0)
  return z
oof=ensemble('oof',tr)
score=ensemble('validation',va)
threshold=validation_threshold(y,oof)
m=evaluate(va.y,score,threshold)
result=dict(threshold=float(threshold),ap=float(m['average_precision']),f1=float(m['f1']),n=len(score))
print(result)
for key,val in [('threshold',0.04938201205627707),('ap',0.884230),('f1',0.811671)]:
 assert abs(result[key]-val)<1e-6
out=D.parent/'results'
out.mkdir(exist_ok=True)
(out/'boosting_validation.json').write_text(json.dumps(result,indent=2),encoding='utf8')
