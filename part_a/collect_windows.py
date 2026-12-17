from retrain_windows import *
import common
old=mac('extras')
base=mac('stage1_comparison')['experiments']['A0']['metrics']
refs={'A0':dict(ap=base['average_precision'],fold_ap=base['fold_ap'],threshold=base['threshold'],f1=base['f1']),**old['cv']}
vrefs={'A0':mac('validation_comparison')['ap']['A0'],**old['validation_ap']}
def ens3(hgb,xgb,lgb,ratio):
 return c.sigmoid((c.logit(c.undo_weight(hgb,ratio))+c.logit(c.undo_weight(xgb,ratio))+c.logit(lgb))/3)
def metrics(d,s,t):
 m=evaluate(d.y,s,t)
 m.update(recall_bins=c.recall_by_lead(d.y,s,d.lead,t,c.LEAD_1S),ap_bins=c.ap_by_lead(d.y,s,d.lead),ap_reference=c.ap_by_ref(d.y,s,d.ref_type))
 return m
keys=['A0','S_hgb','S_xgboost','S_lightgbm']
out={'machine':platform.platform(),'versions':c.versions(),'python':platform.python_version(),'fold_hash':c.fold_hash(ids,f),'data_hash':dh,'models':{}}
oof={};val={}
for key in keys:
 if not (D/f'{key}_6.npz').exists():continue
 oof[key]=np.full(len(y),np.nan)
 for k,(i,j) in enumerate(folds+[(np.arange(len(y)),None)],1):
  p=np.load(D/f'{key}_{k}.npz')
  assert np.array_equal(p['sample_id'],va.ids if j is None else ids[j])
  if j is None:val[key]=p['scores']
  else:oof[key][j]=p['scores']
if len(oof)==4:
 label='E_boost3'
 oof[label]=np.full(len(y),np.nan)
 for i,j in folds:
  oof[label][j]=ens3(*[oof[k][j] for k in keys[1:]],(y[i]==0).sum()/y[i].sum())
 val[label]=ens3(*[val[k] for k in keys[1:]],(y==0).sum()/y.sum())
for name,s in oof.items():
 w=val[name]
 assert np.isfinite(s).all() and np.isfinite(w).all()
 t=validation_threshold(y,s)
 tv=validation_threshold(va.y,w)
 a=metrics(tr,s,t);b=metrics(va,w,tv);fixed=metrics(va,w,t)
 if name=='A0':po,pv=a['precision'],b['precision']
 fold=c.fold_ap(y,s,folds)
 mac_cv=refs[name]
 delta={'ap_oof':a['average_precision']-mac_cv['ap'],'ap_val':b['average_precision']-vrefs[name],'max_fold_ap':max(abs(u-v) for u,v in zip(fold,mac_cv['fold_ap'])),'f1_oof':a['f1']-mac_cv['f1']}
 out['models'][name]=dict(oof=a,fold=fold,validation=b,fixed=fixed,mac_cv=mac_cv,mac_validation_ap=vrefs[name],delta=delta,at_precision_oof=c.at_precision(y,s,tr.lead,po),at_precision_val=c.at_precision(va.y,w,va.lead,pv))
 print(name,delta)
 for key,m in [('oof',a),('val',b),('fixed',fixed)]:
  print(key,*[round(m[x],6) for x in ['average_precision','threshold','f1','precision','recall']],[(v['found'],v['total']) for v in m['recall_bins'].values()])
if len(oof)==5:
 for key,arr,d in [('oof',oof,tr),('validation',val,va)]:
  np.savez_compressed(D/(key+'_scores.npz'),sample_id=d.ids,**arr)
(D/'comparison.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,default=float),encoding='utf8')
