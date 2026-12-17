# Train 검토 사례에서 진입 시점에 가까운 차로 중심선 교차점과 대상 SDC를 확인한다.
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import fisher_exact
from train_source import GEN, scenario_class


def cross(a,b):
    return a[:,0]*b[:,1]-a[:,1]*b[:,0]


def nearest_crossing(scene,row):
    # 대상 차량의 진입 시점 주변에서 고도 차가 작은 서로 다른 차로 중심선의 교차점을 찾는다.
    obj=next(t for t in scene.tracks if t.id==int(row['target_id']))
    s=obj.states[int(row['entry_frame'])]
    assert s.valid
    center=np.array([s.center_x,s.center_y,s.center_z])
    segments=[]
    for f in scene.map_features:
        if not f.HasField('lane') or f.lane.type not in (1,2):
            continue
        pts=np.asarray([(p.x,p.y,p.z) for p in f.lane.polyline])
        if len(pts)<2:
            continue
        pts=pts-center
        lo,hi=pts[:-1],pts[1:]
        keep=(np.minimum(lo[:,:2],hi[:,:2])<=30).all(1)&(np.maximum(lo[:,:2],hi[:,:2])>=-30).all(1)
        if keep.any():
            segments.append((lo[keep],hi[keep],np.full(keep.sum(),f.id)))
    if not segments:
        return np.inf
    a,b,lane=[np.concatenate(xs) for xs in zip(*segments)]
    v=b-a
    length=np.linalg.norm(v[:,:2],axis=1)
    pairs=cKDTree(((a+b)/2)[:,:2]).query_pairs(length.max()+1e-8,output_type='ndarray')
    i,j=pairs.T
    den=cross(v[i],v[j])
    selected=(lane[i]!=lane[j])&(np.abs(den)>1e-10)&(np.abs(den)>=.5*length[i]*length[j])
    i,j,den=i[selected],j[selected],den[selected]
    diff=a[j]-a[i]
    t,u=cross(diff,v[j])/den,cross(diff,v[i])/den
    ok=(t>=0)&(t<=1)&(u>=0)&(u<=1)
    p=a[i]+v[i]*t[:,None]
    q=a[j]+v[j]*u[:,None]
    ok &= (np.abs(p[:,2]-q[:,2])<=2)&(np.abs(p[:,2])<=2)&(np.abs(q[:,2])<=2)
    return float(np.min(np.linalg.norm(p[ok,:2],axis=1),initial=np.inf))


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--data',type=Path,default=Path('data/dataset'))
    arg.add_argument('--descriptor',type=Path,required=True)
    arg.add_argument('--cache',type=Path,default=Path('data/audit_cache'))
    arg.add_argument('--out',type=Path,default=Path('results/diagnostics'))
    args=arg.parse_args()
    Scene=scenario_class(args.descriptor)
    def load(name):
        with (args.data/name).open(encoding='utf-8-sig') as f:
            return [r for r in csv.DictReader(f) if r['split']=='train']
    labs=load('labels.csv')
    index={r['sample_id']:r for r in load('samples.csv')}
    rows=[index[r['sample_id']]|r for r in labs]
    assert len(rows)==117502
    owners={}
    for n in GEN:
        part=json.loads((args.cache/(n+'.json')).read_text('utf8'))
        assert owners.keys().isdisjoint(part)
        owners.update(part)
    assert set(owners)=={r['scenario_id'] for r in rows}
    sdc=np.array([owners[r['scenario_id']] for r in rows])
    ref=sdc==np.array([r['reference_id'] for r in rows])
    assert np.array_equal(ref,[r['reference_type']=='waymo_sdc' for r in rows])
    target=sdc==np.array([r['target_id'] for r in rows])
    y=np.array([int(r['label']) for r in rows])
    with np.load(args.data/'inputs.npz') as z:
        assert len(z['sample_id'])==146776 and z['sample_id'][:len(rows)].tolist()==[r['sample_id'] for r in rows]
        seq=z['X_sequence'][:len(rows),-1,1,5:7].astype(float)
    same=np.round(seq,3)==[5.286,2.332]
    def count(m):
        return dict(n=int(m.sum()),positive=int(y[m].sum()),rate=float(y[m].mean()) if m.any() else None)
    out={'scenarios':len(owners),'reference_sdc':count(ref),'target_sdc':count(target),
         'target_other':count(~target),'both_non_sdc':count(~target & ~ref),
         'width_match_sdc':count(target&same[:,1]),'width_match_other':count(~target&same[:,1]),
         'both_sizes_sdc':count(target&same.all(1)),'both_sizes_other':count(~target&same.all(1))}
    cases=[r for r in rows if r['label_source']=='human' and r['auto_label']=='1']
    assert len(cases)==155
    changed=np.array([r['label']=='0' for r in cases])
    assert changed.sum()==11
    dist=[]
    for r in cases:
        sc=Scene.FromString((args.cache/(r['scenario_id']+'.pb')).read_bytes())
        assert sc.scenario_id==r['scenario_id'] and str(sc.tracks[sc.sdc_track_index].id)==owners[sc.scenario_id]
        dist.append(nearest_crossing(sc,r))
    out['lane_center_crossing']={}
    for radius in (10,20,30):
        near=np.array(dist)<=radius
        table=[[int((m&near).sum()),int((m&~near).sum())] for m in (changed,~changed)]
        out['lane_center_crossing'][str(radius)]={'counts_changed_kept_by_near_far':table,
            'exploratory_fisher_p':float(fisher_exact(table).pvalue)}
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/'source_checks.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(out))

if __name__=='__main__':
    main()
