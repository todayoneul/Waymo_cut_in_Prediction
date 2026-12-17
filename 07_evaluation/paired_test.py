# 저장한 A, D의 동일 표본 점수를 이용해 짝비교한다.
from pathlib import Path
import sys, csv, json, argparse
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'03_tabular_model'))
import common as c
p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,required=True)
p.add_argument('--test-root',type=Path,required=True)
a=p.parse_args()
def load(m):
    return np.load(a.out/(m+'_test.npz')),json.loads((a.out/(m+'_test.json')).read_text())['threshold']
x,t=load('A')
z,u=load('D')
for k in ('ids','y','times'):
    np.testing.assert_equal(x[k],z[k])
with (a.test_root/'data/dataset/samples.csv').open(encoding='utf-8-sig') as f:
    groups={r['sample_id']:r['segment_id'] for r in csv.DictReader(f) if r['split']=='test'}
g=np.array([groups[k] for k in x['ids']])
y=x['y']
left=x['scores']>=t
right=z['scores']>=u
out=dict(segments=len(set(g)),bootstrap_A_minus_D=c.bootstrap_ap_diff(y,x['scores'],z['scores'],g,repeats=1000,seed=1729))
for name,mask in [('positive',y==1),('early',(y==1)&(np.round(x['times'],1)>2)),('negative',y==0)]:
    out[name]=dict(both=int((mask&left&right).sum()),A_only=int((mask&left&~right).sum()),
                   D_only=int((mask&right&~left).sum()),neither=int((mask&~right&~left).sum()))
print(out)
(a.out/'pair_test.json').write_text(json.dumps(out,indent=2))
