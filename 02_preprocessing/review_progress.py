# 추가 검토를 배정 목록과 대조한다. 미완료 건은 일치율에 넣지 않는다.
import argparse
import csv
import json
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parents[1]
def load(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('data/dataset'))
    p.add_argument('--first',type=Path,required=True)
    p.add_argument('--votes',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('results/diagnostics'))
    p.add_argument('--scores',type=Path)
    args=p.parse_args()
    doc=json.loads((ROOT/'02_preprocessing/04_additional_review.ipynb').read_text('utf8'))
    code=''.join(''.join(c['source']) for c in doc['cells'] if c['cell_type']=='code')
    plan=json.JSONDecoder().raw_decode(code.split('ASSIGNED = ',1)[1])[0]
    expected={r['sample_id']:person for person,rs in plan.items() for r in rs}
    assert len(expected)==112 and len(plan)==4
    first={r['sample_id']:r for r in load(args.first) if r['split']=='train'}
    assert len(first)==320
    auto={r['sample_id']:r['auto_label'] for r in load(args.data/'samples.csv') if r['split']=='train'}
    votes={}
    with ThreadPoolExecutor(6) as pool:
        for r in pool.map(lambda f:json.loads(f.read_text('utf-8-sig')),args.votes.glob('*/*.json')):
            k=r['sample_id']
            assert r['split']=='train' and expected[k]==r['reviewer'] and k not in votes
            votes[k]=r
    conf={'confirmed':'1','rejected':'0','uncertain':'?'}
    a,b=Counter(),Counter()
    for k,r in votes.items():
        s=conf[r['status']]
        if k in first:
            assert first[k]['reviewer']!=r['reviewer']
            a[conf[first[k]['status']]+s]+=1
        else:
            b[auto[k]+s]+=1
    valid=sum(a[k] for k in ('11','10','00','01'))
    agree=a['11']+a['00']
    chance=sum((a[x+'1']+a[x+'0'])*(a['1'+x]+a['0'+x]) for x in '10')/valid**2
    out=dict(expected=len(expected),completed=len(votes),
        completed_reviewers=sum(n==28 for n in Counter(v['reviewer'] for v in votes.values()).values()),
        A_assigned=len(set(first)&set(expected)),A_completed=sum(a.values()),A_first_second=dict(a),
        valid=valid,agree=agree,agreement=agree/valid,kappa=(agree/valid-chance)/(1-chance),
        B_completed=sum(b.values()),B_auto_human=dict(b),
        B_valid=sum(b[k] for k in ('11','10','00','01')),B_changed=b['01']+b['10'])
    if len(votes)==112:
        assert set(votes)==set(expected)
        assert all(sum(v['reviewer']==who and k in first for k,v in votes.items())==12 for who in plan)
        out['A_auto_first_second']=dict(Counter(auto[k]+conf[first[k]['status']]+conf[v['status']]
            for k,v in votes.items() if k in first))
        out['deferred_with_memo']=sum(v['status']=='uncertain' and bool(v['memo'].strip()) for v in votes.values())
        from sklearn.metrics import cohen_kappa_score
        pairs=[(conf[first[k]['status']],conf[v['status']]) for k,v in votes.items() if k in first and conf[v['status']]!='?']
        assert len(pairs)==valid and abs(cohen_kappa_score(*zip(*pairs))-out['kappa'])<1e-10
        if args.scores:
            import numpy as np
            with np.load(args.scores,allow_pickle=False) as z:
                ids=z['sample_id'].astype(str)
                assert len(ids)==len(auto) and set(ids)==set(auto)
                scores=[z[col] for col in ('tree_fit','bev')]
            ranks=[x.argsort().argsort() for x in scores]
            out['B_score_check']={}
            for v in '01':
                pool=[i for i,k in enumerate(ids) if k not in first and auto[k]==v]
                pool.sort(key=lambda i:-min(x[i] for x in ranks) if v=='0' else max(x[i] for x in ranks))
                chosen=pool[:32]
                assert set(ids[chosen])=={k for k in votes if k not in first and auto[k]==v}
                key=min((i for i in chosen if conf[votes[ids[i]]['status']]==str(1-int(v))),key=lambda i:ids[i])
                out['B_score_check'][v]=dict(n=len(chosen),first_reversal_tree_bev=[float(x[key]) for x in scores])
    print(out)
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/'review_progress.json').write_text(json.dumps(out,indent=2),encoding='utf8')
if __name__=='__main__':
    main()
