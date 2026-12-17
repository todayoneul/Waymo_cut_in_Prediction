# 저장된 집계표로 보고서 교체용 그림을 만든다.
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'results/diagnostics'
OUT=D/'figures'
sys.path[:0]=[str(ROOT/'03_tabular_model'),str(ROOT)]
import report_figures as rf
common,style,FEATURE_TEXT=rf.common,rf.style,rf.FEATURE_TEXT

def load(path):
    return json.loads(path.read_text('utf8'))

NAVY,BLUE,SKY,ORANGE,GREY='#1F3A5F','#2E6FA7','#8FB8DE','#D87534','#8292A7'

def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.08,facecolor='white')
    plt.close(fig)

def grid(ax,axis='y'):
    ax.grid(axis=axis,ls='--',alpha=.34,color=GREY)
    ax.set_axisbelow(True)

def title(ax,text):
    ax.set_title(text,loc='left',fontsize=11,pad=11,fontweight='bold',color=NAVY)

def split():
    fig,(a,b,c)=plt.subplots(1,3,figsize=(13.1,3.9),layout='constrained')
    n=load(D/'hgb_train.json')['gap']['all']
    val=load(D/'ensemble_vs_lightgbm.json')
    test=load(ROOT/'results/final_evaluation/A_test.json')
    totals=[n['n'],val['n'],test['n']]
    colors=[NAVY,BLUE,GREY]
    title(a,'(a)  Project split by source file')
    a.bar(range(3),totals,color=colors,width=.57)
    a.set_xticks(range(3),['Train\n40 files','Validation\n12 files','Test\n12 files'])
    subs=[f"{n['positive']:,} positive",f"{val['positives']:,} positive",f"{test['tp']+test['fn']:,} positive"]
    for x,(v,sub) in enumerate(zip(totals,subs)):
        a.text(x,v+3000,f'{v:,}\n{sub}',ha='center',color=NAVY,fontsize=9)
    a.set_ylim(0,147000)
    a.set_ylabel('Samples')
    a.yaxis.set_major_formatter('{x:,.0f}')
    title(b,'(b)  Agreement with human review')
    ratios=[(302,314),(158,159),(144,155)]
    for i,(k,n) in enumerate(ratios):
        r=k*100/n
        lo,hi=np.array(binomtest(k,n).proportion_ci(method='wilson'))*100
        b.errorbar(i,r,yerr=[[r-lo],[hi-r]],fmt='o',capsize=5,color=[NAVY,BLUE,ORANGE][i],lw=2,ms=7)
        b.text(i,lo-1.1,f'{r:.1f}%\n({k}/{n})',ha='center',va='top',fontsize=9.3,color=NAVY)
    b.set_xticks(range(3),['All valid','Rule\nnegative','Rule\npositive'])
    b.set(xlim=(-.55,2.55),ylim=(81,101),ylabel='Agreement (%, Wilson 95% CI)')
    title(c,'(c)  Train positives with entry times')
    counts=[v['positives'] for v in load(ROOT/'results/bev/cv/evaluation.json')['lead_bins']]
    c.bar(range(3),counts,color=[SKY,BLUE,NAVY],width=.57)
    for i,v in enumerate(counts):
        c.text(i,v+13,f'{v}  ({v/sum(counts):.1%})',ha='center',color=NAVY,fontsize=9)
    c.set_xticks(range(3),['0–1 s','1–2 s','2–3 s'])
    c.set(ylabel='Train positives (n = 1,584)',ylim=(0,740),xlabel='Time to entry')
    for ax in (a,b,c):
        grid(ax)
    save(fig,'Fig03_split')

def review():
    s=load(D/'review_progress.json')
    fig,axes=plt.subplots(1,2,figsize=(10.5,2.95),layout='constrained')
    cm=LinearSegmentedColormap.from_list('votes',['#F2F6FA','#87B4D9',NAVY])
    for ax,(k,name,ylab) in zip(axes,[
        ('A_first_second',f"(a)  Independent review  ({s['A_completed']}/48)",'First review'),
        ('B_auto_human',f"(b)  Score-selected cases  ({s['B_completed']}/64)",'Rule label')]):
        v=np.array([[s[k].get(i+j,0) for j in '10?'] for i in '10'])
        ax.imshow(v,cmap=cm,vmin=0,vmax=max(21,v.max()),aspect='auto')
        for (i,j),n in np.ndenumerate(v):
            ax.text(j,i,str(n),color='white' if n>16 else NAVY,ha='center',va='center',fontsize=14,fontweight='bold')
        ax.set_yticks([0,1],['Positive','Negative'])
        ax.set_xticks([0,1,2],['Positive','Negative','Undecided'])
        ax.set_xlabel('Second review' if k.startswith('A') else 'Human review')
        ax.set_ylabel(ylab)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        title(ax,name)
    save(fig,'Fig03c_review')

def importance():
    s=load(D/'feature_sources.json')
    items=sorted(s['importance_after_correlation_filter'].items(),key=lambda row:-row[1])[:15]
    fig,(a,b)=plt.subplots(1,2,figsize=(11.5,4.65),width_ratios=[1.55,1],layout='constrained')
    yy=np.arange(len(items))
    vals=[v for _,v in items]
    title(a,'(a)  Permutation importance after correlation filtering')
    bars=a.barh(yy,vals,color=[ORANGE]+[BLUE]*14,height=.69)
    a.bar_label(bars,fmt='%.3f',padding=4,fontsize=9,color=NAVY)
    a.set_yticks(yy,[k for k,_ in items],fontsize=9)
    a.invert_yaxis()
    a.set_xlim(0,.275)
    a.set_xlabel('Decrease in AP  (top 15 of 81 features)')
    grid(a,'x')
    title(b,'(b)  Fold AP by selection step')
    r=load(ROOT/'results/data_analysis/selection_recheck.json')
    for i,k in enumerate(['all','correlation_filtered','selected']):
        fold=r['fold_ap'][k]
        b.scatter(np.linspace(i-.11,i+.11,len(fold)),fold,color=SKY,s=39,zorder=3)
        b.plot([i-.23,i+.23],[np.mean(fold)]*2,color=NAVY,lw=2.4,zorder=4)
        b.text(i,.857,f'{np.mean(fold):.3f}',ha='center',color=NAVY,fontweight='bold')
    b.set_xticks(range(3),[f"All\n{r['columns']['all']}",f"Filtered\n{r['columns']['correlation_filtered']}",f"Selected\n{r['columns']['selected']}"])
    b.set(xlim=(-.55,2.55),ylim=(.775,.864),ylabel='Fold AP',xlabel='Dots show folds. Lines show means.')
    grid(b)
    save(fig,'Fig06_importance')

def validation():
    # 4장의 MLP는 학습 표본이 달라 별도 행에 제시한다.
    a=load(ROOT/'results/windows/boosting_comparison.json')['models']
    rows=[]
    for key,name in [('A0','Weighted HGB'),('S_lightgbm','Tuned LightGBM'),('E_boost3','Boosting ensemble')]:
        v=a[key]['fixed']
        rows.append((name,v,v['recall_bins']))
    for file,name in [('validation/monitor_threshold.json','Base BEV'),('validation-combo/summary.json','Combined BEV')]:
        v=load(ROOT/'results/bev'/file)
        rows.append((name,v['metrics'],v['recall_by_lead_time']))
    v=load(D/'mlp_table7h.json')
    rows.append(('Residual MLP + Gap (83)',v,v['recall_bins']))
    fig,ax=plt.subplots(figsize=(11.9,4.15))
    ax.set(xlim=(0,12),ylim=(-1.12,6.73))
    ax.axis('off')
    xx=[.06,3.17,4.13,4.99,6.44,8.58,10.79]
    for i,h in enumerate(['Model','AP','F1','FP','0–1 s','1–2 s','2–3 s']):
        ax.text(xx[i],6.23,h,ha='center' if i else 'left',va='center',fontsize=11.5,color=NAVY,weight='bold')
    for y,lw in [(6.65,1.3),(5.85,.8),(.89,.7),(-.25,1.1)]:
        ax.plot([0,12],[y,y],color=NAVY,lw=lw)
    for j,(name,m,bins) in enumerate(rows):
        y=5.35-j*.97-(.26 if j==5 else 0)
        for i,v in enumerate([name,format(m['average_precision'],'.3f'),format(m['f1'],'.3f'),str(m['false_positive'])]):
            ax.text(xx[i],y,v,ha='center' if i else 'left',va='center',color=NAVY,fontsize=10.7)
        for i,k in enumerate(['0-1s','1-2s','2-3s']):
            x=xx[4+i]
            hits,total=bins[k]['found'],bins[k]['total']
            assert total==[118,131,153][i]
            ax.barh(y,1.99*hits/total,left=x-.995,height=.71,color=['#E0EDF7','#E0EDF7','#FBE7D8'][i])
            ax.text(x,y,f'{hits}/{total}  ({hits/total:.1%})',ha='center',va='center',color=NAVY,fontsize=10)
        assert sum(b['found'] for b in bins.values())==m['true_positive']
    ax.text(.06,-.79,'Validation recall by time to entry. The MLP used a different Train cohort (117,508 vs 117,502 samples).',
            fontsize=9.5,color='#475569',va='center')
    save(fig,'Fig21b_validation')


def stacking():
    d=ROOT/'results/bev'
    pair=load(d/'experiments/ab07-tree-combo/paired.json')
    bins=pair['overlap_at_monitor_thresholds']['by_lead_time']
    old=load(d/'cv/evaluation.json')
    ap=[old['pooled_ap']]+[pair['models'][k]['pooled_ap'] for k in ['bev','tree_fit','stack']]
    recall=[[r['recall'] for r in old['lead_bins']]]+[[v[k]/v['total'] for v in bins.values()] for k in ['bev','tree','stack']]
    labels=['Base BEV','Combined BEV','HGB (same fit)','HGB + combined BEV']
    cols=[GREY,BLUE,NAVY,ORANGE]
    fig,(a,b)=plt.subplots(1,2,figsize=(11.8,3.9),width_ratios=[1,1.55],layout='constrained')
    title(a,'(a)  Train OOF performance')
    bars=a.barh(range(4),ap,color=cols,height=.6)
    a.bar_label(bars,fmt='%.4f',padding=4,fontsize=9.6,color=NAVY)
    a.set_yticks(range(4),labels)
    a.invert_yaxis()
    a.set(xlim=(0,1.04),xlabel='Pooled AP')
    grid(a,'x')
    title(b,'(b)  Recall at fold-specific monitor thresholds')
    for j,row in enumerate(recall):
        bars=b.bar(np.arange(3)+(j-1.5)*.205,100*np.array(row),width=.192,color=cols[j])
        b.bar_label(bars,fmt='%.1f',padding=3,fontsize=8.4,color=NAVY)
    b.set_xticks(range(3),['0–1 s  (336)','1–2 s  (605)','2–3 s  (643)'])
    b.set(ylim=(0,103),ylabel='Recall (%)',xlabel='Time to entry (positive samples)')
    grid(b)
    save(fig,'Fig19_stacking')

def overlap():
    # 6.7.1절: 같은 fit HGB와의 검출 중복, 두 기준 HGB 대비 stacking의 AP 차이.
    d=ROOT/'results/bev/experiments'
    new,old=load(d/'ab07-tree-combo/paired.json'),load(d/'ab05-tree-bev/paired.json')
    o=new['overlap_at_monitor_thresholds']
    fit=new['models']['tree_fit']['pooled_ap']
    full=new['models']['tree_pool99']['pooled_ap']
    fig,(a,b)=plt.subplots(1,2,figsize=(11.8,3.6),width_ratios=[1,1.25],layout='constrained')
    title(a,f'(a)  Positives detected (fit-only HGB, AP {fit:.4f})')
    v=[o['both'],o['tree_only'],o['bev_only'],o['neither']]
    bars=a.barh(range(4),v,color=[NAVY,BLUE,SKY,GREY],height=.6)
    a.bar_label(bars,padding=4,fontsize=9.6,color=NAVY)
    a.set_yticks(range(4),['Both','HGB only','Combined BEV only','Neither'])
    a.invert_yaxis()
    a.set(xlim=(0,960),xlabel=f"Train positives (n = {new['positives']:,})")
    grid(a,'x')
    title(b,'(b)  Stacking gain by reference HGB')
    rows=[('fit-only HGB',fit,'stack-tree_fit'),('weighted All 99 HGB',full,'stack-tree_pool99')]
    labels=[]
    for i,(ref,ap,key) in enumerate(rows):
        for j,(name,run,color) in enumerate([('Base BEV',old,GREY),('Combined BEV',new,NAVY)]):
            y=i*2.6+j
            c=run['pooled_ap_diff_ci95'][key]
            lo,hi=c['ci95']
            b.errorbar(c['diff'],y,xerr=[[c['diff']-lo],[hi-c['diff']]],fmt='o',color=color,capsize=4,lw=2,ms=7)
            b.text(hi+.0006,y,f"{c['diff']:+.4f}  ({c['folds_up']}/5 folds)",va='center',fontsize=9.3,color=NAVY)
            labels.append((y,f'{name}\nvs {ref} ({ap:.4f})'))
    b.axvline(0,color=NAVY,lw=.9)
    b.set_yticks([y for y,_ in labels],[t for _,t in labels],fontsize=9)
    b.invert_yaxis()
    b.set(xlim=(-.006,.024),xlabel='Δ pooled OOF AP (95% paired bootstrap CI)')
    grid(b,'x')
    save(fig,'Fig20_overlap')

def timeseries():
    # 5장: 시계열 모델의 설정 비교, 경보 기준과 시간대별 검출.
    c=ROOT/'05_time_series/results'
    runs=[('GRU (10 epochs)','gru_cv_folds.csv'),('LSTM (10 epochs)','lstm_cv_folds.csv'),
          ('TCN (10 epochs)','tcn_cv_folds.csv'),('TCN (30 epochs)','tcn_epoch30/tcn_cv_folds.csv'),
          ('TCN (30 epochs, hidden 64)','tcn_epoch30_hidden64/tcn_cv_folds.csv'),
          ('TCN (30 epochs, positive weight 20)','tcn_epoch30_weight20/tcn_cv_folds.csv')]
    summary=lambda f:load(c/f.replace('folds.csv','summary.json'))
    fig,(a,b,d)=plt.subplots(1,3,figsize=(14.2,3.9),width_ratios=[1.3,.78,1.15],layout='constrained')
    title(a,'(a)  Train 5-fold pooled AP')
    for i,(name,f) in enumerate(runs):
        folds=np.genfromtxt(c/f,delimiter=',',names=True)['average_precision']
        ap=summary(f)['average_precision_oof']
        a.barh(i,ap,color=ORANGE if i==5 else (BLUE if i>=2 else GREY),height=.62)
        a.scatter(folds,np.full(len(folds),i),color='white',edgecolor=NAVY,s=16,zorder=3,lw=.8)
        a.text(max(folds.max(),ap)+.012,i,f'{ap:.4f}',va='center',fontsize=9.3,color=NAVY)
    a.set_yticks(range(len(runs)),[n for n,_ in runs],fontsize=9)
    a.invert_yaxis()
    a.set(xlim=(0,.8),xlabel='Pooled OOF AP (dots: folds)')
    grid(a,'x')
    t=load(c/'analysis/validation_summary.json')
    rows=[t['validation_at_0_5'],t['validation_at_train_oof_threshold']]
    title(b,'(b)  Validation alarms')
    x=np.arange(2)
    for k,(key,name,color) in enumerate([('true_positive','Detected positives',BLUE),('false_positive','False alarms',ORANGE)]):
        bars=b.bar(x+(k-.5)*.36,[r[key] for r in rows],width=.34,color=color,label=name)
        b.bar_label(bars,padding=3,fontsize=9.3,color=NAVY)
    b.set_xticks(x,['Threshold 0.5',f"Train OOF\nthreshold {rows[1]['threshold']:.3f}"])
    b.set(ylim=(0,1250),ylabel='Validation samples')
    b.legend(loc='upper right',frameon=False,fontsize=9)
    grid(b)
    title(d,'(c)  Recall by time to entry')
    with (c/'analysis/lead_time_recall.csv').open(encoding='utf8') as f:
        lead=list(csv.DictReader(f))
    for k,(split,name,color) in enumerate([('train_oof','Train OOF',GREY),('validation','Validation',NAVY)]):
        r=[row for row in lead if row['split']==split]
        bars=d.bar(np.arange(3)+(k-.5)*.36,[100*float(row['recall']) for row in r],width=.34,color=color,label=name)
        d.bar_label(bars,labels=[f"{row['detected']}/{row['positives']}" for row in r],padding=3,fontsize=8,color=NAVY)
    d.set_xticks(range(3),['0–1 s','1–2 s','2–3 s'])
    d.set(ylim=(0,104),ylabel='Recall (%)',xlabel='Time to entry')
    d.legend(loc='upper right',bbox_to_anchor=(1,1.02),frameon=False,fontsize=9)
    grid(d)
    save(fig,'Fig05_tcn')

def figure_early(stage1, stage5, report):
    # 같은 precision에서의 남은 시간별 재현율과, 2~3초 전 놓친 양성의 분리도.
    fig, (left, right) = plt.subplots(1, 2, figsize=(style.FULL_WIDTH, 4.9), gridspec_kw={"width_ratios": [1.15, 1]})
    series = [("Weighted HGB", stage1["experiments"]["A0"]["at_a0_precision"], style.BLUE_DARK),
              ("Tuned LightGBM", stage5["outer_cv"]["S_lightgbm"]["at_a0_precision"], style.HIGHLIGHT)]
    bins = [name for name, _, _ in common.LEAD_HALF]
    x = np.arange(len(bins))
    for i, (label, at, color) in enumerate(series):
        values = [at["recall_by_lead_half"][b]["recall"] * 100 for b in bins]
        bars = left.bar(x + (i - .5) * .38, values, width=.36, color=color, zorder=2,
                        label=f'{label} ({at["early_2_3s_found"]}/{at["early_2_3s_total"]} at 2-3 s)')
        for bar, value in zip(bars, values):
            left.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.0f}", ha="center", fontsize=9, color=style.INK)
    totals = [series[0][1]["recall_by_lead_half"][b]["total"] for b in bins]
    left.set_xticks(x, [f"{b}\n(n={n})" for b, n in zip(bins, totals)], fontsize=9.5)
    left.set_ylim(0, 104)
    left.set_ylabel("Recall (%)")
    left.set_xlabel("Time to entry")
    left.set_title(f'Recall at a common precision floor ({stage1["target_precision"]:.3f})', pad=39)
    left.legend(loc="lower left", bbox_to_anchor=(0,1.005), fontsize=9, frameon=False, borderaxespad=0)
    style.grid_lines(left)

    view = report["stage3"]["by_model"]["A0"]
    rows = sorted(view["hit_vs_miss"], key=lambda r: r["분리도 놓침 vs 음성"])
    y = np.arange(len(rows))
    right.barh(y + .19, [r["분리도 맞힘 vs 놓침"] for r in rows], height=.36, color=style.BLUE_LIGHT, zorder=2,
               label="Detected vs missed")
    right.barh(y - .19, [r["분리도 놓침 vs 음성"] for r in rows], height=.36, color=style.NEG, zorder=2,
               label="Missed vs negatives")
    top = len(rows)
    score = view["score_view"]["분리도 놓침 vs 음성 (모델 점수)"]
    right.barh(top - .19, score, height=.36, color=style.BLUE_DARK, zorder=2)
    right.text(score - .008, top - .19, f"{score:.3f}", ha="right", va="center", fontsize=9.5, color="white", fontweight="bold")
    right.set_yticks(list(y) + [top], [FEATURE_TEXT[r["feature"]] for r in rows] + ["Model score (weighted HGB)"], fontsize=9.5)
    right.axvline(.5, color=style.INK, lw=.9)
    right.set_xlim(.5, 1.0)
    right.set_xlabel("Separability (ROC AUC, direction-free)")
    right.set_title(f'Positives 2-3 s before entry ({view["hit"]} detected, {view["miss"]} missed)', pad=39)
    right.legend(loc="lower left", bbox_to_anchor=(0,1.005), fontsize=9, frameon=False, borderaxespad=0)
    style.grid_lines(right, "x")
    style.note(fig, "Train 5-fold OOF predictions · threshold = highest recall with precision at or above the weighted "
                    "HGB operating point · time to entry is used for evaluation only")
    fig.tight_layout(rect=(0, .03, 1, 1))
    save(fig, "Fig10_early")



if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'font.family':['Malgun Gothic','DejaVu Sans'],'axes.spines.top':False,
                        'axes.spines.right':False,'axes.edgecolor':'#94A3B8','axes.labelcolor':'#334155',
                        'xtick.color':'#475569','ytick.color':'#475569','font.size':10})
    split()
    review()
    importance()
    stacking()
    overlap()
    timeseries()
    validation()
    rf.configure()
    figure_early(rf.load("stage1_comparison"),rf.load("stage5_search"),rf.load("stage2_3_report"))
