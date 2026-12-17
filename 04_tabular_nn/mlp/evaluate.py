import numpy as np
from sklearn.metrics import average_precision_score

from src.dataset import evaluate, validation_threshold


def evaluate_fold(y_monitor, p_monitor, y_outer, p_outer):
    # Monitor에서 F1이 최대인 임계값을 Outer에 적용한다.
    threshold = validation_threshold(y_monitor, p_monitor)
    return evaluate(y_outer, p_outer, threshold)


def summarize(y, scores, folds):
    if not np.isfinite(scores).all():
        raise ValueError("OOF 예측값에 누락 또는 무한대가 있습니다.")
    return {"oof_ap": float(average_precision_score(y, scores)),
            "mean_fold_ap": float(np.mean([f["average_precision"] for f in folds]))}


def weighted_ap(y,scores,group_index,weights):
    """주행 구간의 재표집 횟수로 가중한 AP. 동점은 한꺼번에 처리한다."""
    order=np.argsort(-scores,kind="stable")
    idx=group_index[order]
    ends=np.r_[np.flatnonzero(np.diff(scores[order])),len(y)-1]
    positive=np.flatnonzero(y[order])
    bins=np.searchsorted(ends,positive)
    end_pos=np.r_[np.flatnonzero(np.diff(bins)),len(positive)-1]
    rank=ends[bins[end_pos]]
    out=[]
    for w in np.array_split(weights,max(1,(len(weights)+31)//32)):
        count=w[:,idx].cumsum(axis=1)[:,rank]
        tp=w[:,idx[positive]].cumsum(axis=1)[:,end_pos]
        increments=np.diff(tp,axis=1,prepend=0)
        precision=np.divide(tp,count,out=np.zeros_like(tp,dtype=float),where=count>0)
        assert np.all(tp[:,-1]>0)
        out.extend((precision*increments).sum(axis=1)/tp[:,-1])
    return np.asarray(out)
