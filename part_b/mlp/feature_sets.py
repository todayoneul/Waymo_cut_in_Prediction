"""관측 구간의 시계열과 현재 BEV를 이용한 입력 구성."""
import os
from pathlib import Path
from dataclasses import replace

import numpy as np
import torch
from src.features import _columns, _trace
from src.paths import DATASET_DIR

from .models import SkipNet
from .experiments import digest

LATERAL = """dvy yaw_t lat_speed_from_heading lat_rate_2 ref_y_rate_2 tgt_yaw_rate_2
       ref_yaw_rate_2 tgt_vy_change_2 tgt_yaw_rate_5 ref_yaw_rate_5 tgt_vy_change_5
       lat_rate_10 ref_y_rate_10 tgt_yaw_rate_10 ref_yaw_rate_10 tgt_vy_change_10
       tgt_vy_mean tgt_vy_min tgt_vy_max tgt_vy_std yaw_t_mean yaw_t_min lat_quad yaw_quad
       yaw_slope_fit lat_pred_1 lat_pred_fit_2 time_to_edge time_to_center ref_lat_vel_lane
       ref_off_change_1s tgt_lat_vel_lane tgt_lat_vel_ownlane tgt_heading_lane d_ref_lane_rate_5
       d_ref_lane_rate_10 own_off_rate_5 own_off_rate_10 time_to_ref_lane""".split()
GROUPS={'A':['accel_switch','rel_accel_slope','align_score','fwd_accel_2'],
        'G':['adj_front','adj_rear','adj_front_time','adj_rear_time_proxy',
             'lead_pressure','gap_advantage','pressure_opening'],
        'T':['inv_ttlc']}
CORE='dvy yaw_t lat_rate_2 lat_rate_10 tgt_vy_std tgt_yaw_rate_5 tgt_lat_vel_lane tgt_lat_vel_ownlane tgt_heading_lane own_off_rate_5 d_ref_lane_rate_10 time_to_ref_lane'.split()
OPTIONS=['base','A','G','T','R','RAGT','AG','AT','GT','AGT']


def source_fit(d,fit):
    root=Path(os.environ.get('WAYMO_DATA_DIR') or DATASET_DIR).expanduser()
    with np.load(root/'inputs.npz',allow_pickle=False) as z:
        positions={k:i for i,k in enumerate(z['sample_id'].tolist())}
        idx=np.array([positions[s] for s in d.ids[fit]])
        np.testing.assert_array_equal(z['sample_id'][idx],d.ids[fit])
        seq=z['X_sequence'][idx]
        packed=z['X_bev_packed'][idx]
    return seq,packed


def slot(last_target, bev):
    """상대차의 종방향 위치에서 기준 차로의 앞뒤 여유 거리를 구한다."""
    x,y=last_target[:2]
    side=1 if y>=0 else -1
    ref=_trace(_columns(bev[0],side),0,0)
    center=int(np.rint(x))
    xs=np.arange(center-10,center+11)
    if ref is None or ref[0,0]>xs[0] or ref[-1,0]<xs[-1]:
        return None
    mid=24-(np.interp(xs,ref[:,0],ref[:,1])*side).round().astype(int)
    if mid.min()<1 or mid.max()>=47:
        return None
    occupied=bev[4,mid[:,None]+np.arange(-1,2),xs[:,None]+24].any(axis=1)
    # 10m 안에 차량이 없으면 11을 반환한다. 중앙 칸은 앞뒤에 모두 포함한다.
    return tuple(int(np.flatnonzero(np.r_[a,True])[0]) for a in (occupied[10:],occupied[10::-1]))


def compute(seq,gaps,old):
    # 현재 기준차 좌표계에서 0.5초 구간별 가속도 차이와 상대속도 기울기를 구한다.
    vx=seq[:,:,:,2].astype(float)
    ref,tgt=vx[:,-1,0],vx[:,-1,1]
    x,v=old['fwd'],old['dvx']
    t=np.arange(-5,6)/10
    slope=(vx[:,:,1]-vx[:,:,0])@t/(t@t)
    chase=(x<0)&(v>0)
    align=np.where(chase,np.maximum(0,1+x/np.maximum(v,1e-6)/3),0)
    # 앞뒤 거리를 각각 10m로 제한한 뒤 상대차 길이의 절반을 뺀다.
    front,back=np.maximum(0,np.minimum(gaps.astype(float),10)-seq[:,-1,1,5,None]/2).T
    ft=front/np.maximum(tgt,1)
    rt=back/np.maximum(ref,1)
    lead=old['tgt_lead_dist']
    pressure=np.where(lead>=80,0,1/(1+old['tgt_lead_headway']))
    opening=np.minimum(ft,rt)
    # 차로 폭은 3.5m로 가정하고 경계까지의 거리는 최소 0.05m로 둔다.
    edge=old['d_ref_lane']-1.75-old['tgt_wid']/2
    inv=np.maximum(-old['tgt_lat_vel_lane'],0)/np.maximum(edge,.05)
    vals=[2*(vx[:,-1,1]-2*vx[:,5,1]+vx[:,0,1]), slope, align,
          x+2*v+2*slope,front,back,ft,rt,pressure,
          (front-np.minimum(lead,10))/10,pressure*opening/(1+opening),inv]
    return np.column_stack(vals)


def columns(names,key):
    if key not in OPTIONS:
        raise ValueError(key)
    discard=set(LATERAL)-set(CORE) if key.startswith('R') else set()
    keep=[n for n in names if n not in discard]
    return keep+[n for group in GROUPS if group in key for n in GROUPS[group]]


def variant(d,extra,key):
    names=columns(d.names,key)
    all_extra=sum(GROUPS.values(),[])
    data=np.column_stack([d.X[:,d.names.index(n)] if n in d.names else extra[:,all_extra.index(n)] for n in names])
    return replace(d,X=data,names=names)


def matched(names,original):
    """공통 열과 은닉층은 76개 입력 모델과 동일하게 초기화하고 새 열의 가중치는 0으로 둔다."""
    def make(width,*args):
        assert width==len(names)
        model=SkipNet(len(original),*args)
        if names==original:
            return model
        with torch.random.fork_rng(devices=[]),torch.no_grad():
            layer=torch.nn.Linear(width,model.layers[0].out_features)
            layer.weight.zero_()
            layer.bias.copy_(model.layers[0].bias)
            for i,n in enumerate(names):
                if n in original:
                    layer.weight[:,i].copy_(model.layers[0].weight[:,original.index(n)])
            model.layers[0]=layer
        return model
    return make


def make_extra(d, seq, packed):
    """과거 11프레임과 현재 BEV로 특징을 계산한다. 결측치 대치는 Fit에서 한다."""
    if seq.shape != (len(d.ids), 11, 2, 7) or packed.shape != (len(d.ids), 5, 48, 12):
        raise ValueError('시계열 또는 BEV 모양을 확인하세요.')
    gaps=np.full((len(seq),2),np.nan)
    for j in range(0,len(seq),512):
        for i,bev in enumerate(np.unpackbits(packed[j:j+512],axis=-1,count=96),j):
            r=slot(seq[i,-1,1],bev)
            if r is not None:
                gaps[i]=r
    extra=compute(seq,gaps,dict(zip(d.names,d.X.T)))
    if extra.shape != (len(d.ids), 12) or np.isinf(extra).any():
        raise ValueError('추가 특징의 크기 또는 무한대 값을 확인하세요.')
    return extra


def train_extra(d):
    """Train 표본 ID 순서에 맞춰 추가 특징을 계산한다."""
    seq, packed = source_fit(d, np.arange(len(d.ids)))
    extra = make_extra(d, seq, packed)
    return extra, dict(inputs_hash=digest(d.ids, extra), source_hash=digest(seq, packed))
