"""Formation-only state vectors over a fixed exchange-session grid."""
from datetime import date
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from .phase9_price import model, trailing, trend
from .research_universe import LOCK

POLICY_PATH = Path('config/phase16a_analogue_v1.json')
BASIS_START = date(2016,11,28)
LOOKBACK = 65


def policy():
    raw = POLICY_PATH.read_bytes()
    p = json.loads(raw)
    if p['outcome_boundary_exclusive'] != LOCK.isoformat() or p['horizons'] != [5,10,20,40]:
        raise ValueError('Analogue formation must use the registered boundary and horizons')
    return p,sha256(raw).hexdigest()


def development_files(root):
    paths = sorted((root/'development/daily').glob('????-??.parquet'))
    if not paths or any(x.stem>=LOCK.isoformat()[:7] for x in paths):
        raise ValueError('Historical analogue library requires physically separated pre-holdout monthly prices')
    return paths


def window_indexes(t, h, days):
    i,j,k=t+1,t+1+h,t+2+h
    if t<0 or k>=len(days) or days[k]>=LOCK:
        return None
    return i,j,k


def anchors(days):
    return np.array([i for i in range(LOOKBACK,len(days)) if days[i-1].isocalendar()[:2]!=days[i].isocalendar()[:2]],dtype=np.int32)


def raw_log(close):
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.log(close)


def state_rows(close,volume,mi,market_close,selected,blocked,p):
    """Use closes through t, with the beta fit and volume references ending before the shock."""
    t=np.asarray(selected,dtype=np.int32)
    if not len(t):
        return t,np.empty((0,len(p['predictors']))),np.empty((0,5)),{}
    if np.any(t<LOOKBACK) or np.any(t>=len(close)):
        raise ValueError('A state anchor is outside its trailing formation range')
    # Include the close required before the earliest log return, along with the full price-path basis.
    edge=trailing(blocked,t+1,LOOKBACK+1).any(axis=1)
    observed=np.isfinite(close)&(close>0)&np.isfinite(volume)&(volume>0)&np.isfinite(market_close)&(market_close>0)
    complete=trailing(observed,t+1,LOOKBACK+1).all(axis=1)
    passing=t[~edge&complete]
    counts={'anchors_attempted':len(t),'anchors_blocked_actions':int(edge.sum()),'anchors_missing_trailing_rows':int((~complete&~edge).sum())}
    if not len(passing):
        return passing,np.empty((0,len(p['predictors']))),np.empty((0,5)),counts
    t=passing
    lp,ml=raw_log(close),raw_log(market_close)
    asset=np.r_[np.nan,np.diff(lp)]; index=np.r_[np.nan,np.diff(ml)]
    # The shared one-day residual fit gives beta and sigma. Sum residuals over the latest five days.
    base_asset=trailing(asset,t-4,60); base_index=trailing(index,t-4,60)
    _,beta,_,sigma,_,good=model(base_asset,base_index,asset[t],index[t])
    alpha=base_asset.mean(axis=1)-beta*base_index.mean(axis=1)
    values5=trailing(asset,t+1,5)
    with np.errstate(divide='ignore',invalid='ignore'):
        shock=(values5.sum(axis=1)-5*alpha-beta*trailing(index,t+1,5).sum(axis=1))/(sigma*np.sqrt(5))
        rel=lp[t-5]-lp[t-65]-ml[t-5]+ml[t-65]
        vol=np.std(trailing(asset,t+1,20),axis=1,ddof=1)*np.sqrt(252)
        base_vol=volume/mi
        vol_mult=np.log(np.median(trailing(base_vol,t+1,5),axis=1)/np.median(trailing(base_vol,t-4,20),axis=1))
        dd=lp[t]-np.max(trailing(lp,t+1,60),axis=1)
        mvol=np.std(trailing(index,t+1,20),axis=1,ddof=1)*np.sqrt(252)
        liquidity=np.median(trailing(close*volume,t+1,20),axis=1)
        slope=trend(trailing(lp,t+1,20))[0]
        matrix=np.column_stack([shock,rel,np.log(vol),vol_mult,dd])
    stats=np.column_stack([mvol,liquidity,beta,slope,lp[t]-lp[t-20]])
    liquid=(close[t]>=p['minimum_close'])&(liquidity>=p['minimum_median_dollar_volume_20'])
    good&=np.isfinite(matrix).all(axis=1)&np.isfinite(stats).all(axis=1)
    counts.update(anchors_below_liquidity_floor=int((~liquid).sum()),anchors_degenerate=int((liquid&~good).sum()))
    valid=good&liquid
    return t[valid],matrix[valid],stats[valid],counts


def robust_scale(values, p):
    q25,med,q75=np.quantile(values,[.25,.5,.75],axis=0)
    scale=(q75-q25)/p['scale_iqr_divisor']
    if len(values)<100 or not np.isfinite(scale).all() or np.any(scale<=1e-9):
        raise ValueError('Insufficient predictor-only calibration coverage')
    z=(values-med)/scale
    cov=np.cov(np.clip(z,-5,5),rowvar=False)
    shrink=p['covariance_diagonal_shrinkage']
    covariance=(1-shrink)*cov+shrink*np.diag(np.diag(cov))
    return med,scale,np.linalg.inv(covariance)


def regime(vol,p):
    a,b=p['market_vol_regimes_annualized']
    return 'low' if vol<a else 'middle' if vol<b else 'high'


def cutoff_minutes(calendar, days):
    return np.array([(calendar.session_close(d.isoformat())-calendar.session_open(d.isoformat())).total_seconds()/23400 for d in days])
