"""Frozen regressions, formation rosters and close-to-close economic diagnostics."""
from collections import Counter, defaultdict
from math import sqrt, erf
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from massive_acceptance import load
from massive_archive import file_hash
from phase11_data import ROOT, DEV, LOCK, COSTS, SCENARIOS, compatible, parquet, prepare_panel, stage_pin
from alpha_engine.features.phase9_price import dependent_interval

ACTIONS=("primary","unconditional","raw_reversal","matched_nonshock","matched_disclosure","equal_weight",
         "momentum","vwap_positive","vwap_matched_low")
PREDICTORS=("z","raw5","momentum20","reversal2","sigma","logliq","price","clv","beta","momentum252","vwap",
            "lag_momentum20","lag_price")
VALID={"compatible","verified_cash_terminal"}


def window_sum(x, window):
    s=np.r_[0.,np.cumsum(x,dtype=np.float64)]
    return np.r_[np.full(window-1,np.nan),s[window:]-s[:-window]]


def trailing_sum_mask(x,window):
    return window_sum(x.astype(float),window)


def roll(x,length,kind="mean"):
    first=np.full(length-1,np.nan)
    mat=sliding_window_view(x,length)
    if kind=="median":
        tail=np.median(mat,axis=1)
    elif kind=="std":
        tail=np.std(mat,axis=1,ddof=1)
    else:
        tail=np.mean(mat,axis=1)
    return np.r_[first,tail]


def factors(close,industry,blocked):
    with np.errstate(divide="ignore",invalid="ignore"):
        y=np.diff(np.log(close.astype(np.float64)),axis=1,prepend=np.nan)
    y[blocked]=np.nan
    iwm=y[-1].copy()
    group=np.full(y.shape,np.nan,dtype=np.float32)
    for t in range(y.shape[1]):
        codes=industry[:,t]
        good=np.isfinite(y[:,t]) & (codes>0)
        if not good.any():
            continue
        idx=np.flatnonzero(good)
        level=codes[idx]
        val=y[idx,t]
        totals=np.bincount(level,weights=val,minlength=100)
        nn=np.bincount(level,minlength=100)
        eligible=nn[level]>=6
        pos=idx[eligible]
        b=level[eligible]
        group[pos,t]=(totals[b]-y[pos,t])/(nn[b]-1)
    return y,iwm,group


def moment_rows(y,x,j):
    ok=np.isfinite(y)&np.isfinite(x)&np.isfinite(j)
    a,b,c=np.where(ok,y,0.),np.where(ok,x,0.),np.where(ok,j,0.)
    return np.array([ok,a,b,c,a*a,b*b,c*c,a*b,a*c,b*c],dtype=float)


def trailing_moments(values,n,end):
    prefix=np.pad(np.cumsum(values,axis=1),((0,0),(1,0)))
    return prefix[:,end+1]-prefix[:,end+1-n]


def regress(y,x,industry):
    n=len(y)
    dur=np.arange(130,n)
    end=dur-5
    cov=moment_rows(y,x,industry)
    nn,sy,sx,sj,yy,xx,jj,yx,yj,xj=trailing_moments(cov,126,end)
    mx,mj,my=sx/126,sj/126,sy/126
    xx=xx-sx*mx; jj=jj-sj*mj; xj=xj-sx*mj; yx=yx-sx*my; yj=yj-sj*my
    det=xx*jj-xj*xj
    with np.errstate(divide="ignore",invalid="ignore"):
        bx=(yx*jj-yj*xj)/det
        bj=(yj*xx-yx*xj)/det
    intercept=my-bx*mx-bj*mj
    _,sy,sx,sj,yy,xx,jj,yx,yj,xj=trailing_moments(cov,60,end)
    rs=sy-bx*sx-bj*sj
    rq=yy+bx*bx*xx+bj*bj*jj-2*bx*yx-2*bj*yj+2*bx*bj*xj
    with np.errstate(invalid="ignore",divide="ignore"):
        sigma=np.sqrt(np.maximum((rq-rs*rs/60)/59,0))
        raw=window_sum(y,5)[dur] if np.isfinite(y).all() else roll(y,5)[dur]*5
        mx5=roll(x,5)[dur]*5
        mi5=roll(industry,5)[dur]*5
        z=(raw-5*intercept-bx*mx5-bj*mi5)/(sigma*sqrt(5))
    valid=(nn==126)&(det>1e-12)&np.isfinite(sigma)&(sigma>=.002)&np.isfinite(z)
    with np.errstate(invalid="ignore",divide="ignore"):
        daily=(y[dur]-intercept-bx*x[dur]-bj*industry[dur])/sigma
    full=np.full(n,np.nan,dtype=np.float32)
    full[dur[valid]]=daily[valid]
    trailing_ind=roll(industry,60,"std")[end]
    common=(mi5<=-2*trailing_ind*sqrt(5))&np.isfinite(trailing_ind)
    return dur,valid,sigma,bx,z,raw,common,full


def market_regime(iwm):
    v=roll(iwm,21,"std")
    high=np.zeros(len(v),dtype=bool)
    for t in range(273,len(v)):
        x=v[t-252:t]
        if np.isfinite(x).all() and np.isfinite(v[t]):
            high[t]=v[t]>=np.quantile(x,.8)
    return high


def predictor_matrices(panel):
    px=panel["marks"]
    actions=panel["actions"]
    y,iwm,industry=factors(px["close"],panel["industry"],actions["bad"])
    n,k=y.shape
    fields={x:np.full((n,k),np.nan,dtype=np.float32) for x in PREDICTORS}
    flags={x:np.zeros((n,k),dtype=bool) for x in ("eligible","has_sec","common_industry")}
    resid=np.full((n,k),np.nan,dtype=np.float32)
    stress=market_regime(iwm)
    dev=np.array([d>=DEV for d in panel["days"]])
    covdays=np.zeros(k,dtype=int)
    for i,(_,ticker,cik,_) in enumerate(panel["identities"][:-1]):
        if cik not in panel["filings"] or not np.any(panel["industry"][i]):
            continue
        q,has,sigma,beta,z,raw,common,daily=regress(y[i],iwm,industry[i])
        resid[i]=daily
        raw_close=px["close"][i]
        close=raw_close.astype(float)
        dvol=roll(close*px["volume"][i],21,"median")
        lagged=np.r_[np.nan,dvol[:-1]]
        fsec=np.zeros(k)
        filing_days=panel["filings"][cik]
        for x in filing_days:
            fsec[x]=1
        sec=trailing_sum_mask(fsec>=1,7)>0
        shock_without_actions=trailing_sum_mask(actions["ordinary"][i],5)==0
        clean=trailing_sum_mask(actions["bad"][i],131)==0
        observed_filing_history=q>=min(filing_days)
        elig=(has & shock_without_actions[q] & clean[q] & dev[q] & observed_filing_history
              & (close[q]>=5) & (lagged[q]>=5_000_000))
        good=q[elig]
        if not len(good):
            continue
        with np.errstate(divide="ignore",invalid="ignore"):
            log=np.log(close)
            momentum20=log[good]-log[good-20]
            reversal2=log[good]-log[good-2]
            mom=np.full(k,np.nan)
            mom[252:]=log[231:-21]-log[:-252]
            high=px["high"][i]
            low=px["low"][i]
            prev=np.r_[np.nan,close[:-1]]
            ranges=np.maximum(high-low,np.maximum(abs(high-prev),abs(low-prev)))
            atr=roll(ranges,20)
            d=(close[good]-px["vwap"][i,good])/atr[good]
            clv=(2*close[good]-high[good]-low[good])/(high[good]-low[good])
        clv=np.where(np.isfinite(clv),clv,0)
        vals=(z[elig],raw[elig],momentum20,reversal2,sigma[elig],np.log(lagged[good]),close[good],
              clv,beta[elig],mom[good],d,log[good-1]-log[good-21],close[good-1])
        for col,value in zip(PREDICTORS,vals,strict=True):
            fields[col][i,good]=value
        flags["eligible"][i,good]=True
        flags["has_sec"][i,good]=sec[good]
        flags["common_industry"][i,good]=common[elig]
        covdays[good]+=1
    return fields,flags,resid,stress,covdays


def matched_pairs(mapping,t,source,donors,feature_names,ciks):
    if not len(source) or not len(donors):
        return []
    panel=np.array([mapping[name][:,t] for name in feature_names]).T.astype(float)
    complete=np.isfinite(panel).all(axis=1)
    source=source[complete[source]]
    donors=donors[complete[donors]]
    if not len(source) or not len(donors):
        return []
    cohort=np.vstack((panel[source],panel[donors]))
    iqr=np.diff(np.quantile(cohort,[.25,.75],axis=0),axis=0)[0]
    keep=iqr>1e-10
    d=panel[donors][:,keep]/iqr[keep]
    output=[]
    for start in range(0,len(source),64):
        left=source[start:start+64]
        s=panel[left][:,keep]/iqr[keep]
        dd=((d[None,:,:]-s[:,None,:])**2).sum(axis=2)
        dd[ciks[left,None]==ciks[donors][None,:]]=np.inf
        best=np.argmin(dd,axis=1)
        output.extend((int(a),int(donors[k])) for a,k,v in zip(left,best,dd[np.arange(len(left)),best],strict=True)
                      if np.isfinite(v))
    return output


def ordered(values,indices,t,*,descending=False):
    v=values[indices,t]
    key=-v if descending else v
    return indices[np.lexsort((indices,key))]


def roster(panel,features,flags,high):
    ciks=np.array([r[2] for r in panel["identities"]])
    rows=[]
    day_counts=Counter()
    shorter=["lag_momentum20","sigma","logliq","lag_price","beta"]
    full=["z","raw5","momentum20","reversal2","sigma","logliq","price","clv"]
    for t in np.flatnonzero(flags["eligible"].any(axis=0)):
        active=np.flatnonzero(flags["eligible"][:,t])
        shocks=active[features["z"][active,t]<=-2]
        with_sec=shocks[flags["has_sec"][shocks,t]]
        primary=ordered(features["z"],shocks[~flags["has_sec"][shocks,t]],t)
        day_counts["formation_rows"]+=len(active)
        day_counts["all_shocks"]+=len(shocks)
        if not len(primary):
            continue
        def add(name,indices,ref=()):
            refs=list(ref)
            for j,i in enumerate(indices):
                i=int(i)
                d=features["vwap"][i,t]
                rows.append({"arm":name,"t":int(t),"i":i,"event":panel["days"][t],
                   "issue":panel["identities"][i][0],"cik":int(ciks[i]),"rank":j,
                   "links_to":int(refs[j]) if refs else None,"z":float(features["z"][i,t]),
                   "D":float(d) if np.isfinite(d) else None,"sec":bool(flags["has_sec"][i,t]),"stress":bool(high[t]),
                   "common":bool(flags["common_industry"][i,t]),"compatibility":compatible(panel,i,t)})
        peers=active[features["z"][active,t]>-2]
        unconditional=ordered(features["z"],shocks,t)
        raw=ordered(features["raw5"],active,t)
        momentum=active[np.isfinite(features["momentum252"][active,t])]
        momentum=ordered(features["momentum252"],momentum,t,descending=True)
        add("primary",primary)
        add("unconditional",unconditional[:len(primary)])
        add("raw_reversal",raw[:len(primary)])
        # The pinned eligibility mask retains all equal-weight constituents.
        add("momentum",momentum[:len(primary)])
        for name,chosen,donor,cols in (("matched_nonshock",primary,peers,shorter),
                    ("matched_disclosure",primary,with_sec,full),
                    ("vwap_matched_low",primary[features["vwap"][primary,t]>0],
                     primary[np.isfinite(features["vwap"][primary,t])&(features["vwap"][primary,t]<=0)],full)):
            pairs=matched_pairs(features,t,chosen,donor,cols,ciks)
            if pairs:
                left,right=zip(*pairs)
                add(name,right,left)
                if name=="vwap_matched_low":
                    add("vwap_positive",left,left)
        # All shock controls are kept for the registered fingerprints.
        add("all_shocks",unconditional)
    return rows,dict(day_counts)


def disjoint(sessions,h=10):
    prior=-100
    count=0
    for p in sorted(set(sessions)):
        if p+1>prior:
            prior=p+1+h
            count+=1
    return count


def breadth(rows,arm):
    rr=[r for r in rows if r["arm"]==arm]
    mature=[r for r in rr if r["compatibility"]!="maturity_at_lock"]
    valid=[r for r in mature if r["compatibility"] in VALID]
    return {"selected":len(rr),"mature":len(mature),"compatible":len(valid),"issuer_count":len({r["cik"] for r in mature}),
            "dates":len({r["t"] for r in mature}),"disjoint_holds":disjoint(r["t"] for r in valid),
            "compatible_share":len(valid)/max(len(mature),1),"censors":dict(Counter(r["compatibility"] for r in rr))}


def formation():
    dest=ROOT/"a_coverage.json"
    if dest.exists():
        return load(dest)
    start=perf_counter()
    stage_pin("phase11_inputs",{"identity":file_hash(__import__("phase11_data").ID),
              "massive_daily_receipts":file_hash(ROOT.parent/"massive_developer"/"daily_source_manifest.json"),
              "phase9_frozen_roster":file_hash(ROOT.parent/"phase9"/"reversal_roster.parquet")})
    panel=prepare_panel()
    features,flags,resid,stress,cov=predictor_matrices(panel)
    # Store only predecision features (including optional lagged peer reaction inputs).
    aux=ROOT/"network_inputs.npz"
    np.savez_compressed(aux,resid=resid,eligible=flags["eligible"],momentum20=features["momentum20"],
                        reversal2=features["reversal2"],sigma=features["sigma"],logliq=features["logliq"],
                        identity=np.asarray([z[0] for z in panel["identities"]]))
    rows,counts=roster(panel,features,flags,stress)
    rr=ROOT/"a_roster.parquet"
    parquet(rr,pa.Table.from_pylist(rows))
    digest=stage_pin("a_formation",{"roster_sha256":file_hash(rr),"inputs_sha256":file_hash(aux)})
    metrics={a:breadth(rows,a) for a in (*ACTIONS,"all_shocks")}
    a=metrics["primary"]
    prim={(r["t"],r["i"]):r for r in rows if r["arm"]=="primary"}
    paired_vwap=[r for r in rows if r["arm"]=="vwap_matched_low" and r["compatibility"] in VALID and
                 prim.get((r["t"],r["links_to"]),{}).get("compatibility") in VALID]
    vm={"matched_pairs":len(paired_vwap),"dates":len({r["t"] for r in paired_vwap}),"disjoint":disjoint(r["t"] for r in paired_vwap)}
    accepted=(a["mature"]>=500 and a["issuer_count"]>=100 and a["dates"]>=100 and a["disjoint_holds"]>=25
              and a["compatible_share"]>=.8 and metrics["matched_nonshock"]["compatible"]>=200)
    result={"gate_passed":accepted,"vwap_gate_passed":vm["matched_pairs"]>=200 and vm["dates"]>=50 and vm["disjoint"]>=20,
            "vwap_paired_coverage":vm,"source_quality":panel["audit"],"filing_audit":panel["filing_audit"],
            "industry_input_files":panel["source_sic"],"known_actions":panel["actions"]["official_event_counts"],
            "vendor_action_flags":panel["actions"]["vendor_event_counts"],"coverage":metrics,"formation_totals":counts,
            "market_stress_active_dates":int((stress&(cov>0)).sum()),"holdout_outcomes":0,"labels_read":0,
            "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes(),"pin":digest}
    save_json(dest,result)
    return result
