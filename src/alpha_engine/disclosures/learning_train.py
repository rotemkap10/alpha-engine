"""Bounded prospective-only Ridge comparison. Candidate artifacts are shadow records."""
from collections import Counter, defaultdict
from math import ceil
import re
from statistics import mean
import json

import numpy as np

from .context import clock
from .continuous_learning import HISTORICAL_END, number
from .journal import digest


def authorize(approval,p,readiness,signature):
    if not readiness['readiness_passed']:
        raise ValueError('No training authorized while prospective data readiness is blocked')
    if not isinstance(approval,dict) or approval.get('approved') is not True or not str(approval.get('reviewer','')).strip():
        raise ValueError('Separate human approval is required for a shadow candidate training run')
    expected=(p['training_protocol']['id'],digest(p),signature)
    actual=tuple(approval.get(k) for k in ('training_protocol','policy_sha256','dataset_sha256'))
    if actual!=expected:
        raise ValueError('Approval must bind this exact training protocol, policy, and prospective dataset')
    an=approval.get('independent_source_audit',{})
    method=p['training_protocol']; rate=number(an.get('agreement'))
    if (type(an.get('cases')) is not int or an['cases']<method['minimum_independent_source_cases'] or
        rate is None or not method['minimum_independent_source_agreement']<=rate<=1 or
        an.get('critical_errors')!=method['maximum_critical_source_errors'] or
        not re.fullmatch('[0-9a-f]{64}',str(an.get('review_receipt_sha256'))) or an.get('independent') is not True):
        raise ValueError('Independent source approval must meet the frozen quality requirements')


def qtr(t):
    return (t.year,(t.month-1)//3+1)


def purged_folds(rows,method):
    by=defaultdict(list)
    for r in rows:
        by[qtr(clock(r['forecast_at']))].append(r)
    folds=[]
    for key,test in sorted(by.items()):
        first=min(clock(r['forecast_at']) for r in test)
        entry=min(r['entry_session'] for r in test)
        train=[r for r in rows if qtr(clock(r['forecast_at']))<key and clock(r['label_available_at'])<first and r['exit_session']<entry]
        if len(train)>=method['minimum_train'] and len({r['cik'] for r in train})>=method['minimum_train_issuers']:
            folds.append((key,train,test))
    return folds


def matrix(rows,names):
    values=[]
    for rec in rows:
        fields=json.loads(rec['feature_values']) if isinstance(rec['feature_values'],str) else rec['feature_values']
        values.append([number(fields.get(field)) for field in names])
    return np.array(values,dtype=float)


def transform(raw,med,center,scale):
    flags=~np.isfinite(raw)
    ready=np.column_stack((np.where(flags,med,raw),flags.astype(float)))
    return (ready-center)/scale


def fit(train,names,ridge):
    raw=matrix(train,names); y=np.array([r['target'] for r in train],dtype=float)
    med=np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0. for col in raw.T])
    flags=~np.isfinite(raw)
    filled=np.column_stack((np.where(flags,med,raw),flags.astype(float)))
    mean_x=filled.mean(axis=0); sd=filled.std(axis=0)
    scale=np.where(sd>0,sd,1)
    x=(filled-mean_x)/scale
    coefs=np.linalg.solve(x.T@x+len(y)*ridge*np.eye(x.shape[1]),x.T@(y-y.mean()))
    return {'feature_order':names,'imputation_medians':med.tolist(),'center':mean_x.tolist(),'scale':scale.tolist(),
            'coef':coefs.tolist(),'intercept':float(y.mean())}


def predict(model,rows):
    raw=matrix(rows,model['feature_order'])
    return model['intercept']+transform(raw,np.array(model['imputation_medians']),np.array(model['center']),np.array(model['scale']))@np.array(model['coef'])


def cluster_interval(errors,rows,calendar,method):
    issuers=np.unique([r['cik'] for r in rows],return_inverse=True)[1]
    times=np.unique([int(calendar.sessions.searchsorted(str(r['entry_session'])))//21 for r in rows],return_inverse=True)[1]
    if len(set(issuers))<2 or len(set(times))<2:
        return None
    rng=np.random.default_rng(method['seed'])
    means=[]
    for _ in range(method['bootstrap_replicates']):
        weights=rng.exponential(size=max(issuers)+1)[issuers]*rng.exponential(size=max(times)+1)[times]
        means.append(float(np.average(errors,weights=weights)))
    return {'interval_95':np.quantile(means,[.025,.975]).tolist(),
            'issuer_clusters':len(set(issuers)),'calendar_21_session_blocks':len(set(times))}


def selections(rows,est,fraction):
    by_session=defaultdict(list)
    for i,r in enumerate(rows):
        by_session[r['entry_session']].append(i)
    # Same eligible cases and quotas. Single-candidate days carry no cross-sectional selection information.
    selected=[]
    for indices in by_session.values():
        if len(indices)>1:
            order=sorted(indices,key=lambda i:(-est[i],rows[i]['event_id']))
            selected.extend(order[:ceil(len(indices)*fraction)])
    return selected,sum(len(v)>1 for v in by_session.values())


def metrics(rows,y,est,fraction):
    residual=y-est
    selected,n_days=selections(rows,est,fraction)
    variance=float(np.var(est))
    slope=float(np.mean((est-est.mean())*(y-y.mean()))/variance) if variance>1e-15 else None
    return {'mae':float(np.mean(abs(residual))),'rmse':float(np.sqrt(np.mean(residual**2))),
            'mean_actual_minus_prediction':float(residual.mean()),'calibration_slope':slope,
            'calibration_intercept':float(y.mean()-slope*est.mean()) if slope is not None else None,
            'selection_eligible_dates':n_days,'selected_n':len(selected),
            'top_fraction_mean_net_iwm_relative_return':float(y[selected].mean()) if selected else None}


def compare(rows,p,calendar):
    method=p['training_protocol']
    if len(rows)>method['maximum_rows']:
        raise ValueError('Training cap reached. A new registered protocol is required to expand it')
    if any(clock(r['forecast_at']).date()<=HISTORICAL_END or
           not clock(r['forecast_at'])<clock(r['entry_at'])<clock(r['maturity_at'])<=clock(r['label_available_at']) for r in rows):
        raise ValueError('Training rows contain a historical or prematurely labeled observation')
    folds=purged_folds(rows,method)
    if len(folds)<method['minimum_validation_quarters'] or sum(len(test) for _,_,test in folds)<method['minimum_validation']:
        raise ValueError('Too few purged chronological validation observations for the registered shadow test')
    names={'business':p['business_predictors'],'quantitative':p['quantitative_predictors'],
           'hybrid':p['business_predictors']+p['quantitative_predictors']}
    evaluations=[]; estimates=defaultdict(list); manifest=[]
    for quarter,tr,te in folds:
        evaluations.extend(te)
        manifest.append({'quarter':quarter,'train_rows':len(tr),'validation_rows':len(te),
                         'training_last_label':max(clock(r['label_available_at']) for r in tr),
                         'validation_first_forecast':min(clock(r['forecast_at']) for r in te),
                         'training_last_exit':max(r['exit_session'] for r in tr),
                         'validation_first_entry':min(r['entry_session'] for r in te)})
        baseline=mean(r['target'] for r in tr)
        estimates['historical_mean'].extend([baseline]*len(te))
        estimates['zero_excess'].extend([0.]*len(te))
        for arm,fields in names.items():
            estimates[arm].extend(predict(fit(tr,fields,method['ridge_l2_per_observation']),te).tolist())
    y=np.array([r['target'] for r in evaluations])
    metrics_by_arm={key:metrics(evaluations,y,np.array(vals),method['selection_fraction']) for key,vals in estimates.items()}
    differences={}
    use=method['selection_fraction']
    chosen,_=selections(evaluations,estimates['hybrid'],use)
    for reference in ('historical_mean','zero_excess','business','quantitative'):
        error=abs(y-np.array(estimates[reference]))-abs(y-np.array(estimates['hybrid']))
        differences[reference]={'paired_n':len(y),'mean_absolute_error_improvement':float(error.mean()),
                                'dependence_aware_sensitivity':cluster_interval(error,evaluations,calendar,method)}
        if chosen:
            comparison,_=selections(evaluations,estimates[reference],use)
            union=sorted(set(chosen)|set(comparison)); gain=np.zeros(len(y))
            gain[chosen]+=y[chosen]
            gain[comparison]-=y[comparison]
            differences[reference].update(
                mean_selected_net_excess_difference=float(gain.sum()/len(chosen)),
                selected_return_dependence_sensitivity=cluster_interval(
                    gain[union]*(len(union)/len(chosen)),[evaluations[i] for i in union],calendar,method))
    return {'folds':manifest,'metrics':metrics_by_arm,'hybrid_paired_differences':differences,
            'evaluated_rows':len(evaluations),'models':{a:fit(rows,fields,method['ridge_l2_per_observation']) for a,fields in names.items()},
            'deployment_status':'shadow_candidate_only_pending_independent_evaluation_and_human_promotion'}
