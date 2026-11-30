"""Chronological models and paired, issuer-balanced performance for business outcomes."""
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from .conditional_paths import save_json


def matrix(rows):
    return np.asarray([r['features'] for r in rows],dtype=float)


def fit_transform(x):
    finite=np.isfinite(x)
    med=np.array([np.median(a[b]) if b.any() else 0. for a,b in zip(x.T,finite.T,strict=True)])
    good=np.where(finite,x,med)
    low,high=np.quantile(good,[.01,.99],axis=0)
    bounded=np.clip(good,low,high); mean=bounded.mean(axis=0); sd=bounded.std(axis=0)
    return {k:v.tolist() for k,v in dict(median=med,low=low,high=high,mean=mean,scale=np.where(sd>1e-12,sd,1.)).items()}


def transform(x,params):
    finite=np.isfinite(x)
    filled=np.where(finite,x,params['median'])
    standardized=(np.clip(filled,params['low'],params['high'])-params['mean'])/params['scale']
    return np.column_stack([standardized,(~finite[:,4:6]).astype(float)])


def train(name,x,y,p):
    if name=='ridge':
        means=x.mean(axis=0); offset=float(y.mean()); z=x-means
        beta=np.linalg.solve(z.T@z+np.eye(x.shape[1])*p['ridge_l2_per_observation']*len(x),z.T@(y-offset))
        model={'intercept':float(offset-means@beta),'coefficients':beta.tolist()}
        return model,len(json.dumps(model).encode())
    import xgboost as xgb
    if xgb.__version__!=p['xgboost_version']:
        raise ValueError('The fixed XGBoost version is required for the registered nonlinear arm')
    booster=xgb.train(p['xgboost_parameters'],xgb.DMatrix(x,label=y,nthread=1),num_boost_round=p['xgboost_rounds'])
    return booster,len(booster.save_raw(raw_format='json'))


def infer(name,model,x):
    if name=='ridge':
        return x@np.asarray(model['coefficients'])+model['intercept']
    return model.inplace_predict(x)


def quarter(at):
    return at[:4]+'-Q'+str((int(at[5:7])-1)//3+1)


def quarter_open(value):
    return f'{value[:4]}-{1+3*(int(value[-1])-1):02d}-01 00:00:00+00:00'


def paired_band(rows,diffs,p):
    issuers=np.unique([r['cik'] for r in rows],return_inverse=True)[1]
    times=np.unique([quarter(r['issued_at']) for r in rows],return_inverse=True)[1]
    issuer_row_weight=1/np.bincount(issuers)[issuers]
    rng=np.random.default_rng(p['seed']); reps=[]
    for first in range(0,p['bootstrap_replicates'],40):
        n=min(40,p['bootstrap_replicates']-first)
        w=rng.exponential(size=(n,issuers.max()+1))[:,issuers]*rng.exponential(size=(n,times.max()+1))[:,times]
        w*=issuer_row_weight
        reps.extend(((w@diffs)/w.sum(axis=1)).tolist())
    return np.quantile(reps,[.025,.975]).tolist()


def measures(rows,models,target,indices):
    yy=np.array([rows[i]['value'] for i in indices]); scales=np.array([rows[i]['known_yoy_scale'] for i in indices]); out={}
    issuers=np.unique([rows[i]['cik'] for i in indices],return_inverse=True)[1]
    w=1/np.bincount(issuers)[issuers]; w/=w.sum()
    denom=np.array([rows[i]['denominator'] for i in indices])
    for name,values in models.items():
        pp=np.asarray(values)[indices]; err=pp-yy; abs_err=np.abs(err)
        stats={'mae':float(abs_err.mean()),'issuer_balanced_mae':float(w@abs_err),'rmse':float(np.sqrt(np.mean(err**2))),
                'median_absolute_error':float(np.median(abs_err)),'asof_scaled_mae':float(w@(abs_err/scales)),
                'bias':float(w@err),'sign_accuracy':float(w@(np.sign(pp)==np.sign(yy))),
                'residual_q10_q90':np.quantile(-err,[.1,.9]).tolist()}
        if target=='revenue':
            dollar=abs_err*denom
            stats.update(revenue_usd_mae=float(dollar.mean()),revenue_usd_median_absolute_error=float(np.median(dollar)),
                         revenue_usd_rmse=float(np.sqrt(np.mean(dollar**2))),revenue_usd_bias=float(np.mean(err*denom)))
        out[name]=stats
    return out


def has_support(rows,p):
    return (len(rows)>=p['minimum_paired_examples'] and len({r['cik'] for r in rows})>=p['minimum_paired_issuers']
            and len({quarter(r['issued_at']) for r in rows})>=p['minimum_paired_calendar_quarters']
            and len({r['issued_at'][:4] for r in rows})>=p['minimum_validation_years'])


def check_clock(row,lock):
    values=[datetime.fromisoformat(row[k]) for k in ('latest_predictor_proxy','issued_at','published_proxy','matures_at')]
    if not values[0]<values[1]<values[2]<=values[3]<lock:
        raise ValueError('An example crosses the public-information clock or the 2023 outcome lock')


def target_evaluation(rows,target,p):
    boundary=datetime.fromisoformat(p['holdout_exclusive'])
    for r in rows:
        check_clock(r,boundary)
    candidates=[r for r in rows if int(r['issued_at'][:4]) in p['validation_origin_years']]
    groups=defaultdict(list)
    for row in candidates:
        groups[quarter(row['issued_at'])].append(row)
    if not has_support(candidates,p):
        return {'status':'coverage_gate_failed','eligible':len(rows),'validation_eligible':len(candidates),'qualifies':[]}
    output=[]; folds=[]; skipped=[]; model_names=['ridge','xgboost']; xgb_status='available'
    try:
        import xgboost as xgb
        if xgb.__version__!=p['xgboost_version']:
            xgb_status=f'unsupported_local_version_{xgb.__version__}'
    except (ImportError,OSError):
        xgb_status='registered_dependency_not_available'
    if xgb_status!='available':
        model_names.remove('xgboost')
    for q,validation in sorted(groups.items()):
        start=quarter_open(q)
        fit=[r for r in rows if r['matures_at']<start and r['issued_at']<start]
        if len(fit)<p['minimum_train_examples'] or len({r['cik'] for r in fit})<p['minimum_train_issuers']:
            skipped.append({'quarter':q,'validation_rows':len(validation),'train_rows':len(fit)})
            continue
        parameters=fit_transform(matrix(fit)); x=transform(matrix(fit),parameters)
        xv=transform(matrix(validation),parameters); y=np.array([r['value'] for r in fit]); preds={}; detail={}
        for name in model_names:
            tick=perf_counter(); model,size=train(name,x,y,p); trained=perf_counter()-tick
            tick=perf_counter(); prediction=infer(name,model,xv); wall=perf_counter()-tick
            if target=='revenue':
                prediction=np.maximum(prediction,p['revenue_prediction_floor'])
            if not np.isfinite(prediction).all():
                raise ValueError('Training produced an invalid forecast')
            preds[name]=prediction
            detail[name]={'fit_seconds':round(trained,6),'infer_seconds':round(wall,6),'fitted_bytes':size}
            if name=='ridge':
                detail[name]['standardized_coefficients']=model['coefficients']
        folds.append({'quarter':q,'train_count':len(fit),'validation_count':len(validation),'train_last_maturity':max(r['matures_at'] for r in fit),
                      'validation_first':min(r['issued_at'] for r in validation),'models':detail})
        for i,row in enumerate(validation):
            output.append({**row,'predictions':{**row['baselines'],**{n:float(x[i]) for n,x in preds.items()}}})
    if not has_support(output,p):
        return {'status':'paired_calendar_gate_failed','eligible':len(rows),'paired':len(output),'folds':folds,'skipped':skipped,'qualifies':[]}
    methods=tuple(output[0]['predictions']); values={k:[r['predictions'][k] for r in output] for k in methods}
    full=measures(output,values,target,list(range(len(output)))); cohorts={}
    for kind,field in (('year','issued_at'),('sector','sector'),('company_size','size_bucket'),('business_stress','stress')):
        groups=defaultdict(list)
        for i,row in enumerate(output):
            label=row[field][:4] if kind=='year' else str(row[field]); groups[label].append(i)
        cohorts[kind]={str(k):{'n':len(i),'issuers':len({output[j]['cik'] for j in i}),'metrics':measures(output,values,target,i) if len(i)>=20 else None}
                       for k,i in sorted(groups.items())}
    thresholds=p['advance_revenue_minimum_absolute_mae_reduction' if target=='revenue' else 'advance_margin_minimum_absolute_mae_reduction']
    comparisons={}; baseline_names=[m for m in methods if m not in ('ridge','xgboost')]
    for name in model_names:
        comparisons[name]={}
        for b in baseline_names:
            better=full[b]['issuer_balanced_mae']-full[name]['issuer_balanced_mae']
            errors=np.array([abs(r['predictions'][b]-r['value'])-abs(r['predictions'][name]-r['value']) for r in output])
            lo,hi=paired_band(output,errors,p)
            year=cohorts['year']['2022']['metrics']
            last=year[b]['issuer_balanced_mae']-year[name]['issuer_balanced_mae']
            relative=better/full[b]['issuer_balanced_mae'] if full[b]['issuer_balanced_mae']>0 else 0.
            comparisons[name][b]={'issuer_mae_improvement':better,'fraction_of_baseline_mae':relative,'sensitivity_95':[lo,hi],
                  '2022_improvement':last,'passed':bool(better>=thresholds and relative>=p['advance_minimum_relative_mae_reduction'] and lo>0 and last>=0)}
    qualified=[n for n in model_names if all(x['passed'] for x in comparisons[n].values())]
    fallback=min(baseline_names,key=lambda m:full[m]['issuer_balanced_mae'])
    return {'status':'complete','eligible':len(rows),'paired':len(output),'issuers':len({r['cik'] for r in output}),
            'decision_dates':len({r['issued_at'][:10] for r in output}),'fiscal_slots':len({r['target_slot'] for r in output}),
            'folds':folds,'skipped_folds':skipped,'metrics':full,'comparisons':comparisons,'cohorts':cohorts,'strongest_baseline':fallback,
            'qualifies':qualified,'xgboost_status':xgb_status,'predictions':output}


def evaluate(dataset,p,root):
    models={}; results={}
    for target,rows in dataset.items():
        result=target_evaluation(rows,target,p)
        if 'predictions' in result:
            records=result.pop('predictions')
            save_json(root/f'paired_{target}.json',records)
        if result['qualifies']:
            chosen=min(result['qualifies'],key=lambda m:result['metrics'][m]['issuer_balanced_mae'])
            x=matrix(rows); params=fit_transform(x); y=np.array([r['value'] for r in rows]); model,length=train(chosen,transform(x,params),y,p)
            file=root/f'{target}-deployment.json'
            if chosen=='xgboost':
                model.save_model(str(file))
            else:
                save_json(file,model)
            models[target]={'model':chosen,'file':file.name,'model_bytes':length,'parameters':params,
                            'train_boundary':p['holdout_exclusive'],'latest_maturity':max(r['matures_at'] for r in rows)}
        results[target]=result
    return {'targets':results,'eligible_deployment_models':models}
