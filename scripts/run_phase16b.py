"""Run the registered, pre-2023 conditional-distribution diagnostic in sealed stages."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
import fcntl
import json
import os

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','POLARS_MAX_THREADS'):
    os.environ[key]='1'

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.analogue_forecast import current_rosters, estimate, evaluate_scores, form_queries
from alpha_engine.features.analogue_library import guard, sha
from alpha_engine.features.analogue_outcomes import evaluate_episode, read_episodes
from alpha_engine.features.analogue_search import Library
from alpha_engine.features.analogue_state import BASIS_START, policy
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.research_universe import LOCK
from alpha_engine.features.source import grid

CONFIG=Path('config/phase16b_distribution_v1.json')
ARMS=('neighbors','unconditional','regime_volatility')


def load(path):
    return json.loads(path.read_text())


def seal(root, name, value, dependencies):
    destination=root/(name+'.json')
    receipt=root/(name+'-seal.json')
    if receipt.exists():
        raise FileExistsError(f'{name} is already sealed')
    save_json(destination,value)
    save_json(receipt,{'sha256':sha(destination),'inputs':dependencies,'sealed_at':datetime.now(UTC).isoformat()})
    return load(receipt)


def check(root,name,dependencies):
    receipt=load(root/(name+'-seal.json'))
    if receipt['inputs']!=dependencies or sha(root/(name+'.json'))!=receipt['sha256']:
        raise ValueError(f'{name} changed after it was sealed')
    return receipt


def pins(root,prior):
    p=load(CONFIG); old,h=policy(); reg=load(root/'registration.json')
    inputs={'registration_sha256':sha(root/'registration.json'),'policy_sha256':sha(CONFIG),'phase16a_policy_sha256':h,
            'formation_sha256':sha(prior/'formation.parquet'),'phase16a_selection_sha256':sha(prior/'verified/selection.json'),
            'phase16a_reference_sha256':sha(prior/'verified/results.json')}
    if (reg['trial']!=p['trial'] or reg['new_numerical_outcomes_read']!=0 or reg['policy_sha256']!=inputs['policy_sha256']
        or p['phase16a_policy_sha256']!=h
        or p['phase16a_formation_sha256']!=inputs['formation_sha256']
        or any(reg[k]!=inputs[k] for k in ('formation_sha256','phase16a_selection_sha256','phase16a_reference_sha256'))):
        raise ValueError('The registered Phase 16B archive or policy changed')
    return p,old,inputs


def verify_roster(packages,p):
    days,_,_=grid(BASIS_START,LOCK)
    keys={pk['query']['key'] for pk in packages}
    if len(keys)!=len(packages):
        raise ValueError('Duplicate query state')
    last=-1
    for pk in packages:
        q=pk['query']; t=q['t']
        if not 0<=t<len(days) or last>t or days[t].isoformat()!=str(q['state']) or t+p['secondary_horizon']+2>=len(days):
            raise ValueError('Unexpected query calendar or outcome boundary')
        last=t
        for arm in ARMS:
            for episode in pk[arm]:
                j=episode['t']
                if (not 0<=j<t or days[j].isoformat()!=str(episode['state']) or j+p['secondary_horizon']+2>=t
                    or episode['cik']==q['cik'] or episode['key'] in keys):
                    raise ValueError('Outcome-neighbor chronology or disjoint query membership violated')


def formation(root,prior,p,old,inputs):
    start=perf_counter()
    library=Library(prior/'formation.parquet',old)
    current,audit=current_rosters(library,load(prior/'verified/selection.json'),p)
    packages=form_queries(library,p)
    verify_roster(packages,p)
    out={'queries':packages,'current':current,'retrieval_audit':audit,'calibration':library.pin(),
         'runtime_s':round(perf_counter()-start,3),'peak_rss_bytes':peak_rss_bytes(),'new_outcome_rows_read':0}
    return seal(root,'formation',out,inputs)


def load_labels(app,episodes,p):
    marks,span,context,receipts=read_episodes(app,episodes,p,include_formation=False)
    outputs={}
    for key,r in episodes.items():
        row=evaluate_episode(r,marks,span,context,p)['outcomes']
        outputs[key]={h:{k:v for k,v in x.items() if k in {'status','reason','entry','exit','maturity','gross','relative'}} for h,x in row.items()}
    return outputs,receipts


def estimate_all(pk,labels,p,old,detail=False):
    return {str(h):estimate(pk,labels,h,p,old['kernel_bandwidth'],detail=detail)
            for h in (p['primary_horizon'],p['secondary_horizon'])}


def forecasting(app,root,p,old,inputs):
    start=perf_counter()
    formed=check(root,'formation',inputs)
    found=load(root/'formation.json'); packages=found['queries']; verify_roster(packages,p)
    runtime_policy={**old,'horizons':[p['primary_horizon'],p['secondary_horizon']]}
    predictions=[]; reads=[]; labels={}
    batch=p['donor_query_batch_size']
    query_keys={q['query']['key'] for q in packages}
    for offset in range(0,len(packages),batch):
        group=packages[offset:offset+batch]
        needed={r['key']:r for pk in group for arm in ARMS for r in pk[arm] if r['key'] not in labels}
        if needed.keys() & query_keys:
            raise ValueError('Sealed query outcomes cannot enter donor loading')
        if needed:
            drawn,receipt=load_labels(app,needed,runtime_policy)
            labels.update(drawn)
            reads.append(receipt)
        predictions.extend({'query':pk['query'],'estimates':estimate_all(pk,labels,p,old)} for pk in group)
    return seal(root,'forecasts',{'queries':predictions,'donor_reads':reads,'unique_donor_episodes':len(labels),
          'query_keys_loaded':0,'runtime_s':round(perf_counter()-start,3),'peak_rss_bytes':peak_rss_bytes()},
          {**inputs,'formation_seal':formed['sha256']})


def scoring(app,root,p,old,inputs):
    start=perf_counter(); formed=check(root,'formation',inputs)
    frozen=check(root,'forecasts',{**inputs,'formation_seal':formed['sha256']})
    selection=load(root/'formation.json')['queries']; verify_roster(selection,p)
    forecasts=load(root/'forecasts.json')
    selected=[r['query'] for r in selection]
    if forecasts['query_keys_loaded']!=0 or selected!=[r['query'] for r in forecasts['queries']]:
        raise ValueError('The forecast seal does not cover the registered query sample')
    runtime_policy={**old,'horizons':[p['primary_horizon'],p['secondary_horizon']]}
    labels,read=load_labels(app,{r['key']:r for r in selected},runtime_policy)
    out=evaluate_scores(forecasts['queries'],labels,p)
    out.update(query_outcomes=labels,query_reads=read,locked_historical_outcome_rows_read=0,
               runtime_s=round(perf_counter()-start,3),peak_rss_bytes=peak_rss_bytes())
    return seal(root,'scores',out,{**inputs,'forecast_seal':frozen['sha256']})


def current_reports(app,root,prior,p,old,inputs):
    from alpha_engine.features.analogue_forecast_report import render

    start=perf_counter()
    formed=check(root,'formation',inputs)
    frozen=check(root,'forecasts',{**inputs,'formation_seal':formed['sha256']})
    check(root,'scores',{**inputs,'forecast_seal':frozen['sha256']})
    current=load(root/'formation.json')['current']
    results=load(prior/'verified/results.json')['results']
    runtime_policy={**old,'horizons':[p['primary_horizon'],p['secondary_horizon']]}
    # Current reports reuse already-priced Phase 16A neighbors. Only the two wider references need marks.
    estimates={}; reads=[]
    for ticker,pk in current.items():
        needed={r['key']:r for arm in ARMS[1:] for r in pk[arm]}
        labels,read=load_labels(app,needed,runtime_policy); reads.append(read)
        labels.update({r['key']:r['outcomes'] for r in results[ticker]['arms']['cross_security']})
        estimates[ticker]=estimate_all(pk,labels,p,old,detail=True)
    audit=load(root/'formation.json')['retrieval_audit']
    diag=load(root/'scores.json')
    output=render(root,prior,estimates,audit,diag,old['cost_bps'])
    save_json(root/'current-estimates.json',{'estimates':estimates,'reads':reads,'reports':output,
          'locked_historical_outcome_rows_read':0,'runtime_s':round(perf_counter()-start,3),'peak_rss_bytes':peak_rss_bytes()})
    return output


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','forecast','score','reports','business','run'))
    cli.add_argument('--settings',type=Path,default=Path('config/settings.yaml'))
    args=cli.parse_args()
    app=load_settings(args.settings); root=app.data_dir/'reports/phase16b'; prior=root.parent/'phase16a'
    guard(root)
    p,old,inputs=pins(root,prior)
    with (root/'workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out={}
        tasks=[('freeze','formation',lambda:formation(root,prior,p,old,inputs)),
               ('forecast','forecasts',lambda:forecasting(app,root,p,old,inputs)),
               ('score','scores',lambda:scoring(app,root,p,old,inputs)),
               ('reports','current-estimates',lambda:current_reports(app,root,prior,p,old,inputs))]
        for stage,file,task in tasks:
            if args.stage in (stage,'run') and not (root/(file+('-seal.json' if stage!='reports' else '.json'))).exists():
                out[stage]=task()
        if args.stage in ('business','run') and not (root/'business-coverage.json').exists():
            from alpha_engine.features.analogue_event_coverage import audit_sources
            audit=audit_sources(app)
            save_json(root/'business-coverage.json',audit)
            out['business']=str(root/'business-coverage.json')
    print(json.dumps(out,default=str,indent=2))


if __name__=='__main__':
    main()
