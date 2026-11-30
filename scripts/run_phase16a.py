"""Run the local historical analogue engine for a discovered candidate or validation batch."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
import fcntl
import json
import os
import re

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','POLARS_MAX_THREADS'):
    os.environ[key]='1'

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.disclosures.context import clock
from alpha_engine.disclosures.journal import Journal
from alpha_engine.features.analogue_evidence import business_context
from alpha_engine.features.analogue_library import build, chart_and_state, guard, sha
from alpha_engine.features.analogue_outcomes import score
from alpha_engine.features.analogue_search import Library
from alpha_engine.features.analogue_state import policy
from alpha_engine.features.conditional_paths import save_json


def choose(settings, event_ids):
    location=settings.data_dir/'reports/phase15b'
    if not event_ids:
        frozen=json.loads((location/'registration.json').read_bytes())
        return frozen['records'],clock(frozen['records'][0]['information_cutoff']),'phase15b_demo'
    selected=[]
    with Journal(settings.data_dir/'event_intelligence/phase14') as journal:
        for event in event_ids:
            row=journal.latest_candidate(event)
            if not row or row.get('identity',{}).get('status')!='eligible_identity' or not row.get('acceptance_at'):
                raise ValueError(f'No discovered candidate with verified current identity for {event}')
            selected.append({**row,'ticker':row['identity']['ticker']})
    if len({r['ticker'] for r in selected})!=len(selected):
        raise ValueError('Use distinct candidate securities within one report batch')
    return selected,datetime.now(UTC),'candidate_review'


def freeze(settings,root,work,p,h,event_ids=()):
    start=perf_counter(); info=build(settings,root,p,h)
    candidates,cutoff,mode=choose(settings,event_ids)
    local=chart_and_state(settings,candidates,cutoff,p)
    library=Library(root/'formation.parquet',p)
    selected={}
    for row in candidates:
        ticker=row['ticker']; packet=library.search(local[ticker]); sources=row.get('sources',row.get('source_receipts',[]))
        packet.update(event_id=row['event_id'],issuer=row['issuer'],business_families=[x['family'] for x in row.get('families',[])],
                      headline_sources=[{k:x[k] for k in ('url','sha256') if k in x} for x in sources],
                      business_thesis=row.get('thesis'),business_counter_thesis=row.get('counter_thesis'),
                      original_filing_acceptance=row.get('acceptance_at'))
        selected[ticker]=packet
    receipt={'mode':mode,'information_cutoff':cutoff,'policy_sha256':h,'formation_sha256':info['feature_library_sha256'],
             'formation_counts_and_calibration':library.pin(),'packages':selected,'historical_outcome_rows_accessed':0,
             'formation_runtime_s':round(perf_counter()-start,3),'peak_rss_bytes':peak_rss_bytes()}
    file=work/'selection.json'; save_json(file,receipt)
    save_json(work/'selection-seal.json',{'sha256':sha(file),'policy_sha256':h,'formation_sha256':info['feature_library_sha256']})
    return receipt


def evaluate(settings,root,work,p,h):
    selection=work/'selection.json'; pin=json.loads((work/'selection-seal.json').read_text()); expected=sha(root/'formation.parquet')
    frozen=json.loads(selection.read_text())
    if (sha(selection)!=pin['sha256'] or pin['policy_sha256']!=h or frozen['formation_sha256']!=expected
            or pin['formation_sha256']!=expected or frozen['historical_outcome_rows_accessed']!=0):
        raise ValueError('Outcome requests must follow an unchanged predictor-only receipt')
    start=perf_counter()
    results,reads=score(settings,frozen['packages'],p)
    labels=business_context(settings,results)
    for r in results.values():
        # Keep a single representation of the priced and censored episodes in the result.
        for k in ('same_security','cross_security','references'):
            r.pop(k,None)
    receipt={k:v for k,v in frozen.items() if k!='packages'}
    receipt.update(results=results,source_reads=reads,business_event_context=labels,selection_sha256=pin['sha256'],
                   evaluation_runtime_s=round(perf_counter()-start,3),peak_rss_bytes=peak_rss_bytes(),
                   locked_historical_outcome_rows_read=0,runtime_llm_calls=0,additional_financial_cost_usd=0,
                   trading_orders=0,paper_selections=0)
    save_json(work/'results.json',receipt)
    return receipt


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('build','freeze','evaluate','render','run'))
    cli.add_argument('--settings',type=Path,default=Path('config/settings.yaml'))
    cli.add_argument('--run-id',default='phase15b')
    cli.add_argument('--event-id',action='append',default=[],help='Omit for the frozen Phase 15B demonstration')
    args=cli.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,50}',args.run_id) or len(args.event_id)>8:
        cli.error('Use a simple run ID and at most eight candidate events')
    if args.event_id and args.run_id=='phase15b':
        cli.error('Provide a separate --run-id for new discovery events')
    app=load_settings(args.settings); p,h=policy(); root=app.data_dir/'reports/phase16a'; guard(root)
    work=root/args.run_id; work.mkdir(exist_ok=True)
    with (root/'workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.event_id and (work/'selection-seal.json').exists():
            prior=json.loads((work/'selection.json').read_text())
            if set(args.event_id)!={r['event_id'] for r in prior['packages'].values()}:
                cli.error('This run ID already belongs to another candidate batch')
        if args.stage=='build':
            out=build(app,root,p,h)
        else:
            if args.stage in ('freeze','run') and not (work/'selection-seal.json').exists():
                freeze(app,root,work,p,h,args.event_id)
            if args.stage in ('evaluate','run') and not (work/'results.json').exists():
                evaluate(app,root,work,p,h)
            if args.stage in ('render','run'):
                from alpha_engine.features.analogue_report import render_all
                start=perf_counter()
                out=render_all(app,work,p)
                out.update(render_runtime_s=round(perf_counter()-start,3),process_peak_rss_bytes=peak_rss_bytes())
            else:
                path=work/('selection.json' if args.stage=='freeze' else 'results.json')
                d=json.loads(path.read_text()); out={'receipt':str(path),'resource_peak_rss_bytes':d['peak_rss_bytes'],
                    'securities':list(d.get('results',d.get('packages',{}))),'source_reads':d.get('source_reads')}
    print(json.dumps(out,default=str,indent=2))


if __name__=='__main__':
    main()
