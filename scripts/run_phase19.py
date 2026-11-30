"""Reconstruct source-linked historical business events and seal an outcome-blind feasibility gate."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import fcntl
import json
import os

for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','POLARS_MAX_THREADS'):
    os.environ[variable]='1'

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.analogue_event_coverage import periodic_receipts
from alpha_engine.features.analogue_library import guard, sha
from alpha_engine.features.conditional_paths import save_json
from phase19_events import commercial_events, earnings_documents, guidance_and_operations, hydrate_earnings, independent_periodic_check, ownership_events, rpo_pairs, unique_events
from phase19_sources import capture, collect_notes, load, make_plan

POLICY=Path('config/phase19_event_hybrid_v1.json')


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('plan','capture','reconstruct','formation','status'))
    opts=cli.parse_args(); start=perf_counter()
    settings=load_settings(Path('config/settings.yaml')); root=settings.data_dir/'reports/phase19'; guard(root)
    p=load(POLICY); registration=load(root/'registration.json')
    if registration['policy_sha256']!=sha(POLICY) or any(sha(root.parent/k)!=v for k,v in registration['prior_sha256'].items()):
        raise ValueError('Phase 19 frozen policy or earlier outputs changed')
    if p['outcome_boundary_exclusive']!='2023-01-01':
        raise ValueError('The research outcome boundary remains exclusive')
    with (root/'workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if opts.stage=='plan':
            if (root/'plan.json').exists():
                raise ValueError('The acquisition plan is already frozen')
            notes,pins=collect_notes(settings.data_dir)
            save_json(root/'rpo-native-facts.json',notes)
            rpo,checks=rpo_pairs(settings,notes,p,reconcile_minutes=False)
            save_json(root/'rpo-comparisons.json',rpo)
            local,missing=earnings_documents(settings)
            out=make_plan(settings,p,local,rpo)
            out.update(notes_sources=pins,rpo_audit=checks,prior_local_exhibits=len(local),
                       prior_exhibit_reasons=dict(missing),rpo_comparisons_sha256=sha(root/'rpo-comparisons.json'),
                       policy_sha256=sha(POLICY),runtime_s=round(perf_counter()-start,3),peak_rss_bytes=peak_rss_bytes())
            save_json(root/'plan.json',out)
            save_json(root/'plan-seal.json',{'plan_sha256':sha(root/'plan.json'),'prior_locked_outcomes_read':0})
            out={k:v for k,v in out.items() if k!='requests'}|{'planned_requests':len(out['requests'])}
        elif opts.stage=='capture':
            if (root/'capture.json').exists():
                raise ValueError('The bounded capture already has a final receipt')
            plan=load(root/'plan.json'); seal=load(root/'plan-seal.json')
            if sha(root/'plan.json')!=seal['plan_sha256'] or plan['policy_sha256']!=sha(POLICY):
                raise ValueError('Acquisition plan changed')
            out=capture(root,plan,p,settings)
            save_json(root/'capture.json',out)
            out={k:v for k,v in out.items() if k!='rows'}|{'retained_rows':len(out['rows'])}
        elif opts.stage=='reconstruct':
            plan=load(root/'plan.json')
            if (sha(root/'plan.json')!=load(root/'plan-seal.json')['plan_sha256'] or
                plan['rpo_comparisons_sha256']!=sha(root/'rpo-comparisons.json')):
                raise ValueError('Sealed native comparisons changed')
            local,missing=earnings_documents(settings)
            collected=load(root/'capture.json')
            attempted={r['url'] for r in collected['rows']}
            collected['rows'].extend({**r,'status':'unattempted_after_bounded_stop'} for r in plan['requests'] if r['url'] not in attempted)
            combined,rejects=hydrate_earnings(root,local,collected)
            rows,count=guidance_and_operations(combined)
            native=root/'rpo-native-facts.json'
            periodic=periodic_receipts(settings.data_dir)
            rpo,reconciliation=rpo_pairs(settings,load(native),p,periodic=periodic)
            save_json(root/'rpo-reconciled-comparisons.json',rpo)
            rows.extend(rpo)
            rows.extend(rejects)
            rows.extend(commercial_events(root,collected))
            rows.extend(ownership_events(settings,root,collected))
            rows=unique_events(rows)
            save_json(root/'reconstructed-events.json',rows)
            out={**count,'events_and_rejections':len(rows),'historical_forward_rows_read':0,'event_sha256':sha(root/'reconstructed-events.json'),
                 'rpo_source_clock_reconciliation':reconciliation,'rpo_native_facts_sha256':sha(native),
                 'independent_periodic_original_sample':independent_periodic_check(root,collected,rpo,periodic,
                         p['acquisition']['periodic_verification_pairs_total']*2,p['sample_seed']),
                 'runtime_s':round(perf_counter()-start,3),'peak_rss_bytes':peak_rss_bytes()}
            save_json(root/'reconstruction.json',out)
        elif opts.stage=='formation':
            from phase19_formation import form

            cases=load(root/'reconstruction.json')
            if cases['event_sha256']!=sha(root/'reconstructed-events.json'):
                raise ValueError('Reconstruction receipt changed')
            out=form(settings,root,p,load(root/'reconstructed-events.json'))
        else:
            out=load(root/'gate.json')
    print(json.dumps(out,default=str,indent=2))


if __name__=='__main__':
    main()
