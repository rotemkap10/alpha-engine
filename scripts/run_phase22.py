"""Refresh the prospective learning dataset from verified local inputs."""
from argparse import ArgumentParser
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo
import fcntl
import json
import os
import shutil

if __name__=='__main__':
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','POLARS_MAX_THREADS'):
        os.environ[name]='1'

import exchange_calendars

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.disclosures import continuous_learning as learning, daily_operations as ops, learning_store as store, prospective_hybrid
from alpha_engine.disclosures import prospective_references
from alpha_engine.disclosures.business_research import settle_business
from alpha_engine.disclosures.context import clock
from alpha_engine.disclosures.journal import Journal, digest
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.insider.operations import publish
from run_phase15b import observe

EVIDENCE=Path('config/phase18_company_evidence.json')
FORECASTING_METHODS=('revenue-growth and GAAP operating-margin persistence',
                     'historical analogue distributions as descriptive context',
                     'deterministic triage and optional isolated pre-entry manual judgments')
COUNTERS=('event_features','price_labels','business_outcomes','business_revisions')


def counts(db):
    return {table:db.execute(f'SELECT count(*) FROM {table}').fetchone()[0] for table in COUNTERS}


def rows(db,query,*params):
    result=db.execute(query,list(params))
    names=[col[0] for col in result.description]
    return [dict(zip(names,row)) for row in result.fetchall()]


def summary(db,p,p20,as_of,report,persisted,stats,checked,new,root):
    events=rows(db,'SELECT * FROM prospective_learning_v1')
    ready=learning.readiness(events,p,exchange_calendars.get_calendar('XNYS'),as_of)
    labels=rows(db,'SELECT event_id,horizon,status FROM price_labels')
    resolved={(r['event_id'],r['horizon']) for r in labels}
    waiting={}
    for r in events:
        for h in json.loads(r['windows']):
            h=int(h)
            if (r['event_id'],h) not in resolved:
                waiting[h]=waiting.get(h,0)+1
    business=dict(db.execute('SELECT status, count(*) FROM business_outcomes GROUP BY status').fetchall())
    n_forecasts=db.execute('SELECT count(*) FROM business_forecasts').fetchone()[0]
    registry=sorted(path.stem for path in (root/'models').glob('*.json') if path.name!='registry.json')
    return {**ready,**persisted,'status':'complete','as_of':as_of.isoformat(),
            'policy_sha256':digest(p),'phase20_policy_sha256':digest(p20),
            'new_registrations':new['event_features'],'new_financial_outcomes':new['price_labels'],
            'new_business_resolutions':new['business_outcomes'],'new_business_revisions':new['business_revisions'],
            'awaiting_any_price_outcome':len({r['event_id'] for r in events if any((r['event_id'],int(h)) not in resolved
                                           for h in json.loads(r['windows']))}),
            'awaiting_by_horizon':{h:waiting.get(h,0) for h in (5,10,20,40)},
            'label_statuses':dict(Counter(r['status'] for r in labels)),
            'excluded_candidates_retained':db.execute('SELECT count(*) FROM excluded_intake').fetchone()[0],
            'business_forecasts':n_forecasts,'business_resolution_statuses':business,'business_pending':n_forecasts-sum(business.values()),
            'business_revisions':stats['business_revisions'],
            'legacy_phase20_registrations':checked['registered']-len(events),
            'manual_paired_pre_entry':checked['pre_entry_all_three_reviewed'],
            'arm_decisions_and_quality':checked['quality_and_decisions_by_arm'],
            'arm_descriptive_performance':checked['horizons'],
            'active_methods':FORECASTING_METHODS,'shadow_candidate_models':registry,
            'training_status':'awaiting_separate_approval' if ready['readiness_passed'] else 'blocked_by_readiness',
            'report':str(report/'latest.md'),'provider_requests':0,'paid_llm_calls':0,'additional_usd':0,
            'historical_holdout_outcome_reads':0,'orders':0,'paper_selections':0}


def section(r):
    def fraction(value):
        return 'unavailable' if value is None else f'{value:.1%}'

    lines=['## Prospective learning','',
           f"Learning check {clock(r['as_of']).astimezone(ZoneInfo('Asia/Jerusalem')):%Y-%m-%d %H:%M Israel time}.", '',
           f"- New registered events {r['new_registrations']}. Events awaiting an outcome {r['awaiting_any_price_outcome']}. "
           f"New financial outcomes {r['new_financial_outcomes']}. New business forecast resolutions {r['new_business_resolutions']}.",
           f"- Usable training examples {r['usable_training_examples']}. Feature completeness {fraction(r['features_complete_among_mature'])}. "
           f"Outcome completeness {fraction(r['outcomes_complete_among_mature'])}.",
           f"- Pending business forecasts {r['business_pending']}. Excluded candidates retained {r['excluded_candidates_retained']}.",
           f"- Cases with a pre-entry review from all three arms {r['manual_paired_pre_entry']}. "
           f"Mature observed paired cases at 20 sessions {r['arm_descriptive_performance']['20']['paired_mature_observed']}.",
           f"- Current readiness blockers · {', '.join(k.replace('_',' ') for k in r['blockers']) or 'none'}.",
           f"- Active methods · {', '.join(r['active_methods'])}.",
           f"- Shadow candidate model versions · {', '.join(r['shadow_candidate_models']) or 'none'}."]
    if refs:=r.get('phase23_references'):
        primary=refs['horizons'].get('20') or refs['horizons'][20]
        lines.append(f"- Phase 23 references · {refs['enrolled_events']} eligible events, "
                     f"{primary['arm_0_canonical_capital_constrained']['observed']} observed Arm 0 slots, "
                     f"{primary['matched_control_pairs_observed']} observed control pairs. "
                     "Random references use the same coverage as each arm’s pre-entry reviews.")
    for arm,items in r['arm_descriptive_performance']['20']['descriptive_by_manual_decision'].items():
        for decision,values in items.items():
            if values['observations']:
                net=values['mean_benchmark_relative_net']['75']['IWM']
                lines.append(f"- {arm.capitalize()} {decision.replace('_',' ')} · {values['observations']} cases, "
                             f"{net:+.2%} mean 20-session IWM excess after 75 bp. Descriptive.")
    lines.extend(['', f"[Learning report and arm results]({r['report']})", ''])
    return lines


def render(r):
    lines=['# Alpha Engine continuous learning', '', f"Verified local inputs through {r['as_of']}.",'',*section(r)[:-2],
           '## Isolated research arms','',
           'Pre-entry triage and manual decision counts are separate. Realized returns are descriptive.', '']
    for arm,a in r['arm_decisions_and_quality'].items():
        lines.append(f"- {arm.capitalize()} · local triage {a['local_triage'] or 'none'}, manual decisions {a['manual'] or 'none'}, "
                     f"source quality {a['source_quality'] or 'unreviewed'}, decision quality {a['decision_quality'] or 'unreviewed'}.")
    for h,details in r['arm_descriptive_performance'].items():
        lines.extend(['', f'### {h}-session descriptive results','', f"Paired mature and observed {details['paired_mature_observed']}."])
        for arm,decisions in details['descriptive_by_manual_decision'].items():
            for decision,row in decisions.items():
                if row['observations']:
                    lines.append(f"- {arm.capitalize()} {decision} · {row['observations']} cases. "
                                 f"Mean net excess returns by cost in basis points {row['mean_benchmark_relative_net']}.")
    lines.extend(['','## Dataset and gate','',f"- Dataset SHA-256 `{r['dataset_sha256']}`.",
                  f"- Label status {r['label_statuses'] or 'no financial outcomes'}. Awaiting by horizon {r['awaiting_by_horizon']}.",
                  f"- Mature primary windows {r['mature_windows']}. Observed primary labels {r['observed_primary']}. "
                  f"Censored primary labels {r['censored_primary']}. Effective information proxy {r['effective_information_proxy']:.2f}.",
                  f"- Training gate {r['training_status'].replace('_',' ')}. Provider requests 0. Paid AI calls 0. Additional cost $0.",''])
    return '\n'.join(lines)


def update(app,p,root,report):
    timer=perf_counter(); as_of=datetime.now(UTC)
    p20=prospective_hybrid.load_policy(app.data_dir)
    p23=prospective_references.policy()
    observe(app,as_of,cohort_name=p20['version'],prospective_policy=p20,learning_policy=p)
    with Journal(app.data_dir/'event_intelligence/phase14') as ledger:
        with Store(app.data_dir,app.batch_size,resources=app.storage,read_only=True) as financial:
            if {r['forecast_key'] for r in ledger.values('business_forecast')}-{r['forecast_key'] for r in ledger.values('business_actual')}:
                settle_business(ledger,financial,as_of,ops.load(EVIDENCE))
            revision_receipts=store.revision_receipts(ledger,financial,as_of)
        controls_resolved=prospective_references.settle_controls(ledger,app,p23,as_of)
        references=prospective_references.evaluate(ledger,p23)
        evaluation=prospective_hybrid.evaluation(ledger,p20)
        with store.connect(root/'prospective.duckdb') as db:
            db.execute(store.SCHEMA)
            before=counts(db)
            incremental_rows=store.sync(db,ledger.rows,p)
            after=counts(db)
            dataset=store.export(db,root)
            payload=summary(db,p,p20,datetime.now(UTC),report,dataset,after,evaluation,
                            {k:after[k]-before[k] for k in before},root)
        payload.update(journal_head=ledger.rows[-1]['digest'] if ledger.rows else None,journal_rows=len(ledger.rows),
                       incrementally_projected_rows=incremental_rows,revision_receipts_appended=revision_receipts,
                       phase23_references=references,new_phase23_control_labels=controls_resolved)
    models=root/'models'; model_index=models/'registry.json'
    if not model_index.exists():
        save_json(model_index,{'registry_schema':'phase22-model-registry-v1','shadow_only':True,'candidates':[]})
    report.mkdir(parents=True,exist_ok=True)
    payload.update(runtime_seconds=round(perf_counter()-timer,3),peak_rss_bytes=peak_rss_bytes(),
                   filesystem_free_bytes=shutil.disk_usage(root).free)
    save_json(report/'latest.json',payload)
    publish(report/'latest.md',render(payload))
    return payload


def train(app,p,root,report,approval_path):
    from alpha_engine.disclosures.learning_train import authorize, compare

    previous=ops.load(report/'latest.json')
    if not previous['readiness_passed']:
        authorize(None,p,previous,previous['dataset_sha256'])
    # Refresh first so approvals can never be used for changed data.
    current=update(app,p,root,report)
    approval=ops.load(approval_path) if approval_path else None
    authorize(approval,p,current,current['dataset_sha256'])
    metadata={'policy_sha256':digest(p),'dataset_sha256':current['dataset_sha256'],
              'journal_head':current['journal_head'],'protocol_id':p['training_protocol']['id'],
              'approval_sha256':digest(approval)}
    version='shadow-ridge-'+digest({k:v for k,v in metadata.items() if k!='journal_head'})[:16]
    registry=root/'models'; dest=registry/f'{version}.json'
    reused=dest.exists()
    if not reused:
        with store.connect(root/'prospective.duckdb',read_only=True) as db:
            cases=rows(db,'''SELECT * FROM prospective_learning_v1 WHERE feature_complete AND target IS NOT NULL
                            AND label_available_at<=? ORDER BY forecast_at,event_id''',current['as_of'])
        if len(cases)!=current['usable_training_examples']:
            raise ValueError('The approved mature training sample changed')
        candidate=compare(cases,p,exchange_calendars.get_calendar('XNYS'))
        save_json(dest,{'version':version,'fitted_at':datetime.now(UTC),**metadata,**candidate,
                        'training_rows':len(cases),'shadow_only':True,'automatic_promotion':False})
    save_json(registry/'registry.json',{'registry_schema':'phase22-model-registry-v1','shadow_only':True,
              'candidates':sorted(f.stem for f in registry.glob('shadow-*.json'))})
    return {'status':'already_in_shadow_registry' if reused else 'shadow_candidate_registered',
            'version':version,'path':str(dest)}


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('sync','status','train'))
    cli.add_argument('--approval',type=Path)
    args=cli.parse_args()
    ops.enforce_collected_only()
    app=load_settings(Path('config/settings.yaml'))
    root=app.data_dir/'event_intelligence/learning'; report=app.data_dir/'reports/phase22'
    if args.action=='status':
        latest=report/'latest.json'
        result=ops.load(latest) if latest.exists() else {'status':'no_verified_learning_run'}
    elif not ops.ensure_disk(app.data_dir):
        cli.exit(2,'Phase 22 requires 20 GiB free disk plus the bounded scratch allowance.\n')
    else:
        root.mkdir(parents=True,exist_ok=True)
        with (root/'learning.lock').open('a') as fp:
            try:
                fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                cli.exit(2,'Another Phase 22 writer holds the learning lock.\n')
            p=learning.policy()
            if args.action=='sync':
                result=update(app,p,root,report)
            elif not (report/'latest.json').exists():
                cli.exit(2,'Prospective readiness has not been evaluated.\n')
            else:
                try:
                    result=train(app,p,root,report,args.approval)
                except ValueError as exc:
                    cli.exit(2,f'{exc}\n')
    print(json.dumps(result,indent=2,default=str))


if __name__=='__main__':
    main()
