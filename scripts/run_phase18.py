"""Run the integrated research workflow or update the six Phase 15B company dossiers."""
from argparse import ArgumentParser
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from time import perf_counter
import fcntl
import json
import os
import subprocess
import sys

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','POLARS_MAX_THREADS'):
    os.environ[name]='1'

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.normalization import materialize
from alpha_engine.data.storage import Store
from alpha_engine.disclosures.business_research import outlook, register_business, reported_after, reviewed_sources, settle_business
from alpha_engine.disclosures.business_state import dated_balance_pair
from alpha_engine.disclosures import business_state, evidence_completion
from alpha_engine.disclosures.context import Context, clock
from alpha_engine.disclosures import continuous_learning, daily_operations
from alpha_engine.disclosures.integrated_report import build_packet
from alpha_engine.disclosures.journal import Journal, digest
from alpha_engine.disclosures.multi_capture import acquire
from alpha_engine.disclosures.multi_workflow import run
from alpha_engine.disclosures import prospective_hybrid, prospective_references
from alpha_engine.disclosures.semantic import import_response
from alpha_engine.disclosures.valuation import value_company
from alpha_engine.features.analogue_library import guard, sha
from alpha_engine.features.analogue_report import fmt
from alpha_engine.features.conditional_paths import save_json
from run_phase15b import market_snapshot, observe
from run_phase18_fundamentals import POLICY

OBSERVATION='phase18-daily-observation-v1'


def load(path):
    return json.loads(path.read_text())


def command(args):
    try:
        process=subprocess.run(args,capture_output=True,text=True,timeout=240)
    except subprocess.TimeoutExpired:
        return {'status':'refresh_process_failed_timeout','exit_code':124}
    if process.returncode:
        # Child output can contain provider diagnostics. Persist only status and the command's stage.
        return {'status':'refresh_process_failed','exit_code':process.returncode}
    try:
        return json.loads(process.stdout)
    except json.JSONDecodeError:
        return {'status':'completed_process_output_not_json','exit_code':0}


def financial_refresh(app,settings,tickers,ciks,cutoff):
    common=['--config',str(settings),'--symbols',','.join(tickers),'--request-limit',str(len(tickers)+2),
            '--start',str(cutoff.date()-timedelta(days=1100)),'--end',str(cutoff.date()+timedelta(days=1)),
            '--refresh','--memory-mib','512','--threads','1']
    executable=str(Path(sys.executable).with_name('alpha-engine'))
    stages={name:command([executable,name,*common]) for name in ('ingest-filings','ingest-fundamentals')}
    if not any(str(s.get('status','')).startswith('refresh_process_failed') for s in stages.values()):
        with Store(app.data_dir,app.batch_size,resources=app.storage) as db:
            materialize(db,ciks)
        stages['normalized_target_issuers']=len(ciks)
    return stages


def local_refresh_plan(app,records,cutoff):
    from alpha_engine.disclosures.economic_intelligence import assess_business

    planned={}
    if records:
        with Context(app,cutoff) as ctx:
            for event in records[:5]:
                statement,proof=ctx.complete_statement(event,ctx.business_statement(event['cik']))
                business=assess_business(event,ctx.finance(event['cik']),cutoff)
                trajectory=business_state.freeze_state(statement,event,business,cutoff)
                planned[event['ticker']]=evidence_completion.plan(trajectory,proof,business,cutoff)
    return planned


def selections(app,args,now,journal):
    prior=app.data_dir/'reports'; root=app.data_dir/'event_intelligence/phase15'
    if args.mode=='demo':
        records=load(prior/'phase15b/registration.json')['records']
        return records,{'status':'frozen_six_candidate_review','new_provider_requests':0}
    status={}
    if args.operation_state:
        resume=load(args.operation_state) if args.operation_state.exists() else {}
        if args.collected_only:
            status['market']={'status':'retained_sources_only'}
        else:
            status['market']=resume.get('market') or command([sys.executable,'scripts/run_phase6b_daily.py','recover','--limit','1'])
        now=datetime.now(UTC)
        market=daily_operations.market_readiness(app.data_dir,now)
        status['market_readiness']=market
        expected_market=getattr(args,'expected_market_session',None)
        if expected_market is not None and market['target']!=str(expected_market):
            return [],{**status,'operation_blocked':'market_session_changed_during_run'}
        if not market['ready']:
            return [],{**status,'operation_blocked':'stale_or_incomplete_market'}
        sec_day=str(daily_operations.sec_session(now))
        expected_sec=getattr(args,'expected_sec_day',None)
        if expected_sec is not None and sec_day!=str(expected_sec):
            return [],{**status,'operation_blocked':'sec_filing_day_changed_during_run'}
        saved=resume.get('capture')
        if saved and (resume.get('session'),resume.get('sec_day'),resume.get('collected_only'))==(
                     market['target'],sec_day,args.collected_only) and Path(saved).is_file():
            receipt=Path(saved)
        else:
            receipt=acquire(app,root,days=1,limit=args.sec_limit,mode='prospective',
                            network=not args.collected_only,retained_master=True)
        inspected=load(receipt)
        status['sec_http']=inspected['http']
        status['sec_scope']={'expected_day':sec_day,'indexes':inspected['indexes'],'stop_reason':inspected['stop_reason'],
                             'errors':inspected['errors'],'sources_for_business_filings':sum(bool(r['sources']) for r in inspected['rows'])}
        if inspected['stop_reason'] or not any(x['day']==sec_day and x.get('source') for x in inspected['indexes']):
            return [],{**status,'operation_blocked':'sec_index_unavailable_or_provider_stopped','capture':str(receipt)}
        save_json(args.operation_state,{'capture':str(receipt),'session':market['target'],'sec_day':sec_day,
                                         'collected_only':args.collected_only,'market':status['market']})
    elif args.offline:
        receipt=args.capture
        if receipt is None:
            raise ValueError('Supply a retained Phase 15 capture for offline daily replay')
        status['market']={'status':'retained_sources_only'}
    else:
        status['market']=command([sys.executable,'scripts/run_phase6b_daily.py','recover','--limit','1'])
        receipt=acquire(app,root,days=1,limit=args.sec_limit,mode='prospective',network=True)
    found=run(app,root,receipt,packets=not (args.offline or args.operation_state),retain_changed_only=bool(args.operation_state))
    data=load(found); selected={}
    for r in data['primary']:
        ticker=r.get('identity',{}).get('ticker')
        if ticker and r['identity'].get('status')=='eligible_identity' and r['research_decision']=='shortlisted':
            selected.setdefault(ticker,{**r,'ticker':ticker})
        if len(selected)==5:
            break
    status.update(discovery_report=str(found),discovered_shortlist=len(selected),discovery_mode=data['mode'],sec_http=load(receipt)['http'])
    return list(selected.values()),status


def summarize_price(m,q):
    vol=m.get('daily_volatility_20_annualized'); dd=m.get('drawdown_from_252_session_high'); latest=m.get('latest_close')
    vwap=m.get('latest_vwap_context') or (q.get('current',{}).get('vwap_diagnostic') if q else None) or {}
    recent=m.get('recent_returns',{}); ret=recent.get('20') or recent.get('20_session') or {}
    reaction=m.get('first_full_session_after_acceptance_reaction') or {}
    common=f'Last retained close {f"${latest:.2f}" if latest is not None else "unavailable"} on {m.get("latest_session","unknown")}. Annualized 20-session volatility {fmt(vol)}. Drawdown from trailing high {fmt(dd)}.'
    if ret:
        common+=f' 20-session price return {fmt(ret.get("asset"))}, {fmt(ret.get("asset_minus_iwm"),"pp")} vs IWM.'
    if reaction:
        common+=f' First full session after acceptance price return {fmt(reaction.get("asset"))}, {fmt(reaction.get("asset_minus_iwm"),"pp")} vs IWM.'
    if vwap.get('close_minus_vwap_fraction') is not None:
        common+=f' Last aligned close versus VWAP {fmt(vwap["close_minus_vwap_fraction"])} on {vwap.get("session","unknown")}, diagnostic only.'
    if q:
        arm=q['distributions']['cross_security']['20']; v=arm.get('relative',{}); interval=(arm.get('relative_mean_uncertainty') or {}).get('q025_q975_of_mean')
        common+=f' Cross-security analogue sample at 20 sessions {arm["observed"]}; observed IWM-relative median {fmt(v.get("median"),"pp")}.'
        if interval:
            common+=f' Dependence sensitivity for the historical mean {fmt(interval[0],"pp")} to {fmt(interval[1],"pp")}.'
    return common


def build(app,args,records,status,root,config,hybrid_policy=None):
    now=datetime.now(UTC); prior=root.parent; journal_path=app.data_dir/'event_intelligence/phase14'
    p=load(POLICY); found=load(root/'results.json')
    if found['post_boundary_targets_read'] or found['stock_return_outcomes_read'] or found['audit_sha256']!=sha(root/'audit.json'):
        raise ValueError('The business study evidence lost its historical integrity')
    if args.mode=='daily' and not (args.offline or args.collected_only):
        with Journal(journal_path) as j:
            settled={x['forecast_key'] for x in j.values('business_actual')}
            overdue=[r for r in j.values('business_forecast') if r['forecast_key'] not in settled and
                     now-clock(r['recorded_at'])>=timedelta(days=60)]
        planned=local_refresh_plan(app,records,now)
        status['local_evidence_refresh_plan']=planned
        need_refresh=[r for r in records if planned.get(r['ticker'],{}).get('targeted_request_urls')][:2]
        targets={r['ticker']:r['cik'] for r in need_refresh+overdue}
        selected=list(targets)[:5]
        if selected:
            status['targeted_financial_refresh']=financial_refresh(app,args.settings,selected,[targets[t] for t in selected],now)
        now=datetime.now(UTC)
    directory=root/'dossiers'/('six-companies' if args.mode=='demo' else now.strftime('%Y%m%dT%H%M%S%fZ') if args.operation_state
                               else now.strftime('%Y%m%dT%H%M%SZ'))
    directory.mkdir(parents=True,exist_ok=True)
    quantitative=load(prior/'phase16a/verified/results.json')['results'] if args.mode=='demo' else {}
    packed=[]; detail_records={}; observations=0; forecasts=0; actuals=0
    eligible_live=args.mode=='daily' and not args.offline and status.get('discovery_mode')=='prospective'
    prospective=[]; excluded={}
    learning=continuous_learning.policy() if hybrid_policy and eligible_live else None
    references=prospective_references.policy() if hybrid_policy and eligible_live else None
    with Context(app,now) as ctx, Journal(journal_path) as journal:
        if hybrid_policy:
            all_candidates=load(Path(status['discovery_report']))['candidates']
            previous_forecasts=len(journal.values('business_forecast'))
            prospective,observations,excluded=prospective_hybrid.register_daily(journal,ctx,all_candidates,hybrid_policy,config,
                lambda event,c: outlook(ctx.db,event['cik'],now,c,p,root,found),None,preview=not eligible_live,learning=learning,
                references=references,control_scope=status.get('sec_scope'))
            forecasts+=len(journal.values('business_forecast'))-previous_forecasts
        views={r['event_id']:r.get('arm_views') for r in prospective}
        for event in records:
            ticker=event['ticker']; identity=ctx.identity(event['cik'],[ticker]); c=config.get(ticker,{})
            accepted=clock(event['acceptance_at']); day=accepted.astimezone(UTC).date()
            earlier=datetime.combine(day,time.min,UTC)
            estimate=outlook(ctx.db,event['cik'],now,c,p,root,found)
            old=outlook(ctx.db,event['cik'],earlier,c,p,root,found,reconstruction=True)
            market=market_snapshot(ctx,identity,accepted) if identity.get('security_id') else {}
            if not market.get('latest_close') and args.mode=='demo':
                market=event['latest_descriptive_market']
            finance=ctx.finance(event['cik'])
            observed=finance.get('usd',{}); values=dict(c)
            if 'observed' not in values:
                _, compatible_balance=dated_balance_pair(finance,now)
                values['observed']={'trailing_revenue_b':observed['ttm_revenue']/1e9 if observed.get('ttm_revenue') else None,
                   'trailing_operating_income_b':observed['ttm_operating_income']/1e9 if observed.get('ttm_operating_income') is not None else None,
                   'cash_b':observed['cash']/1e9 if compatible_balance and observed.get('cash') is not None else None,
                   'debt_b':observed['debt']/1e9 if compatible_balance and observed.get('debt') is not None else None}
            if market.get('latest_close'):
                valuation=value_company(market['latest_close'],values)
            else:
                valuation={'data_context':'Latest compatible price is unavailable.'}
            q=quantitative.get(ticker); linked=None
            if q and args.mode=='demo':
                linked=str(prior/'phase16b/reports'/f'{ticker}.html')
            evidence_now=reported_after(ctx.db,event['cik'],old,now,c)
            details={'forecast':estimate,'pre_disclosure':old,'subsequently_reported_business':evidence_now,
                     'external':reviewed_sources(c,now),'valuation':valuation,
                     'quant_summary':summarize_price(market,q),'financial_context':finance,'market':market}
            view=views.get(event['event_id'])
            if view:
                details['economic_assessment']=view['business'].get('economic_assessment')
                details['economic_expectations']=view['hybrid'].get('economic_expectations')
                relevant=view['quantitative']['market']['archived_analogues'].get('horizons',{}).get('20',{})
                if relevant:
                    median=(relevant.get('iwm_relative_price_distribution') or {}).get('median')
                    details['quant_summary']+=f" Archived 20-session Phase 20 reference. {relevant['observed']} observed episodes, IWM-relative median {fmt(median)}."
            packet=build_packet(event,details,c,prior,linked)
            target=directory/f'{ticker}.md'; target.write_text(packet)
            packed.append(packet); detail_records[ticker]=details
            if args.mode=='demo' and identity.get('status')=='eligible_identity':
                forecasts+=register_business(journal,event,estimate,now)
        if args.mode=='demo' or eligible_live:
            actuals=settle_business(journal,ctx.db,now,config)
    page=directory/'Alpha Engine - Integrated Company Research Packets.md'
    if args.operation_state:
        page.write_text('# Alpha Engine integrated company research packets\n\n'+
                        '\n'.join(f'- [{r["ticker"]} dossier]({r["ticker"]}.md)' for r in records)+'\n')
    else:
        page.write_text('# Alpha Engine integrated company research packets\n\n'+'\n\n---\n\n'.join(packed))
    (directory/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Alpha Engine research</title><h1>Integrated investment research</h1><ul>'+
          ''.join(f'<li><a href="{r["ticker"]}.md">{r["ticker"]} research packet</a></li>' for r in records)+
          f'</ul><p><a href="{page.name}">Combined manual AI packets</a></p>')
    save_json(directory/'data.json',detail_records)
    result={**status,'mode':args.mode,'as_of':now,'dossiers':list(detail_records),'combined_packets':str(page),'index':str(directory/'index.html'),
            'new_forward_business_forecasts':forecasts,'business_actuals_settled':actuals,'new_stock_observation_registrations':observations,
            'historical_outcome_holdout_reads':0,'paper_selections':0,'orders':0,'paid_llm_calls':0,'financial_cost_usd':0}
    if eligible_live:
        result['stock_observation_updates']=observe(app,now,cohort_name=OBSERVATION)
        result['original_six_observation_updates']=observe(app,now)
        if hybrid_policy:
            result['phase20_price_observation_updates']=observe(app,datetime.now(UTC),cohort_name=hybrid_policy['version'],
                                                              prospective_policy=hybrid_policy,learning_policy=learning)
    if hybrid_policy:
        with Journal(journal_path) as journal:
            snapshot=prospective_hybrid.evaluation(journal,hybrid_policy)
        report=prospective_hybrid.render(directory,prospective,snapshot,hybrid_policy)
        result['phase20']={'report':str(report),'evaluation':str(directory/'phase20-evaluation.json'),
                          'discovery_rows':len(prospective),'new_registrations':observations,'cohort_total':snapshot['registered'],
                          'exclusions':excluded,'offline_preview':not eligible_live}
    return directory,result


def phase20_protocol(data):
    p=prospective_hybrid.load_policy(data)
    root=data/'reports/phase20'; guard(root)
    receipt=root/'registration.json'
    recorded={'policy_sha256':digest(p),'activated_at':p['activated_at'],'predecessor_file_sha256':p['prior_pins'],
              'model_training_authorized':False,'historical_outcome_access_authorized':False}
    if not receipt.exists():
        save_json(receipt,recorded)
    elif load(receipt)!=recorded:
        raise ValueError('The registered Phase 20 protocol or predecessor pins changed')
    return p,root


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('demo','daily','phase20-status'))
    cli.add_argument('--settings',type=Path,default=Path('config/settings.yaml'))
    cli.add_argument('--evidence',type=Path,default=Path('config/phase18_company_evidence.json'))
    cli.add_argument('--offline',action='store_true'); cli.add_argument('--capture',type=Path)
    cli.add_argument('--operation-state',type=Path,help='Use the guarded operational daily entry point')
    cli.add_argument('--collected-only',action='store_true',help='Consume verified live local receipts without network or subprocesses')
    cli.add_argument('--sec-limit',type=int,choices=range(0,25),default=12)
    cli.add_argument('--expected-market-session',type=date.fromisoformat)
    cli.add_argument('--expected-sec-day',type=date.fromisoformat)
    cli.add_argument('--review',nargs=2,metavar=('PACKET_KEY','RESPONSE_JSON'),action='append',default=[])
    cli.add_argument('--phase20-review',type=Path,action='append',default=[],metavar='RESPONSE_JSON')
    cli.add_argument('--phase20-quality',type=Path,action='append',default=[],metavar='QUALITY_JSON')
    args=cli.parse_args()
    if args.collected_only and not args.operation_state:
        cli.error('--collected-only requires --operation-state')
    if args.operation_state and (args.mode!='daily' or args.offline or args.capture):
        cli.error('--operation-state requires daily without replay flags')
    if args.collected_only:
        daily_operations.enforce_collected_only()
    start=perf_counter(); app=load_settings(args.settings); root=app.data_dir/'reports/phase18'; guard(root)
    journal=app.data_dir/'event_intelligence/phase14'; config=load(args.evidence)
    with (root/'integrated.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reviews=[import_response(journal,key,Path(response))['review_status'] for key,response in args.review]
        hybrid=None
        if args.mode!='demo':
            hybrid,cohort_root=phase20_protocol(app.data_dir)
            with Journal(journal) as ledger:
                for path in args.phase20_review:
                    prospective_hybrid.arm_review(ledger,hybrid,load(path),datetime.now(UTC))
                for path in args.phase20_quality:
                    prospective_hybrid.arm_review(ledger,hybrid,load(path),datetime.now(UTC),quality=True)
        if args.mode=='phase20-status':
            directory=cohort_root/'status'/datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')
            with Journal(journal) as ledger:
                snapshot=prospective_hybrid.evaluation(ledger,hybrid)
            report=prospective_hybrid.render(directory,list(snapshot['registrations'].values()),snapshot,hybrid)
            result={'mode':args.mode,'phase20_report':str(report),'registered':snapshot['registered'],
                    'paired_pre_entry_reviews':snapshot['pre_entry_all_three_reviewed'],'horizons':snapshot['horizons']}
        else:
            records,status=selections(app,args,datetime.now(UTC),journal)
            if status.get('operation_blocked'):
                print(json.dumps(status,default=str,indent=2))
                return
            directory,result=build(app,args,records,status,root,config,hybrid)
        result.update(imported_review_status=reviews,runtime_s=round(perf_counter()-start,3),peak_rss_bytes=peak_rss_bytes())
        save_json(directory/'run.json',result)
    print(json.dumps(result,default=str,indent=2))


if __name__=='__main__':
    main()
