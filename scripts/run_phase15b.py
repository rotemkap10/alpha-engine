"""Freeze the six Phase 15 diligence observations and review mature descriptive paths."""
from argparse import ArgumentParser
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from time import perf_counter
import json

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.disclosures.context import Context, clock, paper_windows
from alpha_engine.disclosures.journal import Journal, digest
from alpha_engine.features.conditional_paths import save_json

BENCHMARKS = {'IWM':'seed-iwm','SPY':'seed-spy'}
COHORT = 'phase15b-first-review-v1'


def market_snapshot(context, identity, accepted):
    market = context.market(identity, accepted)
    if market['status']!='eligible_market':
        return market
    prices = context.series(identity['ticker'],identity['security_id'])
    iwm = context.series('IWM',BENCHMARKS['IWM'])
    vendor = market['price_vendor']
    splits = context.split_dates(identity)
    eligible = [d for d in context.days if context.calendar.session_close(d.isoformat()).to_pydatetime()<accepted]
    if len(eligible)>20:
        market['pre_acceptance_20_session'] = context.relative_dates(prices[vendor],iwm[vendor],eligible[-21],eligible[-1],splits)
    window = market['first_full_session_after_acceptance_reaction']
    if window:
        days = (window['from'],window['to'])
        market['reaction_endpoint_receipts'] = {k:[{'session':d,**data[d]} for d in days if d in data] for k,data in prices.items()}
        market['known_split_in_reaction_window'] = any(days[0]<d<=days[1] for d in splits)
    return market


def register(settings, report, now=None):
    t = now or datetime.now(UTC)
    start = perf_counter()
    root = settings.data_dir/'event_intelligence'
    with Journal(root/'phase14') as journal:
        frozen_time = clock(report['cutoff'])
        if t<=frozen_time:
            raise ValueError('Registration must follow the original filing demonstration')
        shortlist = {r['identity']['ticker']:r for r in report['candidates'] if r['research_decision']=='shortlisted'}
        if len(shortlist)!=6:
            raise ValueError('The pilot cohort requires six candidates from the supplied original capture')
        old = [r for r in journal.values('observation_registration') if r['cohort']==COHORT]
        if old:
            if {r['ticker'] for r in old}!=set(shortlist):
                raise ValueError('Existing cohort has an incomplete or unexpected membership')
            return old
        with Context(settings,t) as context:
            windows=paper_windows(context.calendar,t)
            outputs=[]
            for ticker in shortlist:
                e = shortlist[ticker]
                identity = context.identity(e['cik'],[ticker])
                if identity.get('security_id')!=e['identity']['security_id']:
                    raise ValueError('Frozen issuer identity requires reconciliation')
                accepted = clock(e['acceptance_at'])
                m = market_snapshot(context,identity,accepted)
                outputs.append({'cohort':COHORT,'event_id':e['event_id'],'ticker':ticker,'cik':e['cik'],
                                'issuer':e['issuer'],'identity':identity,'registered_at':t,
                                'information_cutoff':t,'source_demo_cutoff':frozen_time,'acceptance_at':accepted,
                                'source_accession':e['accession'],'sources':e['source_receipts'],'families':e['families'],
                                'thesis':e['thesis'],'counter_thesis':e['counter_thesis'],
                                'business_checkpoints':e['business_checkpoints'],'invalidation_conditions':e['invalidation_conditions'],
                                'status':'monitored_research_candidate','paper_approved':False,'retrospective_forecast':False,
                                'latest_descriptive_market':m,'observation_windows':windows,'benchmarks':BENCHMARKS,
                                'return_basis':'Alpaca SIP raw open-to-open descriptive price returns, with IWM primary and SPY secondary. No fills, dividends, costs, or portfolio.'})
        journal.append([('observation_registration',f'{COHORT}:{r["ticker"]}',r) for r in outputs])
        result = [r for r in journal.values('observation_registration') if r['cohort']==COHORT]
        output=settings.data_dir/'reports/phase15b'
        output.mkdir(parents=True,exist_ok=True)
        save_json(output/'registration.json',{'cohort':COHORT,'digest':digest(result),'records':result,
                  'runtime_seconds':round(perf_counter()-start,3),'peak_rss_bytes':peak_rss_bytes()})
        return result


def outstanding(registrations, existing, now,*,learning=False):
    seen = {(r.get('event_id',r['ticker']),r['horizon_sessions']) for r in existing}
    return [(r,int(h),w) for r in registrations for h,w in
            {**r['observation_windows'],**(r.get('learning_windows',{}) if learning else {})}.items()
            if (r.get('event_id',r['ticker']),int(h)) not in seen and clock(w['maturity_at'])<=now]


def observe(settings, now=None, cohort_name=COHORT,*,prospective_policy=None,learning_policy=None):
    t=now or datetime.now(UTC)
    root=settings.data_dir/'event_intelligence/phase14'
    with Journal(root) as journal:
        cohort=[r for r in journal.values('observation_registration') if r['cohort']==cohort_name]
        known=[r for r in journal.values('observation_outcome') if r['cohort']==cohort_name]
        due=outstanding(cohort,known,t,learning=bool(learning_policy))
        result={'cohort':cohort_name,'checked_at':t,'monitored':len(cohort),'due':len(due),'new_outcomes':0,
                'mark_rows_read':0,'historical_outcomes_read':0,'paper_positions_opened':0,'still_pending':0}
        if not due:
            return result
        output=[]
        with Context(settings,t) as context:
            benchmarks={}
            for event,h,w in due:
                learned=bool(learning_policy and event.get('learning_snapshot'))
                if prospective_policy:
                    from alpha_engine.disclosures.prospective_hybrid import require_observation, transaction_sensitivity

                    require_observation(event,prospective_policy,context.calendar,t)
                if learned:
                    from alpha_engine.disclosures.continuous_learning import price_path_statistics, supplemental_windows

                    if (event['learning_snapshot']['policy_digest']!=digest(learning_policy)
                        or event['learning_windows']!=supplemental_windows(context.calendar,clock(event['discovery_cutoff']),learning_policy)):
                        raise ValueError('The learning label window diverges from its frozen registration')
                start,end=map(date.fromisoformat,(w['entry'],w['exit']))
                if context.calendar.session_open(str(start)).to_pydatetime()<=clock(event['registered_at']):
                    raise ValueError('A registered observation starts after its information cutoff')
                sid=event['identity']['security_id']; ticker=event['ticker']
                current=context.identity(event['cik'],[ticker]); reason=None
                if current.get('security_id')!=sid or any(start<=d<=end for d in context.action_dates(current)):
                    reason='identity_or_observed_corporate_action_requires_reconciliation'
                if prospective_policy and not reason and any(start<=d<=end for sym,benchmark_id in event['benchmarks'].items()
                    for d in context.action_dates({'ticker':sym,'security_id':benchmark_id})):
                    reason='benchmark_corporate_action_requires_reconciliation'
                legs={}
                asset_path=None
                if not reason:
                    for sym,security_id in {ticker:sid,**event['benchmarks']}.items():
                        key=(sym,start,end)
                        if sym==ticker or key not in benchmarks:
                            options={'include_range':True} if learned and sym==ticker else {}
                            series=context.series(sym,security_id,start,end,alpaca_only=True,**options)['alpaca']
                            endpoints=[series.get(d) for d in (start,end)]
                            result['mark_rows_read']+=sum(x is not None for x in endpoints)
                            if sym==ticker:
                                asset_path=series
                            else:
                                benchmarks[key]=endpoints
                        else:
                            endpoints=benchmarks[key]
                        a,b=endpoints
                        if not a or not b or not a['open'] or not b['open'] or min(a['open'],b['open'])<=0:
                            reason='missing_compatible_asset_or_benchmark_open'
                            break
                        legs[sym]={'price_return':b['open']/a['open']-1,'entry_alpaca_source_sha256':a['digest'],
                                   'exit_alpaca_source_sha256':b['digest'],'entry_open':a['open'],'exit_open':b['open']}
                        if prospective_policy:
                            legs[sym].update(entry_receipt_at=a['retrieved_at'],exit_receipt_at=b['retrieved_at'])
                if reason and t<clock(w['maturity_at'])+timedelta(days=10):
                    result['still_pending']+=1; continue
                value={'cohort':cohort_name,'ticker':ticker,'event_id':event['event_id'],'horizon_sessions':h,
                       'window':w,'observed_at':t,'status':'censored' if reason else 'observed',
                       'censor_reason':reason,'marks':legs if not reason else {},
                       'excess_price_return':{b:legs[ticker]['price_return']-legs[b]['price_return'] for b in event['benchmarks']} if not reason else {},
                       'paper_approved':False,'historical_strategy_outcome':False}
                if prospective_policy:
                    value['cost_sensitivity']=transaction_sensitivity(legs[ticker]['price_return'],value['excess_price_return'],
                        event['cost_grid_bps']) if not reason else {}
                if learned:
                    value.update(label_schema=learning_policy['version'],
                                 basis='Raw Alpaca open-to-open price proxy; ordinary dividend cash omitted')
                    if not reason:
                        gross=legs[ticker]['price_return']
                        days=[d.date() for d in context.calendar.sessions_in_range(str(start),str(end))]
                        value.update(absolute_return=gross,positive_absolute=gross>0,downside_tail_terminal=gross<=learning_policy['downside_tail_return'],
                            positive_relative={k:v>0 for k,v in value['excess_price_return'].items()},
                            positive_after_cost={bp:{'absolute':row['asset_net']>0,**{k:v>0 for k,v in row['benchmark_relative_net'].items()}}
                                                 for bp,row in value['cost_sensitivity'].items()},
                            **price_path_statistics(asset_path,days,legs[ticker]['entry_open'],legs[ticker]['exit_open'],learning_policy))
                key=ticker if cohort_name==COHORT else event['event_id']
                output.append(('observation_outcome',f'{cohort_name}:{key}:{h}:outcome',value))
        result['new_outcomes']=journal.append(output)
        result['outcomes']=[r for r in journal.values('observation_outcome') if r['cohort']==cohort_name]
        return result


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','observe','status'))
    parser.add_argument('--discovery',type=Path,help='Private discovery receipt for the historical pilot')
    args=parser.parse_args()
    settings=load_settings(Path('config/settings.yaml'))
    root=settings.data_dir/'event_intelligence'
    if args.stage=='register':
        if not args.discovery:
            parser.error('register requires a local --discovery receipt')
        report=json.loads(args.discovery.read_bytes())
        rows=register(settings,report)
        value={'cohort':COHORT,'registered':len(rows),'tickers':[r['ticker'] for r in rows],
               'registration_clock':rows[0]['registered_at'],'windows':rows[0]['observation_windows'],'paper_approved':False}
    elif args.stage=='observe':
        value=observe(settings)
        save_json(settings.data_dir/'reports/phase15b/observation_status.json',value)
    else:
        with Journal(root/'phase14') as journal:
            value={'actions':dict(Counter(row['action'] for row in journal.rows if row['value'].get('cohort')==COHORT)),
                   'holdout_opened':False,'paper_approved':False}
    print(json.dumps(value,default=str,indent=2))


if __name__=='__main__':
    main()
