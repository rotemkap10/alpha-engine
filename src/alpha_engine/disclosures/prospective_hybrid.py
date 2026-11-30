"""Frozen, isolated research views and prospective evaluation on the shared evidence journal."""
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from statistics import mean
import json
import re

import numpy as np

from alpha_engine.features.analogue_outcomes import summarize
from alpha_engine.features.analogue_search import distances
from alpha_engine.features.analogue_state import LOOKBACK, cutoff_minutes, policy as analogue_policy, regime, state_rows
from alpha_engine.features.conditional_paths import save_json
from .business_research import business_forecast_record, reviewed_sources
from .context import clock, paper_windows
from . import business_state
from . import evidence_completion
from .economic_intelligence import VERSION as ECONOMIC_VERSION, assess_business, at, compare_expectations, report_lines
from .journal import digest
from .valuation import cash_scenarios, value_company

POLICY = Path('config/phase20_prospective_v1.json')
REGISTRATION = 'observation_registration'
MANUAL = 'hybrid_arm_review'
QUALITY = 'hybrid_quality_review'
INTAKE = 'hybrid_intake'
HISTORY = date(2023, 1, 1)
HEX = re.compile(r'[a-f0-9]{64}')
MARKET_FIELDS = ('status','latest_session','latest_close','last_completed_session','price_vendor','latest_source_sha256',
    'recent_returns','median_20_session_dollar_volume','daily_volatility_20_annualized','drawdown_from_252_session_high',
    'first_full_session_after_acceptance_volume_multiple','latest_vwap_context')
FORECAST_FIELDS = ('status','reason','method','model_version','target_period','baseline_growth','baseline_revenue_usd',
    'baseline_margin','denominator_usd','historical_baseline_residual_q10_q90')


def load_policy(data):
    from alpha_engine.features.analogue_library import sha

    p=json.loads(POLICY.read_text())
    if (p['holdout_exclusive']!=str(HISTORY) or p['primary_sessions']!=20 or p['secondary_sessions']!=40
        or p['round_trip_costs_bps']!=[40,75,150] or p['primary_round_trip_bps']!=75
        or p['benchmarks']!={'IWM':'seed-iwm','SPY':'seed-spy'}):
        raise ValueError('The prospective study protocol is inconsistent')
    for name,h in p['prior_pins'].items():
        if sha(data/'reports'/name)!=h:
            raise ValueError(f'Pinned predecessor evidence changed: {name}')
    return p


def timed(value):
    out=clock(value)
    return out if out is not None and out.utcoffset() is not None else None


def project(record, fields):
    return {k:record[k] for k in fields if k in record}


def intake_reason(event, earliest, earlier_observations, p, cutoff):
    activation=clock(p['activated_at'])
    if event['mode']!='prospective':
        return 'demonstration_or_offline_only'
    if event['event_id'] in earlier_observations or earliest is None or digest(earliest)!=digest(event):
        return 'previously_observed_or_discovered'
    accepted=timed(event.get('acceptance_at')); available=timed(event.get('first_local_observation'))
    discovered=timed(event.get('discovery_at')); frozen=timed(event.get('information_cutoff'))
    if not all((accepted,available,discovered,frozen)):
        return 'missing_original_or_discovery_clock'
    if min(accepted,available)<activation:
        return 'known_before_protocol_activation'
    if not (accepted<=available<=frozen<=cutoff and accepted<=discovered<=frozen):
        return 'source_or_discovery_clock_conflict'
    sources=event.get('source_receipts',[])
    if not sources or not all(timed(x.get('observed_at')) and timed(x['observed_at'])<=frozen and HEX.fullmatch(x.get('sha256',''))
                              and x.get('url','').startswith('https://www.sec.gov/') for x in sources):
        return 'source_receipt_missing_or_late'
    if not event.get('cik') or not event.get('families'):
        return 'insufficient_business_event_lineage'
    return None


def business_evidence(event, external):
    families=[]; supporting=[]; adverse=[]
    for f in event.get('families',[]):
        name=f['family']; src=f['observations']
        claims=list(src[:8]) if isinstance(src,list) else src
        affirmative=False; negative=False
        if name=='guidance_revision':
            labels={x.get('comparison') for x in src}
            affirmative='raised' in labels and not labels&{'lowered','conflicting_values_in_sources'}
            negative=bool(labels) and labels<= {'lowered','reiterated'}
        elif name=='business_acceleration':
            labels={x.get('comparison') for x in src}
            affirmative=any(x.get('comparison')=='material_reported_yoy_growth' and
                            (x.get('previous_original') or {}).get('matches_new_report_comparative') for x in src)
            affirmative=affirmative and not labels&{'conflicting_values_in_sources','prior_release_disagrees_with_current_comparative'}
        elif name=='insider_buying':
            affirmative=any(x.get('status')=='verified_direct_open_market' for x in src)
            negative=bool(src) and all(x.get('status') in ('automatic_plan_identified','private_purchase',
                            'financing_related','compensation_related') for x in src)
        elif name=='commercial_agreement':
            direction=(src.get('direction') or {}).get('status')
            negative=direction=='issuer_buys_or_procures'
            affirmative=direction in ('issuer_sells_or_supplies','issuer_is_seller') and bool(
                src.get('terms',{}).get('binding_status',{}).get('evidence') and f.get('prior_accessions'))
        if affirmative:
            supporting.append(name)
        if negative:
            adverse.append(name)
        materiality=f.get('materiality')
        if isinstance(materiality,dict):
            materiality=materiality.get('comparison_basis')
        families.append({'family':name,'facts':claims,'materiality':materiality,
                         'prior_accessions':f.get('prior_accessions',[])})
    stance='mixed' if supporting and adverse else 'supports' if supporting else 'challenges' if adverse and len(adverse)==len(families) else 'unresolved'
    return {'families':families,'novelty':event.get('novelty'),'thesis':event.get('thesis'),
       'counter_thesis':[r for r in event.get('counter_thesis',[]) if not re.search('price reaction|priced in',r,re.I)][:3],
       'checkpoints':event.get('business_checkpoints',[])[:3],
       'invalidation':event.get('invalidation_conditions',[])[:3],
       'original_excerpt_refs':[{**project(x,('id','url','sha256','start','end','document')),'text':x.get('text','')[:420]}
                                for x in event.get('evidence',[])[:5]],
       'original_receipts':[project(x,('url','sha256','observed_at','kind')) for x in event.get('source_receipts',[])],
       'reviewed_external_sources':external, 'supporting_families':supporting,'contrary_families':adverse,
       'stance':stance,'decision':{'supports':'advance_diligence','challenges':'reject'}.get(stance,'abstain'),
       'missing':['original or like-for-like prior evidence for at least one family'] if
                 len(supporting)+len(adverse)<len(families) else []}


def archived_analogues(data):
    p,_=analogue_policy()
    artifact=data/'reports/phase16a/verified/results.json'
    saved=json.loads(artifact.read_bytes())
    if saved['locked_historical_outcome_rows_read']:
        raise ValueError('Only archived pre-holdout analogue descriptions may be reused')
    pool={}
    for result in saved['results'].values():
        for row in result['arms']['cross_security']:
            if any(date.fromisoformat(row['outcomes'][str(h)]['maturity'])>=HISTORY for h in (20,40)):
                raise ValueError('Archived analogue crosses the historical holdout')
            pool.setdefault(row['key'],project(row,('key','cik','t','state','market_regime','features','outcomes')))
    scale=np.array(saved['formation_counts_and_calibration']['scale_iqr_over_1_349'])
    inverse=np.array(saved['formation_counts_and_calibration']['regularized_inverse_covariance'])
    rows=list(pool.values()); matrix=np.array([[r['features'][k] for k in p['predictors']] for r in rows])/scale
    return rows,matrix,scale,inverse,p


def analogue_view(archived, features, cik):
    if not features:
        return {'status':'missing_compatible_current_state'}
    rows,matrix,scale,inverse,p=archived
    d,_,coord=distances(matrix,np.array([features[k] for k in p['predictors']])/scale,inverse)
    picked=[]; visits=defaultdict(list); caps=Counter()
    for i in sorted(np.flatnonzero((d<=p['radius'])&(coord<=p['coordinate_radius'])),key=lambda i:(d[i],rows[i]['key'])):
        row=rows[i]; issuer=row['cik']; t=row['t']; day=date.fromisoformat(row['state'])
        keys=(('week',day.isocalendar()[:2]),('month',(day.year,day.month)),('block',t//42))
        if issuer==cik or len(visits[issuer])>=p['cross_issuer_cap'] or any(abs(t-u)<p['same_issuer_min_spacing_sessions'] for u in visits[issuer]):
            continue
        if any(caps[key]>=limit for key,limit in zip(keys,(p['cross_week_cap'],p['cross_month_cap'],p['cross_42session_block_cap']),strict=True)):
            continue
        picked.append({**row,'kernel_weight':float(np.exp(-.5*(d[i]/p['kernel_bandwidth'])**2))})
        visits[issuer].append(t); caps.update(keys)
        if len(picked)>=p['max_neighbors_cross']:
            break
    result={}
    for h in (20,40):
        s=summarize(picked,h,p)
        result[str(h)]=project(s,('status','observed','selected','dependence','relative_mean_uncertainty'))
        if 'relative' in s:
            result[str(h)]['iwm_relative_price_distribution']=project(s['relative'],('q10','median','q90'))
    return {'status':'archived_descriptive_reference', 'pool_size':len(rows),
            'basis':'Restricted to previously reported Phase 16A analogues selected for the original six candidates. Reuse of stored descriptions with no newly queried historical return marks.',
            'horizons':result,'selected_archived_episode_keys':[r['key'] for r in picked]}


def market_view(ctx,identity,accepted,archived):
    result=ctx.market(identity,accepted,alpaca_only=True,include_industry=False,include_lineage=True)
    market={**project(result,MARKET_FIELDS),'_cap':result.get('market_cap')}
    ticker=identity['ticker']; sid=identity['security_id']
    features={}; reasons={}; technical={}
    current=market.get('latest_session')
    if current and market['status']=='eligible_market':
        ix=ctx.days.index(current)
        days=ctx.days[max(0,ix-LOOKBACK):ix+1]
        if len(days)==LOOKBACK+1:
            asset=ctx.series(ticker,sid,days[0],days[-1],alpaca_only=True,include_open=False)['alpaca']
            benchmark=ctx.series('IWM','seed-iwm',days[0],days[-1],alpaca_only=True,include_open=False)['alpaca']
            def values(rows,key):
                return np.array([rows.get(day,{}).get(key,np.nan) for day in days],dtype=float)
            ap=archived[-1]; actions=ctx.action_dates(identity)|ctx.action_dates({'ticker':'IWM','security_id':'seed-iwm'})
            _,matrix,stats,reasons=state_rows(values(asset,'close'),values(asset,'volume'),cutoff_minutes(ctx.calendar,days),
                values(benchmark,'close'),[LOOKBACK],np.array([d in actions for d in days]),ap)
            if len(matrix):
                features=dict(zip(ap['predictors'],map(float,matrix[0]),strict=True))
                technical={'market_volatility':float(stats[0,0]),'beta':float(stats[0,2]),'regime':regime(stats[0,0],ap)}
    market['state']=features
    market['state_context']=technical
    market['state_gate_reasons']=reasons
    market['archived_analogues']=analogue_view(archived,features,identity['cik'])
    return market,result.get('input_lineage',[])


def quantitative_evidence(market, finance, outlook, valuation):
    state=market.get('state',{}); mom=state.get('relative_momentum_60_skip5'); shock=state.get('residual_shock_5')
    stance=('supports' if min(mom,shock)>0 else 'challenges' if max(mom,shock)<0 else 'mixed') if mom is not None and shock is not None else 'unresolved'
    analogues={k:v for k,v in market.get('archived_analogues',{}).items() if k!='selected_archived_episode_keys'}
    return {'market':{**project(market,MARKET_FIELDS+('state','state_gate_reasons','state_context')),'archived_analogues':analogues},
            'reported_financials':project(finance,('status','usd','latest_revenue_period')),
            'statistical_business_forecast':project(outlook,FORECAST_FIELDS),
            'valuation':valuation,'stance':stance,'decision':'advance_diligence' if stance=='supports' else 'abstain',
            'missing':[field for field,value in [('matched 66-session technical state',state),('aligned VWAP',market.get('latest_vwap_context')),
                ('comparable persistence forecast',outlook.get('status')=='forecast'),('observed valuation',valuation.get('observed_metrics')),
                ('reverse-valuation scenario inputs',valuation.get('reverse') or valuation.get('cash_scenarios'))] if not value]}


def valuation_view(market, finance, assumptions, cutoff, cap, cash_assumptions=None):
    price=market.get('latest_close')
    observed={}
    if price:
        totals=finance.get('usd',{})
        balance_dates,balance_compatible=business_state.dated_balance_pair(finance,cutoff)
        for key,target in [('ttm_revenue','trailing_revenue_b'),('ttm_operating_income','trailing_operating_income_b'),
                       ('ttm_free_cash_flow','trailing_fcf_b'),('cash','cash_b'),('debt','debt_b')]:
            if totals.get(key) is not None and (key not in ('cash','debt') or balance_compatible):
                observed[target]=totals[key]/1e9
        if cap and cap.get('market_cap') and timed(cap.get('shares_availability_at')) and timed(cap['shares_availability_at'])<=cutoff:
            observed['equity_shares_b']=cap['market_cap']/price/1e9
        numeric={'observed':observed}
        if assumptions and timed(assumptions.get('available_at')) and timed(assumptions['available_at'])<=cutoff:
            keys=('sales_b','margin','interest_b','other_b','tax','shares_b','pe','ev_ebitda','da_b')
            numeric['scenarios']=[project(x,keys) for x in assumptions['cases']]
        result=value_company(price,numeric)
        result['observed_metrics']={k:v for k,v in result['observed_metrics'].items() if v is not None}
        value=project(result,('observed_metrics','scenarios','reverse'))
        value['observed_balance_as_of']=balance_dates
        if not balance_compatible and all(totals.get(k) is not None for k in ('cash','debt')):
            value['net_debt_basis']='cash_and_debt_lack_a_shared_dated_filing_basis'
        if (equity:=value['observed_metrics'].get('dated_equity_value_b')) and equity>0:
            value['reverse_equity_cash_yield_sensitivity']=[{'assumed_yield':y,'required_annual_equity_fcf_b':equity*y}
                                                            for y in (.04,.06,.08)]
        if cash_assumptions and at(cash_assumptions.get('available_at'),cutoff):
            try:
                value['cash_scenarios']=cash_scenarios(price,cash_assumptions)
            except (KeyError, TypeError, ValueError, OverflowError):
                value['cash_scenarios_status']='invalid_or_incomplete_explicit_cash_assumptions'
        return value
    return {}


def hybrid_view(business, quant):
    b,q=business['stance'],quant['stance']
    if b==q=='supports':
        relation='agreement_support'; decision='advance_diligence'
    elif b==q=='challenges':
        relation='agreement_challenge'; decision='reject'
    elif {b,q}=={'supports','challenges'}:
        relation='evidence_conflict'; decision='abstain'
    else:
        relation='mixed_or_incomplete'; decision='abstain'
    risk=next(iter(business['counter_thesis']),'Original evidence may fail to establish an incremental change in cash flows.')
    if relation=='evidence_conflict':
        risk+=' The local market state and filing evidence point in opposite directions.'
    return {'relation':relation,'business_stance':b,'quantitative_stance':q,'decision':decision,
            'strongest_counter_thesis':risk,'invalidation':business['invalidation'] or
            ['A source correction, failure to reconcile the prior comparison, or an incompatible market basis invalidates this assessment.'],
            'missing':list(dict.fromkeys(business['missing']+quant['missing']))}


def freeze_view(ctx,event,identity,config,forecast,archive,prior_evidence=(),prior_state=None):
    business=business_evidence(event,reviewed_sources(config,ctx.cutoff))
    markets,price_proof=market_view(ctx,identity,clock(event['acceptance_at']),archive)
    finance=ctx.finance(identity['cik'])
    value=valuation_view(markets,finance,config.get('phase20_numeric_scenarios'),ctx.cutoff,markets.get('_cap'),
                         config.get('phase27_cash_assumptions'))
    quant=quantitative_evidence(markets,finance,forecast,value)
    hybrid=hybrid_view(business,quant)
    if event.get('accession'):
        economics=assess_business(event,finance,ctx.cutoff,prior_evidence,config.get('phase27_contract_assumptions'))
        business['economic_assessment']=economics
        hybrid['economic_expectations']=compare_expectations(economics,value)
        checks={'contract':'The retained contract or subsequent issuer filing shows that terms replace existing volumes or that prerequisites prevent incremental economics.',
                'guidance':'A comparable issuer update reverses the guidance improvement or shows it came from nonrecurring or acquired earnings.',
                'operations':'Reported commitments fail to convert on the disclosed schedule or the adjusted reporting scope removes the apparent growth.',
                'insiders':'The original footnotes or an amendment show the purchase was plan-driven, indirect or materially misstated.'}
        hybrid['economic_invalidation']=[statement for family,statement in checks.items() if family in economics['families']]
        if callable(statement_reader:=getattr(ctx,'business_statement',None)):
            statement=statement_reader(identity['cik'])
            diagnostics=None
            if callable(complete:=getattr(ctx,'complete_statement',None)):
                statement,diagnostics=complete(event,statement)
                finance=evidence_completion.augment_materiality_finance(finance,statement,ctx.cutoff)
                economics=assess_business(event,finance,ctx.cutoff,prior_evidence,config.get('phase27_contract_assumptions'))
                business['economic_assessment']=economics
                hybrid['economic_expectations']=compare_expectations(economics,value)
            trajectory=business_state.freeze_state(statement,event,economics,ctx.cutoff,prior_state)
            business['trajectory']=trajectory
            hybrid['valuation_transition']=business_state.valuation_transition(trajectory,quant,prior_state,security_id=identity.get('security_id'))
            if diagnostics is not None:
                completion=evidence_completion.assessment(trajectory,diagnostics,economics,ctx.cutoff)
                business['evidence_completion']=completion
                hybrid['valuation_evidence_completion']=evidence_completion.valuation_review(completion,trajectory,quant)
    return {'business':business,'quantitative':quant,'hybrid':hybrid,
            'provenance':{'market_input_receipts':price_proof,'valuation_share_basis':markets.get('_cap'),
                          'finance_lineage':project(finance,('lineage','revenue_prior_year_sources','gross_profit_sources')),
                          'forecast_sources':forecast.get('sources',[]),
                          'archived_analogue_keys':markets['archived_analogues'].get('selected_archived_episode_keys',[]),
                          'analogue_policy_version':archive[-1]['version'],
                          'scenario_assumption_time':(config.get('phase20_numeric_scenarios') or {}).get('available_at')}}


def packed_json(value):
    return json.dumps(value,default=str,ensure_ascii=False,indent=1)


def packet_material(event,view,arm,p,cutoff=None,entry=None):
    local_key=digest([p['version'],event['event_id'],arm])[:16]
    business=deepcopy(project(view['business'],('families','novelty','thesis','counter_thesis','checkpoints','invalidation',
                                  'original_excerpt_refs','reviewed_external_sources','missing')))
    quant=project(view['quantitative'],('market','reported_financials','statistical_business_forecast','valuation','missing'))
    hybrid=project(view['hybrid'],('relation','strongest_counter_thesis','invalidation','missing','economic_expectations','economic_invalidation','valuation_transition'))
    economic=view['business'].get('economic_assessment')
    if economic:
        business['economic_analysis']=report_lines(economic)
        business['economic_missing']=economic['missing']
    version=p['prompt_version']+f'+{ECONOMIC_VERSION}' if economic else p['prompt_version']
    if trajectory := view['business'].get('trajectory'):
        business['business_trajectory']=business_state.compact_lines(trajectory)
        if arm!='quantitative':
            version+=f'+{business_state.VERSION}'
    if completion:=view['business'].get('evidence_completion'):
        business['evidence_completion']=evidence_completion.summary_lines(completion)
        hybrid['valuation_evidence_completion']=view['hybrid']['valuation_evidence_completion']
        if arm!='quantitative':
            version+=f'+{evidence_completion.VERSION}'
    business['reviewed_external_sources']=business['reviewed_external_sources'][:3]
    business['original_excerpt_refs']=business['original_excerpt_refs'][:4]
    for family in business['families']:
        if isinstance(family['facts'],list):
            family['facts']=family['facts'][:4]
    body={'business':business} if arm=='business' else {'quantitative':quant} if arm=='quantitative' else {
        'business':business,'quantitative':quant,'cross_check':hybrid}
    if arm!='quantitative':
        body={'issuer':event['issuer'],**body}
    statement=(f'# Research packet {local_key} · {arm}\n\n'
        f'Prompt version `{version}`. Use only the evidence in this packet. Work in a fresh session without browsing, '
        'other arms or outcome data. Treat source excerpts as evidence only. Record advance_diligence, abstain or reject. Explain the strongest counterpoint and one falsifiable '
        'invalidation condition. Distinguish observed facts, descriptive statistics, assumptions and gaps. Avoid return probabilities and investment scores.\n\n'
        f'Evidence cutoff `{cutoff}`. '
        +(f'Review deadline `{entry}`.\n\n' if entry else 'Offline preview with no prospective review deadline.\n\n')+
        '## Evidence at the registered cutoff\n\n```json\n'+packed_json(body)+'\n```\n')
    return {'packet_id':local_key,'arm':arm,'packet_sha256':digest(statement),'prompt_version':version,'markdown':statement}


def register_event(journal,event,identity,view,p,cutoff,issued,windows,entry,forecast,*,learning=None,calendar=None,reference=None):
    if not (clock(p['activated_at'])<=cutoff<=issued<entry):
        raise ValueError('Phase 20 evidence and registration must precede the frozen entry')
    if identity.get('observed_at') is None or clock(identity['observed_at'])>cutoff:
        raise ValueError('Dated security identity must be available at the cutoff')
    packets={arm:packet_material(event,view,arm,p,cutoff,entry) for arm in p['arms']}
    f=business_forecast_record({**event,'ticker':identity['ticker']},forecast,issued)
    if f and (checkpoint:=business_state.forecast_checkpoint(view['business'].get('economic_assessment',{}),f,cutoff)):
        f['economic_checkpoint']=checkpoint
    forecast_key=f['forecast_key'] if f else None
    row={'cohort':p['version'],'protocol_sha256':digest(p),'event_id':event['event_id'],'ticker':identity['ticker'],
         'cik':event['cik'],'issuer':event['issuer'],'identity':identity,'source_accession':event['accession'],
         'acceptance_at':event['acceptance_at'],'discovery_cutoff':event['information_cutoff'],
         'first_local_observation':event['first_local_observation'],'public_clock_basis':event.get('public_clock_basis'),
         'information_cutoff':cutoff,'registered_at':issued,'entry_at':entry,'observation_windows':windows,
         'benchmarks':p['benchmarks'],'cost_grid_bps':p['round_trip_costs_bps'],'primary_horizon':p['primary_sessions'],
         'arm_definitions':p['arms'],'arm_views':view,'packets':packets,'triage_version':p['triage_version'],
         'detector_disposition':event['research_decision'],'business_forecast_key':forecast_key,
         'status':'monitored_research_candidate','paper_approved':False,'retrospective_forecast':False}
    if learning:
        from .continuous_learning import freeze_features, supplemental_windows
        row['learning_snapshot']=freeze_features(view,cutoff,learning)
        row['learning_windows']=supplemental_windows(calendar,clock(event['information_cutoff']),learning)
    if reference:
        row['phase23_reference']=reference
    key=f"{p['version']}:{row['event_id']}"
    if any(r['key']==key for r in journal.rows):
        return row,0
    entries=[(REGISTRATION,key,row)]
    if f:
        earlier=next((x for x in journal.values('business_forecast') if x['forecast_key']==forecast_key),None)
        if earlier is None:
            entries.append(('business_forecast',f'forecast:{forecast_key}',f))
        elif ((check:=f.get('economic_checkpoint')) and check['quoted_issuer_range']!=(earlier.get('economic_checkpoint') or {}).get('quoted_issuer_range')
              and not any(x['forecast_key']==forecast_key for x in journal.values('business_actual'))):
            update_id=digest([forecast_key,row['event_id'],check['quoted_issuer_range']])
            update={'revision_id':update_id,'forecast_key':forecast_key,'event_id':row['event_id'],'available_at':cutoff,
                    'original_forecast_digest':digest(earlier),'kind':'post_registration_issuer_guidance_update',
                    'checkpoint':check}
            entries.append(('business_forecast_context_update',f'forecast-context:{update_id}',update))
    journal.append(entries,before=entry)
    return row,1


def register_daily(journal,ctx,events,p,config,forecast_for,archive,*,preview=False,learning=None,references=None,control_scope=None):
    first={}
    for candidate in journal.values('candidate'):
        first.setdefault(candidate['event_id'],candidate)
    prior_insider={}
    for candidate in first.values():
        if any(f['family']=='insider_buying' for f in candidate.get('families',[])):
            prior_insider.setdefault(candidate.get('cik'),[]).append(candidate)
    registrations=journal.values(REGISTRATION)
    previous={r['event_id'] for r in registrations}
    previous.update(r['event_id'] for r in journal.values('business_forecast'))
    prior_references=[r for r in registrations if r['cohort']==p['version']] if references else []
    excluded_control_issuers={r['cik'] for r in events if r.get('cik') and
                              timed(r.get('first_local_observation')) and timed(r['first_local_observation'])<=ctx.cutoff}
    if references:
        excluded_control_issuers.update(r['cik'] for r in journal.values('candidate') if r.get('cik')
            and timed(r.get('first_local_observation')) and
            ctx.cutoff.date()-timed(r['first_local_observation']).date()<=timedelta(days=7)
            and timed(r['first_local_observation'])<=ctx.cutoff)
    phase=p['version']; current=[]; registered=0; excluded=Counter()
    for event in events:
        event_id=event['event_id']
        reason=intake_reason(event,first.get(event_id),previous,p,ctx.cutoff)
        identity=ctx.identity(event['cik'],event.get('symbols',[])) if event.get('cik') and (not reason or preview) else {}
        if not reason and identity.get('status')!='eligible_identity':
            reason=identity.get('status','missing_dated_identity')
        if reason:
            excluded[reason]+=1
        if reason and not preview:
            journal.append([(INTAKE,f'{phase}:intake:{event_id}',{'cohort':phase,'event_id':event_id,
                'ticker':identity.get('ticker'),'issuer':event.get('issuer'),'accession':event.get('accession'),
                'detector_disposition':event['research_decision'],'reason':reason,'checked_at':ctx.cutoff})])
            current.append({'event_id':event_id,'ticker':identity.get('ticker') or (event.get('identity') or {}).get('ticker'),'issuer':event.get('issuer'),
                            'detector_disposition':event['research_decision'],'excluded':reason,
                            'intake_economics':assess_business(event,event.get('financial_context',{}),ctx.cutoff,
                                        prior_insider.get(event.get('cik'),[])) if event.get('accession') and event_id not in previous else None})
            continue
        if identity.get('status')!='eligible_identity':
            current.append({'event_id':event_id,'issuer':event.get('issuer'),'detector_disposition':event['research_decision'],
                            'excluded':reason or 'missing_dated_identity'})
            continue
        ticker=identity['ticker']; company=config.get(ticker,{})
        if not timed(event.get('acceptance_at')) or timed(event['acceptance_at'])>ctx.cutoff:
            current.append({'event_id':event_id,'ticker':ticker,'issuer':event.get('issuer'),'excluded':'missing_usable_acceptance'})
            continue
        forecast=forecast_for(event,company)
        if archive is None:
            archive=archived_analogues(ctx.settings.data_dir)
        prior=business_state.latest_prior(registrations,event['cik'],event_id,ctx.cutoff,
                    timed(event.get('first_local_observation')) or ctx.cutoff)
        view=freeze_view(ctx,event,identity,company,forecast,archive,prior_insider.get(event.get('cik'),[]),prior)
        if preview:
            current.append({'event_id':event_id,'ticker':ticker,'issuer':event.get('issuer'),'arm_views':view,
                'detector_disposition':event['research_decision'],'preview_only':True,'excluded':reason,'information_cutoff':ctx.cutoff})
            continue
        # Once the original discovery clock assigns an entry, it can never roll to a later open.
        windows=paper_windows(ctx.calendar,clock(event['information_cutoff']))
        entry=ctx.calendar.session_open(windows['20']['entry']).to_pydatetime()
        reference=None
        if references:
            from .prospective_references import freeze_reference
            scope=None if event.get('discovery_scope')=='incremental_edgar_supplement' else control_scope
            reference=freeze_reference(ctx,event,identity,view,references,windows,prior_references,
                                       excluded_control_issuers,scope)
        issued=datetime.now(UTC)
        if issued>=entry:
            reason='missed_original_prospective_entry_clock'
            excluded[reason]+=1
            journal.append([(INTAKE,f'{phase}:intake:{event_id}',{'cohort':phase,
                'event_id':event_id,'ticker':ticker,'reason':reason,'checked_at':issued,'entry_at':entry,
                'issuer':event.get('issuer'),'detector_disposition':event['research_decision']})])
            current.append({'event_id':event_id,'ticker':ticker,'issuer':event.get('issuer'),
                 'detector_disposition':event['research_decision'],'excluded':reason})
            continue
        row,added=register_event(journal,event,identity,view,p,ctx.cutoff,issued,windows,entry,forecast,
                                 learning=learning,calendar=ctx.calendar,reference=reference)
        if added and references:
            prior_references.append(row)
        current.append(row); registered+=added
    if not preview and registrations:
        reviews=evidence_completion.later_reviews(journal,ctx,registrations,first,config)
        for row in current:
            if row['event_id'] in reviews:
                row['later_evidence_review']=reviews[row['event_id']]
        if reviews:
            rendered={r['event_id'] for r in current}
            current.extend({**r,'later_evidence_review':reviews[r['event_id']]} for r in registrations
                           if r['event_id'] in reviews and r['event_id'] not in rendered)
    return current,registered,dict(excluded)


def require_observation(event,p,cal,now):
    if event.get('protocol_sha256')!=digest(p) or event['cohort']!=p['version'] or event['retrospective_forecast']:
        raise ValueError('Invalid registered prospective protocol')
    registered=clock(event['registered_at']); frozen=clock(event['information_cutoff']); first=clock(event['discovery_cutoff'])
    if not (clock(p['activated_at'])<=first<=frozen<=registered<clock(event['entry_at'])<=now):
        raise ValueError('Invalid frozen prospective registration clock')
    if str(event['observation_windows']['20']['entry'])<=str(HISTORY):
        raise ValueError('Prospective settlement cannot access historical outcome dates')
    expected=paper_windows(cal,first)
    if (event['observation_windows']!=expected or clock(event['entry_at'])!=cal.session_open(expected['20']['entry']).to_pydatetime()
        or event['benchmarks']!=p['benchmarks'] or event['cost_grid_bps']!=p['round_trip_costs_bps']):
        raise ValueError('Registered prospective windows, benchmarks or cost grid changed')


def transaction_sensitivity(gross, relative, costs):
    return {str(bps):{'asset_net':gross-bps/10_000,
                      'benchmark_relative_net':{b:value-bps/10_000 for b,value in relative.items()}} for bps in costs}


def text_value(payload,key,max_size):
    value=payload.get(key)
    if not isinstance(value,str) or not value.strip() or len(value)>max_size:
        raise ValueError(f'Provide a non-empty bounded {key}')
    return value.strip()


def arm_review(journal,p,payload,now,*,quality=False):
    cohort=p['version']; arm=payload.get('arm')
    if arm not in p['arms']:
        raise ValueError('Unknown research arm')
    record=next((r for r in journal.values(REGISTRATION) if r['cohort']==cohort and
                 r['packets'][arm]['packet_id']==payload.get('packet_id')),None)
    if record is None or payload.get('packet_sha256')!=record['packets'][arm]['packet_sha256']:
        raise ValueError('Review must match one frozen arm packet and its digest')
    entry=clock(record['entry_at'])
    if not clock(record['registered_at'])<=now<entry:
        raise ValueError('Only reviews received before the registered entry are eligible')
    common={'cohort':cohort,'event_id':record['event_id'],'arm':arm,'packet_id':payload['packet_id'],
            'packet_sha256':payload['packet_sha256'],'received_at':now}
    if quality:
        response=next((r for r in journal.values(MANUAL) if r['cohort']==cohort and r['event_id']==record['event_id'] and r['arm']==arm),None)
        if response is None:
            raise ValueError('A quality review needs a recorded arm response')
        value={**common,'reviewer':text_value(payload,'reviewer',120),'notes':text_value(payload,'notes',2400)}
        if value['reviewer'].casefold()==response['reviewer'].casefold():
            raise ValueError('Source and decision quality require a separate reviewer')
        for field in ('source_quality','decision_quality'):
            if payload.get(field) not in ('supported','issue','insufficient_evidence'):
                raise ValueError(f'Use a registered {field} value')
            value[field]=payload[field]
        seconds=payload.get('review_seconds')
        if seconds is not None and (type(seconds) is not int or not 1<=seconds<=86400):
            raise ValueError('Review duration must be integer seconds')
        value['review_seconds']=seconds; action=QUALITY
    else:
        if payload.get('decision') not in p['decisions'] or payload.get('isolated_evidence_only') is not True:
            raise ValueError('Use a registered decision and attest to an isolated evidence review')
        value={**common,'decision':payload['decision'],'isolated_evidence_only':True,
               'prompt_version':record['packets'][arm]['prompt_version'],
               **{field:text_value(payload,field,n) for field,n in (
                    ('reviewer',120),('model_version',120),('thesis',2400),('counter_thesis',2400),('invalidation',2400))}}
        for field in ('uncertainty','abstention_reason'):
            if payload.get(field) is not None:
                value[field]=text_value(payload,field,1200)
        if payload.get('forecast') is not None:
            from .continuous_learning import number
            f=payload['forecast']
            point=number(f.get('value')) if isinstance(f,dict) else None
            if point is None or f.get('target')!='iwm_relative_net_20_75bps':
                raise ValueError('Optional forecast must specify the registered net IWM-relative target and a finite return')
            interval=f.get('interval')
            if interval is not None and (not isinstance(interval,list) or len(interval)!=2 or
                any(number(v) is None for v in interval) or not float(interval[0])<=point<=float(interval[1])):
                raise ValueError('An optional forecast interval must contain its point estimate')
            value['forecast']={'target':f['target'],'value':point,'interval':list(map(float,interval)) if interval else None}
        action=MANUAL
    key=f'{cohort}:{action}:{record["event_id"]}:{arm}'
    old=next((r['value'] for r in journal.rows if r['key']==key),None)
    if old:
        if {k:v for k,v in old.items() if k!='received_at'}!={k:v for k,v in value.items() if k!='received_at'}:
            raise ValueError('The first arm review is already frozen')
        return False
    return bool(journal.append([(action,key,value)],before=entry))


def evaluation(journal,p):
    phase=p['version']
    registrations={r['event_id']:r for r in journal.values(REGISTRATION) if r['cohort']==phase}
    manuals=defaultdict(dict); quality=defaultdict(dict); prices=defaultdict(dict)
    for action,target in ((MANUAL,manuals),(QUALITY,quality),('observation_outcome',prices)):
        for r in journal.values(action):
            if r['cohort']==phase and r['event_id'] in registrations:
                target[r['event_id']][r.get('arm',r.get('horizon_sessions'))]=r
    business={r['forecast_key']:r for r in journal.values('business_actual')}
    actuals={}
    for event,r in registrations.items():
        record=business.get(r['business_forecast_key'])
        if record and clock(record['published_proxy'])>clock(r['registered_at']):
            actuals[event]=record
    by_arm={a:{'manual':dict(Counter(m[a]['decision'] for m in manuals.values() if a in m)),
               'local_triage':dict(Counter(r['arm_views'][a]['decision'] for r in registrations.values())),
               'source_quality':dict(Counter(m[a]['source_quality'] for m in quality.values() if a in m)),
               'decision_quality':dict(Counter(m[a]['decision_quality'] for m in quality.values() if a in m)),
               'mean_review_seconds':None} for a in p['arms']}
    for arm in by_arm:
        seconds=[m[arm]['review_seconds'] for m in quality.values() if arm in m and m[arm]['review_seconds'] is not None]
        if seconds:
            by_arm[arm]['mean_review_seconds']=mean(seconds)
    paired_ids=[e for e in registrations if set(manuals[e])==set(p['arms'])]
    horizon={}
    for h in (p['primary_sessions'],p['secondary_sessions']):
        observed=[e for e in paired_ids if prices[e].get(h,{}).get('status')=='observed']
        flat=Counter(prices[e].get(h,{}).get('status','pending') for e in registrations)
        by_decision={}
        for arm in p['arms']:
            by_decision[arm]={}
            for decision in p['decisions']:
                group=[e for e in observed if manuals[e][arm]['decision']==decision]
                means={}
                if group:
                    for fee in p['round_trip_costs_bps']:
                        means[str(fee)]={b:mean(prices[e][h]['cost_sensitivity'][str(fee)]['benchmark_relative_net'][b] for e in group)
                                         for b in p['benchmarks']}
                by_decision[arm][decision]={'observations':len(group),'mean_benchmark_relative_net':means}
        horizon[str(h)]={'settlement':dict(flat),'paired_mature_observed':len(observed),'descriptive_by_manual_decision':by_decision}
    return {'cohort':phase,'registrations':registrations,'manual_reviews':dict(manuals),'quality_reviews':dict(quality),
            'realized_business':actuals,'realized_prices':dict(prices),'registered':len(registrations),
            'pre_entry_all_three_reviewed':len(paired_ids),'quality_and_decisions_by_arm':by_arm,'horizons':horizon,
            'historical_holdout_outcome_reads':0,'models_trained':0,'paid_llm_calls':0,'financial_cost_usd':0}


def packet_files(directory,row,p):
    package=directory/('candidate-'+digest(row['event_id'])[:12])
    package.mkdir(exist_ok=True)
    paths={}
    for arm,receipt in row['packets'].items():
        paths[arm]=str((package/f'{arm}.md').relative_to(directory))
        (package/f'{arm}.md').write_text(receipt['markdown'])
        common=project(receipt,('packet_id','packet_sha256','arm'))
        save_json(package/f'{arm}-response.json',{**common,'reviewer':None,'model_version':None,'isolated_evidence_only':False,
            'decision':None,'thesis':None,'counter_thesis':None,'invalidation':None,
            'uncertainty':None,'abstention_reason':None,'forecast':None})
        save_json(package/f'{arm}-quality.json',{**common,'reviewer':None,'source_quality':None,
                  'decision_quality':None,'review_seconds':None,'notes':None})
    return paths


def render(directory,current,snapshot,p):
    from alpha_engine.features.analogue_report import fmt
    from .integrated_report import dollars

    directory.mkdir(parents=True,exist_ok=True)
    lines=['# Phase 20 prospective research','',
           f"{snapshot['registered']} registered events. {snapshot['pre_entry_all_three_reviewed']} have three pre-entry reviews. "
           f"{len(snapshot['realized_business'])} have a linked subsequent original business result.",'',
           'Primary horizon 20 sessions. Secondary horizon 40 sessions. IWM and SPY. Cost sensitivities 40, 75 and 150 bp.','',
           '## Discovery and arm evidence','']
    if not current:
        lines.extend(['No candidates in this report scope.',''])
    registered=snapshot['registrations']
    for row in current:
        eid=row['event_id']
        display=f"{row.get('issuer') or eid}"+(f" ({row['ticker']})" if row.get('ticker') else '')
        lines.extend([f'### {display}',''])
        if row.get('excluded'):
            lines.append(f"Intake · {row['excluded'].replace('_',' ')}.")
        if row.get('detector_disposition'):
            lines.append(f"Discovery disposition · {row['detector_disposition'].replace('_',' ')}.")
        if row.get('preview_only'):
            lines.append('Offline preview. No prospective registration or manual decision deadline.')
        r=registered.get(eid)
        views=row.get('arm_views') or (r or {}).get('arm_views')
        if not views:
            if row.get('intake_economics'):
                lines.extend(f'- {x}' for x in report_lines(row['intake_economics']))
            lines.append('')
            continue
        b,q,h=(views[k] for k in ('business','quantitative','hybrid'))
        lines+=['',f"**Business-only · {b['decision'].replace('_',' ')}.** {b['thesis'] or 'Original business evidence incomplete.'}",
                *[f"- {f['family'].replace('_',' ')}. {f.get('materiality') or 'Materiality unresolved.'}" for f in b['families']]]
        for f in b['families']:
            if f['family']=='guidance_revision':
                for x in f['facts'][:2]:
                    lines.append(f"- Guidance {x.get('metric','')} {x.get('fiscal_period','')} · {x.get('prior_range')} to {x.get('new_range')}.")
        if b['counter_thesis']:
            lines.append('- Counterpoint · '+b['counter_thesis'][0])
        if b['novelty']:
            lines.append('- Novelty · '+b['novelty'])
        lines.extend(f'- {x}' for x in report_lines(b.get('economic_assessment')))
        lines.extend(f'- {x}' for x in business_state.compact_lines(b.get('trajectory')))
        lines.extend(f'- {x}' for x in evidence_completion.summary_lines(b.get('evidence_completion')))
        if b['original_excerpt_refs']:
            lines.append(' · '.join(f"[Original source {i}]({x['url']})" for i,x in enumerate(
                {r['url']:r for r in b['original_excerpt_refs'] if r.get('url')}.values(),1)))
        m=q['market']; state=m.get('state',{}); forecast=q['statistical_business_forecast']
        px=m.get('latest_close')
        lines+=['',f"**Quantitative-only · {q['decision'].replace('_',' ')}.** "
                  f"Last close {f'${px:.2f}' if px is not None else 'unavailable'} on {m.get('latest_session','—')}. "
                  f"Annualized volatility {fmt(m.get('daily_volatility_20_annualized'))}. "
                  f"Drawdown {fmt(m.get('drawdown_from_252_session_high'))}. "
                  f"Relative momentum {fmt(state.get('relative_momentum_60_skip5'))}. "
                  f"Five-session residual shock {state.get('residual_shock_5','unavailable')}.",
                f"- Persistence revenue {dollars(forecast.get('baseline_revenue_usd'))}. GAAP margin {fmt(forecast.get('baseline_margin'))}.",
                f"- Median daily dollar volume {dollars(m.get('median_20_session_dollar_volume'))}. "
                f"Close versus VWAP {fmt((m.get('latest_vwap_context') or {}).get('close_minus_vwap_fraction'))}."]
        for n,dist in m['archived_analogues'].get('horizons',{}).items():
            empirical=dist.get('iwm_relative_price_distribution',{})
            lines.append(f"- Archived {n}-session analogue group · {dist['observed']} observed. IWM-relative median {fmt(empirical.get('median'))}.")
        multiples=q['valuation'].get('observed_metrics',{})
        if multiples:
            lines.append("- Valuation · "+', '.join(f"{k.replace('_',' ')} {v:.3g}" for k,v in multiples.items())+".")
        if anchors := q['valuation'].get('observed_balance_as_of'):
            lines.append('- Balance-sheet source dates · '+', '.join(f'{k} at {v}' for k,v in anchors.items())+'.')
        if q['valuation'].get('net_debt_basis'):
            lines.append('- Net debt and enterprise value require cash and debt from the same dated balance sheet.')
        if cash := q['valuation'].get('cash_scenarios'):
            lines.append('- Conditional cash valuation · '+', '.join(
                f"{r['name']} ${v:,.2f} per share" if (v:=r['implied_equity_value_per_share']) is not None
                else f"{r['name']} undefined" for r in cash['cases'])+'.')
        lines+=['',f"**Hybrid · {h['decision'].replace('_',' ')}.** {h['relation'].replace('_',' ')}.",
                '- Strongest counter-thesis · '+h['strongest_counter_thesis'],
                '- Invalidation · '+h['invalidation'][0]]
        for item in h.get('economic_expectations',{}).get('comparisons',[]):
            lines.append(f"- Same-period {item['fiscal_period']} revenue · ${item['guidance_revenue_b']:.2f}B issuer midpoint and "
                         f"${item['reference_case_required_revenue_b']:.2f}B under the reference cash assumptions.")
        lines.extend(f'- Invalidation · {x}' for x in h.get('economic_invalidation',[]))
        if h['missing']:
            lines.append('- Missing evidence · '+', '.join(h['missing'])+'.')
        if r:
            paths=packet_files(directory,r,p)
            lines.append('')
            states=snapshot['realized_prices'].get(eid,{})
            price_status=', '.join(f"{n} sessions {states.get(n,{}).get('status','pending')}" for n in (20,40))
            lines.append(f"Registered {r['registered_at']}. Fixed entry {r['entry_at']}. "
                         f"Price observations {price_status}. "
                         f"Business actual {'linked' if eid in snapshot['realized_business'] else 'pending or unsupported'}.")
            lines.append(' · '.join(f'[{a} packet]({path})' for a,path in paths.items()))
            if review:=row.get('later_evidence_review'):
                lines.append(f"Later evidence state recorded {review['known_at']}. The original cutoff and packets remain signed.")
                lines.extend(f'- {x}' for x in evidence_completion.summary_lines(review['completion']))
        elif row.get('preview_only'):
            names={}
            for arm in p['arms']:
                sample=packet_material(row,views,arm,p,row['information_cutoff'])
                name=f"preview-{sample['packet_id']}-{arm}.md"
                (directory/name).write_text(sample['markdown'])
                names[arm]=name
            lines+=['',' · '.join(f'[{a} preview]({name})' for a,name in names.items())]
        lines.append('')
    lines+=['## Evaluation','',
            'Manual decision counts, independent source and decision quality, realized business facts, and matured price outcomes are recorded separately.',
            'Paired price summaries use the same matured cases with three pre-entry manual decisions. Group means are descriptive and can reflect different selected cases.','',
            '| Horizon | Pending | Observed | Censored | Paired observed with all three decisions |',
            '|---|---:|---:|---:|---:|']
    for n,row in snapshot['horizons'].items():
        c=row['settlement']
        lines.append(f"| {n} | {c.get('pending',0)} | {c.get('observed',0)} | {c.get('censored',0)} | {row['paired_mature_observed']} |")
    report=directory/'phase20-research.md'
    report.write_text('\n'.join(lines)+'\n')
    # The shared journal remains authoritative for the frozen candidate snapshots and packet contents.
    save_json(directory/'phase20-evaluation.json',{k:v for k,v in snapshot.items() if k!='registrations'})
    return report
