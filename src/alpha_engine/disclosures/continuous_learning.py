"""Versioned event features, prospective outcome definitions, and outcome-blind readiness."""
from collections import Counter
from datetime import date
from json import loads
from math import isfinite, log, sqrt
from pathlib import Path
from statistics import NormalDist

from .context import clock, paper_windows
from .economic_intelligence import snapshot as economic_snapshot
from .journal import digest

POLICY = Path('config/phase22_learning_v1.json')
HISTORICAL_END = date(2023, 1, 1)
FAMILIES = ('guidance_revision','business_acceleration','commercial_agreement','insider_buying')


def policy():
    p=loads(POLICY.read_bytes())
    if (p['historical_boundary_exclusive']!=str(HISTORICAL_END) or p['primary_horizon']!=20
            or p['descriptive_horizons']!=[5,10,40] or p['cost_bps']!=[40,75,150] or p['primary_cost_bps']!=75
            or p['primary_benchmark']!='IWM'):
        raise ValueError('Phase 22 no longer matches the registered prospective clock and target')
    return p


def number(value):
    if isinstance(value,bool):
        return None
    try:
        x=float(value)
    except (TypeError,ValueError,OverflowError):
        return None
    return x if isfinite(x) else None


def largest(values):
    return max((n for v in values if (n:=number(v)) is not None),default=None)


def latest_clock(items,key,cutoff):
    evidence=[clock(x[key]) for x in items if x.get(key)]
    if any(t.tzinfo is None or t>cutoff for t in evidence):
        raise ValueError('A feature source was unavailable at the frozen cutoff')
    return max(evidence,default=None)


def freeze_features(view,cutoff,p):
    business=view['business']; q=view['quantitative']; proof=view['provenance']
    branches={f['family']:f for f in business['families']}
    facts=lambda key: branches.get(key,{}).get('facts',[])
    guidance=facts('guidance_revision'); ops=facts('business_acceleration')
    commerce=facts('commercial_agreement') or {}; purchases=facts('insider_buying')
    source_rows=business['original_receipts']
    source_at=latest_clock(source_rows,'observed_at',cutoff)
    reported=[a for a in purchases if a.get('status')=='verified_direct_open_market']
    comparable=[a for a in ops if (a.get('previous_original') or {}).get('matches_new_report_comparative')
                and a.get('comparison')!='conflicting_values_in_sources']
    direction=(commerce.get('direction') or {}).get('status')
    supported_prior=bool(any(f.get('prior_accessions') for f in branches.values()) or any(
                    a.get('prior_accession') for a in guidance) or any(
                    (a.get('previous_original') or {}).get('matches_new_report_comparative') for a in ops))
    x={f'family_{f}':int(f in branches) for f in FAMILIES}
    x.update(
        prior_disclosure_supported=int(supported_prior),
        guidance_revision_fraction=largest(a.get('midpoint_revision_fraction') for a in guidance
                                          if a.get('comparison') in ('raised','lowered','reiterated')),
        reported_operating_growth=largest(a.get('reported_growth') for a in comparable),
        backlog_growth=largest(a.get('reported_growth') for a in comparable if a.get('metric')=='backlog'),
        rpo_growth=largest(a.get('reported_growth') for a in comparable if a.get('metric') in ('rpo','remaining_performance_obligations')),
        contract_direction=direction,
        contract_guaranteed_usd=largest(a.get('amount') for a in commerce.get('amounts',[]) if
                                        a.get('kind')=='guaranteed_minimum' and a.get('currency')=='USD'),
        contract_maximum_potential_usd=largest(a.get('amount') for a in commerce.get('amounts',[]) if
                                              a.get('kind')=='maximum_potential' and a.get('currency')=='USD'),
        insider_purchase_usd=largest(a.get('cash_value') for a in reported),
        insider_direct_holdings_fraction=largest(a.get('share_increase_fraction') for a in reported))
    business_fields=list(x)
    m=q['market']; state=m.get('state',{}); technical=m.get('state_context',{})
    r=m.get('recent_returns',{}); estimates=q['statistical_business_forecast']; reported_finance=q['reported_financials'].get('usd',{})
    d=number(m.get('median_20_session_dollar_volume'))
    dists=m.get('archived_analogues',{}).get('horizons',{})
    at_price=latest_clock(proof.get('market_input_receipts',[]),'retrieved_at',cutoff)
    at_forecast=latest_clock(proof.get('forecast_sources',[]),'available_at',cutoff)
    fproof=proof.get('finance_lineage',{}); fn=[*fproof.get('revenue_prior_year_sources',[])]
    for values in fproof.get('lineage',{}).values():
        fn.extend(values)
    at_finance=latest_clock(fn,'available_at',cutoff)
    x.update(return_5=number((r.get('5') or {}).get('asset')),return_20=number((r.get('20') or {}).get('asset')),
        iwm_excess_20=number((r.get('20') or {}).get('asset_minus_iwm')),
        relative_momentum_60_skip5=number(state.get('relative_momentum_60_skip5')),
        residual_shock_5=number(state.get('residual_shock_5')),volatility_20=number(m.get('daily_volatility_20_annualized')),
        drawdown_252=number(m.get('drawdown_from_252_session_high')),dollar_volume_20=d,
        log_dollar_volume_20=log(d) if d and d>0 else None,
        vwap_displacement=number((m.get('latest_vwap_context') or {}).get('close_minus_vwap_fraction')),
        market_beta=number(technical.get('beta')),market_volatility=number(technical.get('market_volatility')),
        market_regime=technical.get('regime'),
        analogue_20_observed=dists.get('20',{}).get('observed'),
        analogue_20_relative_median=number(dists.get('20',{}).get('iwm_relative_price_distribution',{}).get('median')),
        analogue_40_relative_median=number(dists.get('40',{}).get('iwm_relative_price_distribution',{}).get('median')),
        ttm_revenue_usd=number(reported_finance.get('ttm_revenue')),
        ttm_revenue_growth=number(reported_finance.get('ttm_revenue_growth')),
        ttm_operating_margin=number(reported_finance.get('ttm_operating_margin')),
        revenue_growth_persistence=number(estimates.get('baseline_growth')),gaap_margin_persistence=number(estimates.get('baseline_margin')),
        forecast_revenue_usd=number(estimates.get('baseline_revenue_usd')))
    valuation=q['valuation']; metrics=valuation.get('observed_metrics') or {}
    for key in ('dated_equity_value_b','simplified_enterprise_value_b','enterprise_to_trailing_revenue','trailing_fcf_yield','net_debt_b'):
        x[key]=number(metrics.get(key))
    reverse=(valuation.get('reverse') or {}).get('earnings',[]); reasonable=reverse[len(reverse)//2] if reverse else {}
    x['reverse_required_eps']=number(reasonable.get('required_eps'))
    x['reverse_assumed_pe']=number(reasonable.get('multiple'))
    lineage={'business':'arm_views.business.original_receipts / families',
             'forecast':'arm_views.provenance.forecast_sources', 'finance':'arm_views.provenance.finance_lineage',
             'valuation':'arm_views.provenance / arm_views.quantitative.valuation',
             'market':'arm_views.provenance.market_input_receipts'}
    groups={}
    for field,value in x.items():
        if value is None:
            continue
        market_clock=at_price if at_price is not None else cutoff
        group='business' if field in business_fields else 'forecast' if field in (
            'revenue_growth_persistence','gaap_margin_persistence','forecast_revenue_usd') else 'finance' if field.startswith('ttm_') else (
                'valuation' if field in metrics or field.startswith('reverse_') else 'market')
        bound={'business':source_at,'forecast':at_forecast,'finance':at_finance,'market':market_clock,
               'valuation':cutoff}[group]
        if field=='vwap_displacement':
            bound=cutoff  # Local partition readiness is checked at the cutoff. No vendor publication time is assumed.
        groups[field]={'group':group,'available_by':bound or cutoff,'clock_basis':'conservative local-availability bound',
                       'journal_receipt_path':lineage[group]}
    magnitude=any(x[k] is not None for k in ('guidance_revision_fraction','reported_operating_growth',
                                          'contract_guaranteed_usd','insider_purchase_usd'))
    economics=economic_snapshot(view,cutoff)
    trajectory=business.get('trajectory')
    if trajectory:
        from .business_state import validate_state
        if not validate_state(trajectory,cutoff) or clock(trajectory['known_at'])!=cutoff:
            raise ValueError('The business trajectory must be frozen at the original cutoff')
    completion=business.get('evidence_completion')
    if completion:
        from .evidence_completion import validate_completion
        validate_completion(completion,cutoff)
        if not trajectory or completion['state_id']!=trajectory['state_id']:
            raise ValueError('Local recovery must bind the associated business state')
    return {'schema':p['feature_schema'],'policy_digest':digest(p),'cutoff':cutoff,'values':x,'families':sorted(branches),
            'available':groups,'missing_fields':sorted(k for k,v in x.items() if v is None),
            'complete':bool(source_rows and magnitude and all(x[k] is not None for k in p['required_quantitative'])),
            'source_receipt_digest':digest({'business':source_rows,'quantitative':proof}),
            'novelty':business['novelty'],'materiality':{k:v['materiality'] for k,v in branches.items()},
            **({'event_economics':economics} if economics else {}),
            **({'business_trajectory':trajectory} if trajectory else {}),
            **({'evidence_completion':completion} if completion else {})}


def supplemental_windows(calendar,decision,p):
    return paper_windows(calendar,decision,tuple(h for h in p['descriptive_horizons'] if h!=40))


def price_path_statistics(series,days,entry_open,exit_open,p):
    """Use full in-window vendor days and the exit open. Exclude all later exit-day extrema."""
    path=[series.get(day) for day in days[:-1]]
    if any(not r or number(r.get('high')) is None or number(r.get('low')) is None or
            r['low']<=0 or r['high']<r['low'] for r in path):
        return {'mae':None,'mfe':None,'downside_tail_excursion':None,'excursion_basis':'censored_missing_or_inconsistent_ohlc',
                'missing_excursion_sessions':sum(not r or number(r.get('high')) is None or number(r.get('low')) is None or
                                                  r['low']<=0 or r['high']<r['low'] for r in path)}
    low=min([entry_open,exit_open,*[r['low'] for r in path]])/entry_open-1
    high=max([entry_open,exit_open,*[r['high'] for r in path]])/entry_open-1
    return {'mae':low,'mfe':high,'downside_tail_excursion':low<=p['downside_tail_return'],
            'excursion_basis':'Alpaca vendor daily OHLC during holding sessions plus exit open; no intraday sequencing claim',
            'path_source_receipt_hashes':sorted({r['digest'] for r in path})}


def kish(counts):
    return sum(counts)**2/sum(n*n for n in counts) if counts else 0.


def readiness(events,p,calendar,as_of):
    rated=[r for r in events if clock(r['maturity_at'])<=as_of]
    labeled=[r for r in rated if r['label_available_at'] and clock(r['label_available_at'])<=as_of]
    observed=[r for r in labeled if r['target'] is not None]
    usable=[r for r in observed if r['feature_complete']]
    issuers=Counter(r['cik'] for r in usable)
    dates=[date.fromisoformat(str(r['entry_session'])) for r in usable]
    quarters=Counter((d.year,(d.month-1)//3+1) for d in dates)
    disjoint=0; last=None
    for r in sorted(usable,key=lambda r:r['exit_session']):
        if last is None or r['entry_session']>last:
            last=r['exit_session']; disjoint+=1
    blocks=Counter(int(calendar.sessions.searchsorted(str(d)))//21 for d in dates)
    effective=min(disjoint,kish(list(issuers.values())),kish(list(blocks.values())))
    law=NormalDist(); g=p['readiness']
    z=law.inv_cdf(1-g['two_sided_alpha']/2)+law.inv_cdf(g['target_power'])
    mde=z*g['cluster_sd']/sqrt(effective) if effective else None
    stress=z*g['stress_cluster_sd']/sqrt(effective) if effective else None
    signal=g['maximum_mde']*sqrt(effective)/g['cluster_sd']
    critical=law.inv_cdf(1-g['two_sided_alpha']/2)
    power=1-law.cdf(critical-signal)+law.cdf(-critical-signal) if effective else None
    positive=sum(r['target']>0 for r in usable)
    minority=min(positive,len(usable)-positive)
    feature_fraction=sum(bool(r['feature_complete']) for r in rated)/len(rated) if rated else None
    outcome_fraction=len(observed)/len(rated) if rated else None
    top=max(quarters.values(),default=0)/len(usable) if usable else None
    checks={'usable_event_count':len(usable)>=g['usable_events'],'issuer_count':len(issuers)>=g['issuers'],
            'quarters':len(quarters)>=g['quarters'],'years':len({d.year for d in dates})>=g['years'],
            'nonoverlapping_windows':disjoint>=g['nonoverlapping_windows'],
            'quarter_concentration':top is not None and top<=g['maximum_quarter_share'],
            'feature_coverage':feature_fraction is not None and feature_fraction>=g['feature_coverage'],
            'outcome_coverage':outcome_fraction is not None and outcome_fraction>=g['outcome_coverage'],
            'class_balance':minority>=g['minimum_class_count'] and minority/len(usable)>=g['minimum_class_fraction'],
            'effective_information':mde is not None and mde<=g['maximum_mde']}
    return {'registered_events':len(events),'mature_windows':len(rated),'observed_primary':len(observed),
            'usable_training_examples':len(usable),'features_complete_among_mature':feature_fraction,'outcomes_complete_among_mature':outcome_fraction,
            'issuers':len(issuers),'quarters':len(quarters),'nonoverlap':disjoint,'effective_information_proxy':effective,
            'issuer_kish':kish(list(issuers.values())),'block_kish':kish(list(blocks.values())),
            'primary_mde':mde,'stress_mde':stress,'approximate_power_at_decision_effect':power,
            'positive_targets':positive,'nonpositive_targets':len(usable)-positive,
            'largest_quarter_share':top,'largest_issuer_share':max(issuers.values(),default=0)/len(usable) if usable else None,
            'family_coverage':dict(Counter(f for r in usable for f in r['families'])),
            'registered_family_coverage':dict(Counter(f for r in events for f in r['families'])),
            'censored_primary':sum(r['outcome_status']=='censored' for r in labeled),'readiness_checks':checks,
            'readiness_passed':all(checks.values()),'blockers':[k for k,v in checks.items() if not v]}
