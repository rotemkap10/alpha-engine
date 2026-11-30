"""Count reconstructable ownership episodes without requesting documents or forward prices."""
from collections import Counter, defaultdict
from datetime import date
import duckdb
import exchange_calendars

from alpha_engine.disclosures.context import clock
from alpha_engine.features.analogue_library import action_maps, archive, attach, connect, valid_halt_archive
from alpha_engine.insider.rules import NY, behavior, senior_officer
from phase19_formation import link_identities
from phase23_history import LOCK, predictor_liquidity

OWNERSHIP_FIELDS=r"""
WITH single_owner AS (
  SELECT source_id,accession,min(owner_cik) owner_cik,bool_or(director) director,bool_or(officer) officer,
         bool_or(ten_percent) ten_percent,min(officer_title) officer_title
  FROM owners GROUP BY 1,2 HAVING count(*)=1 AND count(owner_cik)=1
)
SELECT f.issuer_cik AS cik,f.accession,f.ticker,f.available_at,f.acceptance_at,f.plan_10b5_1,
       o.owner_cik,o.officer,o.director,o.ten_percent,o.officer_title,t.value,t.transaction_date,
       t.economic_fingerprint,t.classification
FROM historical_filings f JOIN single_owner o USING(source_id,accession)
JOIN transactions t USING(source_id,accession)
WHERE f.filing_date>=? AND f.form='4' AND NOT t.derivative AND t.direct_indirect='D'
 AND NOT coalesce(t.equity_swap,false) AND t.value>0 AND t.economic_fingerprint IS NOT NULL
 AND NOT coalesce(f.plan_10b5_1,false) AND t.transaction_date<=f.filing_date AND len(t.evidence_footnote_ids)>0
 AND regexp_matches(coalesce(t.security_title,''),'(?i)\b(common|ordinary)\b')
 AND t.classification IN ('verified_open_market_purchase','verified_open_market_sale')
ORDER BY f.available_at,f.accession,t.source_row
"""


def records(db,sql,args):
    query=db.execute(sql,args)
    names=[c[0] for c in query.description]
    return [dict(zip(names,r)) for r in query.fetchall()]


def calendar_episodes(purchases,sessions,span):
    groups={}; out=[]
    for r in purchases:
        issuer=r['cik']
        ix=int(sessions.searchsorted(str(r.get('anchor_session',r['available_at'].astimezone(NY).date()))))
        prior=groups.get(issuer)
        if not prior or ix-prior['start_index']>=span:
            day=sessions[ix].date()
            prior={'id':f'{issuer}:{day}','first':r,'start_index':ix,'last_index':ix,'day':day,'lines':[]}
            groups[issuer]=prior
            out.append(prior)
        prior['last_index']=ix
        prior['lines'].append(r)
    return out


def inventory(settings,events,p):
    rule=p['insider_inventory']; cal=exchange_calendars.get_calendar('XNYS',start='2015-08-01',end='2023-02-01'); start=date.fromisoformat(rule['development_start'])
    with duckdb.connect(str(settings.data_dir/'event_intelligence/insider.duckdb'),read_only=True,
                        config={'threads':1,'memory_limit':'512MiB','max_temp_directory_size':'512MiB'}) as db:
        db.execute("SET TimeZone='UTC'")
        bulk=records(db,"""SELECT count(*) line_count,count_if(NOT t.derivative AND t.transaction_code='P') p_non_derivative,
          count_if(NOT t.derivative AND t.transaction_code='P' AND t.direct_indirect='D') p_direct,
          count_if(NOT t.derivative AND t.transaction_code='P' AND t.direct_indirect='I') p_indirect,
          count_if(NOT t.derivative AND t.transaction_code='P' AND t.classification='verified_open_market_purchase') archive_explicit,
          count_if(NOT t.derivative AND t.transaction_code='P' AND f.form='4/A') p_amendment,
          count_if(NOT t.derivative AND t.transaction_code='P' AND f.acceptance_at IS NOT NULL) p_precise_clock
          FROM historical_filings f JOIN transactions t USING(source_id,accession) WHERE f.filing_date>=? AND f.form IN ('4','4/A')""",[start])[0]
        archive_total=db.execute("""SELECT count(*) FROM transactions t JOIN sources s USING(source_id) WHERE s.kind='archive'""").fetchone()[0]
        lines=records(db,OWNERSHIP_FIELDS,[rule['behavior_warmup']])
        amends=records(db,"""SELECT DISTINCT f.issuer_cik cik,o.owner_cik,t.economic_fingerprint,f.available_at
           FROM historical_filings f JOIN owners o USING(source_id,accession)
           JOIN transactions t USING(source_id,accession)
           WHERE f.form='4/A' AND f.filing_date>=? AND t.transaction_code='P' AND NOT t.derivative
             AND t.economic_fingerprint IS NOT NULL AND o.owner_cik IS NOT NULL""",[start])
    changes=defaultdict(list)
    for r in amends:
        changes[(r['cik'],r['owner_cik'],r['economic_fingerprint'])].append(r['available_at'])
    histories=defaultdict(list); seen=set(); purchases=[]; duplicate=0
    for r in lines:
        owner=(r['cik'],r['owner_cik']); key=(*owner,r['economic_fingerprint'])
        if key in seen:
            duplicate+=1
            continue
        seen.add(key)
        earlier_amend=any(t<=r['available_at'] for t in changes[key])
        histories[owner].append({'date':r['transaction_date'],'available_at':r['available_at'],'ambiguous':earlier_amend})
        if r['classification']=='verified_open_market_purchase' and r['transaction_date']>=start and not earlier_amend:
            purchases.append(r)
    episodes=calendar_episodes(sorted(purchases,key=lambda r:(r['available_at'],r['accession'])),cal.sessions,rule['episode_sessions'])
    lookup=[{'event_id':r['id'],'cik':r['first']['cik'],'decision_session':r['day'],'form_symbol':r['first']['ticker']}
            for r in episodes if r['day']<LOCK]
    _,identity,reference,_=archive(settings)
    with connect(settings) as db:
        attach(db,identity)
        matches=link_identities(db,lookup)
        splits,regular,other,official=action_maps(settings,db,reference,LOCK)
    halts=valid_halt_archive(settings)
    trailing=[]
    for r in episodes:
        hit=matches.get(r['id']); ix=r['start_index']
        if not hit or ix<60 or cal.sessions[ix-60].date()<hit['identity_start']:
            continue
        a,b=cal.sessions[ix-60].date(),cal.sessions[ix-1].date()
        ticker=hit['ticker']
        if not any(a<=day<=b for day in splits.get(ticker,set())|other.get(ticker,set())|official.get(r['first']['cik'],set())|halts):
            trailing.append({'id':r['id'],'ticker':ticker,'day':b})
    liq=predictor_liquidity(settings,trailing,cal,60)
    leads=defaultdict(list)
    strict=[e for e in events if e['family']=='insider' and e['status']=='source_verified' and e['positive']]
    strict_accessions={e['accession'] for e in strict}
    original_rows=[]
    for e in strict:
        t=clock(e['acceptance_at'])
        d=cal.date_to_session(t.astimezone(NY).date(),direction='next')
        if cal.session_open(d).to_pydatetime()<=t:
            d=cal.next_session(d)
        original_rows.append({'cik':e['cik'],'available_at':t,'anchor_session':d.date()})
    strict_episodes=calendar_episodes(sorted(original_rows,key=lambda r:r['available_at']),cal.sessions,rule['episode_sessions'])
    for e in events:
        if e['family']!='insider' and e['status']=='source_verified' and e['acceptance_at']:
            leads[e['cik']].append(clock(e['acceptance_at']))
    totals=Counter(); details=[]
    years=Counter(); owners=Counter()
    for r in episodes:
        first=r['first']; cik=first['cik']; clock0=first['available_at']; ix=r['start_index']; day=r['day']
        if day>=LOCK:
            totals['proxy_decision_crosses_boundary']+=1
            continue
        years[day.year]+=1
        anchor_owner=first['owner_cik']; pattern=behavior(day.year,histories[cik,anchor_owner],archive_years_complete=range(2013,2023))
        owners[pattern]+=1
        members=r['lines']; at_anchor=[m for m in members if m['available_at']==clock0]
        ticker=matches.get(r['id'],{}).get('ticker')
        prior=liq.get(r['id']); tradeable=bool(prior and prior[0]==60 and prior[1]>=rule['minimum_operational_liquidity'] and prior[2]>=rule['minimum_prior_close'])
        w_end=cal.sessions[ix+21].date() if ix+21<len(cal.sessions) else LOCK
        corresponding=frozenset(x['owner_cik'] for x in members)
        same_day_threshold=sum(x['value'] for x in at_anchor)>=100_000
        flags={
            'dated_identity':bool(ticker and matches[r['id']]['figi']),
            'matched_identity_and_trailing_liquidity':tradeable,
            'liquidity_unknown_or_partial':not prior or prior[0]<60,
            'identity_interval_ends_before_20_exit':bool(ticker and matches[r['id']]['identity_end']<=w_end and w_end<LOCK),
            'known_action_or_venue_halt_within_20_candidates_only':bool(ticker and w_end<LOCK and any(day<=t<=w_end for t in
                splits.get(ticker,set())|other.get(ticker,set())|official.get(cik,set())|halts)),
            'single_anchor_senior_officer':bool(first['officer'] and senior_officer(first['officer_title'])),
            'single_anchor_director':bool(first['director']),
            'single_anchor_ten_percent_owner':bool(first['ten_percent']),
            'anchor_at_least_100k_structured_estimate':same_day_threshold,
            'cluster_at_first_clock_two_owners':len({x['owner_cik'] for x in at_anchor})>=2,
            'cluster_two_owners_when_later_filings_arrived':len(corresponding)>=2,
            'repeat_purchase_lines':len(members)>1,
            'related_retained_other_event_at_anchor':any(cal.sessions[max(0,ix-4)].date()<=t.astimezone(NY).date() and t<=clock0 for t in leads[cik]),
            'original_acceptance_in_structured_archive':first['acceptance_at'] is not None,
            'plan_status_unknown':first['plan_10b5_1'] is None}
        totals.update({k:int(v) for k,v in flags.items()})
        details.append({'episode_id':r['id'],'cik':cik,'day':day,'first_accession':first['accession'],'proxy_at':clock0,
                        'number_of_lines':len(members),'first_value_usd_unverified_currency':first['value'],'behavior':pattern,**flags})
    return {'archive_all_transaction_rows':archive_total,'2016_2022_bulk_line_counts':bulk,
            'eligible_archive_proxy_lines':len(purchases),'duplicates_suppressed_across_eligible_purchase_sale_lines':duplicate,
            'archive_proxy_episodes':len(details),'proxy_issuers':len({r['cik'] for r in details}),'episodes_by_year':years,
            'conditions':totals,'behavior_at_first_clock':owners,'phase19_strict_original_events':len(strict),
            'phase19_strict_original_issuers':len({e['cik'] for e in strict}),
            'phase19_original_five_session_issuer_episodes':len(strict_episodes),
            'phase19_original_accessions_also_in_proxy_lines':len(strict_accessions&{r['accession'] for r in purchases}),
            'proxy_episode_details':details,'new_strict_originals_established':0,'forward_outcomes_read':0}
