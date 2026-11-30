"""Source and point-in-time formation for the registered filing-magnitude diagnostic."""
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date, timedelta
from hashlib import sha256
from math import sqrt
from statistics import NormalDist
from zipfile import ZipFile
import json
import re

import exchange_calendars
import pyarrow as pa

from alpha_engine.data.storage import Store
from alpha_engine.disclosures.context import clock
from alpha_engine.features.analogue_library import action_maps, archive, attach, conflicts, valid_halt_archive
from alpha_engine.insider.rules import NY
from phase19_formation import kish, link_identities

LOCK=date(2023,1,1)
IWM='IWM'
FORMS=('8-K','10-Q','10-K','8-K/A','10-Q/A','10-K/A')
NS='https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip#'


def quarter(day):
    return f'{day.year}Q{(day.month-1)//3+1}'


def load(path):
    return json.loads(path.read_bytes())


def read_filings(settings,p):
    begin=date.fromisoformat(p['development_start'])-timedelta(days=20)
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as db:
        rows=db.query("""SELECT cik,accession,form,filed_date,period_end,acceptance_at,acceptance_raw,items,source_url,payload_sha256
            FROM filings WHERE provider='sec' AND filed_date>=? AND filed_date<? AND form IN (SELECT unnest(?::VARCHAR[]))
            ORDER BY acceptance_at NULLS LAST,cik,accession LIMIT ?""",[begin,LOCK,list(FORMS),p['maximum_filing_metadata']+1])
        cap=db.query("""SELECT count(*) AS observations FROM historical_security_market_cap
                         WHERE session>=? AND session<?""",[p['development_start'],LOCK])[0]
    if len(rows)>p['maximum_filing_metadata']:
        raise ValueError('Filing metadata budget exceeded')
    return rows,cap['observations']


def exact_seconds(r):
    raw=r['acceptance_raw'] or ''
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})',raw):
        return False
    try:
        stated=clock(raw)
    except ValueError:
        return False
    return stated==r['acceptance_at'] and stated.date()<LOCK


def accepted(r):
    return (exact_seconds(r) and bool(re.fullmatch('[a-f0-9]{64}',r['payload_sha256'] or ''))
            and r['source_url'].startswith(NS))


def main_form(r):
    return r['form'] in ('10-Q','10-K') or (r['form']=='8-K' and '2.02' in (r['items'] or '').replace(' ','').split(','))


def calendar():
    return exchange_calendars.get_calendar('XNYS',start='2019-10-01',end='2023-01-10')


def anchors(rows,cal,p):
    days=[d.date() for d in cal.sessions]
    opens=[cal.session_open(d).to_pydatetime() for d in cal.sessions]
    closes=[cal.session_close(d).to_pydatetime() for d in cal.sessions]
    primary=[r for r in rows if main_form(r) and accepted(r)]
    episodes={}; output=[]; blocked=Counter(); examined=[]
    start=date.fromisoformat(p['development_start'])
    for r in sorted(primary,key=lambda r:(r['acceptance_at'],r['cik'],r['accession'])):
        t=r['acceptance_at']
        target=bisect_right(opens,t)
        if not p['lookback']+1<=target<len(days)-1:
            continue
        if target-episodes.get(r['cik'],-1000)<p['episode_sessions']:
            if r['filed_date']>=start:
                blocked['issuer_episode_repeat']+=1
            continue
        episodes[r['cik']]=target
        if r['filed_date']<start:
            continue
        previous=target-1
        examined.append(r)
        if days[target]<start or days[target+1]>=LOCK:
            blocked['event_or_maturity_boundary']+=1
            continue
        if not closes[previous]<=t<opens[target]:
            blocked['inside_regular_session_or_at_open']+=1
            continue
        if any(closes[j]-opens[j]!=timedelta(minutes=390) for j in (previous,target)):
            blocked['shortened_bordering_session']+=1
            continue
        local=t.astimezone(NY)
        half='after_close' if local.date()==days[previous] else 'before_open' if local.date()==days[target] else 'non_session'
        output.append({**r,'event_id':f"{r['cik']}:{r['accession']}",'decision_session':days[target],
            'prev_session':days[previous],'trail_start':days[previous-p['lookback']],
            'target_index':target,'maturity_at':opens[target+1], 'time_bucket':half,'form_symbol':None})
    kept=[r for r in rows if r['filed_date']>=start]
    potential=[r for r in kept if main_form(r)]
    included=[r for r in primary if r['filed_date']>=start]
    return output,{'all_filing_rows':len(kept),'all_issuers':len({r['cik'] for r in kept}),
                   'all_forms':dict(Counter(r['form'] for r in kept)),
                   'all_matching_acceptance_seconds':sum(map(exact_seconds,kept)),
                   'all_exact_source_clocks':sum(map(accepted,kept)),
                   'all_filing_date_only_or_unverified':sum(not exact_seconds(r) for r in kept),
                   'potential_primary_filing_rows_before_clock_gate':len(potential),
                   'potential_primary_issuers_before_clock_gate':len({r['cik'] for r in potential}),
                   'candidate_filing_rows':len(included),
                   'candidate_issuers':len({r['cik'] for r in included}),'candidate_forms':dict(Counter(r['form'] for r in included)),
                   'candidate_precise_clocks':len(included),
                   'deduplicated_issuer_episodes':len(examined),'deduplicated_issuers':len({r['cik'] for r in examined}),
                   'off_hours':len(output),'clock_and_duplicate_exclusions':blocked}


def source_audit(settings,rows,roster,p):
    sample=defaultdict(list)
    for r in rows:
        if r['filed_date']>=date.fromisoformat(p['development_start']) and accepted(r) and main_form(r):
            sample[r['filed_date'].year,r['form']].append(r)
    matched=0; checked=[]
    path=settings.data_dir/'raw/sec_bulk/filings.zip'
    seal=load(path.with_suffix('.json'))
    with ZipFile(path) as z:
        for group in sorted(sample):
            picked=sorted(sample[group],key=lambda r:sha256((p['version']+r['accession']).encode()).digest())[:p['source_audit_per_year_form']]
            for r in picked:
                member,archive_sha=r['source_url'][len(NS):].split(';sha256=',1)
                if archive_sha!=seal['sha256']:
                    raise ValueError('SEC metadata points to a different archive receipt')
                body=z.read(member); x=json.loads(body)
                f=x.get('filings',{}).get('recent',x)
                i=f['accessionNumber'].index(r['accession'])
                ok=(sha256(body).hexdigest()==r['payload_sha256'] and clock(f['acceptanceDateTime'][i])==r['acceptance_at']
                    and f['form'][i]==r['form'] and (f['items'][i] or None)==(r['items'] or None))
                matched+=ok
                checked.append({'accession':r['accession'],'form':r['form'],'member':member,'exact':ok})
    timing=settings.data_dir/'reports/phase3d_pead_v1/timing_evidence.jsonl'
    corroborated={}; exhibits={}
    with timing.open() as f:
        for line in f:
            r=json.loads(line); a=r['archive_receipts'].get('candidate_accession')
            if a and r['archive_verified']:
                exhibits[a]=r['item_acceptance_at']
            public=r.get('public_evidence') or {}
            if a and r.get('public_clock_class') in ('before_US_open','at_or_after_regular_US_close_clock') and public.get('at'):
                corroborated[a]=public
    mapped={r['accession'] for r in roster}
    return {'exact_raw_archive_sample_matches':matched,'raw_archive_sample_cases':len(checked),'archive_sample':checked,
            'retained_phase3d_original_exhibit_accessions':len(exhibits),'matched_eligible_original_exhibits':len(mapped&set(exhibits)),
            'known_corrob_public_minute_accessions':len(corroborated),'matched_eligible_known_public_minutes':len(mapped&set(corroborated)),
            'primary_clock_basis':'SEC acceptance proxy. Public or wire release may have a different time.'}


def pinned_paths(settings):
    _,_,_,files=archive(settings)
    return [str(p) for p in files if '2019-11'<=p.stem<'2023-01']


def stage_bars(db,files,rows):
    keys=[{'ticker':r['ticker'],'first':r['trail_start'],'last':r['prev_session']} for r in rows]
    keys.extend({'ticker':IWM,'first':r['trail_start'],'last':r['prev_session']} for r in rows)
    db.register('ranges',pa.Table.from_pylist(keys))
    db.execute("""CREATE TEMP TABLE p24_trailing AS
        SELECT ticker,session,close,high,low,volume FROM (
          SELECT p.ticker,p.session,p.close,p.high,p.low,p.volume,p.valid_ohlcv,p.valid_window_start,p.source_sha256,
                 count(*) OVER(PARTITION BY p.ticker,p.session) AS n
          FROM read_parquet(?) p SEMI JOIN ranges r ON p.ticker=r.ticker AND p.session BETWEEN r.first AND r.last
          SEMI JOIN trading_days ON trading_days.session=p.session
          ANTI JOIN conflicts c ON p.ticker=c.ticker AND p.session=c.session
          WHERE p.session>=DATE '2019-11-01' AND p.session<DATE '2023-01-01'
        ) WHERE n=1 AND valid_ohlcv AND valid_window_start AND
                close>0 AND high>0 AND low>0 AND volume>0 AND source_sha256 IS NOT NULL""",[files])


def prepare(settings,db,cases,cal,p):
    _,identity,reference,_=archive(settings)
    attach(db,identity)
    linked=link_identities(db,cases)
    split,normal,other,official=action_maps(settings,db,reference,LOCK)
    halts=valid_halt_archive(settings)
    action_exits=defaultdict(set)
    membership=[str(reference/f'membership_{year}.parquet') for year in (2019,2020,2021,2022)]
    for figi,day in db.execute("""SELECT DISTINCT share_class_figi,try_cast(substr(delisted_at_raw,1,10) AS DATE)
           FROM read_parquet(?) WHERE ref_session<DATE '2023-01-01' AND active_snapshot=false
           AND share_class_figi IS NOT NULL AND try_cast(substr(delisted_at_raw,1,10) AS DATE)<DATE '2023-01-01'""",[membership]).fetchall():
        action_exits[figi].add(day)
    db.register('conflicts',conflicts(settings))
    exclusions=Counter()
    assets=[]
    for r in cases:
        s=linked.get(r['event_id']); start=r['trail_start']; event=r['decision_session']
        if not s or not s['figi'] or not s['identity_sha256']:
            exclusions['no_unique_dated_share_class']+=1
            continue
        if s['identity_start']>start or s['identity_end']<=event:
            exclusions['identity_continuity']+=1
            continue
        ticker=s['ticker']
        if ticker in (IWM,'SPY'):
            exclusions['benchmark_as_asset']+=1
            continue
        unstable=set().union(split[ticker],split[IWM],other[ticker],other[IWM],official[r['cik']],halts,action_exits[s['figi']])
        if any(start<d<=r['prev_session'] for d in unstable):
            exclusions['trailing_action_or_halt']+=1
            continue
        end_censor=event in unstable or event in normal[ticker] or event in normal[IWM]
        assets.append({**r,'ticker':ticker,'figi':s['figi'],'identity_sha256':s['identity_sha256'],'later_action_censor':end_censor})
    if not assets:
        return [],{'unique_dated_share_class':len(linked),'exclusions':exclusions,'final_eligible':0}
    files=pinned_paths(settings)
    db.register('trading_days',pa.table({'session':pa.array([d.date() for d in cal.sessions],type=pa.date32())}))
    stage_bars(db,files,assets)
    db.register('formation',pa.Table.from_pylist([{k:r[k] for k in ('event_id','ticker','prev_session','trail_start','decision_session')} for r in assets]))
    trail=db.execute("""WITH pairing AS (
        SELECT f.event_id,a.session,a.close,b.close AS mc,a.high,a.low,a.volume
        FROM formation f JOIN p24_trailing a ON f.ticker=a.ticker AND a.session BETWEEN f.trail_start AND f.prev_session
        JOIN p24_trailing b ON b.ticker='IWM' AND b.session=a.session
      ), movements AS (
        SELECT *,ln(close/lag(close) OVER w) AS r,ln(mc/lag(mc) OVER w) AS m
        FROM pairing WINDOW w AS (PARTITION BY event_id ORDER BY session)
      )
      SELECT event_id,count(*),stddev_samp(r-m),stddev_samp(r),stddev_samp(m),
             CASE WHEN var_samp(m)>0 THEN sqrt(greatest(0.,var_samp(r)-covar_samp(r,m)*covar_samp(r,m)/var_samp(m))) END,
             sqrt(avg(least(r,0)*least(r,0)) FILTER (WHERE r IS NOT NULL)),
             avg(volume), avg(close*volume),avg(ln(high/low)),ln(last(close ORDER BY session)/first(close ORDER BY session))
      FROM movements GROUP BY 1""").fetchall()
    names=('n','vol_excess','vol_asset','vol_market','vol_idio','vol_down','volume','dollar_volume','range','momentum')
    features={r[0]:dict(zip(names,r[1:])) for r in trail}
    # The pre-gate target-path projection uses row/identity/validity metadata only. It returns no price, volume amount or return.
    marks=db.execute("""WITH needed AS (
        SELECT event_id,ticker,decision_session AS session FROM formation
        UNION ALL SELECT event_id,'IWM',decision_session FROM formation
        UNION ALL SELECT event_id,'SPY',decision_session FROM formation),
      check_keys AS (
        SELECT n.event_id,n.ticker,n.session,count(*) AS n,
               bool_and(p.valid_ohlcv AND p.valid_window_start AND p.source_sha256 IS NOT NULL AND p.volume>0) AS valid
        FROM read_parquet(?) p JOIN needed n ON n.ticker=p.ticker AND n.session=p.session
        ANTI JOIN conflicts c ON p.ticker=c.ticker AND p.session=c.session
        WHERE p.session>=DATE '2020-01-01' AND p.session<DATE '2023-01-01'
        GROUP BY 1,2,3)
      SELECT f.event_id,count_if((k.ticker=f.ticker OR k.ticker='IWM') AND k.n=1 AND k.valid),
                        count_if(k.ticker='SPY' AND k.n=1 AND k.valid)
      FROM formation f LEFT JOIN check_keys k USING(event_id) GROUP BY 1""",[files]).fetchall()
    indicators={e:(n,spy) for e,n,spy in marks}
    out=[]; trailing=0
    for r in assets:
        f=features.get(r['event_id'])
        if not f or f['n']!=p['lookback']+1 or f['vol_excess'] is None or f['vol_excess']<=0 or f['vol_idio'] is None:
            exclusions['partial_or_degenerate_trailing_marks']+=1
            continue
        trailing+=1
        if r['later_action_censor']:
            exclusions['target_action_halt_or_ex_dividend']+=1
            continue
        n,spy=indicators[r['event_id']]
        if n!=2:
            exclusions['missing_or_conflicting_target_bar_metadata']+=1
            continue
        out.append({**r,'features':f,'spy_metadata':spy==1})
    vs=settings.data_dir/'processed/massive_enrichment/development/daily_vwap'
    vfiles=[str(x) for x in sorted(vs.glob('????-??.parquet')) if '2019-11'<=x.stem<'2023-01']
    vwap={e for (e,) in db.execute("""SELECT DISTINCT f.event_id FROM formation f JOIN read_parquet(?) v
              ON v.ticker=f.ticker AND v.session=f.prev_session
              WHERE v.session<DATE '2023-01-01' AND v.vwap>0 AND v.positive_grouped_activity
                AND NOT v.grouped_close_conflict""",[vfiles]).fetchall()} if vfiles else set()
    return out,{'unique_dated_share_class':sum(bool(s.get('figi') and s.get('identity_sha256')) for s in linked.values()),
                'continuous_dated_identity':len(assets)+exclusions['trailing_action_or_halt'],
                'after_trailing_action_checks':len(assets),'compatible_pre_event_features':trailing,
                'final_eligible':len(out),'benchmark_spy_comparable_row_presence':sum(r['spy_metadata'] for r in out),
                'optional_previous_vwap_count_before_target_screen':len(vwap),
                'optional_previous_vwap_count_final':sum(r['event_id'] in vwap for r in out),
                'excluded':exclusions,'development_month_files':len(files)}


def readiness(events,summary,audit,p):
    g=p['gate']; start=date.fromisoformat(p['validation_start'])
    test=[r for r in events if r['decision_session']>=start]
    training=[r for r in events if r['maturity_at'].date()<start]
    q=Counter(quarter(r['decision_session']) for r in test)
    firms=Counter(r['cik'] for r in test)
    blocks=Counter(r['target_index']//21 for r in test)
    per_day=Counter(r['decision_session'] for r in test)
    n=len(test); largest=max(q.values(),default=0)/n if n else None
    effective=min(kish(blocks.values()),kish(firms.values()),len(per_day))
    normal=NormalDist(); z=normal.inv_cdf(1-g['alpha']/2)+normal.inv_cdf(g['power'])
    mde=z*g['cluster_sd']/sqrt(effective) if effective else None
    stress=z*g['stress_cluster_sd']/sqrt(effective) if effective else None
    linked=summary.get('continuous_dated_identity',0)
    coverage=len(events)/linked if linked else None
    checks={'initial_train':len(training)>=g['minimum_initial_train'] and len({r['cik'] for r in training})>=g['minimum_initial_train_issuers'],
        'validation_events':n>=g['minimum_validation_events'],'validation_issuers':len(firms)>=g['minimum_validation_issuers'],
        'validation_quarters':len(q)>=g['minimum_validation_quarters'],'calendar_concentration':largest is not None and largest<=g['maximum_validation_quarter_fraction'],
        'metadata_outcome_coverage':coverage is not None and coverage>=g['minimum_eligible_share_of_linked'],
        'source_integrity':audit['exact_raw_archive_sample_matches']==audit['raw_archive_sample_cases'] and audit['raw_archive_sample_cases']>0,
        'effective_coverage':effective>=g['minimum_effective_clusters'] and mde is not None and mde<=g['maximum_mde']}
    return {'checks':checks,'pass':all(checks.values()),'train_events':len(training),'train_issuers':len({r['cik'] for r in training}),
        'validation_events':n,'validation_issuers':len(firms),'validation_quarters':q,'maximum_validation_quarter_fraction':largest,
        'validation_dates':len(per_day),'occupied_time_blocks':len(blocks),'kish_time_blocks':kish(blocks.values()),
        'validation_events_by_21_session_block':dict(sorted(blocks.items())),
        'kish_issuers':kish(firms.values()),'effective_information_proxy':effective,'primary_hypothetical_mde':mde,
        'stress_hypothetical_mde':stress,'coverage_of_continuous_dated_identity':coverage}
