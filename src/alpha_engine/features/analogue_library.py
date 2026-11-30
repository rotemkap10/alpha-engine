"""Bounded archive reads with separate formation, current context and historical marks."""
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import date, timedelta
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import shutil

import duckdb
import exchange_calendars
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.disclosures.context import Context, closed_sessions
from .analogue_state import BASIS_START, LOOKBACK, anchors, cutoff_minutes, development_files, state_rows, window_indexes
from .conditional_paths import save_json
from .phase6a_inputs import cited_universe
from .research_universe import LOCK
from .source import grid

VENUES = ('XNYS','XNAS','XASE','ARCX','BATS','XCHI','IEXG','MEMX','LTSE','XPSX','XPHL','XCIS')
STATS = ('market_volatility','median_dollar_volume','beta','slope_20','simple_momentum_log_20')
GUARD = 20*2**30
MASSIVE_REPORT = 'massive_developer'


def sha(path):
    with Path(path).open('rb') as fd:
        return file_digest(fd,'sha256').hexdigest()


def guard(root):
    root.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(root).free<GUARD+2*2**30:
        raise RuntimeError('Insufficient disk for the 20 GiB reserve and bounded archive workspace')


def connect(settings,tmp=None):
    con=duckdb.connect(config={'threads':1,'memory_limit':f'{min(settings.storage.memory_mib,512)}MiB',
                               'max_temp_directory_size':f'{min(settings.storage.temp_limit_mib,768)}MiB',
                               'preserve_insertion_order':'false'})
    if tmp:
        con.execute("SET temp_directory="+literal(tmp))
    return con


def literal(p):
    return "'"+str(p).replace("'","''")+"'"


def archive(settings):
    base=settings.data_dir/'processed/massive_developer'
    identity=base/'development/quality/identity_windows.parquet'
    reference=base/'reference'
    return base,identity,reference,development_files(base)


def conflicts(settings):
    root=settings.data_dir/'reports'/MASSIVE_REPORT
    a=json.loads((root/'acceptance.json').read_text())['raw_close_comparison']['close']['largest_discrepancies']
    b=json.loads((root/'requalification.json').read_text())['unresolved_alpaca_close_comparisons']
    return pa.Table.from_pylist([{'session':date.fromisoformat(day),'ticker':ticker} for day,ticker in sorted({
        (r.get('session') or r['day'],r['ticker']) for r in a+b if (r.get('session') or r['day'])<LOCK.isoformat()})],
        schema=pa.schema([('session',pa.date32()),('ticker',pa.string())]))


def action_maps(settings, con, reference, before):
    rows=con.execute('''SELECT ticker,effective_session,action_kind,detail,cash_amount FROM read_parquet(?,union_by_name=true)
                       WHERE effective_session<? AND effective_session IS NOT NULL''',
                   [[str(reference/'splits.parquet'),str(reference/'dividends.parquet')],before]).fetchall()
    splits, usual, other, issuer=defaultdict(set),defaultdict(set),defaultdict(set),defaultdict(set)
    for ticker,day,kind,detail,cash in rows:
        if kind=='splits':
            splits[ticker].add(day)
        elif detail and detail.casefold()=='recurring' and cash is not None and cash>0:
            usual[ticker].add(day)
        else:
            other[ticker].add(day)
    for cik,group in cited_universe(settings).official.items():
        for value in group:
            if value['basis']!='cash_per_old_share' and value.get('market_session') and date.fromisoformat(value['market_session'])<before:
                issuer[int(cik)].add(date.fromisoformat(value['market_session']))
    return splits,usual,other,issuer


def attach(con, identity):
    con.execute(f'''CREATE TEMP VIEW identity AS SELECT segment,cik,ticker,share_class_figi,ref_session,end_day,source_blob_sha256
               FROM read_parquet({literal(identity)}) WHERE ref_session<DATE '{LOCK}' AND cik IS NOT NULL''')


def stage_months(con, paths, work):
    for k,path in enumerate(paths):
        out=work/f'{path.stem}.parquet'
        con.execute(f'''COPY (WITH p AS (
               SELECT session,ticker,close,volume,valid_ohlcv,valid_window_start, count(*) OVER(PARTITION BY session,ticker) AS n
               FROM read_parquet({literal(path)}) WHERE session<DATE '{LOCK}' )
              SELECT i.segment,i.ticker,i.cik,i.share_class_figi,p.session,p.close,p.volume,
                     CAST(hash(i.segment)%16 AS INTEGER) AS bucket
              FROM p JOIN identity i ON p.ticker=i.ticker AND p.session>=i.ref_session AND p.session<i.end_day
              ANTI JOIN conflicts c ON p.ticker=c.ticker AND p.session=c.session
              WHERE p.n=1 AND p.valid_ohlcv AND p.valid_window_start AND p.close>0 AND p.volume>0
              ORDER BY bucket,segment,session)
            TO {literal(out)} (FORMAT parquet,COMPRESSION zstd,ROW_GROUP_SIZE 16384)''')
    return sorted(work.glob('????-??.parquet'))


def dense(days, session, values):
    fill=np.full(len(days),np.nan,dtype=float)
    dates=np.array(days,dtype='datetime64[D]')
    actual=np.array(session,dtype='datetime64[D]')
    indices=np.searchsorted(dates,actual)
    if np.any(indices>=len(days)) or np.any(dates[indices]!=actual) or np.any(indices[1:]<=indices[:-1]):
        raise ValueError('Archive contained duplicate or out-of-grid keys')
    fill[indices]=values
    return fill,indices


def blocked_marks(days, groups):
    blocked=set().union(*groups)
    return np.array([d in blocked for d in days],dtype=bool)


def feature_schema(p):
    f=[('t',pa.int16()),('state',pa.date32()),('segment',pa.string()),('ticker',pa.string()),('cik',pa.int64()),('figi',pa.string())]
    return pa.schema(f+[(n,pa.float64()) for n in p['predictors']+list(STATS)])


def valid_halt_archive(settings):
    # These are documented broad venue halts in the pinned earlier research, not outcomes.
    return {date.fromisoformat(x) for x in cited_universe(settings).halt_sessions if date.fromisoformat(x)<LOCK}


def build(settings,root,p,policy_hash):
    guard(root)
    dest=root/'formation.parquet'; manifest=root/'formation.json'
    if dest.exists() and manifest.exists():
        pin=json.loads(manifest.read_text())
        if pin['policy_sha256']==policy_hash and sha(dest)==pin['feature_library_sha256']:
            return pin
        raise ValueError('Formation library or policy changed. Retain prior evidence under a separately named version')
    start=perf_counter(); _,identity,reference,files=archive(settings)
    days,_,_=grid(BASIS_START,LOCK)
    calendar=exchange_calendars.get_calendar('XNYS',start=str(BASIS_START),end='2023-01-07')
    mi=cutoff_minutes(calendar,days)
    start_date=date.fromisoformat(p['calibration_start']); retrieval=date.fromisoformat(p['retrieval_start'])
    ts=np.array([int(t) for t in anchors(days) if days[t]>=start_date and (days[t]<retrieval or window_indexes(int(t),40,days))],dtype=np.int32)
    counts=Counter(); temp_peak=0; schema=feature_schema(p); tx=dest.with_suffix('.pending')
    with TemporaryDirectory(dir=root,prefix='formation-work-') as temp:
        work=Path(temp)
        with connect(settings,work/'spill') as con:
            attach(con,identity)
            con.register('conflicts',conflicts(settings))
            s,d,o,c=action_maps(settings,con,reference,LOCK)
            halt=valid_halt_archive(settings)
            m=con.execute('''SELECT session,close FROM read_parquet(?) WHERE ticker='IWM' AND session<?
                AND valid_ohlcv AND valid_window_start AND close>0 AND volume>0
                QUALIFY count(*) OVER(PARTITION BY session)=1 ORDER BY session''',[[str(x) for x in files],LOCK]).fetchall()
            market,_=dense(days,[r[0] for r in m],[r[1] for r in m])
            packed=stage_months(con,files,work)
            temp_peak=sum(x.stat().st_size for x in packed)
            with pq.ParquetWriter(tx,schema,compression='zstd') as writer:
                for bucket in range(16):
                    table=con.execute('''SELECT segment,ticker,cik,share_class_figi,session,close,volume FROM read_parquet(?)
                                         WHERE bucket=? ORDER BY segment,session''',[[str(x) for x in packed],bucket]).fetch_arrow_table()
                    counts['quality_price_rows']+=len(table)
                    if not len(table):
                        continue
                    v=[table.column(i).combine_chunks().to_numpy(zero_copy_only=False) for i in range(table.num_columns)]
                    boundaries=np.r_[0,np.flatnonzero(v[0][1:]!=v[0][:-1])+1,len(table)]
                    values=[]
                    for x,y in zip(boundaries[:-1],boundaries[1:],strict=True):
                        segment,ticker,cik,figi=(v[i][x] for i in range(4)); cik=int(cik)
                        close,indices=dense(days,v[4][x:y],v[5][x:y]); volume=np.full(len(days),np.nan); volume[indices]=v[6][x:y]
                        subset=ts[(ts>=indices[0]+LOOKBACK)&(ts<=indices[-1])]
                        if not len(subset):
                            continue
                        mask=blocked_marks(days,(s[ticker],o[ticker],c[cik],s['IWM'],o['IWM'],halt))
                        t,f,z,events=state_rows(close,volume,mi,market,subset,mask,p); counts.update(events)
                        for ti,ff,zz in zip(t,f,z,strict=True):
                            values.append({'t':int(ti),'state':days[ti],'segment':segment,'ticker':ticker,'cik':cik,'figi':figi,
                                         **dict(zip(p['predictors']+list(STATS),[float(n) for n in (*ff,*zz)],strict=True))})
                    if values:
                        writer.write_table(pa.Table.from_pylist(values,schema=schema))
                    counts['formation_states']+=len(values)
    tx.replace(dest)
    pin={'policy_sha256':policy_hash,'feature_library_sha256':sha(dest),'identity_sha256':sha(identity),
         'historical_close_volume_partitions':len(files),'historical_boundary_exclusive':LOCK,'min_calendar':days[0],
         'last_calendar':days[-1],'outcome_columns_read':[],'counts':dict(counts),
         'storage_bytes':dest.stat().st_size,'measured_intermediate_bytes':temp_peak,
         'runtime_s':round(perf_counter()-start,3),'peak_rss_bytes':peak_rss_bytes()}
    save_json(manifest,pin)
    return pin


def month_range(paths,first,last):
    return [str(p) for p in paths if first.isoformat()[:7]<=p.stem<=last.isoformat()[:7]]


def chart_and_state(settings, rows, cutoff, p):
    """Read post-boundary closes solely to describe known current candidates and their latest state."""
    base,historical,reference,development=archive(settings)
    current=settings.data_dir/'processed/massive_enrichment/locked/identity/dated_windows.parquet'
    today=cutoff.date()
    try:
        five_years_ago=today.replace(year=today.year-5)
    except ValueError:
        five_years_ago=today.replace(year=today.year-5,day=28)
    days=list(closed_sessions(exchange_calendars.get_calendar('XNYS'),cutoff,five_years_ago))
    if not days:
        raise ValueError('No completed exchange session exists at the information cutoff')
    ix={d:i for i,d in enumerate(days)}
    lean=replace(settings,storage=replace(settings.storage,memory_mib=min(416,settings.storage.memory_mib),threads=1,
                                         temp_limit_mib=min(768,settings.storage.temp_limit_mib)))
    with Context(lean,cutoff) as context:
        out={}
        locked=sorted((base/'locked/daily').glob('????-??.parquet'))
        files=month_range(development+locked,days[0],days[-1]); mi=cutoff_minutes(context.calendar,days)
        iw=context.series('IWM','seed-iwm',include_open=False)
        for record in rows:
            ticker=record['ticker']; requested=record['identity']
            identity=context.identity(record['cik'],[ticker]); sid=identity.get('security_id')
            if not sid or sid!=requested.get('security_id'):
                out[ticker]={'status':'current_dated_identity_unverified','ticker':ticker,'identity':requested,'figi':None,'price_history':[]}; continue
            mapped=context.db.query('''SELECT cik,ticker,share_class_figi,ref_session,reference_sha256 FROM read_parquet(?)
                                     WHERE ticker=? AND cik=? AND ref_session<=? AND share_class_figi IS NOT NULL
                                     AND security_type='CS' ORDER BY ref_session DESC LIMIT 1''',[str(current),ticker,identity['cik'],days[-1]])
            figi=mapped[0]['share_class_figi'] if mapped else None
            basis=[]
            if figi and files:
                identity_sql='''SELECT DISTINCT ticker,ref_session AS low,end_day AS high FROM read_parquet(?)
                         WHERE cik=? AND share_class_figi=? UNION ALL SELECT DISTINCT ticker,start_in_partition,end_in_partition FROM read_parquet(?)
                         WHERE cik=? AND share_class_figi=? AND security_type='CS' '''
                identity_args=[str(historical),identity['cik'],figi,str(current),identity['cik'],figi]
                aliases=[r['ticker'] for r in context.db.query(f'SELECT DISTINCT ticker FROM ({identity_sql})',identity_args)]
                basis=context.db.query(f'''WITH ids AS ({identity_sql})
                    SELECT p.session,p.ticker,p.close,p.source_sha256 FROM read_parquet(?) p
                    WHERE p.session BETWEEN ? AND ? AND p.retrieved_at<=? AND p.valid_ohlcv AND p.valid_window_start AND p.close>0
                    AND list_contains(?::VARCHAR[],p.ticker)
                    AND EXISTS (SELECT 1 FROM ids r WHERE p.ticker=r.ticker AND p.session>=r.low AND p.session<r.high)
                    QUALIFY count(*) OVER(PARTITION BY p.session)=1 ORDER BY p.session''',
                    [*identity_args,files,days[0],days[-1],cutoff,aliases])
            # Anchor the recent state to one vendor. Extend the descriptive chart by retained SIP only after the last Massive mark.
            prices=context.series(ticker,sid,include_open=False); vendor=max(prices,key=lambda k:(max(prices[k],default=days[0]),k=='alpaca'))
            last=max(prices[vendor],default=None)
            split=context.split_dates(identity)
            action=context.action_dates(identity)
            proxies=[set(action),set(split)]
            for path in (reference/'dividends.parquet',):
                proxies.append({r[0] for r in context.db.db.execute('''SELECT effective_session FROM read_parquet(?) WHERE ticker=?
                      AND (detail IS NULL OR detail<>'recurring') AND try_cast(retrieved_at AS TIMESTAMPTZ)<=?''',[str(path),ticker,cutoff]).fetchall()})
            chart=[{'session':r['session'],'ticker':r['ticker'],'close':r['close'],'source':r['source_sha256'],'vendor':'massive',
                    'break':r['session'] in action} for r in basis]
            first_receipt_tail=chart[-1]['session'] if chart else days[0]-timedelta(days=1)
            chart.extend({'session':d,'ticker':ticker,'close':v['close'],'source':v['digest'],'vendor':'alpaca','break':d in action}
                         for d,v in sorted(prices['alpaca'].items()) if d>first_receipt_tail)
            latest_massive=max(prices['massive'],default=None)
            vwap=context.vwap(ticker,latest_massive,prices['massive'][latest_massive]['close']) if latest_massive else None
            state={'status':'insufficient_current_trailing_data','ticker':ticker,'identity':identity,'figi':figi,
                   'reference':mapped[0] if mapped else None,'price_history':chart,'cutoff':cutoff,'session':last,'vendor':vendor,
                   'last_completed_session':days[-1],'vwap_diagnostic':vwap}
            if last and last in ix and ix[last]>=LOOKBACK and (len(days)-1-ix[last])<=2:
                variants={}
                for name in (vendor,'massive') if vendor!='massive' else (vendor,'alpaca'):
                    prices_here=prices[name]; m_here=iw[name]
                    latest=max(set(prices_here)&set(m_here),default=None)
                    if not latest or latest not in ix or (len(days)-1-ix[latest])>2:
                        continue
                    t=ix[latest]; selected=np.array([t]); cl=np.array([prices_here.get(d,{}).get('close',np.nan) for d in days]);
                    vo=np.array([prices_here.get(d,{}).get('volume',np.nan) for d in days]); bm=np.array([m_here.get(d,{}).get('close',np.nan) for d in days]);
                    if name=='massive' and (not figi or any(d not in {r['session'] for r in basis[-110:]} for d in days[t-LOOKBACK:t+1])):
                        continue
                    t_out,f,z,reasons=state_rows(cl,vo,mi,bm,selected,blocked_marks(days,proxies),p)
                    if len(t_out):
                        variants[name]={'session':latest,'features':dict(zip(p['predictors'],map(float,f[0]),strict=True)),
                                        'context':dict(zip(STATS,map(float,z[0]),strict=True)),
                                        'trajectory_20_log':list(map(float,np.log(cl[t-20:t+1]/cl[t-20]))),
                                        'state_close':float(cl[t]),'provider_source_sha256':prices_here[latest]['digest']}
                state['vendor_variants']=variants
                if vendor in variants:
                    state.update(variants[vendor],status='historical_reference_candidate')
            out[ticker]=state
        return out
