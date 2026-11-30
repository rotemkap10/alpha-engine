"""Measure conditional development-path coverage without projecting return labels."""
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from itertools import batched, groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.phase6a_inputs import cited_universe
from alpha_engine.features.phase9_price import model, read_formation_prices, trailing
from alpha_engine.features.research_universe import action_date
from alpha_engine.features.source import grid
from massive_acceptance import LOCK, load
from massive_archive import connect, daily_paths, literal, sql_paths, file_hash
from massive_reference import NORMAL
from massive_requalification import VENUES
from run_massive_developer import PROCESSED, REPORT, check_space

WARM_START=date(2018,10,1)
DEVELOPMENT=date(2020,1,1)
HORIZONS=(5,10,21,60)
ROOT=PROCESSED/"development"/"quality"
KNOWN=("SPY","IWM")
OWNERSHIP_DATES={date(2020,9,1),date(2020,12,1)}


def last_seen_windows(con, members):
    """Validity ranges use the last observed reference and advance at a new snapshot."""
    con.execute(f"""CREATE TEMP TABLE ref AS SELECT * FROM read_parquet({sql_paths(members)}, union_by_name=true)
                WHERE active_snapshot AND ref_session < DATE '{LOCK}'""")
    con.execute(f"""CREATE TEMP TABLE timeline AS
        SELECT ref_session AS start_day, lead(ref_session,1,DATE '{LOCK}') OVER(ORDER BY ref_session) AS end_day,
               row_number() OVER(ORDER BY ref_session) AS sequence FROM (SELECT DISTINCT ref_session FROM ref)""")
    con.execute(f"""CREATE TEMP TABLE common AS
        SELECT ref_session, t.end_day, t.sequence, ticker,cik,share_class_figi,venue,
               source_blob_sha256,vendor_row_updated_at
        FROM ref JOIN timeline t ON t.start_day=ref.ref_session
        WHERE security_type='CS' AND venue IN ({','.join(map(literal,sorted(VENUES)))})
        QUALIFY count(*) OVER(PARTITION BY ref_session,ticker)=1""")
    con.execute("""CREATE TEMP TABLE identities AS
        WITH spans AS (
          SELECT *, CAST(sequence-row_number() OVER
                  (PARTITION BY ticker,share_class_figi,cik,venue ORDER BY ref_session) AS VARCHAR) AS streak
          FROM common WHERE share_class_figi IS NOT NULL AND share_class_figi <> ''
        )
        SELECT *, sha256(CAST(row(ticker,share_class_figi,cik,venue,streak) AS VARCHAR)) AS segment FROM spans""")
    rows=con.execute("""SELECT count(*),count(DISTINCT share_class_figi),count(DISTINCT segment)
                    FROM identities""").fetchone()
    ROOT.mkdir(parents=True,exist_ok=True,mode=0o700)
    out=ROOT/"identity_windows.parquet"
    con.execute(f"""COPY (SELECT * FROM identities ORDER BY ticker,ref_session) TO {literal(out.with_suffix('.partial'))}
                   (FORMAT parquet,COMPRESSION zstd,COMPRESSION_LEVEL 3)""")
    out.with_suffix(".partial").replace(out)
    return {"monthly_dated_identity_rows":rows[0],"common_share_class_figis":rows[1],
            "ticker_class_venue_segments":rows[2],"identity_parquet":str(out),"sha256":file_hash(out)}


def known_conflicts():
    new=load(REPORT/"requalification.json")["unresolved_alpaca_close_comparisons"]
    exclusions=[{"session":date.fromisoformat(x["session"]),"ticker":x["ticker"]} for x in new if x["session"]<str(LOCK)]
    prior=load(REPORT/"acceptance.json")["raw_close_comparison"]["close"]["largest_discrepancies"]
    exclusions.extend({"session":date.fromisoformat(x["day"]),"ticker":x["ticker"]} for x in prior if x["day"]<str(LOCK))
    return pa.Table.from_pylist(exclusions,schema=pa.schema([("session",pa.date32()),("ticker",pa.string())]))


def pack_conditional(con, directory, months):
    path_status=Counter()
    con.register("cross_provider_censors",known_conflicts())
    con.execute("CREATE TEMP TABLE observed_classes (figi VARCHAR PRIMARY KEY)")
    packed=[]
    for path in months:
        relation=f"read_parquet({literal(path)})"
        con.execute(f"""CREATE OR REPLACE TEMP VIEW dated AS
          SELECT p.session,p.ticker,p.valid_ohlcv,p.valid_window_start,p.close,p.volume,
                 c.ticker IS NOT NULL AS common,c.share_class_figi,
                 i.cik,i.segment,
                 u.ticker IS NOT NULL AS cross_provider_conflict,
                 count(*) OVER(PARTITION BY p.session,p.ticker)=1 AS unique_daily_key
          FROM {relation} p
          LEFT JOIN common c ON p.ticker=c.ticker AND p.session>=c.ref_session AND p.session<c.end_day
          LEFT JOIN identities i ON c.ticker=i.ticker AND c.ref_session=i.ref_session
          LEFT JOIN cross_provider_censors u ON u.ticker=p.ticker AND u.session=p.session""")
        computed=con.execute("""SELECT count(*) AS raw_bars,
                         count_if(common) AS common_rows,
                         count_if(common AND valid_ohlcv) AS common_positive_rows,
                         count_if(common AND valid_ohlcv AND NOT valid_window_start) AS common_positive_misaligned_rows,
                         count_if(common AND valid_ohlcv AND NOT unique_daily_key) AS common_positive_duplicate_rows,
                         count_if(common AND valid_ohlcv AND segment IS NULL) AS positive_without_defensible_class_identity,
                         count_if(common AND valid_ohlcv AND segment IS NOT NULL AND cross_provider_conflict) AS known_basis_conflict,
                         count_if(common AND valid_ohlcv AND valid_window_start AND unique_daily_key
                                   AND segment IS NOT NULL AND NOT cross_provider_conflict) AS conditional_quality_marks
                         FROM dated""")
        totals=computed.fetchone()
        path_status.update(dict(zip((c[0] for c in computed.description),totals,strict=True)))
        con.execute("""INSERT OR IGNORE INTO observed_classes
                    SELECT DISTINCT share_class_figi FROM dated
                    WHERE segment IS NOT NULL AND valid_ohlcv AND valid_window_start AND unique_daily_key
                          AND NOT cross_provider_conflict""")
        if path.stem<WARM_START.isoformat()[:7]:
            continue
        out=directory/path.name
        con.execute(f"""COPY (SELECT segment,any_value(cik) OVER(PARTITION BY segment) AS cik,
                              ticker,session,close,volume,hash(segment)%16 AS bucket
                              FROM dated WHERE valid_ohlcv AND valid_window_start AND unique_daily_key
                              AND segment IS NOT NULL AND NOT cross_provider_conflict
                              ORDER BY segment,session)
                         TO {literal(out)} (FORMAT parquet,COMPRESSION zstd,ROW_GROUP_SIZE 32768)""")
        packed.append(out)
    path_status["distinct_share_classes_with_conditional_marks"]=con.execute(
        "SELECT count(*) FROM observed_classes").fetchone()[0]
    return dict(path_status), packed


def around_actions(dataset, dates):
    blocked=np.zeros(len(dates),dtype=bool)
    for day in dataset:
        if day in dates:
            blocked[dates[day]]=True
    return blocked


def moving_mask(arr, width):
    return np.r_[np.zeros(width-1,dtype=bool),sliding_window_view(arr,width).all(axis=1)]


def action_dates(con):
    source=sql_paths([NORMAL/"splits.parquet",NORMAL/"dividends.parquet"])
    lookup=defaultdict(set)
    for symbol,dt in con.execute(f"""SELECT ticker,effective_session FROM read_parquet({source},union_by_name=true)
             WHERE effective_session < DATE '{LOCK}' AND (action_kind='splits'
             OR (action_kind='dividends' AND (detail IS NULL OR detail <> 'recurring')))""").fetchall():
        lookup[symbol].add(dt)
    return lookup


def official_action_dates(universe):
    blocked=defaultdict(set)
    for cik,record in universe.official.items():
        for x in record:
            if x["basis"]!="cash_per_old_share" and x.get("market_session"):
                blocked[cik].add(date.fromisoformat(x["market_session"]))
    return blocked


def make_vectors(records, ix):
    close=np.full(len(ix),np.nan)
    volume=close.copy()
    opened=np.zeros(len(ix),bool)
    for day,price,vol,has_open in records:
        j=ix.get(day)
        if j is not None and has_open and price is not None and vol is not None and np.isfinite(price) and np.isfinite(vol) and price>0 and vol>0:
            close[j],volume[j],opened[j]=price,vol,True
    return close,volume,opened


class Coverage:
    def __init__(self, days, market, spy, halts, fundamental, text):
        self.days=days
        self.ix={d:i for i,d in enumerate(days)}
        self.market=np.r_[np.nan,np.diff(np.log(market[0]))]
        self.benchmark=market[2]&spy[2]
        self.halts={self.ix[d] for d in halts if d in self.ix}
        self.fund=fundamental
        self.text=text
        self.count=Counter()
        self.path=Counter()
        self.features=Counter()
        self.daily=Counter()
        self.path_by_day={h:Counter() for h in HORIZONS}
        self.equities=set()
        self.fund_rows=set()
        self.text_rows=set()
        self.market_month_rows=set()
        self.shocks=[]
        self.match_ids=defaultdict(set)
        self.match_coverage=defaultdict(dict)
        self.ownership={}
        seen_month=set()
        seen_week=set()
        self.monthly=set()
        self.weekly=set()
        for i,d in enumerate(days):
            if d<DEVELOPMENT:
                continue
            month=d.year,d.month
            week=tuple(d.isocalendar()[:2])
            if month not in seen_month:
                self.monthly.add(i)
                seen_month.add(month)
            if week not in seen_week:
                self.weekly.add(i)
                seen_week.add(week)

    def ingest(self,issue,cik,ticker,records,member,blocked,action_windows):
        close,volume,opened=make_vectors(records,self.ix)
        complete=member & opened
        self.count["valid_marks_in_identity_segments"]+=int(complete.sum())
        matched_key=(cik,ticker) if cik is not None else None
        if matched_key and np.any(complete):
            self.match_ids[matched_key].add(issue)
        if np.any(complete):
            self.equities.add(issue)
        n=len(close)
        t=np.flatnonzero(moving_mask(complete,62) & (close>=5))
        t=t[np.array([self.days[i]>=DEVELOPMENT for i in t],dtype=bool)]
        if not t.size:
            return
        dollar=close*volume
        dvol=np.median(trailing(dollar,t,20),axis=1)
        latest_monthly=set()
        # Require a confirmed identity and an action archive over each complete window.
        def covered(q,first,last):
            out=np.zeros(len(q),dtype=bool)
            for a,b in action_windows:
                out|=(q+first>=a)&(q+last<=b)
            return out
        blackout=around_actions(blocked,self.ix)
        if cik is not None:
            decision=np.array([self.ix[d] for d in sorted(OWNERSHIP_DATES) if d in self.ix],dtype=int)
            warm=moving_mask(complete & ~blackout,253)
            future=complete & ~blackout & self.benchmark
            for q0 in decision[warm[decision] & covered(decision,-252,0)]:
                q0=int(q0)
                path=(q0+62<n and future[q0+1:q0+62].all()
                      and covered(np.array([q0]),1,61)[0]
                      and q0+1 not in self.halts and q0+61 not in self.halts)
                key=(cik,ticker,self.days[q0])
                if key in self.ownership and self.ownership[key][0]!=issue:
                    self.ownership[key]=(None,False)
                else:
                    self.ownership[key]=(issue,bool(path))
        good_form=moving_mask(~blackout,62)[t] & covered(t,-61,0)
        log=np.log(close)
        daily=np.r_[np.nan,np.diff(log)]
        predictors=trailing(daily,t,60)
        z,_,_,_,_,stable=model(predictors,trailing(self.market,t,60),daily[t],self.market[t])
        eligible=good_form & stable & (dvol>=1_000_000)
        q=t[eligible]
        for p in q:
            self.daily[int(p)]+=1
        self.count["eligible_daily_formations"]+=int(q.size)
        self.shocks.extend((cik or issue,int(p)) for p in t[eligible & (z<=-2.5)])
        long_support=moving_mask(complete & ~blackout,253)
        self.count["eligible_plus_252_session_history"]+=int((long_support[q] & covered(q,-252,0)).sum())
        for name in ("trend_quality_60_lagged","trend_persistence_20","close_based_breakout_20",
                     "relative_price_path_20","relative_negative_shock_60"):
            self.features[name]+=int(q.size)
        self.record_match(matched_key,0,q,n)
        for p in q:
            i=int(p)
            if i in self.monthly and cik is not None:
                day=self.days[i]
                key=(cik,day)
                latest_monthly.add(key)
                if key in self.text:
                    self.text_rows.add(key)
                if key in self.fund:
                    self.fund_rows.add(key)
        self.market_month_rows.update(latest_monthly)
        for horizon in HORIZONS:
            live=q[q+horizon+2<n]
            self.path[(horizon,"eligible")] += int(q.size)
            self.path[(horizon,"mature")] += int(live.size)
            if not live.size:
                continue
            entry=live+1
            exit=entry+horizon
            guarded=complete & ~blackout & self.benchmark
            compat=(sliding_window_view(guarded,horizon+1)[entry].all(axis=1)
                    & covered(live,1,horizon+1))
            if self.halts:
                compat&=~np.isin(entry,list(self.halts))&~np.isin(exit,list(self.halts))
            priced=live[compat]
            self.path[(horizon,"compatible")] += int(priced.size)
            self.record_match(matched_key,horizon,priced,n)
            for p in priced:
                self.path_by_day[horizon][int(p)]+=1
            if horizon==21 and priced.size:
                # At a new query date, its 20-session formation is disjoint from the earliest historical label.
                self.features["shape_analog_with_earlier_mature_candidate"]+=int((q-20>priced.min()+23).sum())
            if horizon==60:
                self.count["compatible_60_with_252_close_history"]+=int((long_support[priced] & covered(priced,-252,61)).sum())

    def record_match(self,key,horizon,dates,length):
        if key is None or not dates.size:
            return
        mask=np.zeros(length,dtype=bool)
        mask[dates]=True
        value=int.from_bytes(np.packbits(mask,bitorder="little").tobytes(),"little")
        entry=self.match_coverage[key]
        entry[horizon]=entry.get(horizon,0)|value

    def summary(self):
        # The event clock uses one issuer-wide cooldown across share classes.
        last={}
        ready_dates=set()
        ready_count=0
        for cik,q in sorted(self.shocks,key=lambda pair:(pair[1],str(pair[0]))):
            if q-last.get(cik,-100)<6:
                continue
            last[cik]=q
            ready_dates.add(q)
            ready_count+=1
        qualified=[q for q in sorted(self.weekly) if self.path_by_day[21][q]>=80]
        disjoint=0
        prior=-1
        for q in qualified:
            if q+1>prior:
                disjoint+=1
                prior=q+22
        path={str(h):{x:self.path[h,x] for x in ("eligible","mature","compatible")} for h in HORIZONS}
        return {"formations":dict(self.count),"security_keys_with_valid_formation_input":len(self.equities),
                "decision_dates_with_eligible_names":len(self.daily),"paths":path,
                "features":dict(self.features),"monthly_market_issuer_decisions":len(self.market_month_rows),
                "monthly_financial_core_links":len(self.fund_rows),"monthly_text_roster_links":len(self.text_rows),
                "phase9_predictor_only_shocks_after_cooldown":ready_count,"shock_event_dates":len(ready_dates),
                "phase9_conditional_trend_qualified_weekly_dates":len(qualified),
                "phase9_conditional_trend_disjoint_holds":disjoint,"projected_return_labels":0,
                "verified_total_return_paths":0}


def filter_inputs(con, days, receipts):
    files=sql_paths(receipts)
    output={}
    for t in KNOWN:
        records=con.execute(f"""SELECT session,close,volume,valid_ohlcv AND valid_window_start FROM read_parquet({files})
              WHERE ticker=? AND session>=? AND session<?
              QUALIFY count(*) OVER(PARTITION BY session)=1 ORDER BY session""",[t,WARM_START,LOCK]).fetchall()
        output[t]=make_vectors(records,days)
    return output


def published_fundamental_sets():
    base=REPORT.parent
    cols=["cik","decision_session","revenue_yoy_growth","operating_margin","fundamental_availability_proxy_at"]
    frozen=pq.read_table(base/"phase5d"/"development_features_3000.parquet",columns=cols).to_pylist()
    if any(r["decision_session"]>=LOCK for r in frozen):
        raise ValueError("Fundamental bridge crosses the outcome lock")
    fundamental={(r["cik"],r["decision_session"]) for r in frozen if r["cik"] and r["revenue_yoy_growth"] is not None
                 and r["operating_margin"] is not None and r["fundamental_availability_proxy_at"] is not None}
    text=pq.read_table(base/"phase9"/"text_scored_roster.parquet",columns=["cik","event"]).to_pylist()
    if any(r["event"]>=LOCK for r in text):
        raise ValueError("Text bridge crosses the outcome lock")
    return fundamental,{(r["cik"],r["event"]) for r in text}


def interval_mask(days, intervals):
    mask=np.zeros(len(days),bool)
    for start,end in intervals:
        lo,hi=np.searchsorted(days,[start,end])
        mask[lo:hi]=True
    return mask


def alpaca_actions(universe,ticker,cik,official,index):
    windows=[]
    blocked=set(official.get(cik,()))
    for w in universe.actions.get(ticker,()):
        windows.append((np.searchsorted(index,w.first),np.searchsorted(index,w.last,side="right")-1))
        for kind,r in w.events:
            if kind=="cash_dividends" and (r.get("special") is False or r.get("sub_type")=="regular"):
                continue
            try:
                day=action_date(r)
            except (ValueError,TypeError):
                day=None
            if day is None:
                blocked.update(d for d in index if w.first<=d<=w.last)
            else:
                blocked.add(day)
    return blocked,windows


def alpaca(settings,universe,days,halt_dates,fund,text,official):
    from alpha_engine.features.research_universe import BENCHMARKS
    ix={d:i for i,d in enumerate(days)}
    calendar=np.array(days)
    warm=WARM_START
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        benchmark=defaultdict(list)
        for sid,d,c,v,o,_ in read_formation_prices(store,BENCHMARKS.values(),warm):
            benchmark[sid].append((d,c,v,o))
        market=make_vectors(benchmark[BENCHMARKS["IWM"]],ix)
        spy=make_vectors(benchmark[BENCHMARKS["SPY"]],ix)
        stats=Coverage(days,market,spy,halt_dates,fund,text)
        for block in batched(sorted(universe.intervals),100):
            rows=read_formation_prices(store,block,warm)
            for sid,records in groupby(rows,key=lambda r:r[0]):
                data=[(d,c,v,o) for _,d,c,v,o,_ in records]
                scoped=defaultdict(list)
                for span in universe.intervals[sid]:
                    from datetime import timedelta
                    scoped[span.symbol,span.cik].append((span.first.day,span.last.day+timedelta(days=1)))
                for (ticker,cik),intervals in scoped.items():
                    member=interval_mask(calendar,intervals)
                    blocked,windows=alpaca_actions(universe,ticker,cik,official,calendar)
                    if windows:
                        stats.ingest(sid,cik,ticker,data,member,blocked,windows)
    return stats


def massive(con, packed, days, benchmark, halt_dates, fund, text, official):
    stats=Coverage(days,benchmark["IWM"],benchmark["SPY"],halt_dates,fund,text)
    events=action_dates(con)
    lookup=sql_paths(packed)
    for bucket in range(16):
        scan=con.execute(f"""SELECT segment,cik,ticker,session,close,volume
                            FROM read_parquet({lookup}) WHERE bucket=? ORDER BY segment,session""",[bucket])
        for segment,records in groupby(scan.fetchall(),key=lambda r:r[0]):
            items=list(records)
            _,cik,ticker,*_=items[0]
            if any(x[1]!=cik or x[2]!=ticker for x in items):
                raise ValueError("An issue segment crosses an identifier boundary")
            observed=[(d,c,v,True) for _,_,_,d,c,v in items]
            member=np.ones(len(days),dtype=bool)  # The segment ID bounds the input rows.
            stats.ingest(segment,cik,ticker,observed,member,events.get(ticker,set())|official.get(cik,set()),
                         [(0,len(days)-1)])
    return stats


def split_adjusted_sql(bars,windows,actions,basis):
    """Price-only conversion limited to an explicitly declared effective-share basis."""
    if basis>=LOCK:
        raise ValueError("Split basis crosses the development holdout")
    return f"""WITH mapped AS (
        SELECT p.session,p.ticker,p.open,p.high,p.low,p.close,p.volume,w.segment
        FROM read_parquet({sql_paths(bars)}) p JOIN read_parquet({literal(windows)}) w
             ON p.ticker=w.ticker AND p.session>=w.ref_session AND p.session<w.end_day
        WHERE p.valid_ohlcv AND p.valid_window_start AND p.session<=DATE '{basis}'
        QUALIFY count(*) OVER (PARTITION BY p.session,p.ticker)=1),
      actions AS (
        SELECT a.ticker,a.effective_session,a.split_to/a.split_from AS share_ratio,w.segment,
               count(*) OVER (PARTITION BY w.segment,a.effective_session) AS terms
        FROM read_parquet({literal(actions)}) a JOIN read_parquet({literal(windows)}) w
             ON a.ticker=w.ticker AND a.effective_session>=w.ref_session AND a.effective_session<w.end_day
        WHERE a.detail IN ('forward_split','reverse_split') AND a.effective_session<=DATE '{basis}'),
      factors AS (
        SELECT m.session,m.ticker,m.segment,coalesce(product(a.share_ratio),1.0) AS factor,
               count(*) FILTER(WHERE a.effective_session IS NOT NULL AND
                     (a.terms>1 OR a.share_ratio IS NULL OR a.share_ratio<=0
                      OR NOT isfinite(a.share_ratio))) AS conflicts
        FROM mapped m LEFT JOIN actions a ON m.segment=a.segment AND a.effective_session>m.session
        GROUP BY m.session,m.ticker,m.segment)
      SELECT m.session,m.ticker,m.segment,m.open/f.factor AS split_open,m.high/f.factor AS split_high,
             m.low/f.factor AS split_low,m.close/f.factor AS split_close,m.volume*f.factor AS split_share_volume,f.factor
      FROM mapped m JOIN factors f USING (session,ticker,segment)
      WHERE conflicts=0 AND isfinite(f.factor) AND f.factor>0"""


def paired_coverage(alpaca, massive):
    usable={key for key in alpaca.match_ids.keys()&massive.match_ids.keys()
            if len(alpaca.match_ids[key])==len(massive.match_ids[key])==1}
    table={}
    for h in (0,*HORIZONS):
        old_count=new_count=overlap=0
        for key in usable:
            a=alpaca.match_coverage.get(key,{}).get(h,0)
            b=massive.match_coverage.get(key,{}).get(h,0)
            old_count+=a.bit_count()
            new_count+=b.bit_count()
            overlap+=(a&b).bit_count()
        table["formations" if not h else str(h)]={"alpaca":old_count,"massive":new_count,"both":overlap}
    return {"conditional_exact_cik_and_dated_ticker_keys":len(usable),"coverage":table}


def ownership_coverage(settings, massive):
    """Project only original mapping grades and path counts for the two pilot cohorts."""
    keys=load(REPORT.parent/"phase8b"/"mapping_ledger.json")
    rows=pq.read_table(settings.data_dir/"processed/phase8b/pilot/breadth_coverage.parquet",
                       columns=["security_id","mapping_grade","report_period","decision_session"]).to_pylist()
    audit=load(REPORT/"historical_cusip_audit.json")
    candidate={(r["quarter"],r["security_id"]) for r in audit["rows"] if r["vendor_corroborated"]}
    scopes=defaultdict(Counter)
    for r in rows:
        if r["decision_session"] not in OWNERSHIP_DATES:
            raise ValueError("Unexpected institutional cohort")
        q=str(r["report_period"])
        meta=keys[q][r["security_id"]]
        tracked=massive.ownership.get((meta["cik"],meta["ticker"],r["decision_session"]))
        support=bool(tracked and tracked[0])
        compatible=support and tracked[1]
        c=scopes[q]
        if r["mapping_grade"]=="verified_dated":
            c["original_verified_breadth_rows"]+=1
            c["original_alpaca_compatible_momentum_rows"]+=bool(meta["momentum"] and meta["path_60"])
            c["massive_conditional_complete_252_session_predictor"]+=support
            c["massive_conditional_verified_ownership_60_session_paths"]+=compatible
        elif (q,r["security_id"]) in candidate:
            c["vendor_corroborated_advisory_breadth_rows"]+=1
            c["vendor_corroborated_massive_60_session_paths"]+=compatible
    return dict(scopes)


def run():
    start=perf_counter()
    persisted=REPORT/"historical_coverage.json"
    if persisted.exists():
        return load(persisted)
    before,free=check_space(650_000_000)
    if not (REPORT/"historical_reference.json").exists() or not (REPORT/"bulk.json").exists():
        raise RuntimeError("Complete manifests are required for coverage computation")
    days,_,ix=grid(WARM_START,LOCK)
    settings=load_settings(Path("config/settings.yaml"))
    universe=cited_universe(settings)
    halt_dates={date.fromisoformat(x) for x in universe.halt_sessions}
    official=official_action_dates(universe)
    fund,text=published_fundamental_sets()
    paths=daily_paths(development=True)
    with connect() as con, TemporaryDirectory(prefix="massive-coverage-",dir=PROCESSED/"tmp") as scratch:
        memberships=sorted(x for x in NORMAL.glob("membership_????.parquet") if x.stem[-4:]<="2022")
        member=last_seen_windows(con,memberships)
        split_query=split_adjusted_sql([p for p in paths if p.stem=="2020-08"],
                    ROOT/"identity_windows.parquet",NORMAL/"splits.parquet",date(2020,8,31))
        split=con.execute(f"""SELECT ticker,session,factor FROM ({split_query})
                     WHERE ticker IN ('AAPL','TSLA') AND session IN ('2020-08-28','2020-08-31')
                     ORDER BY ticker,session""").fetchall()
        expected=[("AAPL",date(2020,8,28),4.0),("AAPL",date(2020,8,31),1.0),
                  ("TSLA",date(2020,8,28),5.0),("TSLA",date(2020,8,31),1.0)]
        if split!=expected:
            raise ValueError("Known AAPL/TSLA actions failed the effective-share basis verification")
        counts,packed=pack_conditional(con,Path(scratch),paths)
        all_memberships=sorted(NORMAL.glob("membership_????.parquet"))
        counts["retrospectively_delisted_classes_with_development_marks"]=con.execute(f"""
            SELECT count(DISTINCT m.share_class_figi)
            FROM read_parquet({sql_paths(all_memberships)},union_by_name=true) m
            JOIN observed_classes b ON m.share_class_figi=b.figi
            WHERE NOT m.active_snapshot AND m.security_type='CS'
            AND substr(m.delisted_at_raw,1,10) BETWEEN '2016-11-28' AND '2026-11-25'
        """).fetchone()[0]
        result_massive=massive(con,packed,days,filter_inputs(con,ix,paths),halt_dates,fund,text,official)
    old=alpaca(settings,universe,days,halt_dates,fund,text,official)
    after,left=check_space()
    result={"date_range":["2020-01-01","2022-12-31"],"warm_start":WARM_START,
            "layer_b_development_coverage":counts,"reference_coverage":member,
            "alpaca_conditional":old.summary(),"massive_conditional":result_massive.summary(),
            "conditionally_matched_issue_coverage":paired_coverage(old,result_massive),
            "institutional_252_session_and_60_session_path_coverage":ownership_coverage(settings,result_massive),
            "monthly_fundamental_union":len(old.fund_rows|result_massive.fund_rows),
            "monthly_fundamental_intersection":len(old.fund_rows&result_massive.fund_rows),
            "available_frozen_financial_issuer_decisions":len(fund),"available_frozen_text_issuer_decisions":len(text),
            "split_basis_controls_AAPL_TSLA":split,"holdout_technical_prices_used_for_coverage":False,
            "numeric_return_labels":0,"models_trained":0,"peak_rss_bytes":peak_rss_bytes(),
            "runtime_seconds":round(perf_counter()-start,3),"phase_bytes_start_end":[before,after],"free_start_end":[free,left]}
    save_json(persisted,result)
    return result
