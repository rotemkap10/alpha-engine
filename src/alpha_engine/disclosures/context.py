"""Point-in-time eligibility and descriptive context from existing local stores."""
from bisect import bisect_right
from collections import defaultdict
from datetime import UTC,datetime,timedelta
from decimal import Decimal
from math import isfinite, sqrt
from pathlib import Path
from statistics import median,stdev
from zipfile import ZipFile
import json
import re

import duckdb
import exchange_calendars

from alpha_engine.data.normalization import as_of
from alpha_engine.data.providers.alpaca import ADJUSTMENT
from alpha_engine.data.storage import Store
from alpha_engine.insider.rules import NY

VENUES={"NASDAQ","NYSE","NYSEARCA","NYSE AMERICAN","AMEX","NYSEAMERICAN","CBOE","BATS","IEX","XNAS","XNYS"}
HORIZONS=(20,40)
MIN_DOLLAR=2_000_000
CAP_RANGE=(250_000_000,5_000_000_000)


def clock(value):
    if value is None or isinstance(value,datetime):
        return value
    return datetime.fromisoformat(value.replace("Z","+00:00"))


def p_ret(first,last):
    return last/first-1 if first>0 and last>0 else None


def closed_sessions(cal,cutoff,start=None):
    now=cutoff.astimezone(NY)
    begin=start or now.date()-timedelta(days=420)
    return [d.date() for d in cal.sessions_in_range(str(begin),str(now.date())) if cal.session_close(d).to_pydatetime()<=cutoff]


def paper_windows(cal,decision,horizons=HORIZONS):
    dt=decision.astimezone(NY)
    begin=cal.date_to_session(dt.date(),direction="next")
    j=cal.sessions.searchsorted(begin)
    if cal.session_open(begin).to_pydatetime()<=decision:
        j+=1
    return {str(h):{"entry":str(cal.sessions[j].date()),"exit":str(cal.sessions[j+h].date()),
                    "maturity_at":cal.session_open(cal.sessions[j+h+1]).to_pydatetime().isoformat()} for h in horizons}


def fiscal_number(row):
    return 4*row["fiscal_year"]+row["fiscal_quarter"]


def four_quarters(rows,last):
    choices={fiscal_number(r):r for r in rows}
    return [choices.get(last-j) for j in range(3,-1,-1)]


def sum_available(rows):
    return float(sum(Decimal(str(r["value"])) for r in rows)) if all(r is not None for r in rows) else None


def evidence_for(rows):
    return [{"accession":r["accession"],"version":r["version_id"],"period_end":r["period_end"],"clock":r["clock_basis"],
             "url":f"https://www.sec.gov/Archives/edgar/data/{r['cik']}/{r['accession'].replace('-', '')}/{r['accession']}-index.htm",
             "available_at":r["used_available_at"],"input_observation_ids":r["input_observation_ids"]} for r in rows if r]


class Context:
    def __init__(self,settings,cutoff):
        if cutoff.tzinfo is None or cutoff>datetime.now(UTC)+timedelta(seconds=2):
            raise ValueError("Use a current or preceding observed cutoff")
        self.settings=settings
        self.cutoff=cutoff
        self.calendar=exchange_calendars.get_calendar("XNYS")
        self.days=closed_sessions(self.calendar,cutoff)
        self.db=Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True)
        self.db.__enter__()
        self.root=settings.data_dir
        self.recent=self.days[0] if self.days else cutoff.date()-timedelta(days=420)
        self.massive=[str(p) for p in sorted((self.root/"processed/massive_developer/locked/daily").glob("*.parquet"))
                      if self.recent.isoformat()[:7]<=p.stem<=cutoff.date().isoformat()[:7]]
        self.alpaca=[str(p) for p in sorted((self.root/"event_intelligence/prospective_momentum").glob("*/daily_bars.parquet"))
                      if self.recent.isoformat()<=p.parent.name<=cutoff.date().isoformat()]
        self._sic=None

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.db.__exit__(*exc)

    def identity(self,cik,symbols):
        rows=self.db.query("""SELECT security_id,ticker,name,exchange,cik,security_type,listing_status,observed_at,
            source_url FROM securities_master WHERE cik=? AND observed_at<=? AND NOT benchmark
            AND (listing_date IS NULL OR listing_date<=?) AND (delisting_date IS NULL OR delisting_date>?)""",
            [cik,self.cutoff,self.cutoff.astimezone(NY).date(),self.cutoff.astimezone(NY).date()])
        common=[r for r in rows if r["security_type"]=="common_stock" and r["listing_status"]=="listed_observed" and r["exchange"].upper() in VENUES]
        if symbols:
            common=[r for r in common if r["ticker"] in symbols]
        if len(common)!=1:
            return {"status":"ambiguous_common_class" if len(common)>1 else "dated_common_share_unverified",
                    "candidate_tickers":[r["ticker"] for r in common],"filing_cover_symbols":symbols}
        selected=common[0]
        return {**selected,"status":"eligible_identity","basis":"filing_cover_and_observed_master" if symbols else "single_observed_common_share_master",
                "filing_cover_symbols":symbols}

    def finance(self,cik):
        rows=as_of(self.db,self.cutoff,allow_acceptance_proxy=True,cik=cik,require_local_filing_receipt=True)
        by_metric=defaultdict(list)
        for r in rows:
            if r["period_kind"]=="quarter" and r["unit"]=="USD":
                by_metric[r["metric"]].append(r)
        if not by_metric["revenue"]:
            return {"status":"no_comparable_normalized_revenue"}
        last=max(fiscal_number(r) for r in by_metric["revenue"])
        current={m:four_quarters(by_metric[m],last) for m in ("revenue","operating_income","operating_cash_flow","free_cash_flow")}
        totals={f"ttm_{m}":sum_available(rs) for m,rs in current.items()}
        prior_comparative={m:four_quarters(by_metric[m],last-4) for m in current}
        prior=prior_comparative['revenue']
        previous=sum_available(prior)
        revenue=totals["ttm_revenue"]
        totals["ttm_revenue_growth"]=revenue/previous-1 if revenue is not None and previous and previous>0 else None
        totals["ttm_operating_margin"]=totals["ttm_operating_income"]/revenue if revenue and totals["ttm_operating_income"] is not None else None
        end=max(r["period_end"] for r in by_metric["revenue"])
        balance_comparison={}
        for m in ("cash","debt"):
            usable=[r for r in by_metric[m] if r["period_end"]<=end]
            totals[m]=float(usable[-1]["value"]) if usable else None
            current[m]=usable[-1:] if usable else []
            last_point=[r for r in usable if r['period_end']==end and fiscal_number(r)==last]
            prior_point=[r for r in usable if fiscal_number(r)==last-4]
            if len(last_point)==len(prior_point)==1:
                current_point, earlier_point=last_point[0],prior_point[0]
                if 350 <= (end-earlier_point['period_end']).days <= 380:
                    balance_comparison[m]={'current_usd':float(current_point['value']),'prior_usd':float(earlier_point['value']),
                                           'sources':evidence_for([current_point,earlier_point])}
        gross,gross_refs=self.gross_profit(cik,current["revenue"])
        totals["ttm_gross_margin"]=gross/revenue if gross is not None and revenue else None
        return {"status":"conditional_acceptance_proxy_or_verified_originals","usd":totals,"latest_revenue_period":end,
                "revenue_prior_year_sources":evidence_for(prior),"lineage":{k:evidence_for(v) for k,v in current.items()},
                "annual_prior_usd":{k:sum_available(v) for k,v in prior_comparative.items()},
                "annual_prior_lineage":{k:evidence_for(v) for k,v in prior_comparative.items()},
                "balance_comparison":balance_comparison,
                "gross_profit_sources":gross_refs}

    def business_statement(self,cik):
        from .business_state import statement_inputs

        return statement_inputs(self.db,cik,self.cutoff)

    def complete_statement(self,event,statement):
        from .evidence_completion import completed_statement

        return completed_statement(self.db,self.root,event,statement,self.cutoff)

    def gross_profit(self,cik,revenue_rows):
        if not all(revenue_rows):
            return None,[]
        accessions=sorted({r["accession"] for r in revenue_rows})
        facts=self.db.query("""SELECT observation_id,accession,period_start,period_end,try_cast(value_raw AS DOUBLE) AS value
            FROM fundamental_facts WHERE cik=? AND provider='sec' AND retrieved_at<=? AND concept='GrossProfit'
            AND unit='USD' AND accession IN (SELECT unnest(?::VARCHAR[]))""",[cik,self.cutoff,accessions])
        selected=[]
        for r in revenue_rows:
            q=[f for f in facts if (f["accession"],f["period_start"],f["period_end"])==(r["accession"],r["period_start"],r["period_end"]) and f["value"] is not None]
            if len({f["value"] for f in q})!=1:
                return None,[]
            selected.append(q[0])
        return sum(row["value"] for row in selected),selected

    def series(self,ticker,sid,start=None,end=None,*,alpaca_only=False,include_open=True,include_range=False):
        start=start or self.recent
        end=min(end,self.days[-1]) if end else self.days[-1]
        fields='session,open,close,volume' if include_open else 'session,close,volume'
        if include_range:
            fields+=',high,low'
        local=self.db.query(f"""SELECT {fields},payload_sha256 AS digest,retrieved_at FROM daily_prices
            WHERE security_id=? AND provider='alpaca' AND adjustment=? AND session>=? AND session<=?
            AND retrieved_at<=? AND payload_sha256 IS NOT NULL AND close>0 AND volume>0""",
            [sid,ADJUSTMENT,start,end,self.cutoff])
        sip={r["session"]:r for r in local}
        if self.alpaca:
            supplemental=self.db.query(f"""SELECT {fields},payload_sha256 AS digest,retrieved_at
                FROM read_parquet(?) WHERE security_id=? AND session>=? AND session<=? AND retrieved_at<=?
                AND payload_sha256 IS NOT NULL AND close>0 AND volume>0""",
                [self.alpaca,sid,start,end,self.cutoff])
            for r in supplemental:
                sip.setdefault(r["session"],r)
        massive={}
        if self.massive and not alpaca_only:
            rows=self.db.query(f"""SELECT {fields},source_sha256 AS digest,retrieved_at FROM read_parquet(?)
                WHERE ticker=? AND session>=? AND session<=? AND retrieved_at<=? AND valid_ohlcv AND valid_window_start""",
                [self.massive,ticker,start,end,self.cutoff])
            massive={r["session"]:r for r in rows}
        return {"alpaca":sip,"massive":massive}

    def split_dates(self,identity):
        src=self.root/"processed/massive_developer/reference/splits.parquet"
        observed={r[0] for r in self.db.db.execute("""SELECT session FROM corporate_actions WHERE security_id=?
            AND lower(action_type) LIKE '%split%' AND retrieved_at<=?""",[identity["security_id"],self.cutoff]).fetchall()}
        if src.exists():
            observed.update(r[0] for r in self.db.db.execute("""SELECT effective_session FROM read_parquet(?)
                WHERE ticker=? AND try_cast(retrieved_at AS TIMESTAMPTZ)<=?""",[str(src),identity["ticker"],self.cutoff]).fetchall())
        return observed

    def action_dates(self,identity):
        return {r[0] for r in self.db.db.execute("""SELECT session FROM corporate_actions WHERE security_id=?
            AND retrieved_at<=? AND regexp_matches(lower(action_type),'merger|spinoff|spin.off|delist|name.change|ticker.change|liquidat|special.*dividend|return.*capital')""",
            [identity["security_id"],self.cutoff]).fetchall()} | self.split_dates(identity)

    def relative_dates(self,prices,market,begin,end,splits):
        if (begin not in prices or end not in prices or begin not in market or end not in market or
                any(begin<x<=end for x in splits)):
            return None
        asset=p_ret(prices[begin]["close"],prices[end]["close"])
        compare=p_ret(market[begin]["close"],market[end]["close"])
        return {"from":begin,"to":end,"asset":asset,"iwm":compare,"asset_minus_iwm":asset-compare}

    def market(self,identity,acceptance,*,alpaca_only=False,include_industry=True,include_lineage=False):
        if identity["status"]!="eligible_identity":
            return {"status":"identity_required"}
        ticker,sid=identity["ticker"],identity["security_id"]
        available=self.series(ticker,sid,alpaca_only=alpaca_only,include_open=not alpaca_only)
        vendor=max(available,key=lambda k:(max(available[k],default=self.recent-timedelta(days=1)),k=="alpaca"))
        prices=available[vendor]
        if not prices:
            return {"status":"no_sourced_daily_market_data"}
        eligible=[d for d in self.days if d in prices]
        if not eligible:
            return {"status":"no_completed_sourced_daily_market_data"}
        latest=eligible[-1]
        position=self.days.index(latest)
        trail=self.days[max(0,position-19):position+1]
        liq=median(prices[d]["close"]*prices[d]["volume"] for d in trail) if len(trail)==20 and all(d in prices for d in trail) else None
        status="eligible_market" if liq is not None and len(self.days)-1-position<=2 else "stale_or_incomplete_market_history"
        benchmark=self.series("IWM","seed-iwm",alpaca_only=alpaca_only,include_open=not alpaca_only)[vendor]
        splits=self.split_dates(identity)
        recent={str(n):self.relative_dates(prices,benchmark,self.days[position-n],latest,splits) if position>=n else None for n in (1,5,20)}
        vol_window=self.days[max(0,position-20):position+1]
        no_split=not any(vol_window[0]<d<=latest for d in splits)
        volatility=stdev(p_ret(prices[a]["close"],prices[b]["close"]) for a,b in zip(vol_window,vol_window[1:]))*sqrt(252) if len(vol_window)==21 and no_split and all(d in prices for d in vol_window) else None
        wick=self.days[max(0,position-251):position+1]
        # Split-naive long drawdown is never promoted across a known share-basis break.
        drawdown=prices[latest]["close"]/max(prices[d]["close"] for d in wick)-1 if len(wick)==252 and all(d in prices for d in wick) and not any(wick[0]<d<=latest for d in splits) else None
        pre=None; post=None; post_volume=None; pre_idx=None; post_idx=None
        if acceptance:
            pre_days=[d for d in self.days if self.calendar.session_close(d.isoformat()).to_pydatetime()<acceptance]
            begin_days=[d for d in self.days if self.calendar.session_open(d.isoformat()).to_pydatetime()>=acceptance]
            if pre_days:
                pre_idx=self.days.index(pre_days[-1])
                if pre_idx>=5:
                    pre=self.relative_dates(prices,benchmark,self.days[pre_idx-5],pre_days[-1],splits)
            if pre_days and begin_days:
                first=begin_days[0]; post_idx=self.days.index(first)
                post=self.relative_dates(prices,benchmark,pre_days[-1],first,splits)
                prior=self.days[max(0,post_idx-20):post_idx]
                if post and len(prior)==20 and all(d in prices for d in prior) and first in prices:
                    post_volume=prices[first]["volume"]/median(prices[d]["volume"] for d in prior)
        window=recent["20"]
        industry=self.industry_relative(identity,vendor,window) if window and include_industry else None
        cap=self.db.query("""SELECT market_cap,shares_availability_at,shares_source_url,shares_observation_id
            FROM historical_security_market_cap WHERE security_id=? AND session=? AND shares_availability_at<=? LIMIT 2""",
            [sid,latest,self.cutoff])
        market_cap=cap[0] if len(cap)==1 else None
        result={"status":status,"price_vendor":vendor,"basis":"daily_raw_price_proxy_no_dividends", "latest_session":latest,
                "latest_close":prices[latest]["close"],"latest_source_sha256":prices[latest]["digest"],
                "last_completed_session":self.days[-1],"median_20_session_dollar_volume":liq,"recent_returns":recent,
                "industry_20_session":industry,"daily_volatility_20_annualized":volatility,"drawdown_from_252_session_high":drawdown,
                "pre_acceptance_5_session":pre,"first_full_session_after_acceptance_reaction":post,
                "first_full_session_after_acceptance_volume_multiple":post_volume,"reaction_clock":"SEC acceptance proxy, original public announcement unknown",
                "latest_vwap_context":self.vwap(ticker,latest,prices[latest]["close"]),"market_cap":market_cap,
                "market_cap_preference":"unknown" if market_cap is None else "within_preferred_range" if CAP_RANGE[0]<=market_cap["market_cap"]<=CAP_RANGE[1] else "outside_preferred_range"}
        if include_lineage:
            window_days=self.days[max(0,position-251):position+1]
            result["input_lineage"]=[{"leg":leg,"session":day,"sha256":series[day]["digest"],
                "retrieved_at":series[day]["retrieved_at"]} for leg,series in (("asset",prices),("IWM",benchmark))
                for day in window_days if day in series]
        return result

    def industry_groups(self):
        if self._sic is None:
            self._sic={}
            archive=self.root/"raw/sec_bulk/filings.zip"
            receipt=archive.with_suffix(".json")
            if any(not p.exists() or datetime.fromtimestamp(p.stat().st_mtime,UTC)>self.cutoff for p in (archive,receipt)):
                return self._sic
            self.sic_receipt=json.loads(receipt.read_bytes())
            with ZipFile(archive) as z:
                live=self.db.query("SELECT security_id,cik,ticker FROM securities_master WHERE security_type='common_stock' AND NOT benchmark AND cik IS NOT NULL AND observed_at<=?",
                                   [self.cutoff])
                for row in live:
                    try:
                        with z.open(f"CIK{row['cik']:010d}.json") as f:
                            src=f.read(8192)
                    except KeyError:
                        continue
                    match=re.search(rb'"sic"\s*:\s*"(\d{4})"',src)
                    if match:
                        self._sic.setdefault(match[1][:2].decode(),[]).append(row)
        return self._sic

    def industry_relative(self,identity,vendor,window):
        target=next(((k,v) for k,v in self.industry_groups().items() if any(x["cik"]==identity["cik"] for x in v)),None)
        if not target:
            return None
        sic,roster=target
        names={}
        for r in sorted(roster,key=lambda x:(x["cik"],x["ticker"])):
            if r["cik"]!=identity["cik"]:
                names.setdefault(r["cik"],r)
        if len(names)<5:
            return None
        col="ticker" if vendor=="massive" else "security_id"
        keys=[r[col] for r in list(names.values())[:160]]
        if vendor=="massive" and self.massive:
            query="""SELECT ticker AS key,session,close FROM read_parquet(?) WHERE valid_ohlcv AND valid_window_start
              AND ticker IN (SELECT unnest(?::VARCHAR[])) AND session IN (?,?) AND retrieved_at<=?"""
            rows=self.db.query(query,[self.massive,keys,window["from"],window["to"],self.cutoff])
        else:
            query="""SELECT security_id AS key,session,close FROM daily_prices WHERE provider='alpaca' AND adjustment=?
              AND security_id IN (SELECT unnest(?::VARCHAR[])) AND session IN (?,?) AND retrieved_at<=? AND volume>0"""
            rows=self.db.query(query,[ADJUSTMENT,keys,window["from"],window["to"],self.cutoff])
        maps=defaultdict(dict)
        for r in rows:
            if r["close"] and r["close"]>0:
                maps[r["key"]][r["session"]]=r["close"]
        values=[]
        for r in maps.values():
            if window["from"] in r and window["to"] in r:
                ret=p_ret(r[window["from"]],r[window["to"]]); values.append(ret)
        if len(values)<5:
            return None
        result=median(values)
        return {"sic2":sic,"peer_count":len(values),"peer_median_price_return":result,"asset_minus_sic_peer_median":window["asset"]-result,
                "basis":"risk context using retained bulk SIC and dated observed common-share roster, raw peers may contain unresolved actions",
                "classification_source":"SEC company submissions bulk archive"}

    def vwap(self,ticker,day,close):
        p=self.root/"processed/massive_enrichment/locked/daily_vwap"/(day.isoformat()[:7]+".parquet")
        if not p.exists() or datetime.fromtimestamp(p.stat().st_mtime,UTC)>self.cutoff:
            return None
        row=self.db.db.execute("""SELECT vwap FROM read_parquet(?) WHERE ticker=? AND session=? AND vwap>0
            AND positive_grouped_activity AND NOT grouped_close_conflict""",[str(p),ticker,day]).fetchone()
        if not row:
            return None
        return {"session":day,"vendor":"massive_grouped_daily","vwap":row[0],"close_minus_vwap_fraction":(close-row[0])/row[0],
                "basis":"positive and vendor-internally compatible, asset close may use a separate vendor"}

    def short_interest(self,ticker):
        path=self.root/"processed/massive_enrichment/locked/short_interest"/(self.cutoff.date().isoformat()[:7]+".parquet")
        if not path.exists():
            return None
        rows=self.db.query("""SELECT observation_date, publication_date, retrieved_at,short_interest,days_to_cover,availability_basis
            FROM read_parquet(?) WHERE ticker=? AND publication_date<=? AND retrieved_at<=?
            ORDER BY observation_date DESC LIMIT 1""",[str(path),ticker,self.cutoff.astimezone(NY).date(),self.cutoff])
        return {**rows[0],"scope":"observed contemporary vendor snapshot, first vintage and revisions unverified, no screening use"} if rows else None

    def latest_insider_source(self,cik):
        path=self.root/"event_intelligence/insider.duckdb"
        if not path.exists():
            return None
        try:
            with duckdb.connect(str(path),read_only=True) as con:
                r=con.execute("""SELECT accession,form,first_seen_at FROM filings WHERE issuer_cik=? AND first_seen_at<=?
                  AND first_seen_at> ? ORDER BY first_seen_at DESC LIMIT 1""",[cik,self.cutoff,self.cutoff-timedelta(days=45)]).fetchone()
        except duckdb.Error:
            return None
        return {"accession":r[0],"form":r[1],"observed_at":r[2],"economic_interpretation":"unreviewed ownership filing"} if r else None
