"""Independent evidence dossier for current local research."""
from dataclasses import asdict, dataclass
from datetime import UTC,datetime,timedelta
from pathlib import Path
from typing import Protocol
import json
import math

import exchange_calendars

from alpha_engine.data.storage import Store
from alpha_engine.features.source import RAW_BASIS
from alpha_engine.insider.ledger import database,query
from alpha_engine.insider.operations import publish
from alpha_engine.insider.rules import NY
from alpha_engine.insider.text_compare import VERSION


@dataclass(frozen=True)
class EvidenceReference:
    kind: str
    locator: str
    payload_sha256: str | None
    observed_at: str


@dataclass(frozen=True)
class SemanticAuditRequest:
    dossier_id: str
    observed_at: str
    unresolved_questions: tuple[str,...]
    evidence: tuple[EvidenceReference,...]


class SemanticAuditor(Protocol):
    def review(self,packet: SemanticAuditRequest) -> dict:
        """Return passage-grounded findings, contradictions and unresolved claims."""


def financial(store,cik,at):
    selected = store.query("""
      SELECT n.fiscal_year,n.fiscal_quarter,n.period_end,n.period_kind,n.metric,n.value,n.unit,n.version_id,n.method,
             n.input_observation_ids,n.accession,f.document_url,f.acceptance_at,
             coalesce(n.verified_available_at,n.acceptance_proxy_at) AS available_at,
             n.verified_available_at IS NOT NULL AS independently_verified_clock
      FROM sec_normalized_v1 n JOIN filings f ON n.cik=f.cik AND n.accession=f.accession AND f.provider='sec'
      WHERE n.cik=? AND n.period_kind IN ('quarter','annual') AND n.vintage='current_period' AND n.accession=n.calendar_accession
        AND n.metric IN ('revenue','operating_income','net_income','operating_cash_flow','capital_expenditures',
                         'free_cash_flow','cash','debt')
        AND coalesce(n.verified_available_at,n.acceptance_proxy_at)<?
      QUALIFY row_number() OVER(PARTITION BY n.metric,n.period_kind ORDER BY n.period_end DESC,
        coalesce(n.verified_available_at,n.acceptance_proxy_at),n.version_id)=1
      ORDER BY n.period_kind,n.metric
    """,[cik,at])
    snapshot = store.query("""
       SELECT fiscal_year,fiscal_quarter,period_end,available_at,snapshot_id,clock_basis,
              revenue_acceleration,operating_margin_yoy_change,free_cash_flow_yoy_growth
       FROM fundamental_feature_snapshots WHERE cik=? AND mode='exploratory' AND available_at<?
         AND (revenue_acceleration IS NOT NULL OR operating_margin_yoy_change IS NOT NULL)
       ORDER BY period_end DESC,available_at DESC,snapshot_id LIMIT 1
    """,[cik,at])
    return selected,(snapshot[0] if snapshot else None)


def market(store,ledger,sid,at):
    calendar = exchange_calendars.get_calendar("XNYS")
    today = calendar.date_to_session(at.astimezone(NY).date().isoformat(),direction="next")
    last = calendar.previous_session(today)
    if calendar.is_session(at.astimezone(NY).date().isoformat()) and at>calendar.session_close(today).to_pydatetime():
        last = today
    pos = calendar.sessions.searchsorted(last)
    days = [x.date() for x in calendar.sessions[pos-63:pos+1]]
    ids = [sid,"seed-iwm"]
    rows = store.query("""
       SELECT security_id,session,close,volume,source_url,payload_sha256,retrieved_at, 'research_archive' AS origin
       FROM daily_prices
       WHERE security_id IN (SELECT unnest(?::VARCHAR[])) AND session IN (SELECT unnest(?::DATE[]))
         AND provider='alpaca' AND currency='USD' AND adjustment=? AND greatest(retrieved_at,ingested_at)<?
    """,[ids,days,RAW_BASIS,at])
    rows+=query(ledger,"""
       SELECT b.security_id,b.session,b.close,b.volume,r.source_url,r.payload_sha256,r.retrieved_at,'current_sidecar' AS origin
       FROM shadow_market_bars b JOIN shadow_market_receipts r USING(receipt_id)
       WHERE b.security_id IN (SELECT unnest(?::VARCHAR[])) AND b.session IN (SELECT unnest(?::DATE[]))
          AND greatest(b.ingested_at,r.retrieved_at)<?
       QUALIFY row_number() OVER(PARTITION BY security_id,b.session ORDER BY r.retrieved_at DESC,r.receipt_id)=1
    """,[ids,days,at])
    latest = {(r["security_id"],r["session"]):r for r in rows}
    common = [d for d in days if all((r:=latest.get((key,d))) and r["close"] is not None and
              r["close"]>0 and math.isfinite(r["close"]) and r["volume"] and r["volume"]>0 for key in ids)]
    date_common = common[-1] if common else None
    trailing = []
    if date_common:
        end=days.index(date_common)
        trailing=days[max(end-60,0):end+1]
    score=None
    if len(trailing)==61 and all(d in common for d in trailing):
        a,b=trailing[0],trailing[-1]
        stock = latest[(sid,b)]["close"]/latest[(sid,a)]["close"]-1
        iwm = latest[("seed-iwm",b)]["close"]/latest[("seed-iwm",a)]["close"]-1
        score = stock-iwm
    risk=store.query("""
      SELECT session,available_at,realized_volatility_20,rolling_max_drawdown_60,clock_basis,source_hash
      FROM daily_market_features WHERE mode='exploratory' AND security_id=? AND available_at<? AND session<=?
      ORDER BY session DESC,available_at DESC LIMIT 1
    """,[sid,at,date_common]) if date_common else []
    return {"required_market_session":last.date(),"latest_common_session":date_common,"fresh":date_common==last.date(),
            "sixty_session_iwm_relative_raw_price_change":score,"basis":RAW_BASIS,
            "primary_sources":[latest[(key,d)] for key in ids for d in trailing if (key,d) in latest
                               and d in {trailing[0],trailing[-1]}],
            "risk_inputs":risk[0] if risk else None}


def insider(ledger,cik,at):
    return query(ledger,"""
      WITH latest AS (
        SELECT f.source_id,f.accession,f.filing_date,f.first_seen_at,f.form,f.ticker,src.source_url,src.sha256
        FROM filings f JOIN sources src USING(source_id)
        LEFT JOIN shadow_recovered_documents rec USING(source_id)
        WHERE starts_with(f.source_id,'live:') AND f.issuer_cik=? AND f.filing_date>=?
          AND coalesce(rec.parsed_at,f.first_seen_at)<?
        QUALIFY row_number() OVER(PARTITION BY f.accession ORDER BY f.first_seen_at DESC,f.source_id)=1
      )
      SELECT d.*,count(t.source_row) AS observed_transaction_lines,count_if(t.classification='verified_open_market_purchase'
                 AND t.direct_indirect='D' AND NOT coalesce(t.equity_swap,false)) AS supported_direct_purchase_lines
      FROM latest d LEFT JOIN transactions t ON d.accession=t.accession AND d.source_id=t.source_id
      GROUP BY ALL ORDER BY d.first_seen_at DESC,d.accession
    """,[cik,(at-timedelta(days=45)).astimezone(NY).date(),at])


def textual(ledger,cik,at):
    result = query(ledger,"""
      SELECT e.* FROM text_event_observations e
      WHERE issuer_cik=? AND observed_at<? AND analysis_version=?
      QUALIFY row_number() OVER(PARTITION BY section ORDER BY
        try_cast(json_extract_string(evidence,'$.sources[1].sec_acceptance_at') AS TIMESTAMPTZ) DESC,
        observed_at DESC,event_id)=1 ORDER BY section
    """,[cik,at,VERSION])
    for record in result:
        evidence=json.loads(record.pop("evidence"))
        record["metrics"]=evidence["metrics"]
        record["source_documents"]=evidence["sources"]
        record["passages"]=evidence["topics"][:8]
    return result


def dossier(settings,symbols):
    at=datetime.now(UTC)
    if not 1<=len(set(symbols))<=3 or len(set(symbols))!=len(symbols):
        raise ValueError("Choose from one to three distinct dossier symbols")
    output = {}
    path=settings.data_dir/"event_intelligence/insider.duckdb"
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store,             database(path,settings.storage,read_only=True) as ledger:
        for symbol in symbols:
            keys=store.query("""SELECT security_id,cik,name,ticker,exchange,observed_at AS reference_observed_at
                             FROM securities_master
                             WHERE ticker=? AND cik IS NOT NULL AND security_type='common_stock' AND NOT benchmark""",
                             [symbol])
            if len(keys)!=1:
                raise ValueError("Dossier symbol must resolve to one current classified security")
            asset=keys[0]
            facts,acceleration=financial(store,asset["cik"],at)
            market_data=market(store,ledger,asset["security_id"],at)
            insiders=insider(ledger,asset["cik"],at)
            changes=textual(ledger,asset["cik"],at)
            warnings=[]
            if not market_data["fresh"]:
                warnings.append("Fresh prior-session price is unavailable for this issue and benchmark pair.")
            if not insiders:
                warnings.append("The bounded ownership feed provided no recent original for this issuer.")
            warnings.extend(["SEC acceptance is an availability proxy where indicated.",
                             "SIP raw changes omit dividends and use vendor volumes. Trade execution is unverified."])
            if not changes or all(r["collection_scope"]=="historical_document_pilot" for r in changes):
                warnings.append("Historical text evidence does not describe a newly observed current reporting-period change.")
            refs=[EvidenceReference("text",x["document_url"],x["payload_sha256"],str(x["first_observed_at"]))
                  for r in changes for x in r["source_documents"]]
            refs += [EvidenceReference("market",r["source_url"],r["payload_sha256"],str(r["retrieved_at"]))
                     for r in market_data["primary_sources"]]
            refs += [EvidenceReference("insider",r["source_url"],r["sha256"],str(r["first_seen_at"]))
                     for r in insiders]
            refs += [EvidenceReference("financial_version",r["document_url"],None,str(r["available_at"])) for r in facts]
            packet=SemanticAuditRequest(f"phase4e:{symbol}:{at.date()}",at.isoformat(),tuple(warnings),tuple(refs))
            output[symbol]={"company":asset,"facts":facts,"acceleration":acceleration,"market":market_data,
                            "insiders":insiders,"textual_changes":changes,"warnings":warnings,
                            "semantic_auditor_request":asdict(packet),"created_at":at,
                            "research_only":True,"decisions_written":0,"llm_calls":0}
    return output


def formatting(value,fmt):
    return format(value,fmt) if value is not None else "Unavailable"


def percentage_points(value):
    return f"{100*value:.2f} percentage points" if value is not None else "unavailable"


def business_checks(dossier):
    """Make a bounded interpretation from observed evidence, with its counterchecks."""
    balance=[]
    catalyst=[]
    snapshot=dossier.get("acceleration")
    quote=dossier["market"]["sixty_session_iwm_relative_raw_price_change"]
    if snapshot:
        growth=snapshot["revenue_acceleration"]
        margin=snapshot["operating_margin_yoy_change"]
        if growth is not None and growth<=0:
            balance.append("The latest available revenue-growth acceleration is nonpositive.")
        if growth is not None and growth<=0 and margin is not None and margin>0:
            balance.append("Operating margin improved while revenue growth decelerated. These are mixed operating readings.")
        if snapshot["free_cash_flow_yoy_growth"] is None:
            balance.append("The selected feature snapshot has no comparable free-cash-flow growth value.")
        catalyst.append("The next original filing can test whether the latest operating-margin and revenue trends persist.")
    if quote is not None and quote>0:
        balance.append("The observed stock-price proxy led IWM over 60 sessions. That weakens a prior-price-lag interpretation.")
    if not dossier["insiders"] or not any(x["supported_direct_purchase_lines"] for x in dossier["insiders"]):
        balance.append("The bounded Form 4 sample supplied no qualifying direct open-market purchase for corroboration.")
    if dossier["textual_changes"]:
        catalyst.append("Check the cited demand, pricing and liquidity passages against the next filing. Text tags alone do not establish direction.")
    return {"possible_follow_up_catalysts":catalyst,"counterevidence_and_limits":balance,
            "interpretation_basis":"bounded current observations above; no strategy admission or trade approval"}


def write_dossiers(folder,dossiers,*,include_business_checks=False):
    paths=[]
    for symbol,r in dossiers.items():
        if include_business_checks:
            r={**r,"business_change_checks":business_checks(r)}
        publish(folder/(symbol+".json"),json.dumps(r,default=str,indent=2)+"\n")
        lines=[f"# {symbol} · Current research dossier","",f"Observed {r['created_at'].isoformat()}.",
               "Local research observations with source clocks and unresolved conditions.","","## Financial evidence","",
               "| Metric | Basis | Period end | Normalized value | Source |","| --- | --- | --- | ---: | --- |"]
        for item in r["facts"]:
            lines.append(f"| {item['metric'].replace('_',' ')} | {item['period_kind']} | {item['period_end']} | "
                         f"{item['value']:,.0f} {item['unit']} | [SEC filing]({item['document_url']}) |")
        if a:=r["acceleration"]:
            lines.extend(["",f"Feature snapshot for {a['period_end']} using {a['clock_basis'].replace('_',' ')}.",
                          f"Revenue growth acceleration {percentage_points(a['revenue_acceleration'])}.",
                          f"Operating margin change {percentage_points(a['operating_margin_yoy_change'])} year over year.",
                          f"Free cash flow growth {formatting(a['free_cash_flow_yoy_growth'],'.2%')} year over year."])
        market=r["market"]
        lines.extend(["","## Market and ownership","",
            f"Latest matched market session {market['latest_common_session']}.",
            f"60-session raw price change relative to IWM {formatting(market['sixty_session_iwm_relative_raw_price_change'],'.2%')}."
        ])
        if risk:=market["risk_inputs"]:
            lines.extend([f"Exploratory 20-session realized volatility {formatting(risk['realized_volatility_20'],'.2%')} "
                          f"and 60-session drawdown {formatting(risk['rolling_max_drawdown_60'],'.2%')} "
                          f"as of {risk['session']}."])
        if r["insiders"]:
            lines.extend(f"- {x['form']} filed {x['filing_date']}, observed "
                         f"{x['first_seen_at'].isoformat()}, supported direct purchases {x['supported_direct_purchase_lines']}. "
                         f"[Original]({x['source_url']})" for x in r["insiders"])
        lines.extend(["","## Filing language",""])
        for text in r["textual_changes"]:
            a,b=text["source_documents"]
            topics=", ".join(dict.fromkeys(t["topic"].replace("_"," ") for t in text["passages"])) or "none tagged"
            lines.append(f"- {text['section'].replace('_',' ')} from {a['accession']} to {b['accession']}. "
                         f"Token-count cosine {text['metrics']['cosine_raw_term_counts']:.3f}. "
                         f"Changed passages tagged for {topics}. [Earlier]({a['document_url']}) · [Later]({b['document_url']})")
        if checks:=r.get("business_change_checks"):
            lines.extend(["","## Potential catalysts to verify",""])
            lines.extend(f"- {x}" for x in checks["possible_follow_up_catalysts"])
            lines.extend(["","## Counterevidence and limitations",""])
            lines.extend(f"- {x}" for x in checks["counterevidence_and_limits"])
        lines.extend(["","## Open checks",""]+[f"- {x}" for x in r["warnings"]])
        path=folder/(symbol+".md")
        publish(path,"\n".join(lines)+"\n")
        paths.append(str(path))
    return paths
