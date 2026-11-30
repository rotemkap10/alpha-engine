"""Bounded complementary Yahoo chart evaluation. Scope confirmation precedes all requests."""
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
import inspect
import json

import exchange_calendars
import pandas as pd

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.models import Price, Security
from alpha_engine.data.providers.transport import DiskCache, ProviderError, RequestBudget
from alpha_engine.data.providers.yahoo import YahooFinanceProvider
from alpha_engine.data.reconciliation import action_comparison, price_overlap
from alpha_engine.data.storage import Store
from alpha_engine.features.pead_evidence import digest
from alpha_engine.insider.ledger import LOCK_DATE

PLAN = Path("config/phase4d_yahoo_pilot_v1.json")


def policy():
    content = json.loads(PLAN.read_bytes())
    if content["historical_end_exclusive"]!=str(LOCK_DATE) or not 10<=len(content["cases"])<=20:
        raise ValueError("Yahoo pilot exceeds historical lock or configured case bounds")
    for row in content["cases"]:
        if not date.fromisoformat(row["start"])<date.fromisoformat(row["end"])<=LOCK_DATE:
            raise ValueError("Yahoo date window touches the final holdout")
    return content


def adjustment_fixture():
    """Measure the pinned library's local transformation on known input, without a network client."""
    import yfinance as yf
    from yfinance import utils

    convention = pd.DataFrame({"Open":[80.],"High":[110.],"Low":[70.],"Close":[100.],
                               "Adj Close":[90.],"Volume":[500.]})
    auto = utils.auto_adjust(convention.copy())
    backward = utils.back_adjust(convention.copy())
    from yfinance.scrapers.history import PriceHistory
    method = inspect.getsource(PriceHistory.history)
    return {"installed_yfinance_version":yf.__version__,"input_close":100,"input_adjusted_close":90,
            "auto_adjust_open":float(auto.Open.iloc[0]),"auto_adjust_close":float(auto.Close.iloc[0]),
            "auto_adjust_volume":float(auto.Volume.iloc[0]),"back_adjust_open":float(backward.Open.iloc[0]),
            "back_adjust_close":float(backward.Close.iloc[0]),
            "repair_hooks_present":any(t in method for t in ("_fix_unit_mixups","_fix_bad_stock_splits","_fix_zeroes")),
            "initial_pilot_settings":{"auto_adjust":False,"back_adjust":False,"repair":False},
            "is_fixture":True,"provider_data_downloaded":False}


def run(settings, *, confirmed=False, durable_local=False):
    started = perf_counter()
    plan = policy()
    base = {"plan":plan,"plan_sha256":digest(PLAN),"authorization":"user_reported_personal_research_permission",
            "software_adjustment_fixture":adjustment_fixture(),"cost_usd":0}
    if not confirmed:
        return {**base,"status":"awaiting_scripted_method_and_local_retention_confirmation",
                "actual_yahoo_requests":0,"cases":[],"runtime_seconds":round(perf_counter()-started,3),
                "peak_rss_bytes":peak_rss_bytes()}
    # A finite platform scope is handled in scratch. Only a separate confirmation
    # of durable private retention can leave complete raw payloads on disk.
    scratch = None if durable_local else TemporaryDirectory(prefix="alpha-yahoo-")
    root = settings.data_dir/"raw/phase4d_yahoo" if durable_local else Path(scratch.name)
    budget = RequestBudget(min(settings.yahoo_requests_per_second,0.5),min(settings.request_limit,64))
    provider = YahooFinanceProvider(True,HttpSettings(timeout=12,attempts=1),budget,
        DiskCache(root/"raw",7 if durable_local else 0,budget),root/"yfinance_state")
    rows = []
    calendar = exchange_calendars.get_calendar("XNYS")
    try:
        with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
            for case in plan["cases"]:
                if budget.halted:
                    break
                sym = case["symbol"]
                s,e = (date.fromisoformat(case[k]) for k in ("start","end"))
                reference = store.query("SELECT security_id,exchange FROM securities_master WHERE ticker=?",
                                        [case.get("local_ticker")])
                match = reference[0] if len(reference)==1 else {}
                sec = Security(f"phase4d:{sym}",sym,sym,match.get("exchange","unknown"),
                               "https://finance.yahoo.com",datetime.now(UTC),yahoo_symbol=sym)
                try:
                    batch = provider.history(sec,s,e)
                except ProviderError as error:
                    rows.append({**case,"status":error.code})
                    if error.stop or budget.halted:
                        break
                    continue
                days = sorted(r.session for r in batch.prices)
                expected = {d.date() for d in calendar.sessions if s<=d.date()<e}
                existing = [Price(*r) for r in store.db.execute("""
                    SELECT session,open,high,low,close,volume,adj_close,currency,adjustment FROM daily_prices
                    WHERE security_id=? AND provider='alpaca' AND session>=? AND session<?
                """,[match.get("security_id"),s,e]).fetchall()] if match else []
                rows.append({**case,"status":"observed","provider":asdict(batch.source),
                             "first_session":days[0] if days else None,"last_session":days[-1] if days else None,
                             "missing_calendar_sessions":len(expected-set(days)),
                             "adjusted_close_rows":sum(r.adj_close is not None for r in batch.prices),
                             "null_or_zero_volume":sum(r.volume is None or r.volume==0 for r in batch.prices),
                             "action_observations":[asdict(a) for a in batch.actions],
                             "known_terms_checks":action_comparison(
                                 [(a,date.fromisoformat(d),v) for a,d,v in case.get("expected_actions",[])],batch.actions),
                             "overlap":price_overlap(existing,batch.prices),
                             "issue_identity":"unverified_provider_symbol",
                             "terminal_payout_evidence":False,"historical_analyst_vintage_observed":False})
    finally:
        provider.close()
        if scratch is not None:
            scratch.cleanup()
    return {**base,"status":"bounded_live_chart_pilot","actual_yahoo_requests":budget.counters.requests,
            "network":asdict(budget.counters),"durable_raw_response_retention":durable_local,
            "cases":rows,"runtime_seconds":round(perf_counter()-started,3),"peak_rss_bytes":peak_rss_bytes(),
            "authoritative_writes":False}
