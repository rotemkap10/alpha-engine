from datetime import UTC, date, datetime, timedelta
from pathlib import Path
import importlib.util

import numpy as np
import pytest

from alpha_engine.features.market import MarketSeries
from alpha_engine.features.momentum_readiness import historical_slices, predictor
from alpha_engine.features.phase6b_text import extract_passages, sample_pairs, tagged_day
from alpha_engine.features.prospective_momentum import latest_recoverable_session, missing_sessions, monthly_window, observed_dataset, parquet_write, read_observed
from alpha_engine.insider.text_compare import Block


def section(*texts):
    return {"blocks":[Block(text,100*i,100*i+len(text),None,False) for i,text in enumerate(texts)]}


def test_text_fact_candidates_require_sequence_and_reject_forecasts_and_scope_changes():
    text = ("Order backlog increased by 20% year-over-year.",
            "Order backlog increased by 51% year-over-year due to acquisitions.",
            "We expect order backlog to increase by 10% year-over-year.",
            "Working capital was $435.6 million at March 31, 2022.")
    observations = extract_passages(section("Before."), section(*text), "md_and_a")
    assert len(observations) == 4
    assert observations[0]["primary_candidate"]["change_percent"] == "20"
    assert "primary_candidate" not in observations[1]
    assert observations[2]["assessment"] == "forecast_or_uncertain"
    assert observations[3]["secondary_candidate"]["value"] == "435600000.0"
    assert observations[3]["secondary_candidate"]["currency"] is None
    assert not extract_passages(section(text[0]),section(text[0]),"md_and_a")


def test_filing_dates_and_deterministic_sample_after_json_roundtrip():
    assert tagged_day("Sept. 30, 2022") == date(2022,9,30)
    assert tagged_day("2022-12-31") == date(2022,12,31)
    rows = [{"cik":i,"accession":str(i),"preceding_accession":str(i+4),"decision_session":"2021-07-08",
             "form":"10-Q","market_path_supported":i!=3} for i in range(4)]
    p = sample_pairs(rows,[rows[0]],{"1":{},"5":{}},2)
    assert [r["cik"] for r in p] == [0,1]


def test_evening_recovery_includes_completed_early_close_after_sip_delay(tmp_path):
    friday = date(2026,11,27)
    wednesday = date(2026,11,25)
    premarket = datetime(2026,11,27,12,30,tzinfo=UTC)
    before_delay = datetime(2026,11,27,18,14,59,tzinfo=UTC)
    eligible = datetime(2026,11,27,18,15,tzinfo=UTC)
    saturday = datetime(2026,11,28,12,tzinfo=UTC)
    assert latest_recoverable_session(premarket)==wednesday
    assert latest_recoverable_session(before_delay)==wednesday
    assert latest_recoverable_session(eligible)==friday
    assert latest_recoverable_session(saturday)==friday
    assert missing_sessions(tmp_path,eligible,since=wednesday)==[wednesday,friday]


def test_monthly_window_and_the_three_scheduled_jobs():
    script = Path(__file__).resolve().parents[1]/"scripts/shadow_launchd.py"
    spec = importlib.util.spec_from_file_location("shadow_launchd",script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    friday=datetime(2026,11,27,12,30,tzinfo=UTC)
    first=datetime(2026,12,1,14,30,tzinfo=UTC)
    day, (entry, exit_, maturity) = monthly_window(first)
    assert day == date(2026,12,1) and entry == date(2026,12,2) and entry < exit_ < maturity
    assert monthly_window(first+timedelta(minutes=15)) is None
    assert module.dispatch_job(friday) == "daily"
    assert module.dispatch_job(friday+timedelta(hours=1)) == "shadow"
    assert module.dispatch_job(first) == "decision"
    assert module.dispatch_job(first+timedelta(days=1)) is None
    assert module.dispatch_job(friday-timedelta(days=1)) is None


def test_prospective_parquet_rejects_receipts_at_or_after_decision_cutoff(tmp_path):
    day = date(2026,11,25)
    at = datetime(2026,11,27,14,30,tzinfo=UTC)
    directory = tmp_path/str(day)
    directory.mkdir()
    parquet_write(directory/"daily_bars.parquet",[{"security_id":sid,"retrieved_at":clock,"session":day}
        for sid,clock in (("included",at-timedelta(seconds=1)),("at",at),("future",at+timedelta(seconds=1)))])
    values = read_observed(observed_dataset(tmp_path,day,day),("included","at","future"),at)
    assert list(values) == ["included"]


def test_shared_momentum_formula_honors_the_registered_skip_and_breaks():
    close = np.arange(100.,353.)
    false = np.zeros(len(close),dtype=bool)
    series = MarketSeries(close,volume=np.ones(len(close)),excluded=false,split_before=false,identity_break=false,action_break=false)
    status, score, liquidity = predictor(252,(series,*historical_slices(series)),252,21)
    assert status == "eligible_exploratory"
    assert score == pytest.approx(close[-22]/close[0]-1)
    assert liquidity == pytest.approx(np.median(close[-20:]))


def test_decision_freezes_pair_of_cohorts_and_excludes_later_snapshot(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from alpha_engine.features import prospective_momentum as research

    at=datetime(2026,12,1,14,32,tzinfo=UTC)
    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return at
    monkeypatch.setattr(research,"datetime",FixedClock)
    prior=date(2026,11,30)
    before=at-timedelta(hours=1)
    work=tmp_path/str(prior)
    work.mkdir()
    rows=[{"ticker":f"T{i}","security_id":f"id{i}","cik":i+100,"listing_status":"listed_observed",
           "benchmark":False,"anchor_session":prior,"reference_observed_at":before,
           "computed_at":before if i<25 else at+timedelta(seconds=1),"prior_session_observed":True,
           "raw_252_21_price_momentum":float(i),"vendor_daily_median_dollar_volume_20":10.}
          for i in range(26)]
    rows.append({**rows[0],"ticker":"IWM","security_id":"seed-iwm","benchmark":True})
    parquet_write(work/"feature_snapshot.parquet",rows)
    research.json_write(work/"action_evidence.json",{"groups":[]})
    window=SimpleNamespace(first=date(2025,11,1),last=at.date(),events=())
    monkeypatch.setattr(research,"read_action_windows",lambda *_: {r["ticker"]:[window] for r in rows})
    first=research.freeze_decision(tmp_path)
    assert first["status"]=="recorded" and first["frozen_names"]==25
    stored=research.pq.ParquetFile(tmp_path/"decisions/2026-12-01/cohorts.parquet").read().to_pylist()
    assert sum(r["momentum_weight"] for r in stored)==pytest.approx(1.)
    assert sum(r["equal_weight"] for r in stored)==pytest.approx(1.)
    assert {r["ticker"] for r in stored if r["momentum_weight"]}=={f"T{i}" for i in range(20,25)}
    assert research.freeze_decision(tmp_path)["status"]=="recorded"
