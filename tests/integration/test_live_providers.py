"""Explicitly opted-in, bounded provider integration tests."""

from datetime import date
import os

import pytest

from alpha_engine.config import HttpSettings
from alpha_engine.data.models import Security, utc_now
from alpha_engine.data.providers.sec import SECEdgarProvider, SecHTTP
from alpha_engine.data.providers.transport import DiskCache, HttpClient, RequestBudget
from alpha_engine.data.providers.yahoo import YahooFinanceProvider
from alpha_engine.data.universe import NasdaqDirectory

pytestmark = [pytest.mark.live, pytest.mark.skipif(os.environ.get("ALPHA_RUN_LIVE") != "1", reason="Set ALPHA_RUN_LIVE=1 to opt in")]


def test_public_exchange_directory(tmp_path):
    budget = RequestBudget(1, 2)
    client = HttpClient("nasdaq_directory", "alpha-engine/0.1 (personal research)", HttpSettings(attempts=1),
                        budget, DiskCache(tmp_path, 0, budget))
    rows = NasdaqDirectory(client=client).securities()
    assert any(row.ticker == "AAPL" and row.exchange == "XNAS" and row.security_type == "common_stock" for row in rows)
    assert {row.ticker for row in rows if row.benchmark} == {"IWM", "SPY"}
    assert all(row.source_as_of_raw for row in rows)
    assert budget.counters.requests == 2


@pytest.mark.skipif(not os.environ.get("SEC_USER_AGENT"), reason="Requires real SEC contact in SEC_USER_AGENT")
def test_sec_one_issuer(tmp_path):
    budget = RequestBudget(2, 7)
    client = HttpClient("sec", os.environ["SEC_USER_AGENT"], HttpSettings(attempts=1), budget, DiskCache(tmp_path, 0, budget))
    provider = SECEdgarProvider(SecHTTP(client))
    start, end = date(2023, 1, 1), date(2024, 1, 1)
    filings = provider.filings(320193, start, end)
    facts = provider.facts(320193, start, end)
    accessions = {row.accession for row, _ in filings.rows if row.acceptance_at is not None}
    assert not filings.issues and len(accessions) >= 4
    assert any(row.accession in accessions and row.value_raw and row.unit == "USD" for row, _ in facts.rows)


@pytest.mark.skipif(os.environ.get("ALPHA_YAHOO_AUTHORIZED") != "1", reason="Requires express Yahoo permission")
def test_yahoo_one_symbol(tmp_path):
    budget = RequestBudget(0.5, 8)
    provider = YahooFinanceProvider(True, HttpSettings(attempts=1), budget, DiskCache(tmp_path / "cache", 0, budget), tmp_path / "state")
    security = Security("test-aapl", "AAPL", "Apple Inc.", "XNAS", "fixture", utc_now(), yahoo_symbol="AAPL")
    try:
        batch = provider.history(security, date(2020, 8, 25), date(2020, 9, 10))
    finally:
        provider.close()
    assert len(batch.prices) >= 9 and all(row.close > 0 for row in batch.prices)
    assert any(event.action_type == "split" and event.value == 4 for event in batch.actions)
