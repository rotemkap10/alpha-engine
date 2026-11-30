from datetime import date, datetime, timezone
from email.message import Message
from io import BytesIO
from urllib.error import HTTPError
from zipfile import ZipFile

import pytest

from alpha_engine.config import HttpSettings
from alpha_engine.data.providers.sec import SECEdgarProvider, SecBulk, SecHTTP, acceptance_time
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.data.providers.yahoo import YahooFinanceProvider, normalize_chart

START = date(2024, 1, 1)
END = date(2024, 7, 1)


def test_yahoo_chart_keeps_missing_values_and_events(fixture_dir, market_source):
    batch = normalize_chart((fixture_dir / "yahoo_chart.json").read_bytes(), market_source, START, END)
    assert [p.session.isoformat() for p in batch.prices] == ["2024-03-08", "2024-03-11", "2024-03-12"]
    assert batch.prices[1].volume is None
    assert batch.prices[0].close != batch.prices[0].adj_close
    assert [(a.action_type, a.value, a.currency) for a in batch.actions] == [("dividend", 0.25, "USD"), ("split", 2.0, None)]


def test_yahoo_exclusive_end_and_actions_filtered(fixture_dir, market_source):
    result = normalize_chart((fixture_dir / "yahoo_chart.json").read_bytes(), market_source, START, date(2024, 3, 11))
    assert len(result.prices) == 1 and not result.actions


def test_yahoo_invalid_shape(market_source):
    with pytest.raises(ProviderError, match="Invalid Yahoo"):
        normalize_chart(b"{}", market_source, START, END)


@pytest.mark.parametrize("raw", [None, "2024-01-01", "2024-02-29T10:02:03", "not timestamp"])
def test_unknown_acceptance_not_inferred(raw):
    assert acceptance_time(raw) is None


def test_acceptance_preserves_zone_and_precision():
    assert acceptance_time("2024-02-29T16:02:03.123456-05:00") == datetime(2024, 2, 29, 21, 2, 3, 123456, timezone.utc)


def test_sec_bulk_loads_filings_shards_and_exact_numbers(sec_archives):
    path, fact_path = sec_archives
    with SecBulk(path, "filings", 10000, 10000) as bulk:
        result = SECEdgarProvider(bulk).filings(42, date(2019, 1, 1), END)
        assert len(result.rows) == 4 and not result.issues
        assert [row.accession for row, _ in result.rows if row.form == "10-Q"] == ["0000000042-20-000001"]
        assert [row.items for row, _ in result.rows if row.form == "8-K"] == ["2.02,9.01"]
        assert all("sha256=" in source.source_url for _, source in result.rows)
    with SecBulk(fact_path, "fundamentals", 10000, 10000) as bulk:
        result = SECEdgarProvider(bulk).facts(42, START, END)
        assert len(result.rows) == 5
        assert {row.value_raw for row, _ in result.rows} >= {"9223372036854775809", "1.234567890123456789"}
        assert next(row for row, _ in result.rows if row.unit == "shares").currency is None


def test_sec_bulk_limit_and_partial_shard(tmp_path, fixture_dir, sec_archives):
    with pytest.raises(ProviderError, match="configured limit"):
        with SecBulk(sec_archives[0], "filings", 1, 10000):
            pytest.fail("Archive limit ignored")
    with SecBulk(sec_archives[0], "filings", 10000, 20) as bulk:
        with pytest.raises(ProviderError, match="per-member"):
            SECEdgarProvider(bulk).filings(42, START, END)
    path = tmp_path / "partial.zip"
    with ZipFile(path, "w") as archive:
        archive.write(fixture_dir / "sec_submissions.json", "CIK0000000042.json")
    with SecBulk(path, "filings", 10000, 10000) as bulk:
        result = SECEdgarProvider(bulk).filings(42, date(2019, 1, 1), END)
        assert len(result.rows) == 3 and "bulk_missing_member" in result.issues[0]


def test_provider_gates(tmp_path):
    budget = RequestBudget(1, 10)
    cache = DiskCache(tmp_path, 1, budget)
    with pytest.raises(ProviderError, match="SEC_USER_AGENT"):
        SecHTTP(HttpClient("sec", "", HttpSettings(), budget, cache))
    with pytest.raises(ProviderError, match="express permission"):
        YahooFinanceProvider(False, HttpSettings(), budget, cache, tmp_path)
    assert budget.counters.requests == 0


class MockOpener:
    def __init__(self, failures):
        self.failures = iter(failures)

    def open(self, request, timeout):
        failure = next(self.failures, None)
        if failure:
            headers = Message()
            headers["Retry-After"] = "90"
            raise HTTPError(request.full_url, failure, "mock", headers, None)
        return BytesIO(b'{"sample":1}')


def test_backoff_cache_and_provenance(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr("alpha_engine.data.providers.transport.time.sleep", sleeps.append)
    budget = RequestBudget(5, 10)
    client = HttpClient("test", "fixture", HttpSettings(backoff_seconds=2), budget, DiskCache(tmp_path, 1, budget))
    client.opener = MockOpener([500, 502])
    first = client.get("https://fixture.test/data")
    assert first == client.get("https://fixture.test/data")
    assert (budget.counters.requests, budget.counters.retries, budget.counters.cache_hits) == (3, 2, 1)
    assert 2 in sleeps and 4 in sleeps


@pytest.mark.parametrize("status,code", [(401, "access_restricted"), (403, "access_restricted"), (429, "throttled"), (451, "access_restricted")])
def test_http_access_stops_later_requests(tmp_path, status, code):
    budget = RequestBudget(1, 10)
    client = HttpClient("test", "fixture", HttpSettings(), budget, DiskCache(tmp_path, 0, budget))
    client.opener = MockOpener([status])
    for _ in range(2):
        with pytest.raises(ProviderError, match="Retry-After") as halted:
            client.get("https://fixture.test/data")
        assert halted.value.code == code and halted.value.stop
    assert budget.counters.requests == 1


def test_budget_bounds_requests():
    budget = RequestBudget(1, 1)
    budget.before_request()
    with pytest.raises(ProviderError, match="limit"):
        budget.before_request()
    assert budget.counters.requests == 1


def test_yahoo_adapter_tracks_chart_cache_and_restrictions(tmp_path, fixture_dir, security, monkeypatch):
    yf = pytest.importorskip("yfinance")
    from types import SimpleNamespace
    from curl_cffi.requests import Session

    url = "https://query2.finance.yahoo.com/v8/finance/chart/DEMO"
    codes = iter([200, 429])
    fixture = (fixture_dir / "yahoo_chart.json").read_bytes()

    def response(self, method, request_url, **kwargs):
        assert kwargs["allow_redirects"] is False and kwargs["timeout"] == 20
        code = next(codes)
        return SimpleNamespace(status_code=code, ok=code == 200, content=fixture, headers={"Retry-After": "30"})

    class MockTicker:
        def __init__(self, symbol, session):
            self.session = session

        def history(self, **kwargs):
            assert kwargs["auto_adjust"] is False and kwargs["repair"] is False
            self.session.get(url, params={"period1": 1, "period2": 2})

    monkeypatch.setattr(Session, "request", response)
    monkeypatch.setattr(yf, "Ticker", MockTicker)
    budget = RequestBudget(1000, 10)
    provider = YahooFinanceProvider(True, HttpSettings(), budget, DiskCache(tmp_path / "raw", 1, budget), tmp_path / "state")
    try:
        first = provider.history(security, START, END)
        assert provider.history(security, START, END) == first
        assert first.source.payload_sha256 and first.actions[1].split_denominator == 1
        for _ in range(2):
            with pytest.raises(ProviderError, match="429"):
                provider.history(security, START, date(2024, 7, 2))
        assert (budget.counters.requests, budget.counters.cache_hits) == (2, 1)
    finally:
        provider.close()


def test_yahoo_explicit_chart_access_error_stops(market_source):
    body = b'{"chart":{"error":{"code":"Unauthorized","description":"Fixture access restriction"}}}'
    with pytest.raises(ProviderError, match="Fixture access restriction") as err:
        normalize_chart(body, market_source, START, END)
    assert err.value.stop


def test_server_retry_after_is_honored_without_retry(tmp_path):
    budget = RequestBudget(1, 10)
    client = HttpClient("test", "fixture", HttpSettings(), budget, DiskCache(tmp_path, 0, budget))
    client.opener = MockOpener([503])
    with pytest.raises(ProviderError, match="Retry-After") as result:
        client.get("https://fixture.test/maintenance")
    assert result.value.code == "provider_backoff" and budget.counters.requests == 1
