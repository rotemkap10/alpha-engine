from types import SimpleNamespace

import pytest

from alpha_engine.config import HttpSettings
from alpha_engine.data.providers.transport import DiskCache, ProviderError, RequestBudget
from alpha_engine.data.providers.yahoo import YahooFinanceProvider, classify_http_response
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.yahoo_acceptance import probe


def test_yahoo_diagnostic_distinguishes_status_from_upstream_body_marker():
    url = "https://query1.finance.yahoo.com/v1/test/getcrumb?crumb=private"
    response = SimpleNamespace(status_code=200, headers={"Retry-After": "bad header", "Set-Cookie": "private"},
                               content=b"Too Many Requests")
    observation = classify_http_response("GET", url, response)
    assert observation.status == 200
    assert observation.body_signals_rate_limit
    assert observation.retry_after is None
    assert observation.path == "/v1/test/getcrumb"
    assert "private" not in repr(observation)
    response.status_code = 429
    response.headers["Retry-After"] = "Wed, 21 Oct 2015 07:28:00 GMT"
    assert classify_http_response("GET", url, response).retry_after == response.headers["Retry-After"]


def test_yahoo_session_records_first_restriction_and_prevents_retry(tmp_path, monkeypatch):
    from curl_cffi.requests import Session

    called = []
    def transport(self, method, url, **kwargs):
        called.append((method, kwargs["allow_redirects"]))
        return SimpleNamespace(status_code=429, headers={"Retry-After": "60"}, content=b"Too Many Requests")

    monkeypatch.setattr(Session, "request", transport)
    budget = RequestBudget(.5, 3)
    trace = []
    provider = YahooFinanceProvider(True, HttpSettings(timeout=12, attempts=1), budget,
                                    DiskCache(tmp_path/"raw", 0, budget), tmp_path/"state", observe_http=trace.append)
    try:
        for _ in range(2):
            with pytest.raises(ProviderError) as error:
                provider.session.get("https://query1.finance.yahoo.com/v1/test/getcrumb")
            assert error.value.stop and error.value.code == "throttled"
    finally:
        provider.close()
    assert called == [("GET", False)]
    assert budget.counters.requests == len(trace) == 1
    assert trace[0].status == 429 and trace[0].retry_after == "60"


def test_recorded_probe_does_not_access_settings_or_request_again(tmp_path):
    for status in ("started", "throttled", "observed"):
        saved = {"status": status}
        save_json(tmp_path/"probe.json", saved)
        assert probe(None, tmp_path) == saved
