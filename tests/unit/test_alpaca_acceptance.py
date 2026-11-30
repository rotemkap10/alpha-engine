from datetime import date, datetime
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from alpha_engine.data.providers.transport import ProviderError, RequestBudget
from scripts.validate_alpaca import Alpaca, BAR_URL, ZONE, assess_daily, read_headers, regular_check


def test_reads_local_aliases_without_executing_env(tmp_path):
    env = tmp_path / ".env"
    env.write_text("OTHER=$(exit 1)\nALPACA_API_KEY_ID='example-key'\nexport ALPACA_API_SECRET_KEY=example-secret\n")
    env.chmod(0o600)
    assert read_headers(env) == {"APCA-API-KEY-ID": "example-key", "APCA-API-SECRET-KEY": "example-secret"}
    env.chmod(0o644)
    with pytest.raises(ProviderError, match="owner-only"):
        read_headers(env)


def test_pagination_preserves_explicit_sip_and_refuses_cursor_loop():
    client = Alpaca.__new__(Alpaca)
    queries = []

    def repeated_page(params):
        queries.append(dict(params))
        return {"bars": {"AAPL": []}, "next_page_token": "same-cursor"}

    client.page = repeated_page
    with pytest.raises(ProviderError, match="repeated"):
        client.bars(("AAPL",), "2020-01-01", "2020-01-10")
    assert queries[0]["feed"] == queries[1]["feed"] == "sip"
    assert "page_token" not in queries[0] and queries[1]["page_token"] == "same-cursor"


def test_http_error_reports_status_without_echoing_credentials():
    client = Alpaca.__new__(Alpaca)
    client._headers = {"APCA-API-SECRET-KEY": "example-secret"}
    client.budget = RequestBudget(1000, 1)

    class Rejection:
        def open(self, request: Request, timeout):
            assert request.full_url.startswith(BAR_URL)
            assert request.get_method() == "GET"
            raise HTTPError(request.full_url, 403, "example-secret", {}, None)

    client.opener = Rejection()
    with pytest.raises(ProviderError, match="HTTP 403") as result:
        client.page({"feed": "sip"})
    assert "example-secret" not in str(result.value)
    assert client.budget.counters.failed_requests == 1 and result.value.stop


def test_early_close_bucket_is_kept_out_of_strict_regular_volume():
    def row(stamp, volume):
        return {"t": stamp, "o": 10, "h": 12, "l": 9, "c": 11, "v": volume}

    opened = datetime(2025, 11, 28, 9, 30, tzinfo=ZONE)
    closed = datetime(2025, 11, 28, 13, 0, tzinfo=ZONE)
    daily = row("2025-11-28T05:00:00Z", 1000)
    minutes = [row("2025-11-28T14:30:00Z", 500), row("2025-11-28T18:00:00Z", 100)]
    result = regular_check(daily, minutes, opened, closed)
    assert result["daily_minus_regular"]["v"] == 500
    assert result["daily_minus_regular_including_boundary"] == 400
    assert result["expected_minutes"] == 210
    metrics = assess_daily([daily, daily], [date(2025, 11, 27), date(2025, 11, 28)])
    assert metrics["duplicate_sessions"] == 1
    assert metrics["missing_before_first"] == 1
