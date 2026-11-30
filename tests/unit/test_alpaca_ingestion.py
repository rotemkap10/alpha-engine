from datetime import date, datetime, timedelta, timezone
import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from alpha_engine.data.ingestion import Window, prices_ingestor, run_targets
from alpha_engine.data.models import MarketBatch, Source
from alpha_engine.data.providers.alpaca import ADJUSTMENT, AlpacaProvider, parse_bar
from alpha_engine.data.providers.transport import Counters, ProviderError

DAY = date(2024, 7, 1)
END = date(2024, 7, 3)
NOW = datetime(2024, 7, 4, tzinfo=timezone.utc)
BAR = dict(t="2024-07-01T04:00:00Z", o=12, h=13, l=11, c=12.4, v=1_234)


class Pages:
    def __init__(self, pages):
        self.responses = iter(pages)
        self.calls = []

    def get(self, url):
        self.calls.append(parse_qs(urlsplit(url).query))
        payload = next(self.responses)
        if isinstance(payload, Exception):
            raise payload
        return json.dumps(payload).encode(), Source("alpaca", url, NOW, str(len(self.calls)))


def securities():
    return [SimpleNamespace(ticker=name, security_id=str(i)) for i, name in enumerate(("AAA", "BBB"))]


@pytest.mark.parametrize("update", [{"t":"2024-07-01T05:00:00Z"}, {"v":10.5}, {"v":True}, {"v":2**53+1}, {"h":0}, {"c":float("nan")}])
def test_invalid_or_out_of_window_bar_is_a_stop(update):
    with pytest.raises(ProviderError) as raised:
        parse_bar({**BAR, **update}, DAY, END)
    assert raised.value.stop


def test_page_origins_and_shared_batched_history():
    client = Pages([
        {"bars":{"AAA":[BAR]}, "next_page_token":"page2"},
        {"bars":{"BBB":[BAR]}, "next_page_token":None},
    ])
    first, second = securities()
    provider = AlpacaProvider(client, [first, second])
    a = provider.history(first, DAY, END)
    b = provider.history(second, DAY, END)
    assert len(client.calls) == 2
    assert client.calls[0]["feed"] == ["sip"] and client.calls[0]["adjustment"] == ["raw"]
    assert client.calls[0]["timeframe"] == ["1Day"]
    assert client.calls[0]["end"] == ["2024-07-02"]
    assert client.calls[1]["page_token"] == ["page2"]
    assert a.price_sources[DAY].payload_sha256 == "1"
    assert b.price_sources[DAY].payload_sha256 == "2"
    assert b.prices[0].adjustment == ADJUSTMENT and b.prices[0].adj_close is None


def test_failed_page_does_not_memoize_partial_group():
    client = Pages([
        {"bars":{"AAA":[BAR]}, "next_page_token":"page2"},
        ProviderError("network_error", "irrelevant provider error"),
        {"bars":{"AAA":[BAR], "BBB":[BAR]}, "next_page_token":None},
    ])
    first, second = securities()
    provider = AlpacaProvider(client, [first, second])
    with pytest.raises(ProviderError, match="historical bars request failed") as raised:
        provider.history(first, DAY, END)
    assert raised.value.stop
    assert provider.history(second, DAY, END).prices[0].session == DAY
    assert len(client.calls) == 3
    assert "page_token" not in client.calls[-1]


def test_first_window_append_and_refresh_record_revision(store, security):
    class Daily:
        name = "alpaca"
        close = BAR["c"]
        at = NOW

        def history(self, target, start, end):
            source = Source("alpaca", "https://data.alpaca.markets", self.at, "page")
            observation = {**BAR, "c": self.close}
            return MarketBatch([parse_bar(observation, start, end)], [], source,
                               actions_complete=None, price_sources={DAY: source})

    daily = Daily()
    window = Window(DAY, END)
    work = prices_ingestor(store, daily, [security])
    targets = [security.security_id]
    assert run_targets(store, "daily_prices", "alpaca", targets, window, work, Counters())["status"] == "complete"
    assert store.db.execute("SELECT count(*),min(close) FROM daily_prices").fetchone() == (1, 12.4)
    daily.close, daily.at = 12.5, NOW + timedelta(days=1)
    refreshed = prices_ingestor(store, daily, [security])
    assert run_targets(store, "daily_prices", "alpaca", targets, window, refreshed, Counters(), resume=False)["status"] == "complete"
    assert store.db.execute("SELECT count(*),min(close) FROM daily_prices").fetchone() == (1, 12.5)
    assert store.db.execute("SELECT count(*) FROM market_revisions").fetchone() == (1,)
