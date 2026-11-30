"""Inspect recent public MarketParquet samples in memory and emit aggregate results only."""

from argparse import ArgumentParser
from dataclasses import asdict
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener
import json
import time

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.config import HttpSettings, market_today
from alpha_engine.data.calendar import sessions
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget

VALUES = ("open", "high", "low", "close", "volume")
SCHEMA = pa.schema([
    ("date", pa.date32()), ("symbol", pa.string()), ("asset_type", pa.string()),
    *((column, pa.float64()) for column in VALUES),
])
ASSETS = {"stock": "Stock", "etf": "ETF"}
REFERENCE_SYMBOLS = ("AAPL", "AMZN", "TSLA")
BENCHMARKS = {"IWM", "SPY"}


class PublicDownloadRedirect(HTTPRedirectHandler):
    """Follow the documented HTTPS delivery redirect, with no credentials attached."""

    max_redirections = 1

    def __init__(self, budget: RequestBudget):
        self.budget = budget

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if (target.scheme != "https" or target.username is not None or target.hostname is None
                or not target.hostname.endswith(".r2.cloudflarestorage.com")):
            return None
        redirect = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirect is not None:
            self.budget.before_request()
        return redirect


def inspect_day(body: bytes, asset: str, day: date) -> tuple[pl.DataFrame, dict]:
    try:
        with pq.ParquetFile(BytesIO(body)) as file:
            if file.schema_arrow != SCHEMA:
                raise ProviderError("unexpected_sample_schema", str(file.schema_arrow.remove_metadata()))
            decoded_bytes = sum(file.metadata.row_group(i).total_byte_size for i in range(file.num_row_groups))
            if not 0 < file.metadata.num_rows <= 30_000 or decoded_bytes > 16 * 1024**2:
                raise ProviderError("unexpected_sample_size", "Daily Parquet sample exceeds its evaluation bounds or is empty")
            frame = pl.from_arrow(file.read())
    except (OSError, pa.ArrowException) as error:
        raise ProviderError("invalid_parquet", str(error)) from error
    dates = frame.get_column("date")
    asset_types = frame.get_column("asset_type")
    if dates.null_count() or dates.unique().to_list() != [day] or asset_types.unique().to_list() != [ASSETS[asset]]:
        raise ProviderError("unexpected_sample_partition", "File rows differ from its requested date or asset class")
    invalid_ohlc = ((pl.col("low") > pl.col("high")) |
                    ~pl.col("open").is_between(pl.col("low"), pl.col("high")) |
                    ~pl.col("close").is_between(pl.col("low"), pl.col("high")))
    invalid_price = pl.any_horizontal([(pl.col(col) <= 0) | ~pl.col(col).is_finite() for col in VALUES[:-1]])
    metrics = frame.select(
        pl.col("symbol").drop_nulls().n_unique().alias("unique_symbols"),
        pl.struct(["date", "symbol"]).is_duplicated().sum().alias("rows_with_duplicate_keys"),
        invalid_ohlc.fill_null(False).sum().alias("invalid_ohlc_rows"),
        invalid_price.fill_null(False).sum().alias("invalid_price_rows"),
        ((pl.col("volume") < 0) | ~pl.col("volume").is_finite()).fill_null(False).sum().alias("invalid_volume_rows"),
        (pl.col("volume") == 0).sum().alias("zero_volume_rows"),
    ).row(0, named=True)
    metrics.update(rows=frame.height, bytes=len(body), parquet_uncompressed_row_group_bytes=decoded_bytes,
                   nulls=frame.null_count().row(0, named=True), schema={name: str(schema_type) for name, schema_type in frame.schema.items()},
                   benchmarks_present=sorted(BENCHMARKS.intersection(frame.get_column("symbol"))))
    return frame, metrics


def compare_reference(client: HttpClient, bars: dict, start: date, end: date) -> dict:
    compared = []
    for symbol in REFERENCE_SYMBOLS:
        params = urlencode({"api_token": "demo", "fmt": "json", "from": start, "to": end})
        body, _ = client.get(f"https://eodhd.com/api/eod/{symbol}.US?{params}")
        try:
            for row in json.loads(body):
                sample = bars.get((symbol, date.fromisoformat(row["date"])))
                if sample is None:
                    continue
                price_match = all(abs(float(row[key]) - sample[key]) < 1e-6 for key in VALUES[:-1])
                compared.append((price_match, abs(float(row["volume"]) - sample["volume"])))
        except (ValueError, KeyError, TypeError) as error:
            raise ProviderError("invalid_eodhd_demo", f"Unexpected EODHD demo response for {symbol}") from error
    return {"stock_dates_compared": len(compared), "matching_all_ohlc": sum(price for price, _ in compared),
            "matching_volume": sum(delta < 1e-6 for _, delta in compared),
            "max_absolute_volume_difference": max((delta for _, delta in compared), default=None)}


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--date", action="append", type=date.fromisoformat, required=True)
    parser.add_argument("--compare-eodhd-demo", action="store_true")
    args = parser.parse_args()
    today = market_today()
    days = sorted(set(args.date))
    public_sessions = sessions(today - timedelta(days=7), today)
    if len(days) > 2 or any(day not in public_sessions for day in days):
        parser.error("Choose at most two completed US trading dates from the public seven-calendar-day window")
    start = time.perf_counter()
    budget = RequestBudget(rate=1, limit=2 * len(days) * len(ASSETS))
    settings = HttpSettings(attempts=1)
    client = HttpClient("marketparquet", "alpha-engine/0.1 (public sample evaluation)", settings,
                        budget, DiskCache(Path(), 0, budget), max_bytes=2 * 1024**2)
    client.opener = build_opener(PublicDownloadRedirect(budget))
    payloads = []
    symbols_by_day = {}
    prices = {}
    reference_budget = RequestBudget(rate=1, limit=len(REFERENCE_SYMBOLS))
    result = {"mode": "evaluation_in_memory", "files": payloads}
    try:
        for asset in ASSETS:
            for day in days:
                suffix = ".parquet" if asset == "stock" else ""
                url = f"https://marketparquet.com/api/data/download/{asset}_daily/{day}{suffix}"
                body, source = client.get(url)
                frame, metrics = inspect_day(body, asset, day)
                payloads.append({"dataset": f"{asset}_daily", "date": day, **asdict(source), **metrics})
                symbols_by_day[(asset, day)] = set(frame.get_column("symbol").drop_nulls())
                if asset == "stock" and args.compare_eodhd_demo:
                    for row in frame.filter(pl.col("symbol").is_in(REFERENCE_SYMBOLS)).to_dicts():
                        prices[(row["symbol"], row["date"])] = row
        if len(days) == 2:
            result["symbol_changes_between_files"] = {
                asset: {"only_in_first": len(symbols_by_day[(asset, days[0])] - symbols_by_day[(asset, days[1])]),
                        "only_in_second": len(symbols_by_day[(asset, days[1])] - symbols_by_day[(asset, days[0])])}
                for asset in ASSETS
            }
        if args.compare_eodhd_demo:
            ref = HttpClient("eodhd_demo", "alpha-engine/0.1 (demo comparison)", settings,
                             reference_budget, DiskCache(Path(), 0, reference_budget), max_bytes=64 * 1024)
            result["eodhd_demo_comparison"] = compare_reference(ref, prices, min(days), max(days))
    except ProviderError as error:
        result["error"] = {"code": error.code, "detail": str(error)}
    result.update(requests=asdict(budget.counters), comparison_requests=asdict(reference_budget.counters),
                  runtime_seconds=round(time.perf_counter() - start, 4), peak_rss_bytes=peak_rss_bytes())
    print(json.dumps(result, indent=2, default=str))
    return 2 if "error" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())
