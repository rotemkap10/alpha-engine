from dataclasses import replace
from datetime import date, datetime, timezone

import pytest

from alpha_engine.config import Settings, UniverseFilters, load_settings
from alpha_engine.data.models import Source
from alpha_engine.data.providers.transport import ProviderError
from alpha_engine.data.universe import NasdaqDirectory, classify, enrich_ciks, parse_directory, selected


def test_config_relative_paths_and_defaults(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("data_dir: store\nuniverse_csv: seeds.csv\nstart: 2020-01-01\nend: 2024-01-01\n")
    config = load_settings(path)
    assert config.start == date(2020, 1, 1)
    assert config.data_dir == tmp_path / "store"
    assert config.universe_csv == tmp_path / "seeds.csv"
    assert config.max_securities == 10


@pytest.mark.parametrize("options", [{"sec_requests_per_second": 10}, {"yahoo_requests_per_second": 0},
    {"start": date(2030, 1, 1)}, {"batch_size": True}, {"overlap_days": -1}, {"request_limit": 0}])
def test_invalid_settings(tmp_path, options):
    with pytest.raises(ValueError):
        Settings(tmp_path, tmp_path / "csv", **options)


def test_financial_filter_requires_eligible_data():
    with pytest.raises(ValueError, match="labeled dated dataset"):
        UniverseFilters(min_market_cap=300e6)


def test_exchange_classification_and_cik_enrichment(fixture_dir):
    rows = NasdaqDirectory(directory=fixture_dir).securities()
    rows = enrich_ciks(rows, {("DEMO", "XNAS"): 42, ("DEMO", "XNYS"): 120})
    eligible = {row.ticker for row in rows if selected(row, UniverseFilters())}
    assert eligible == {"DEMO", "HYP", "IWM", "SPY"}
    assert next(row.cik for row in rows if row.ticker == "DEMO") == 42
    assert classify("Example Depositary Shares representing common shares", "N") == "unsupported"
    assert "ZTEST" not in {row.ticker for row in rows}


def test_truncated_directory(fixture_dir):
    text = (fixture_dir / "nasdaqlisted.txt").read_text().split("File Creation Time")[0]
    with pytest.raises(ProviderError, match="Missing footer"):
        parse_directory(text, "nasdaqlisted.txt", Source("nasdaq", "fixture://directory", datetime.now(timezone.utc)))


def test_security_identity_and_ticker_change(store, security):
    with store.transaction():
        store.save_securities([security])
        store.save_securities([replace(security, ticker="NEW", yahoo_symbol="NEW")])
        reused = store.save_securities([replace(security, security_id="", cik=99, name="Unrelated Co.")])[0]
    assert reused.security_id != security.security_id
    names = store.query("SELECT identifier FROM security_identifiers WHERE security_id = ? AND scheme = 'ticker' ORDER BY 1", [security.security_id])
    assert [row["identifier"] for row in names] == ["DEMO", "NEW"]


def test_storage_limits_and_shared_readers(tmp_path):
    import duckdb

    from alpha_engine.config import StorageSettings
    from alpha_engine.data.storage import Store

    path = tmp_path / "settings.yaml"
    path.write_text("data_dir: work\nuniverse_csv: seed.csv\nstorage:\n  memory_mib: 256\n  temp_limit_mib: 0\n")
    settings = load_settings(path)
    assert settings.storage == StorageSettings(memory_mib=256, temp_limit_mib=0)
    with Store(settings.data_dir, resources=settings.storage) as writer:
        assert writer.db.execute("SELECT current_setting('threads'),current_setting('memory_limit')").fetchone() == (1,"256.0 MiB")
    with (Store(settings.data_dir, resources=settings.storage, read_only=True) as first,
          Store(settings.data_dir, resources=settings.storage, read_only=True) as second):
        assert first.securities() == second.securities() == []
        with pytest.raises(duckdb.Error, match="read-only"):
            first.db.execute("DELETE FROM securities_master")
    with pytest.raises(ValueError, match="storage.threads"):
        StorageSettings(threads=True)
