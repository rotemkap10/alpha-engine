import json

import duckdb

from alpha_engine.cli import main


def test_all_cli_commands_offline(tmp_path, fixture_dir, sec_archives, monkeypatch, capsys):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    monkeypatch.delenv("ALPHA_YAHOO_AUTHORIZED", raising=False)
    config = tmp_path / "settings.yaml"
    config.write_text("data_dir: repo_data\nuniverse_csv: universe.csv\nstart: 2019-01-01\nend: 2025-01-01\n")
    (tmp_path / "universe.csv").write_text(
        "security_id,ticker,yahoo_symbol,name,exchange,cik,sector,security_type,benchmark\n"
        "local-demo,DEMO,DEMO,Demo Analytics Inc.,XNAS,42,Technology,common_stock,false\n"
    )

    def invoke(command, *args, code=0):
        assert main(["--config", str(config), command, *args]) == code
        return json.loads(capsys.readouterr().out)

    assert invoke("init-db")["schema_version"] == 1
    assert invoke("discover-universe", "--exchange-dir", str(fixture_dir))["cik_mapped"] == 1
    assert invoke("ingest-prices", "--symbols", "DEMO", code=2)["status"] == "paused"
    assert invoke("ingest-filings", "--symbols", "DEMO", code=2)["requests"] == 0
    assert invoke("ingest-filings", "--bulk-zip", str(sec_archives[0]), "--symbols", "DEMO")["rows_seen"] == 4
    assert invoke("ingest-fundamentals", "--bulk-zip", str(sec_archives[1]), "--symbols", "DEMO")["rows_seen"] == 5
    assert invoke("ingest-fundamentals", "--bulk-zip", str(sec_archives[1]), "--symbols", "DEMO")["skipped"] == 1
    assert invoke("coverage", "--symbols", "DEMO")["prices"]["missing_pct"] == 100
    audited = invoke("audit", "--symbols", "DEMO")
    assert "warning / missing_acceptance_timestamp" in audited["quality_issue_groups"]
    assert invoke("status")["tables"]["fundamental_facts"] == 5
    destination = tmp_path / "output.parquet"
    assert invoke("export-prices", "--output", str(destination))["bytes"] > 0
    assert duckdb.read_parquet(str(destination)).count("*").fetchone() == (0,)
