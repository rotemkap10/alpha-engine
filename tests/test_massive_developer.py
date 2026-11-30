from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
import gzip
import importlib

import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    return tuple(importlib.import_module(name) for name in (
        "run_massive_developer", "massive_acceptance", "massive_archive", "massive_gate_diagnostics"
    ))


def test_s3_signature_and_request_credential_scope(modules):
    source, *others = modules
    request = source.s3_request("GET", source.object_key("2016-11-28"),
                                {"two":"d+","style":"a b"}, "FAKEID","fake-secret",
                                datetime(2026,11,27,16,20,tzinfo=UTC))
    assert request.full_url == ("https://files.massive.com/flatfiles/us_stocks_sip/day_aggs_v1/2016/11/"
                                "2016-11-28.csv.gz?style=a%20b&two=d%2B")
    assert request.headers["Authorization"].endswith(
        "Signature=d723901f417efaa1a971e99a994961360e0d80e05f3d0034b37164b705ba151c"
    )
    assert source.sanitize({"apiKey":"id","note":"echo TOKEN","nested":[{"Authorization":"Bearer TOKEN"}]},
                           ("TOKEN",)) == {"note":"echo [redacted]","nested":[{}]}


def test_raw_activity_and_ticker_reuse_are_distinct(modules):
    _, acceptance, _, diagnostics = modules
    a = {"ticker":"FOX","type":"CS","primary_exchange":"XNAS","cik":"001754301",
         "share_class_figi":"CLASS-B","composite_figi":"COMPOSITE-B","name":"Fox Class B"}
    assert acceptance.same_issue(a, {**a, "composite_figi":"NEW-COMPOSITE-B"})
    assert not acceptance.same_issue(a, {**a, "share_class_figi":"CLASS-A"})
    assert not acceptance.same_issue(a, {**a, "cik":"1000"})
    row = {"o":40.17,"h":12345.0,"l":40.17,"c":12345.0,"v":0.0,"n":0}
    assert diagnostics.reasons(row) == "zero_volume_and_transactions"
    assert diagnostics.reasons({**row,"v":42.0}) == "other_nonpositive_activity"
    assert diagnostics.reasons({**row,"v":42.0,"n":1}) == "trade_activity"


def test_failed_gate_blocks_bulk_before_listing_or_network(modules, tmp_path, monkeypatch):
    _, _, archive, _ = modules
    monkeypatch.setattr(archive, "REPORT", tmp_path)
    (tmp_path/"acceptance.json").write_text('{"acquisition_accepted":false}')
    with pytest.raises(RuntimeError, match="did not pass"):
        archive.bulk(object())
    assert not (tmp_path/"bulk_progress.json").exists()


def test_normalization_preserves_zero_trade_rows_and_holdout_partition(modules, tmp_path, monkeypatch):
    source, _, archive, _ = modules
    monkeypatch.setattr(archive, "PROCESSED", tmp_path)
    def archive_receipt(day, ns):
        path=tmp_path/(day+".csv.gz")
        raw = (source.CSV_HEADER+"\n"
               +f"TEST,0,11.50,11.50,11.50,11.50,{ns},0\n"
               +f"WRONGTIME,2,7,7,7,7,{ns+86_400_000_000_000},1\n"
               +f"SPY,220.5,27,28,30,25,{ns},11\n").encode()
        compressed=gzip.compress(raw,mtime=0)
        path.write_bytes(compressed)
        return {"day":day,"rows":3,"sha256":sha256(compressed).hexdigest(),
                "received_at":"2026-11-27T16:20:00+00:00"}
    monkeypatch.setattr(archive, "path_for", lambda day:tmp_path/(day+".csv.gz"))
    train=archive_receipt("2022-12-30",1672376400000000000)
    locked=archive_receipt("2023-01-03",1672722000000000000)
    with archive.connect() as con:
        first=archive.write_month(con,"2022-12",[train])
        assert first["invalid_ohlcv"]==1 and first["rows"]==3
        assert first["misaligned_daily_rows"]==1
        assert archive.write_month(con,"2022-12",[train])==first
        archive.write_month(con,"2023-01",[locked])
        dev_paths=archive.daily_paths(development=True)
        assert [p.stem for p in dev_paths]==["2022-12"]
        assert [p.stem for p in archive.daily_paths(development=False)]==["2023-01"]
        result=con.execute(f"SELECT volume,transaction_count,valid_ohlcv FROM read_parquet({archive.sql_paths(dev_paths)}) WHERE ticker='TEST'").fetchone()
        assert result==(0.0,0,False)


def test_requalification_union_penalizes_missing_liquid_common_marks(modules):
    use=importlib.import_module("massive_requalification")
    bar={"o":10.0,"h":12.0,"l":10.0,"c":11.0,"v":110_000,"n":100}
    raw={"AAA":{**bar,"v":0,"n":0},"BBB":bar,"SPY":bar,"IWM":bar}
    reported={t:bar for t in ("AAA","BBB","OTHER","SPY","IWM")}
    ref={t:{"primary_exchange":"XNAS","share_class_figi":t,"cik":"12"} for t in ("AAA","BBB")}
    result=use.inspect_sample("2022-01-04",raw,reported,ref,{"AAA":bar})
    assert result["raw_rows"]==4
    assert result["liquid_common_activity_union"]==2
    assert result["liquid_missing_or_invalid_file"]==["AAA"]
    assert result["active_common_zero_file"]==["AAA"]
    assert result["independent_tradable_controls_valid"]==0
    assert result["benchmarks_valid"]


def test_split_view_refuses_locked_basis(modules, tmp_path):
    coverage=importlib.import_module("massive_coverage")
    from datetime import date
    with pytest.raises(ValueError,match="holdout"):
        coverage.split_adjusted_sql([],tmp_path,tmp_path,date(2023,1,1))


def test_dated_reference_gaps_and_reuse_break_identity(modules, tmp_path, monkeypatch):
    _, _, archive, _ = modules
    coverage=importlib.import_module("massive_coverage")
    from datetime import date
    import pyarrow as pa
    import pyarrow.parquet as pq
    monkeypatch.setattr(archive,"PROCESSED",tmp_path)
    monkeypatch.setattr(coverage,"ROOT",tmp_path/"quality")
    path=tmp_path/"source.parquet"
    rows=[]
    def dated(d,t,f):
        return {"ref_session":date.fromisoformat(d),"ticker":t,"active_snapshot":True,
                "security_type":"CS","venue":"XNAS","cik":1,"share_class_figi":f,
                "source_blob_sha256":"fixture","vendor_row_updated_at":"2026-11-27"}
    rows.extend(dated(d,"BENCH-DUMMY","BE") for d in ("2022-06-01","2022-07-01","2022-08-01","2023-01-03"))
    rows.extend([dated("2022-06-01","ABC","OLD"),dated("2022-08-01","ABC","NEW"),
                 dated("2023-01-03","ABC","AFTER")])
    pq.write_table(pa.Table.from_pylist(rows),path)
    with archive.connect() as con:
        coverage.last_seen_windows(con,[path])
        linked=con.execute("SELECT ref_session,end_day,share_class_figi,segment FROM identities WHERE ticker='ABC' ORDER BY ref_session").fetchall()
    assert [(a.isoformat(),b.isoformat(),f) for a,b,f,_ in linked]==[
        ("2022-06-01","2022-07-01","OLD"),("2022-08-01","2023-01-01","NEW")]
    assert linked[0][-1]!=linked[1][-1]


def test_split_basis_preserves_event_day_and_normalizes_pre_split_marks(modules, tmp_path):
    _, _, archive, _ = modules
    coverage=importlib.import_module("massive_coverage")
    from datetime import date
    import duckdb
    import pyarrow as pa
    import pyarrow.parquet as pq
    d1,d2=date(2020,8,28),date(2020,8,31)
    bars,spans,actions=(tmp_path/f"{n}.parquet" for n in ("bars","spans","actions"))
    pq.write_table(pa.Table.from_pylist([
        {"session":day,"ticker":"AAPL","open":px,"high":px,"low":px,"close":px,"volume":vol,
         "valid_ohlcv":True,"valid_window_start":True}
        for day,px,vol in ((d1,400.,100.),(d2,100.,400.))
    ]),bars)
    pq.write_table(pa.Table.from_pylist([{"ticker":"AAPL","segment":"stable","ref_session":d1,
                                         "end_day":date(2020,9,1)}]),spans)
    pq.write_table(pa.Table.from_pylist([{"ticker":"AAPL","effective_session":d2,
                                         "split_to":4.0,"split_from":1.0,"detail":"forward_split"}]),actions)
    query=coverage.split_adjusted_sql([bars],spans,actions,d2)
    with duckdb.connect() as con:
        result=con.execute(f"SELECT session,split_close,split_share_volume,factor FROM ({query}) ORDER BY session").fetchall()
    assert result==[(d1,100.,400.,4.),(d2,100.,400.,1.)]


def test_enrichment_waits_for_short_interest_dissemination(modules):
    from datetime import date
    enrichment=importlib.import_module("massive_enrichment")
    compact=importlib.import_module("massive_compact_enrichment")
    historic=date(2022,12,30)
    published,proxy,kind=compact.positioning_clock("short_interest",historic)
    assert published is None and proxy==date(2023,1,14) and "unverified" in kind
    assert enrichment.partition(historic.isoformat())=="development"
    assert enrichment.partition(proxy.isoformat())=="locked"
    known=compact.positioning_clock("short_interest",date(2026,11,13))
    assert known[:2]==(date(2026,11,24),date(2026,11,25))


def test_grouped_enrichment_only_persists_incremental_values(modules):
    daily=importlib.import_module("massive_daily_enrichment")
    raw={"AAPL":{"o":100.,"c":102.,"v":1000.,"n":50.}}
    body={"T":"AAPL","o":100.,"c":102.,"v":1100.,"n":50,"vw":101.25,
          "t":int(datetime(2020,3,16,20,tzinfo=UTC).timestamp()*1000)}
    output=daily.daily_fields([body],raw,"2020-03-16")
    assert output[0]["vwap"]==101.25
    assert output[0]["grouped_volume_if_different"]==1100.
    assert output[0]["grouped_transactions_if_different"] is None
    assert "open" not in output[0] and "close" not in output[0]
    with pytest.raises(ValueError, match="wrong New York date"):
        daily.daily_fields([body],raw,"2020-03-17")


def test_enrichment_pagination_rejects_a_non_provider_destination(modules):
    compact=importlib.import_module("massive_compact_enrichment")
    class Fake:
        def rest(self,url,params):
            return (200,{"results":[{}],"next_url":"https://example.com/stocks/v1/short-interest?cursor=fake"},
                    "2026-11-27T16:20:00+00:00")
    with pytest.raises(ValueError,match="Unexpected cursor"):
        list(compact.pages(Fake(),"/stocks/v1/short-interest",{}))
