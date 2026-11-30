"""Measure an offline incremental replay and scoped reads at production scale."""
from argparse import ArgumentParser
from datetime import date, datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import duckdb
import json
import subprocess
import sys

from alpha_engine.data.ingestion import Window, fundamentals_ingestor, peak_rss_bytes, prices_ingestor, run_targets
from alpha_engine.data.models import MarketBatch, Price, Source, utc_now
from alpha_engine.data.normalization import as_of
from alpha_engine.data.providers.sec import BULK_URLS, SECEdgarProvider
from alpha_engine.data.providers.transport import Counters, decode_json
from alpha_engine.data.storage import Store

END = date(2026, 11, 25)
WINDOW = Window(date(2026, 11, 18), END)
CIKS = (320193, 910521, 1163165)
SEC_REPLAY_CIKS = (720005, 825542, 6281)
TICKERS = ("AAPL", "DECK", "COP", "ASO", "CROX", "ELF", "MATX", "MSA", "SPY", "IWM")


def readonly(root):
    start = perf_counter()
    results = {}
    with Store(root, read_only=True) as store:
        cutoff = datetime(2026, 11, 25, tzinfo=timezone.utc)
        for name, reader in (("raw_proxy", lambda cik:store.facts_as_of(cutoff,allow_acceptance_proxy=True,cik=cik)),
                             ("normalized_proxy", lambda cik:as_of(store,cutoff,allow_acceptance_proxy=True,cik=cik))):
            t = perf_counter()
            rows = sum(len(reader(cik)) for cik in CIKS)
            results[name] = {"seconds":round(perf_counter()-t,4),"rows":rows}
    return {"reads":results,"runtime_seconds":round(perf_counter()-start,4),"peak_rss_bytes":peak_rss_bytes()}


class LocalPrices:
    name = "alpaca"

    def __init__(self, primary):
        self.primary = primary

    def history(self, security, start, end):
        rows = self.primary.query("""
            SELECT session,open,high,low,close,volume,adj_close,currency,adjustment,
                   source_url,payload_sha256 FROM daily_prices WHERE provider='alpaca'
            AND security_id=? AND session>=? AND session<? ORDER BY session
        """,[security.security_id,start,end])
        prices, sources = [], {}
        at = utc_now()
        for row in rows:
            sources[row["session"]] = Source(self.name,row.pop("source_url"),at,row.pop("payload_sha256"))
            prices.append(Price(**row))
        return MarketBatch(prices,[],next(iter(sources.values()),Source(self.name,"offline://alpaca",at)),None,
                           price_sources=sources)


class LocalCompanyFacts:
    def __init__(self, archive):
        self.archive = archive

    def get(self, name, url):
        body = self.archive.read(name)
        return decode_json(body),Source("sec",f"{BULK_URLS['fundamentals']}#{name}",utc_now(),sha256(body).hexdigest())


def replay(root):
    start = perf_counter()
    with TemporaryDirectory(prefix="phase1e-incremental-",dir=root) as directory:
        scratch = Path(directory)
        with Store(root,read_only=True) as primary, Store(scratch) as store:
            securities = [row for row in primary.securities() if row.ticker in TICKERS and (row.cik or row.benchmark)]
            assert len(securities) == len(TICKERS)
            store.save_securities(securities)
            # Seed genuine preceding rows so the routine write uses the existing-key path.
            with store.relation("prior_prices", primary.db.execute("""
                SELECT * FROM daily_prices WHERE provider='alpaca'
                AND security_id IN (SELECT unnest(?::VARCHAR[]))
                AND session>=DATE '2026-10-01' AND session<?
            """, [[row.security_id for row in securities],WINDOW.start]).fetch_arrow_table().to_pylist()):
                store.db.execute("INSERT INTO daily_prices BY NAME SELECT * FROM prior_prices")
            with store.relation("prior_facts", primary.db.execute("""
                SELECT * FROM fundamental_facts WHERE cik IN (SELECT unnest(?::BIGINT[])) AND filed_date<?
            """, [list(SEC_REPLAY_CIKS),WINDOW.start]).fetch_arrow_table().to_pylist()):
                store.db.execute("INSERT INTO fundamental_facts BY NAME SELECT * FROM prior_facts")
            output = {}
            market = prices_ingestor(store,LocalPrices(primary),securities)
            with ZipFile(root/"raw/sec_bulk/fundamentals.zip") as archive:
                sec = fundamentals_ingestor(store,SECEdgarProvider(LocalCompanyFacts(archive)))
                for dataset, provider, targets, writer in (
                    ("daily_prices","alpaca",[row.security_id for row in securities],market),
                    ("fundamental_facts","sec",[str(cik) for cik in SEC_REPLAY_CIKS],sec),
                ):
                    first = run_targets(store,dataset,provider,targets,WINDOW,writer,Counters(),incremental=True)
                    repeat = run_targets(store,dataset,provider,targets,WINDOW,writer,Counters(),incremental=True)
                    assert first["status"] == repeat["status"] == "complete" and first["rows_seen"] > 0
                    assert repeat["skipped"] == len(targets)
                    output[dataset] = {"initial":first,"replay":repeat}
        size = store.path.stat().st_size
    return {"runs":output,"scratch_db_bytes":size,"runtime_seconds":round(perf_counter()-start,4),
            "peak_rss_bytes":peak_rss_bytes()}


def archive_append(root):
    """Compare alternate mutation costs over the same existing and incoming rows."""
    def sql_path(path):
        return "'" + str(path).replace("'", "''") + "'"

    with TemporaryDirectory(prefix="phase1e-append-",dir=root) as directory:
        scratch = Path(directory)
        with duckdb.connect(str(scratch/"append.duckdb"),config={
            "threads":1,"memory_limit":"768MiB","max_temp_directory_size":"1GiB",
            "temp_directory":str(scratch/"spill"),
        }) as db:
            db.execute(f"ATTACH {sql_path(root/'processed/alpha.duckdb')} AS live (READ_ONLY)")
            db.execute("""
                CREATE TEMP TABLE cohort AS
                SELECT cik FROM (SELECT DISTINCT cik FROM live.fundamental_facts)
                ORDER BY md5(cik::VARCHAR) LIMIT 96
            """)
            db.execute("CREATE TABLE existing AS SELECT * FROM live.fundamental_facts WHERE cik IN (SELECT cik FROM cohort)")
            db.execute("ALTER TABLE existing ADD PRIMARY KEY(observation_id)")
            db.execute("""
                CREATE TEMP TABLE incoming AS
                (SELECT * FROM existing ORDER BY observation_id LIMIT 512)
                UNION ALL
                (SELECT * FROM live.fundamental_facts
                 WHERE filed_date=DATE '2026-11-24' AND cik NOT IN (SELECT cik FROM cohort)
                 ORDER BY observation_id LIMIT 512)
            """)
            base, delta, rewritten = (scratch/f"{item}.parquet" for item in ("base","delta","rewritten"))
            order = "cik,taxonomy,concept,unit,period_end,filed_date,accession,observation_id"
            codec = "(FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 3, ROW_GROUP_SIZE 122880)"
            db.execute(f"COPY (SELECT * FROM existing ORDER BY {order}) TO {sql_path(base)} {codec}")
            before = db.execute("SELECT count(*) FROM existing").fetchone()[0]
            started = perf_counter()
            db.execute("INSERT OR IGNORE INTO existing SELECT * FROM incoming")
            native_seconds = perf_counter()-started
            started = perf_counter()
            db.execute(f"""
                COPY (
                    SELECT i.* FROM incoming i ANTI JOIN read_parquet({sql_path(base)}) b USING (observation_id)
                    ORDER BY {order}
                ) TO {sql_path(delta)} {codec}
            """)
            delta_seconds = perf_counter()-started
            combined = f"FROM read_parquet([{sql_path(base)},{sql_path(delta)}])"
            started = perf_counter()
            db.execute(f"COPY (SELECT * {combined} ORDER BY {order}) TO {sql_path(rewritten)} {codec}")
            rewrite_seconds = perf_counter()-started
            added = db.execute(f"SELECT count(*) FROM read_parquet({sql_path(delta)})").fetchone()[0]
            assert added == 512 and db.execute("SELECT count(*) FROM existing").fetchone()[0] == before + added
            assert db.execute(f"""
                SELECT (SELECT count(*) FROM (SELECT * FROM existing EXCEPT ALL SELECT * {combined})),
                       (SELECT count(*) FROM (SELECT * {combined} EXCEPT ALL SELECT * FROM existing))
            """).fetchone() == (0,0)
            sizes = {item:path.stat().st_size for item,path in (("base",base),("delta",delta),("rewritten",rewritten))}
        return {"baseline_rows":before,"incoming_rows":1024,"new_rows":added,
                "native_seconds":round(native_seconds,4),"append_with_dedup_seconds":round(delta_seconds,4),
                "parquet_rewrite_seconds":round(rewrite_seconds,4),"bytes":sizes,"peak_rss_bytes":peak_rss_bytes()}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--worker",choices=("replay","readonly","archive_append"))
    args = parser.parse_args()
    root = Path("data").resolve()
    if args.worker:
        print(json.dumps({"replay":replay,"readonly":readonly,"archive_append":archive_append}[args.worker](root),default=str))
        return
    report = {}
    for run in ("replay","readonly","archive_append"):
        result = subprocess.run([sys.executable,__file__,"--worker",run],capture_output=True,text=True)
        if result.returncode:
            raise SystemExit(result.stderr)
        report[run] = json.loads(result.stdout)
    (root/"reports/phase1e_incremental_benchmark.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
