"""Benchmark bounded copies of real SEC facts without opening the primary store for writes."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
import json
import shutil
import subprocess
import sys

import duckdb

from alpha_engine.data.ingestion import peak_rss_bytes

CONFIG = {"threads": 1, "memory_limit": "768MiB", "max_temp_directory_size": "1GiB"}
VARIANTS = ("duckdb", "snappy_sorted", "zstd_unsorted", "zstd_sorted", "zstd_bucketed")
ORDER = "cik, taxonomy, concept, unit, period_end, filed_date, accession, observation_id"
ANCHORS = (320193, 910521, 1163165, 1108524)
PIN = "2023-02-16 17:42:43+00"
WORKLOAD = {
    "observation_id_lookup": "SELECT observation_id,value_raw,accession FROM facts WHERE observation_id=?",
    "issuer_history": "SELECT concept,unit,count(*),min(period_end),max(period_end) FROM facts WHERE cik=320193 GROUP BY ALL ORDER BY 1,2",
    "issuer_batch": """SELECT f.cik,count(*),count(d.acceptance_at)
        FROM facts f LEFT JOIN reference.filings d USING (provider,cik,accession)
        WHERE f.cik IN (320193, 910521, 1163165, 1108524) AND f.period_end>='2022-01-01'
        GROUP BY f.cik ORDER BY f.cik""",
    "cross_section": """SELECT cik,count(*),sum(length(value_raw)) FROM facts
        WHERE taxonomy='us-gaap' AND concept='Assets' AND period_end>='2022-01-01' GROUP BY cik ORDER BY cik""",
    "full_value_scan": "SELECT taxonomy,count(value_raw),sum(length(value_raw)) FROM facts GROUP BY taxonomy ORDER BY taxonomy",
}
ASOF = """SELECT f.observation_id,f.value_raw,f.accession,d.acceptance_at,
    coalesce(f.availability_at,d.availability_at,CASE WHEN ? THEN d.acceptance_at END) AS available
    FROM facts f LEFT JOIN reference.filings d USING (provider,cik,accession)
    WHERE f.cik=1163165 AND f.taxonomy='us-gaap' AND f.unit='USD'
      AND f.concept='RevenueFromContractWithCustomerExcludingAssessedTax'
      AND f.period_start='2021-01-01' AND f.period_end='2021-12-31'
      AND available < ?::TIMESTAMPTZ ORDER BY available,f.observation_id"""


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def tree_bytes(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


@contextmanager
def measure_directory(path, metrics, key):
    done = Event()
    baseline = tree_bytes(path)
    peaks = [baseline, 0]

    def sample():
        while not done.is_set():
            try:
                peaks[0] = max(peaks[0], tree_bytes(path))
                peaks[1] = max(peaks[1], tree_bytes(path/"spill"))
            except FileNotFoundError:
                pass
            done.wait(.035)

    thread = Thread(target=sample, daemon=True)
    thread.start()
    started = perf_counter()
    try:
        yield
    finally:
        done.set()
        thread.join()
        metrics[key] = {"seconds":round(perf_counter()-started,4),
                        "peak_extra_tree_bytes":max(peaks[0],tree_bytes(path))-baseline,
                        "peak_spill_bytes_sampled":peaks[1]}


def connect(path, scratch, read_only=False):
    db = duckdb.connect(str(path), read_only=read_only, config={**CONFIG,"temp_directory":str(scratch/"spill")})
    db.execute("SET TimeZone='UTC'")
    return db


def build_sample(root, scratch):
    with connect(scratch/"sample.duckdb", scratch) as db:
        db.execute(f"ATTACH {literal(root/'data/processed/alpha.duckdb')} AS live (READ_ONLY)")
        db.execute("""
            CREATE TABLE sample_issuers AS
            WITH totals AS (SELECT cik,count(*) AS facts FROM live.fundamental_facts GROUP BY cik),
            ranked AS (SELECT *,ntile(4) OVER (ORDER BY facts,cik) AS stratum FROM totals)
            SELECT *, cik IN (320193,910521,1163165,1108524) AS anchor FROM ranked
            QUALIFY row_number() OVER (
                PARTITION BY stratum ORDER BY cik NOT IN (320193,910521,1163165,1108524), md5(cik::VARCHAR)
            ) <= 24
        """)
        db.execute("""CREATE TABLE raw AS SELECT f.* FROM live.fundamental_facts f
                      WHERE f.cik IN (SELECT cik FROM sample_issuers)""")
        for table, predicate in (("filings","cik"), ("sec_normalized_v1","cik"), ("securities_master","cik")):
            db.execute(f"CREATE TABLE {table} AS SELECT * FROM live.{table} WHERE {predicate} IN (SELECT cik FROM sample_issuers)")
        rows = db.execute("SELECT count(*) FROM raw").fetchone()[0]
        issuers = db.execute("SELECT * FROM sample_issuers ORDER BY stratum,cik").fetchall()
    return {"rows":rows,"issuers":[dict(zip(("cik","facts","volume_stratum","anchor"),row)) for row in issuers],
            "scratch_db_bytes":(scratch/"sample.duckdb").stat().st_size}


def timings(db, sql, params=()):
    elapsed = []
    result = None
    for _ in range(6):
        start = perf_counter()
        latest = db.execute(sql,params).fetchall()
        elapsed.append((perf_counter()-start)*1000)
        if result is None:
            result = latest
        else:
            assert result == latest
    return {"first_ms":round(elapsed[0],3),"warm_median_ms":round(median(elapsed[1:]),3),
            "output_rows":len(result)}, result


def compare_exact(db, left, right):
    return db.execute(f"""
        SELECT (SELECT count(*) FROM ({left} EXCEPT ALL {right})),
               (SELECT count(*) FROM ({right} EXCEPT ALL {left}))
    """).fetchone()


def variant(name, scratch):
    sample = scratch/"sample.duckdb"
    output = scratch/("native.duckdb" if name=="duckdb" else name if name=="zstd_bucketed" else f"{name}.parquet")
    if output.exists() or (name == "duckdb" and (scratch/"compact.duckdb").exists()):
        raise FileExistsError("The benchmark requires fresh output paths")
    metrics = {}
    with measure_directory(scratch,metrics,"export"):
        with connect(output if name=="duckdb" else ":memory:",scratch) as db:
            db.execute(f"ATTACH {literal(sample)} AS reference (READ_ONLY)")
            if name=="duckdb":
                db.execute("CREATE TABLE facts AS FROM reference.raw")
                db.execute("CHECKPOINT")
                def used_bytes():
                    return db.execute("""
                        SELECT block_size * used_blocks FROM pragma_database_size()
                        WHERE database_name=current_database()
                    """).fetchone()[0]

                metrics["native_without_pk_used_bytes"] = used_bytes()
                db.execute("ALTER TABLE facts ADD PRIMARY KEY(observation_id)")
                db.execute("CHECKPOINT")
                metrics["native_pk_used_bytes"] = used_bytes() - metrics["native_without_pk_used_bytes"]
            else:
                layout = "PARTITION_BY (bucket), ROW_GROUP_SIZE 65536" if name=="zstd_bucketed" else "ROW_GROUP_SIZE 122880"
                projection = "*, (cik % 8)::INTEGER AS bucket" if name=="zstd_bucketed" else "*"
                sort = "" if name=="zstd_unsorted" else f" ORDER BY {ORDER}"
                if name=="zstd_bucketed":
                    sort = f" ORDER BY bucket,{ORDER}"
                codec = "SNAPPY" if name=="snappy_sorted" else "ZSTD, COMPRESSION_LEVEL 3"
                db.execute(f"COPY (SELECT {projection} FROM reference.raw{sort}) TO {literal(output)} (FORMAT PARQUET, COMPRESSION {codec}, {layout})")
    metrics["export"]["process_peak_rss_bytes"] = peak_rss_bytes()
    metrics["bytes"] = tree_bytes(output) if output.is_dir() else output.stat().st_size
    metrics["files"] = len(list(output.rglob("*.parquet"))) if output.is_dir() else 1
    with connect(output if name=="duckdb" else ":memory:",scratch, read_only=name=="duckdb") as db:
        db.execute(f"ATTACH {literal(sample)} AS reference (READ_ONLY)")
        schema = db.execute("DESCRIBE reference.raw").fetchall()
        fields = ",".join('"' + row[0] + '"' for row in schema)
        if name!="duckdb":
            files = output/"**/*.parquet" if output.is_dir() else output
            db.execute(f"CREATE TEMP VIEW facts AS SELECT {fields} FROM read_parquet({literal(files)}, hive_partitioning=true)")
        db.execute("CREATE TEMP VIEW expected AS SELECT * FROM reference.raw")
        metrics["schema_matches"] = [x[:2] for x in db.execute("DESCRIBE facts").fetchall()]==[x[:2] for x in schema]
        metrics["rows"] = db.execute("SELECT count(*) FROM facts").fetchone()[0]
        assert metrics["schema_matches"]
        with measure_directory(scratch,metrics,"equivalence"):
            metrics["mismatched_rows"] = list(compare_exact(db,f"SELECT {fields} FROM facts",f"SELECT {fields} FROM expected"))
            assert metrics["mismatched_rows"] == [0,0]
        metrics["queries"] = {}
        pointer = db.execute("SELECT min(observation_id) FROM expected WHERE cik=320193").fetchone()[0]
        with measure_directory(scratch,metrics,"queries_resources"):
            for key, sql in WORKLOAD.items():
                params = [pointer] if key=="observation_id_lookup" else []
                result, out = timings(db,sql,params)
                assert out == db.execute(sql.replace("FROM facts","FROM expected"),params).fetchall()
                metrics["queries"][key] = result
            if name=="zstd_bucketed":
                sql = WORKLOAD["issuer_history"].replace("FROM facts",f"FROM read_parquet({literal(files)}, hive_partitioning=true)").replace("WHERE cik=320193", "WHERE bucket=1 AND cik=320193")
                metrics["queries"]["issuer_history_with_partition_pruning"], _ = timings(db, sql)
            metrics["restatement_values"] = {}
            for key, params in (("strict",[False,PIN]), ("proxy_at",[True,PIN]), ("proxy_after",[True,"2023-02-16 17:42:44+00"])):
                result, out = timings(db,ASOF,params)
                assert out == db.execute(ASOF.replace("FROM facts","FROM expected"),params).fetchall()
                metrics["queries"]["asof_"+key] = result
                metrics["restatement_values"][key] = sorted({row[1] for row in out if row[1] is not None})
            assert metrics["restatement_values"] == {"strict":[],"proxy_at":["45828000000"],"proxy_after":["34590000000","45828000000"]}
            assert db.execute("""SELECT count(*) FROM facts
                WHERE cik=1108524 AND accession='0001108524-21-000014'""").fetchone()[0]==555
    if name=="duckdb":
        compact = scratch/"compact.duckdb"
        with measure_directory(scratch,metrics,"compaction"):
            with connect(output,scratch) as db:
                db.execute("DELETE FROM facts WHERE cik % 2 = 0")
                db.execute("CHECKPOINT")
                metrics["deleted_and_checkpointed_bytes"] = output.stat().st_size
                db.execute(f"ATTACH {literal(compact)} AS compact")
                db.execute("COPY FROM DATABASE native TO compact")
                db.execute("CHECKPOINT compact")
                assert compare_exact(db,"FROM native.facts","FROM compact.facts")==(0,0)
                metrics["compacted_rows"] = db.execute("SELECT count(*) FROM compact.facts").fetchone()[0]
                assert db.execute("SELECT count(*) FROM duckdb_constraints() WHERE database_name='compact' AND constraint_type='PRIMARY KEY'").fetchone()[0]==1
        metrics["compacted_bytes"] = compact.stat().st_size
        compact.unlink()
        if not (scratch/"native.duckdb").is_file():
            raise RuntimeError("Native fixture was not retained for measurement")
    metrics["process_peak_rss_bytes"] = peak_rss_bytes()
    if output.is_dir():
        shutil.rmtree(output)
    else:
        output.unlink()
    return metrics


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,default=Path("data/reports/phase1e_fact_benchmarks.json"))
    cli.add_argument("--worker",choices=VARIANTS)
    cli.add_argument("--scratch",type=Path)
    args = cli.parse_args()
    if args.worker:
        print(json.dumps(variant(args.worker,args.scratch)))
        return
    if args.output.suffix != ".json" or args.output.is_symlink():
        cli.error("--output must be a JSON report path")
    root = Path.cwd()
    if shutil.disk_usage(root).free < 8 * 1024**3:
        raise SystemExit("Insufficient free disk for the bounded experiment")
    with TemporaryDirectory(prefix="phase1e-",dir=root/"data") as working:
        scratch = Path(working)
        sample = build_sample(root,scratch)
        results = {}
        for name in VARIANTS:
            print(f"Measuring {name} over {sample['rows']:,} observations",flush=True)
            run = subprocess.run([sys.executable,__file__,"--worker",name,"--scratch",working],
                                 stdout=subprocess.PIPE,text=True,check=True)
            results[name] = json.loads(run.stdout)
        report = {"sample":sample,"duckdb_version":duckdb.__version__,"config":CONFIG,"variants":results,
                  "measured_at":datetime.now(timezone.utc).isoformat()}
    args.output.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
