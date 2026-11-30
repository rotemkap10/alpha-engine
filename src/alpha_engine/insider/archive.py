"""Stream accepted SEC quarters into normalized transactional ledger tables."""
from collections import Counter
from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import json
import re
import shutil

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.insider.ledger import TABLES, VERSION, transaction
from alpha_engine.insider.rules import classification_sql

BASE = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/"
NEW_BASE = "https://www.sec.gov/files/datastandardsinnovation/data/insider-transactions-data-sets/"
QUARTER = re.compile(r"20(?:1[3-9]|2[0-6])q[1-4]")
MAX_ARCHIVE = 32*1024**2
MAX_MEMBER = 64*1024**2


def quarter_url(quarter):
    if not QUARTER.fullmatch(quarter) or quarter>"2026q3":
        raise ValueError("Quarter is outside the registered official archive range")
    return (NEW_BASE if quarter>="2026q2" else BASE)+quarter+"_form345.zip"


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def stage_members(db, archive, directory):
    paths = {}
    with ZipFile(archive) as zipfile:
        entries = [zipfile.getinfo(name+".tsv") for name in TABLES]
        if len({member.filename for member in zipfile.infolist()})!=len(zipfile.infolist()):
            raise ValueError("Duplicate table names in the ownership ZIP")
        if any(member.file_size>MAX_MEMBER for member in entries):
            raise ValueError("Ownership ZIP member exceeds configured bound")
        for member in entries:
            target = directory/member.filename
            with target.open("xb") as output, zipfile.open(member) as source:
                shutil.copyfileobj(source,output,length=1024**2)
            paths[member.filename.removesuffix(".tsv")] = target
    schemas = {}
    for table,path in paths.items():
        db.execute(f"""CREATE OR REPLACE TEMP TABLE input_{table} AS SELECT * FROM
            read_csv(?, delim='\t', header=true, all_varchar=true, quote='"', escape='"',
                     strict_mode=true, parallel=false, max_line_size=2097152)""",[str(path)])
        schemas[table] = [row[0] for row in db.execute(f"DESCRIBE input_{table}").fetchall()]
    return schemas


def staged_transactions(db, name, columns):
    derivative = name=="DERIV_TRANS"
    fns = [col for col in columns if col.endswith("_FN")]
    links = "regexp_extract_all(concat_ws(' ', "+", ".join(fns)+"), 'F[0-9]+')"
    tx_date = "TRY_CAST(try_strptime(TRANS_DATE,'%d-%b-%Y') AS DATE)"
    deemed = "TRY_CAST(try_strptime(DEEMED_EXECUTION_DATE,'%d-%b-%Y') AS DATE)"
    shares = "TRY_CAST(TRANS_SHARES AS DECIMAL(27,8))"
    price = "TRY_CAST(TRANS_PRICEPERSHARE AS DECIMAL(27,8))"
    after = "TRY_CAST(SHRS_OWND_FOLWNG_TRANS AS DECIMAL(27,8))"
    optional = lambda name,typ: f"TRY_CAST({name} AS {typ})" if name in columns else f"NULL::{typ}"
    db.execute(f"""
      CREATE OR REPLACE TEMP TABLE raw_{name} AS
      SELECT accession_number AS accession, {str(derivative).lower()} AS derivative,
             {name}_SK AS source_row, security_title, {tx_date} AS traded_on, {deemed} AS deemed_on,
             upper(TRANS_CODE) AS code, upper(TRANS_ACQUIRED_DISP_CD) AS direction,
             {shares} AS shares, {price} AS price, {after} AS shares_after,
             upper(DIRECT_INDIRECT_OWNERSHIP) AS ownership, NATURE_OF_OWNERSHIP AS nature,
             list_distinct({links}) AS ref_ids,
             {optional('TRANS_TOTAL_VALUE','DECIMAL(32,8)')} AS declared_value,
             {optional('UNDLYNG_SEC_TITLE','VARCHAR')} AS underlying_title,
             {optional('UNDLYNG_SEC_SHARES','DECIMAL(27,8)')} AS underlying_shares,
             {optional('CONV_EXERCISE_PRICE','DECIMAL(27,8)')} AS exercise_price,
             {optional('EQUITY_SWAP_INVOLVED','BOOLEAN')} AS equity_swap,
             (TRANS_PRICEPERSHARE IS NOT NULL AND {price} IS NULL) OR
             (TRANS_SHARES IS NOT NULL AND {shares} IS NULL) AS invalid_numeric
      FROM input_{name}
    """)


def insert_transactions(db, source_id):
    db.execute(f"""
      INSERT INTO transactions
      WITH raw AS (
        SELECT * FROM raw_NONDERIV_TRANS UNION ALL SELECT * FROM raw_DERIV_TRANS
      ), attached AS (
        SELECT r.*, least(128000,length(remarks)) AS remarks_length,
               lower(coalesce((SELECT string_agg(fn.FOOTNOTE_TXT,' ' ORDER BY fn.FOOTNOTE_ID)
                              FROM input_FOOTNOTES fn WHERE fn.ACCESSION_NUMBER=r.accession
                                AND list_contains(r.ref_ids,fn.FOOTNOTE_ID)),'')) AS evidence,
               s.issuer_cik
        FROM raw r JOIN filings s ON s.accession=r.accession AND s.source_id=?
      )
      SELECT ?,accession,derivative,source_row,security_title,traded_on,deemed_on,code,direction,shares,price,
        CASE WHEN shares>0 AND price>0 THEN TRY(CAST(shares*price AS DECIMAL(32,8))) END,
        declared_value,shares_after,
        CASE WHEN shares_after>=0 AND shares>=0 AND direction='A' AND shares_after>=shares THEN shares_after-shares
             WHEN shares_after>=0 AND shares>=0 AND direction='D' THEN TRY(CAST(shares_after+shares AS DECIMAL(27,8))) END,
        ownership,nature,underlying_title,underlying_shares,exercise_price,equity_swap,ref_ids,
        {classification_sql()},
        list_filter([CASE WHEN invalid_numeric THEN 'invalid_numeric' END,
                     CASE WHEN traded_on IS NULL THEN 'missing_transaction_date' END,
                     CASE WHEN shares IS NULL OR shares<=0 OR price IS NULL OR price<=0 THEN 'cash_value_unavailable' END,
                     CASE WHEN ownership='I' THEN 'indirect_ownership' END,
                     CASE WHEN ownership IS NULL OR ownership NOT IN ('D','I') THEN 'ownership_unresolved' END,
                     CASE WHEN equity_swap THEN 'equity_swap' END,
                     CASE WHEN shares_after>=0 AND shares>shares_after AND direction='A' THEN 'inconsistent_prior_ownership' END],
                     flag -> flag IS NOT NULL),
        CASE WHEN traded_on IS NOT NULL AND shares>0 AND price>0 AND code IN ('P','S')
             THEN sha256(to_json([issuer_cik::VARCHAR,lower(trim(security_title)),traded_on::VARCHAR,
                                  code,direction,shares::VARCHAR,price::VARCHAR])) END
      FROM attached
    """,[source_id,source_id])


def ingest(db, archive, metadata, quarter):
    started = perf_counter()
    archive = Path(archive)
    checksum = digest(archive)
    if (metadata["sha256"]!=checksum or metadata["bytes"]!=archive.stat().st_size or
            metadata["source_url"]!=quarter_url(quarter)):
        raise ValueError("Quarter archive receipt does not match the official local payload")
    source_id = f"archive:{quarter}:{checksum}"
    if db.execute("SELECT count(*) FROM sources WHERE source_id=?",[source_id]).fetchone()[0]:
        return {"quarter":quarter,"status":"already_ingested"}
    if db.execute("SELECT count(*) FROM sources WHERE kind='archive' AND source_url=?",
                  [metadata["source_url"]]).fetchone()[0]:
        raise ValueError("Quarter has a different retained vintage. Review before replacing any source.")
    received = (datetime.fromisoformat(metadata["retrieved_at"]) if metadata.get("retrieved_at")
                else datetime.fromtimestamp(archive.stat().st_mtime,UTC))
    with TemporaryDirectory(prefix=".insider-tsv-",dir=archive.parent) as temp, transaction(db):
        schemas = stage_members(db,archive,Path(temp))
        raw_counts = {name:db.execute(f"SELECT count(*) FROM input_{name}").fetchone()[0] for name in TABLES}
        plan = "TRY_CAST(AFF10B5ONE AS BOOLEAN)" if "AFF10B5ONE" in schemas["SUBMISSION"] else "NULL::BOOLEAN"
        db.execute(f"""
          INSERT INTO filings
          WITH s AS (
            SELECT *, try_strptime(filing_date,'%d-%b-%Y')::DATE AS filed_on
            FROM input_SUBMISSION
          )
          SELECT ?,accession_number,document_type,TRY_CAST(issuercik AS BIGINT),issuername,
                 nullif(upper(issuertradingsymbol),'NONE'),filed_on,
                 try_strptime(period_of_report,'%d-%b-%Y')::DATE,
                 try_strptime(date_of_orig_sub,'%d-%b-%Y')::DATE,NULL,NULL,NULL,
                 timezone('America/New_York',(filed_on+1)::TIMESTAMP),
                 'official_filing_date_next_ny_day_proxy',{plan},remarks
          FROM s
        """,[source_id])
        db.execute("""
          INSERT INTO owners
          SELECT ?,accession_number,row_number() OVER (PARTITION BY accession_number ORDER BY
                    RPTOWNERCIK,RPTOWNERNAME,RPTOWNER_RELATIONSHIP,RPTOWNER_TITLE,RPTOWNER_TXT),
                 TRY_CAST(RPTOWNERCIK AS BIGINT),RPTOWNERNAME,RPTOWNER_RELATIONSHIP,RPTOWNER_TITLE,
                 RPTOWNER_TXT,coalesce(contains(RPTOWNER_RELATIONSHIP,'Director'),false),
                 coalesce(contains(RPTOWNER_RELATIONSHIP,'Officer'),false),
                 coalesce(contains(RPTOWNER_RELATIONSHIP,'TenPercentOwner'),false)
          FROM input_REPORTINGOWNER
        """,[source_id])
        db.execute("""INSERT INTO footnotes
            SELECT ?,accession_number,footnote_id,coalesce(footnote_txt,'')
            FROM input_FOOTNOTES""",[source_id])
        for name in ("NONDERIV_TRANS","DERIV_TRANS"):
            staged_transactions(db,name,schemas[name])
        insert_transactions(db,source_id)
        expected = raw_counts["NONDERIV_TRANS"]+raw_counts["DERIV_TRANS"]
        written = db.execute("SELECT count(*) FROM transactions WHERE source_id=?",[source_id]).fetchone()[0]
        if written!=expected:
            raise ValueError("Transaction source rows did not reconcile")
        db.execute("INSERT INTO sources VALUES (?,?,?,?,?,?,?,?)",
                   [source_id,"archive",metadata["source_url"],checksum,received,str(archive),VERSION,
                    json.dumps(raw_counts)])
    return {"quarter":quarter,"status":"ingested","raw_members":raw_counts,"transactions":written,
            "source_sha256":checksum,"raw_bytes":archive.stat().st_size,
            "runtime_seconds":round(perf_counter()-started,4),"peak_rss_bytes":peak_rss_bytes()}
