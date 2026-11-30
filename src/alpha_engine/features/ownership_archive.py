"""Read-only SEC 13F archive normalization and source clock reconciliation."""
from datetime import date, datetime, timezone
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import json
import shutil

import duckdb

from alpha_engine.features.conditional_paths import save_json

ARCHIVE_BASE = "https://www.sec.gov/files/structureddata/data/form-13f-data-sets/"
VALUE_RULE = date(2023, 1, 3)
MEMBERS = ("SUBMISSION", "COVERPAGE", "SUMMARYPAGE", "OTHERMANAGER", "OTHERMANAGER2", "INFOTABLE")


def digest_file(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def filing_url(quarter):
    if len(quarter)!=6 or not quarter[:4].isdigit() or quarter[4]!="q" or quarter[5] not in "1234":
        raise ValueError("Expected a 13F filing-archive quarter")
    return ARCHIVE_BASE+f"{quarter}_form13f.zip"


def value_scale(filing_date):
    return 1000 if filing_date < VALUE_RULE else 1


def _sql_path(path):
    return "'" + str(path).replace("'", "''") + "'"


def _strict_scan(path, columns=None):
    source = f"read_csv({_sql_path(path)}, delim='\t', header=true, all_varchar=true, quote='', parallel=false, buffer_size=1048576)"
    return source if columns is None else f"(SELECT {columns} FROM {source})"


def _copy(db, sql, target):
    db.execute(f"COPY ({sql}) TO {_sql_path(target)} (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 50000)")


def _extract(archive, member, scratch, max_member):
    source = archive.getinfo(f"{member}.tsv")
    if source.file_size > max_member:
        raise ValueError(f"13F member {member} exceeds its scratch budget")
    target = scratch/source.filename
    with archive.open(source) as inp, target.open("wb") as out:
        shutil.copyfileobj(inp,out,length=1024*1024)
    return target


def _summary(db, staging):
    def read(name):
        return f"read_parquet({_sql_path(staging/(name+'.parquet'))})"
    sources = {name:read(name) for name in ("filings","holdings","other_managers","included_managers")}
    for key, value in sources.items():
        db.execute(f"CREATE OR REPLACE TEMP VIEW {key} AS SELECT * FROM {value}")
    verification = db.execute("""
        SELECT count(*), count(DISTINCT (accession,holding_key)),
            count(*) FILTER (WHERE f.accession IS NULL),
            count(*) FILTER (WHERE h.reported_value IS NULL OR h.reported_amount IS NULL)
        FROM holdings h LEFT JOIN filings f USING (accession)
    """).fetchone()
    rows, unique, orphan, invalid_number = verification
    if rows!=unique or orphan or invalid_number:
        raise ValueError(f"13F holdings structural verification failed {(rows,unique,orphan,invalid_number)}")
    result = db.execute("""
        WITH holds AS (
          SELECT accession, count(*) AS entries, sum(reported_value)::HUGEINT AS reported_value
          FROM holdings GROUP BY accession
        )
        SELECT count(*), count(DISTINCT manager_cik), count(DISTINCT accession),
               count(*) FILTER (WHERE f.summary_entries=coalesce(h.entries,0)),
               count(*) FILTER (WHERE f.summary_value=h.reported_value),
               count(*) FILTER (WHERE f.report_period<>f.cover_period),
               min(f.filed_on), max(f.filed_on)
        FROM filings f LEFT JOIN holds h USING (accession)
    """).fetchone()
    names=("filings","unique_manager_ciks","unique_accessions","summary_count_matches","summary_value_matches",
           "cover_period_mismatches","first_filing_date","last_filing_date")
    if result[0]!=result[2]:
        raise ValueError("Duplicate filing accession joins in 13F archive")
    distribution = db.execute("""SELECT report_period, submission_type, amendment_type,
                  count(*) FROM filings GROUP BY ALL ORDER BY ALL""").fetchall()
    return dict(zip(names,result,strict=True)) | {"holding_rows":rows,
                "linked_other_managers":db.execute("SELECT count(*) FROM other_managers").fetchone()[0],
                "linked_included_managers":db.execute("SELECT count(*) FROM included_managers").fetchone()[0],
                "report_period_and_form_counts":distribution}


def normalize_archive(path, receipt, output, settings, policy):
    """Publish a complete source-partition dataset and preserve original values."""
    sha = digest_file(path)
    if receipt["sha256"] != sha or receipt["bytes"]!=path.stat().st_size:
        raise ValueError("The SEC 13F archive differs from its acquisition receipt")
    if (output/"manifest.json").is_file():
        existing=json.loads((output/"manifest.json").read_text())
        if existing["source_sha256"]!=sha or existing["version"]!=policy["version"]:
            raise ValueError("Existing 13F ledger is from a different source or version")
        if any(digest_file(output/name)!=expected for name,expected in existing["normalized_sha256"].items()):
            raise ValueError("Existing 13F partition content differs from its ledger")
        return existing
    output.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(output.parent).free < policy["minimum_free_bytes"]:
        raise ValueError("Insufficient local disk headroom for the 13F normalizer")
    with TemporaryDirectory(prefix="alpha13f-") as tmp, TemporaryDirectory(dir=output.parent) as stage, duckdb.connect(
        config={"threads":settings.storage.threads,"memory_limit":f"{settings.storage.memory_mib}MiB",
                "max_temp_directory_size":f"{settings.storage.temp_limit_mib}MiB", "temp_directory":str(Path(tmp)/"duck"),
                "preserve_insertion_order":False}
    ) as db, ZipFile(path) as archive:
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Duplicate 13F archive member")
        stage=Path(stage)
        scratch=Path(tmp)
        extracted = {member:_extract(archive,member,scratch,policy["temporary_member_max_bytes"]) for member in MEMBERS}
        for view, member in (("sub","SUBMISSION"),("cov","COVERPAGE"),("sum_page","SUMMARYPAGE")):
            db.execute(f"CREATE TEMP VIEW {view} AS SELECT * FROM {_strict_scan(extracted[member])}")
        if db.execute("""SELECT count(*) FROM cov c LEFT JOIN sub s USING (accession_number)
                        WHERE s.accession_number IS NULL""").fetchone()[0]:
            raise ValueError("13F cover pages are missing submission keys")
        _copy(db, """
            SELECT s.accession_number AS accession, cast(s.cik AS BIGINT) manager_cik,
                   upper(s.submissiontype) submission_type,
                   strptime(s.filing_date,'%d-%b-%Y')::DATE filed_on,
                   strptime(s.periodofreport,'%d-%b-%Y')::DATE report_period,
                   strptime(c.reportcalendarorquarter,'%d-%b-%Y')::DATE cover_period,
                   c.filingmanager_name manager_name, c.form13ffilenumber manager_number,
                   c.crdnumber crd, c.secfilenumber sec_number, c.reporttype report_type,
                   c.isamendment is_amendment, try_cast(c.amendmentno AS INTEGER) amendment_number,
                   c.amendmenttype amendment_type, c.confdeniedexpired confidential_release,
                   try_strptime(c.datedeniedexpired,'%d-%b-%Y')::DATE confidential_release_date,
                   try_strptime(c.datereported,'%d-%b-%Y')::DATE confidential_date_reported,
                   c.reasonfornonconfidentiality confidential_release_reason, c.additionalinformation additional_information,
                   try_cast(m.otherincludedmanagerscount AS INTEGER) included_manager_count,
                   try_cast(m.tableentrytotal AS BIGINT) summary_entries, try_cast(m.tablevaluetotal AS BIGINT) summary_value,
                   m.isconfidentialomitted confidential_omitted,
                   CASE WHEN strptime(s.filing_date,'%d-%b-%Y')::DATE < DATE '2023-01-03'
                        THEN 1000 ELSE 1 END AS usd_value_multiplier
            FROM sub s LEFT JOIN cov c USING(accession_number) LEFT JOIN sum_page m USING(accession_number)
        """,stage/"filings.parquet")
        _copy(db, f"""
            SELECT i.accession_number AS accession, i.infotable_sk holding_key, i.nameofissuer issuer_name,
                   i.titleofclass security_class, i.cusip, i.figi,
                   CAST(i.value AS BIGINT) reported_value, CAST(i.sshprnamt AS BIGINT) reported_amount,
                   i.sshprnamttype amount_type, i.putcall put_call, i.investmentdiscretion discretion,
                   i.othermanager other_manager_sequence,
                   CAST(i.voting_auth_sole AS BIGINT) voting_sole, CAST(i.voting_auth_shared AS BIGINT) voting_shared,
                   CAST(i.voting_auth_none AS BIGINT) voting_none
            FROM {_strict_scan(extracted['INFOTABLE'])} i
        """,stage/"holdings.parquet")
        for name, member, idx in (("other_managers","OTHERMANAGER","othermanager_sk"),
                                  ("included_managers","OTHERMANAGER2","sequencenumber")):
            _copy(db, f"""SELECT accession_number accession, {idx} AS source_sequence, try_cast(cik AS BIGINT) manager_cik,
                          form13ffilenumber manager_number, crdnumber crd, secfilenumber sec_number, name manager_name
                          FROM {_strict_scan(extracted[member])}""",stage/(name+".parquet"))
        stats = _summary(db,stage)
        summary = {"version":policy["version"],"source_url":receipt["source_url"],"source_sha256":sha,
                   "source_bytes":path.stat().st_size,"normalized_bytes":sum(f.stat().st_size for f in stage.glob("*.parquet")),
                   "normalized_sha256":{f.name:digest_file(f) for f in sorted(stage.glob("*.parquet"))},
                   "raw_members":{i.filename:i.file_size for i in archive.infolist()},**stats}
        save_json(stage/"manifest.json",summary)
        stage.replace(output)
    return json.loads((output/"manifest.json").read_text())


def submissions_metadata(path, accession_ciks, issuer_ciks, first, last):
    """Select original acceptance metadata and issuer names using the existing SEC bulk archive."""
    clocks={}
    issuer_names={}
    ciks=set(accession_ciks)|set(issuer_ciks)
    with ZipFile(path) as archive:
        for cik in sorted(ciks):
            prefix=f"CIK{cik:010}"
            name=prefix+".json"
            try:
                with archive.open(name) as handle:
                    issuer=json.load(handle)
            except KeyError:
                continue
            if int(issuer["cik"])!=cik:
                raise ValueError("SEC submissions CIK mismatch")
            if cik in issuer_ciks:
                issuer_names[cik]={"name":issuer.get("name"),"former":issuer.get("formerNames",[]),"source_member":name}
            wanted=accession_ciks.get(cik)
            if not wanted:
                continue
            filings=issuer.get("filings",{})
            def collect(block, source_member):
                for i,a in enumerate(block.get("accessionNumber",[])):
                    if a not in wanted:
                        continue
                    instant=block["acceptanceDateTime"][i]
                    if instant:
                        recorded=datetime.fromisoformat(instant)
                        if recorded.tzinfo is None:
                            raise ValueError("Unzoned SEC acceptance metadata")
                        v={"acceptance_at":recorded.astimezone(timezone.utc),"source_member":source_member,
                              "document":block["primaryDocument"][i],"filed_on":date.fromisoformat(block["filingDate"][i])}
                        if a in clocks and clocks[a]["acceptance_at"]!=v["acceptance_at"]:
                            raise ValueError("Conflicting accession acceptance timestamps")
                        clocks[a]=v
            collect(filings.get("recent",{}),name)
            for shard in filings.get("files",[]):
                if shard["filingTo"] < first.isoformat() or shard["filingFrom"] > last.isoformat():
                    continue
                with archive.open(shard["name"]) as handle:
                    collect(json.load(handle),shard["name"])
    return clocks,issuer_names
