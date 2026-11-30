"""Read-only inventory of project files and DuckDB allocation."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import shutil

import duckdb


def category(path):
    parts = path.parts
    if (any(part.endswith((".tmp", ".part")) for part in parts)
            or len(parts)>1 and parts[0]=="data" and parts[1].startswith("phase1e-")):
        return "temporary"
    if path.name.endswith(".duckdb.wal"):
        return "database_wal"
    if parts[:2] == ("data", "reports"):
        return "reports"
    if parts[:3] == ("data", "raw", "sec_bulk"):
        return "sec_archives" if path.suffix == ".zip" else "sec_archive_manifests"
    if parts[:3] == ("data", "raw", "sec_original"):
        return "original_sec_evidence"
    if parts[:3] == ("data", "raw", "sec_validation_exchange"):
        return "exchange_reference_evidence"
    if len(parts) > 2 and parts[:2] == ("data", "raw"):
        return "provider_cache_" + parts[2]
    if path == Path("data/processed/alpha.duckdb"):
        return "primary_database"
    if path.suffix == ".parquet":
        return "parquet"
    if path.suffix == ".duckdb":
        return "development_databases"
    if parts[0] == "data":
        return "other_data_artifacts"
    if parts[0] in {".venv", ".git"}:
        return parts[0]
    if "__pycache__" in parts or ".pytest_cache" in parts or parts[0] == "build":
        return "regenerable_build_and_test_artifacts"
    return "other_project_files"


def inventory(root):
    totals, details = {}, []
    data_totals = Counter()
    for path in root.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        relative = path.relative_to(root)
        info = path.stat()
        kind = category(relative)
        bucket = totals.setdefault(kind, Counter())
        item = {"files": 1, "logical_bytes": info.st_size, "allocated_bytes": info.st_blocks * 512}
        bucket.update(item)
        if relative.parts[0] == "data":
            data_totals.update(item)
        if relative.parts[0] == "data" or kind == "regenerable_build_and_test_artifacts":
            details.append({"path": str(relative), "category": kind, **item})
    return totals, sorted(details, key=lambda row: (row["category"], row["path"])), data_totals


def database_inventory(database):
    with duckdb.connect(str(database), read_only=True, config={"threads": 1, "memory_limit": "768MiB",
                                                                "temp_directory": ""}) as db:
        cursor = db.execute("PRAGMA database_size")
        sizes = dict(zip((col[0] for col in cursor.description), cursor.fetchone()))
        block_size = sizes["block_size"]
        metadata = {row[0] for row in db.execute("PRAGMA metadata_info").fetchall()}
        names = db.execute("""SELECT table_name,index_count FROM duckdb_tables()
                              WHERE schema_name='main' AND NOT internal ORDER BY table_name""").fetchall()
        claims = {}
        rows = []
        for name, indexes in names:
            column_blocks = {}
            for column, block, extra in db.execute("""
                SELECT column_name,block_id,additional_block_ids FROM pragma_storage_info(?)
                WHERE persistent
            """, [name]).fetchall():
                seen = column_blocks.setdefault(column, set())
                seen.update(b for b in [block, *(extra or ())] if b is not None and b >= 0)
            blocks = set().union(*column_blocks.values())
            for block in blocks:
                claims.setdefault(block, set()).add(name)
            quoted = '"' + name.replace('"', '""') + '"'
            rows.append({"table":name,"indexes":indexes,"rows":db.execute(f"SELECT count(*) FROM {quoted}").fetchone()[0],
                         "referenced_data_bytes":len(blocks)*block_size,
                         "column_block_bytes":{key:len(value)*block_size for key,value in column_blocks.items()}})
        for row in rows:
            row["exclusive_data_bytes"] = sum(owners=={row["table"]} for owners in claims.values()) * block_size
        occupied_other = sizes["used_blocks"] - len(set(claims) | metadata)
        return {**sizes, "file_bytes": database.stat().st_size, "file_header_or_padding_bytes":database.stat().st_size-sizes["total_blocks"]*block_size,
                "free_bytes": sizes["free_blocks"]*block_size, "table_data_bytes":len(claims)*block_size,
                "shared_table_block_bytes":sum(len(s)>1 for s in claims.values())*block_size,
                "metadata_blocks_bytes":len(metadata-set(claims))*block_size,
                "index_and_other_unattributed_bytes":occupied_other*block_size,
                "table_storage":sorted(rows,key=lambda row:-row["referenced_data_bytes"])}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--output",type=Path,default=Path("data/reports/phase1e_storage_audit.json"))
    args = parser.parse_args()
    if args.output.suffix != ".json" or args.output.is_symlink():
        parser.error("--output must be a JSON report path")
    totals, details, data_totals = inventory(args.root)
    database = database_inventory(args.root/"data/processed/alpha.duckdb")
    result = {"categories":totals,"data_totals":data_totals,"files":details,"database":database,
              "volume_free_bytes":shutil.disk_usage(args.root).free}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
