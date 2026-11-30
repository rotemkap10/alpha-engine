"""Measure allocated project storage and read DuckDB block metadata without writing the databases."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path
import csv
import os
import shutil

import duckdb

from alpha_engine.features.conditional_paths import save_json


def files(root):
    for directory, folders, names in os.walk(root, followlinks=False):
        folders.sort()
        for name in sorted(names):
            path=Path(directory)/name
            if path.is_symlink():
                continue
            try:
                stat=path.stat()
            except FileNotFoundError:
                continue
            if path.is_file():
                yield path,stat.st_size,stat.st_blocks*512


def purpose(relative):
    s=relative.as_posix()
    if relative.suffix=='.wal' or '.duckdb.tmp/' in s:
        return 'database_wal_or_spill'
    if s=='data/processed/alpha.duckdb':
        return 'authoritative_financial_database'
    if s=='data/event_intelligence/insider.duckdb':
        return 'authoritative_ownership_database'
    if s.startswith(('data/raw/sec_insider_live/','data/event_intelligence/phase14/payloads/',
                     'data/event_intelligence/phase15/payloads/','data/event_intelligence/phase15/receipts/')):
        return 'live_sec_source_evidence'
    if s.startswith('data/event_intelligence/prospective_momentum/'):
        return 'incremental_market_data_and_receipts'
    if s.startswith('data/event_intelligence/phase14/journal'):
        return 'prospective_journal'
    if s.startswith(('data/event_intelligence/launchd/','data/reports/phase21/','data/reports/phase18/dossiers/',
                     'data/event_intelligence/phase15/','data/reports/phase4c/')):
        return 'daily_operations_artifacts'
    if s.startswith('data/event_intelligence/'):
        return 'other_event_evidence'
    if s.startswith('data/reports/'):
        return 'retained_research_and_reports'
    if s.startswith('data/raw/'):
        return 'source_archives_or_provider_cache'
    if s.startswith('data/processed/'):
        return 'processed_research_data'
    if s.startswith('data/'):
        return 'other_project_data'
    return 'project_runtime_or_source'


def snapshot(project):
    result=defaultdict(lambda:{'files':0,'logical':0,'allocated':0})
    for path,logical,allocated in files(project/'data'):
        relative=path.relative_to(project)
        group=result[purpose(relative)]; group['files']+=1
        group['logical']+=logical; group['allocated']+=allocated
    return dict(result)


def delta(before,after):
    return {k:{m:after.get(k,{}).get(m,0)-before.get(k,{}).get(m,0) for m in ('files','logical','allocated')}
            for k in sorted(before.keys()|after.keys())}


def database_storage(path):
    with duckdb.connect(str(path),read_only=True,config={'threads':1,'memory_limit':'256MiB'}) as db:
        cursor=db.execute('PRAGMA database_size')
        names=[x[0] for x in cursor.description]
        status=dict(zip(names,cursor.fetchone(),strict=True))
        counts=db.execute('''SELECT schema_name,table_name,estimated_size,index_count FROM duckdb_tables()
                             WHERE NOT internal AND NOT temporary ORDER BY 1,2''').fetchall()
        block_owners=defaultdict(set); tables=[]
        for schema,table,rows,indexes in counts:
            name=f'{schema}.{table}'
            if not all(x.replace('_','').isalnum() for x in (schema,table)):
                raise ValueError('Unexpected database object name')
            blocks={r[0] for r in db.execute('''SELECT DISTINCT block_id FROM pragma_storage_info(?)
                WHERE persistent AND block_id>=0''',[name]).fetchall()}
            for block in blocks:
                block_owners[block].add(name)
            tables.append({'table':name,'estimated_rows':rows,'catalog_indexes':indexes,'visible_blocks':len(blocks)})
        size=status['block_size']
        for row in tables:
            row['exclusive_visible_data_bytes']=sum(size for owners in block_owners.values() if owners=={row['table']})
        return {'database':str(path),'status':status,'tables':sorted(tables,key=lambda k:k['exclusive_visible_data_bytes'],reverse=True),
            'unique_visible_column_data_bytes':len(block_owners)*size,
            'shared_column_block_bytes':sum(len(owners)>1 for owners in block_owners.values())*size,
            'unattributed_used_block_bytes':max(0,status['used_blocks']-len(block_owners))*size}


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def audit(project,output):
    output.mkdir(parents=True,exist_ok=True)
    rows=[]; groups=defaultdict(Counter); nested=defaultdict(Counter); sizes=defaultdict(list)
    for path,logical,allocated in files(project):
        rel=path.relative_to(project); s=rel.as_posix(); category=purpose(rel)
        row={'path':s,'logical_bytes':logical,'allocated_bytes':allocated,'purpose':category}
        if s.startswith('data/') and not s.startswith('data/reports/phase21/'):
            rows.append(row)
            if logical>=1_000_000 and logical<=64_000_000:
                sizes[logical].append(path)
        for container in (rel.parts[0],):
            groups[container].update(logical=logical,allocated=allocated,files=1)
        if rel.parts[0]=='data' and len(rel.parts)>1:
            k='/'.join(rel.parts[:3]) if len(rel.parts)>2 else s
            nested[k].update(logical=logical,allocated=allocated,files=1)
    rows.sort(key=lambda r:(-r['allocated_bytes'],r['path']))
    with (output/'storage-files.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    duplicates=[]; hashed=0
    for same in sizes.values():
        if len(same)<2:
            continue
        equal=defaultdict(list)
        for path in same:
            equal[digest(path)].append(str(path.relative_to(project))); hashed+=1
        duplicates.extend(v for v in equal.values() if len(v)>1)
    value={'project_path':str(project),'root_groups':dict(groups),'data_components':dict(nested),
           'data_categories':snapshot(project),'largest_data_files':rows[:45],
           'byte_identical_groups_bounded_by_1_to_64_MB':duplicates,'same_size_candidates_hashed':hashed,
           'free_disk_bytes':shutil.disk_usage(project).free,'databases':[database_storage(project/name) for name in
                ('data/processed/alpha.duckdb','data/event_intelligence/insider.duckdb')]}
    save_json(output/'storage-audit.json',value)
    return value


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    args=parser.parse_args()
    root=args.root.resolve()
    result=audit(root,root/'data/reports/phase21')
    print(f"Storage audit written. Free GiB {result['free_disk_bytes']/2**30:.2f}.")
