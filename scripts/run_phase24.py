"""Run one frozen, local filing reaction magnitude feasibility test."""
from argparse import ArgumentParser
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import fcntl
import json
import os
import shutil

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','POLARS_MAX_THREADS'):
    os.environ[name]='1'

import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.disclosures.daily_operations import enforce_collected_only
from alpha_engine.disclosures.journal import Journal
from alpha_engine.disclosures.prospective_hybrid import load_policy
from alpha_engine.features.analogue_library import archive, connect, guard, sha
from alpha_engine.features.conditional_paths import save_json
from phase11b_coverage import source_receipts
from phase24_formation import LOCK, anchors, calendar, load, pinned_paths, prepare, quarter, read_filings, readiness, source_audit

POLICY=Path('config/phase24_filing_reaction_v1.json')


def register(app,root):
    p=load(POLICY)
    if p['exclusive_outcome_boundary']!=str(LOCK) or not p['development_start']<p['validation_start']<str(LOCK):
        raise ValueError('The registered historical bound or role dates changed')
    data=app.data_dir
    _,identity,reference,_=archive(app)
    earlier=data/'reports/phase23/phase23-source-corrections-v1/corrections-and-recount.json'
    fee=load(earlier)
    if fee['human_audit_passed'] or any(fee[k]['numeric_gate_passed'] for k in (
            'first_order_business_gate','first_order_price_gate','rpo_hybrid_gate')):
        raise ValueError('This registration assumes the preserved earlier decisions')
    paths=[earlier,identity,reference/'dividends.parquet',reference/'splits.parquet',
           data/'raw/sec_bulk/filings.json',data/'reports/phase3d_pead_v1/timing_evidence.jsonl',
           *map(Path,pinned_paths(app))]
    paths.extend(reference/f'membership_{year}.parquet' for year in (2019,2020,2021,2022))
    manifest={'protocol_sha256':sha(POLICY),'definition':p,
              'input_sha256':{str(path.relative_to(data)):sha(path) for path in paths},
              'prior_numerical_gates_preserved':True,'independent_phase19_human_audit':False}
    path=root/'registration.json'
    if path.exists():
        if load(path)['frozen']!=manifest:
            raise ValueError('The frozen Phase 24 protocol or input evidence changed')
    else:
        save_json(path,{'registered_at':datetime.now(UTC),'frozen':manifest})
    return p


def write_roster(path,rows,scratch):
    keys=('event_id','cik','accession','form','acceptance_at','acceptance_raw','prev_session','decision_session',
          'trail_start','maturity_at','ticker','figi','identity_sha256','payload_sha256','source_url','time_bucket')
    if rows:
        staged=scratch/path.name
        pq.write_table(pa.Table.from_pylist([{k:r[k] for k in keys} for r in rows]),staged,compression='zstd')
        if not path.exists() or sha(path)!=sha(staged):
            staged.replace(path)


def run(app,root):
    started=perf_counter()
    p=register(app,root)
    cal=calendar()
    filings,cap=read_filings(app,p)
    source_cases,source_summary=anchors(filings,cal,p)
    with TemporaryDirectory(dir=root,prefix='scratch-') as temp,connect(app,Path(temp)) as db:
        rows,market=prepare(app,db,source_cases,cal,p)
        audit=source_audit(app,filings,rows,p)
        gate=readiness(rows,market,audit,p)
        _,predecessors=source_receipts()
        pins=load_policy(app.data_dir)
        with Journal(app.data_dir/'event_intelligence/phase14') as j:
            journal={'entry_count':len(j.rows),'head_sha256':j.rows[-1]['digest'] if j.rows else None}
        flags=[k for k,v in gate['checks'].items() if not v]
        receipt={'protocol':p['version'],'protocol_sha256':sha(POLICY),'source_scope':source_summary,'market_scope':market,
                 'source_audit':audit,'gate':gate,'eligible_issuers':len({r['cik'] for r in rows}),
                 'decision':'blocked' if flags else 'feasible_unscored','failed_checks':flags,
                 'eligible_forms':Counter(r['form'] for r in rows),'eligible_time_buckets':Counter(r['time_bucket'] for r in rows),
                 'eligible_quarters':Counter(quarter(r['decision_session']) for r in rows),
                 'eligible_months':len({r['decision_session'].strftime('%Y-%m') for r in rows}),
                 'eligible_sessions':len({r['decision_session'] for r in rows}),
                 'verified_market_cap_rows_in_development_store':cap,'forward_numerical_targets_read_before_gate':0,
                 'numerical_targets_read':0,'models_fit':0,'historical_holdout_rows_read':0,
                 'provider_requests':0,'runtime_llm_calls':0,'cost_usd':0,'shadow_integration_supported':False,
                 'phase20_pins_verified':len(pins['prior_pins']),
                 'prior_research_digests_verified':predecessors['prior_research_digests_verified'],'journal_at_run':journal,
                 'runtime_s':round(perf_counter()-started,3),'peak_rss_bytes':peak_rss_bytes(),
                 'free_disk_bytes':shutil.disk_usage(root).free}
        write_roster(root/'eligible-episodes.parquet',rows,Path(temp))
        save_json(root/'feasibility.json',receipt)
        return {'status':receipt['decision'],'eligible':len(rows),'failed_checks':flags,'report':str(root/'feasibility.json')}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.parse_args()
    enforce_collected_only()
    app=load_settings(Path('config/settings.yaml'))
    root=app.data_dir/'reports/phase24'
    guard(root)
    with (root/'workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        output=run(app,root)
    print(json.dumps(output,indent=2,default=str))


if __name__=='__main__':
    main()
