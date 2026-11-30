"""Verify the outcome-blind Phase 19 exports, source receipts and predecessor gates."""
from collections import Counter
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import gzip
import json
import shutil

import pyarrow.parquet as pq

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.analogue_library import sha
from alpha_engine.features.conditional_paths import save_json
from phase11b_coverage import source_receipts
from phase11b_refresh_schedule import status
from phase19_events import at
from phase19_sources import load
from verify_phase12 import verify_ledger


def verify(root):
    capture=load(root/'capture.json'); plan=load(root/'plan.json'); ledger={}
    for line in (root/'sec-transfer.jsonl').read_text().splitlines():
        row=json.loads(line)
        ledger[row['request_id']]=row['bytes']
    observed=[r for r in capture['rows'] if r['status']=='observed']
    charge=sum(ledger.values()); logical_bytes=sum(r['source']['bytes'] for r in observed)
    assert len(ledger)==capture['network']['requests']==len(capture['rows'])
    assert logical_bytes<=capture['network']['download_bytes']<=charge<=220_000_000
    assert set(r['url'] for r in capture['rows'])<={r['url'] for r in plan['requests']}
    for r in observed:
        proof=r['source']
        with gzip.open(root/'payloads'/(proof['sha256']+'.gz'),'rb') as file:
            raw=file.read(4*1024**2+1)
        assert len(raw)==proof['bytes'] and sha256(raw).hexdigest()==proof['sha256']
    reconstruct=load(root/'reconstruction.json'); gate=load(root/'gate.json')
    assert sha(root/'reconstructed-events.json')==reconstruct['event_sha256']
    assert sha(root/'event-features.json')==gate['event_features_sha256']
    events=load(root/'reconstructed-events.json'); features=load(root/'event-features.json')
    by_id={x['id']:x for x in events}
    assert len(events)==len(by_id)==reconstruct['events_and_rejections']
    assert len(features)==len({r['event_id'] for r in features})==gate['feature_rows']
    rpo=0; timed=0
    for f in features:
        e=by_id[f['event_id']]; cutoff=at(f['decision_at'])
        assert e['status']=='source_verified' and e['accession']==f['accession'] and at(e['acceptance_at'])<cutoff
        for key,window in f['horizons'].items():
            assert f['decision_session']<window['entry']<window['exit']<window['maturity']
            assert window['pre_boundary']==(window['maturity']<'2023-01-01')
        for proof in [*f['fundamentals']['input_proof'],*f['fundamentals']['balance_evidence'].values()]:
            assert at(proof['available_at'])<cutoff
            timed+=1
        if f.get('market'):
            assert f['market']['last_session']==f['decision_session']<'2023-01-01'
        if e['subtype']=='rpo':
            old=e['prior']; current=e['current']
            assert old['slot']+4==current['slot'] and at(old['precise_acceptance_at'])<at(e['acceptance_at'])
            for item in (old,current):
                assert Decimal(item['fact_usd'])==Decimal(item['secondary']['amount'])
                assert at(item['precise_acceptance_at'])==at(item['secondary']['acceptance_at'])
            rpo+=1
    path=root/'event-features.parquet'; tab=pq.read_table(path,columns=['event_id','decision_session'])
    assert dict(zip(tab['event_id'].to_pylist(),tab['decision_session'].to_pylist(),strict=True))=={
        r['event_id']:date.fromisoformat(r['decision_session']) for r in features}
    schema=pq.read_schema(path)
    assert not any(name in schema.names for name in ('target','label','forward_return','exit_price','entry_price'))
    blind=root/'INDEPENDENT_REVIEW_PACKET.json'; review=load(blind); template=load(root/'HUMAN_REVIEW_TEMPLATE.json')
    assert sha(blind)==template['packet_sha256']==gate['human_review']['packet_sha256']
    assert [r['case'] for r in review['cases']]==[r['case'] for r in template['cases']]
    assert not template['independent_attestation'] and all(r['status'] is None for r in template['cases'])
    assert all(gate[k]==0 for k in ('development_forward_returns_read','locked_outcome_rows_read','models_fit'))
    assert not gate['identity_and_market_reads']['forward_price_columns_read'] and not gate['future_model_gate_passed']
    assert gate['identity_and_market_reads']['last_price_day']<'2023-01-01'
    return {'capture_bodies_verified':len(observed),'body_status':dict(Counter(r['status'] for r in capture['rows'])),
            'durable_transfer_charge_bytes':charge,'successful_payload_bytes':logical_bytes,
            'source_verified_rpo_pairs_rechecked':rpo,'fundamental_feature_clocks_checked':timed,
            'formation_rows_and_decision_clocks_checked':len(features),'blinded_case_receipts':len(review['cases']),
            'parquet_sha256':sha(path),'cutoff_exclusive':'2023-01-01','outcomes_or_models_opened':0}


if __name__=='__main__':
    start=perf_counter()
    s=load_settings(Path('config/settings.yaml')); root=s.data_dir/'reports/phase19'
    out=verify(root)
    _,network=source_receipts()
    out.update(network_seals=network,previous_trial_ledger=verify_ledger(),manual_refresh_and_collector=status(),
               retained_artifact_file_bytes=sum(x.stat().st_size for x in root.rglob('*') if x.is_file()),
               free_disk_bytes=shutil.disk_usage(root).free,runtime_s=round(perf_counter()-start,3),peak_rss_bytes=peak_rss_bytes())
    assert out['free_disk_bytes']>=20*2**30 and out['retained_artifact_file_bytes']<500_000_000
    save_json(root/'verification.json',out)
    print(json.dumps(out,indent=2,default=str))
