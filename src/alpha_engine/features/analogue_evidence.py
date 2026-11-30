"""Keep cited historical event evidence separate from price-state retrieval."""
from collections import defaultdict
from datetime import date
from hashlib import sha256
from pathlib import Path
import gzip

import duckdb
import pyarrow as pa

from alpha_engine.data.storage import Store
from alpha_engine.insider.ownership_xml import parse_original
from .analogue_library import connect
from .analogue_state import BASIS_START
from .research_universe import LOCK
from .source import grid


def original_purchases(settings, keys):
    profile=settings.data_dir/'event_intelligence/insider.duckdb'
    if not profile.exists() or not keys:
        return {},0
    with duckdb.connect(str(profile),read_only=True,config={'threads':1,'memory_limit':'384MiB'}) as con:
        rows=con.execute('''SELECT f.issuer_cik,f.accession,f.acceptance_at,s.source_url,s.sha256,s.file_path FROM filings f
             JOIN sources s USING(source_id) WHERE s.kind='historical_original' AND f.form='4'
             AND f.acceptance_at<? AND f.issuer_cik IN (SELECT unnest(?::BIGINT[]))
             AND EXISTS(SELECT 1 FROM transactions t WHERE t.source_id=f.source_id AND t.accession=f.accession
                        AND t.classification='verified_open_market_purchase' AND t.direct_indirect='D' AND NOT t.derivative)''',
             [LOCK,sorted(keys)]).fetchall()
    answer=defaultdict(list)
    for cik,acc,at,url,digest,path in rows:
        with gzip.open(Path(path),'rb') as f:
            raw=f.read(4*1024**2+1)
        if len(raw)>4*1024**2 or sha256(raw).hexdigest()!=digest:
            raise ValueError('Original ownership evidence digest changed')
        parsed,owners,_,tx=parse_original(raw,acc)
        if parsed['acceptance_at']!=at or len(owners)!=1 or parsed['plan_10b5_1']:
            continue
        found=[x for x in tx if x['code']=='P' and x['direction']=='A' and x['value'] and not x['derivative'] and x['ownership']=='D'
               and ('open market' in x['evidence'] or 'open-market' in x['evidence'])]
        if found:
            answer[cik].append({'family':'insider_buying','acceptance_at':at,'source_url':url,'sha256':digest,'accession':acc,
                                'basis':'original ownership submission; later archive acquisition; acceptance clock proxy'})
    return answer,len(rows)


def business_context(settings, results):
    days,next_opens,_=grid(BASIS_START,LOCK)
    episodes={r['key']:r for o in results.values() for q in ('same_security','cross_security') for r in o['arms'][q]}
    if not episodes:
        return {'status':'no_admitted_price_state_examples'}
    rows=[{'key':r['key'],'cik':r['cik'],'lower':next_opens[max(0,r['t']-6)],'upper':next_opens[r['t']]} for r in episodes.values()]
    verified,checks=original_purchases(settings,{r['cik'] for r in rows})
    metadata=defaultdict(list)
    schema=pa.schema([('key',pa.string()),('cik',pa.int64()),('lower',pa.timestamp('us',tz='UTC')),('upper',pa.timestamp('us',tz='UTC'))]); tmp=pa.Table.from_pylist(rows,schema=schema)
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as db:
        db.db.register('regions',tmp)
        for a,acc,at,items,url in db.db.execute('''SELECT r.key, f.accession,f.acceptance_at,f.items,f.document_url
          FROM regions r JOIN filings f ON r.cik=f.cik AND f.acceptance_at>=r.lower AND f.acceptance_at<r.upper
          WHERE f.provider='sec' AND f.acceptance_at<? AND f.form IN ('8-K','8-K/A')
                AND regexp_matches(coalesce(f.items,''),'(^|[^0-9])(1[.]01|2[.]02|7[.]01)([^0-9]|$)')
          ORDER BY r.key,f.acceptance_at''',[LOCK]).fetchall():
            metadata[a].append({'accession':acc,'acceptance_at':at,'items':items,'document_url':url,'classification':'unverified_event_locator'})
    dates={r['key']:r for r in rows}
    paths=sorted((settings.data_dir/'processed/massive_enrichment/development/daily_vwap').glob('????-??.parquet'))
    vwap={}
    if paths and all(x.stem<LOCK.isoformat()[:7] for x in paths):
        with connect(settings) as con:
            con.register('keys',pa.Table.from_pylist([{'key':r['key'],'ticker':r['ticker'],'session':date.fromisoformat(str(r['state']))} for r in episodes.values()]))
            for key,value in con.execute('''SELECT k.key,v.vwap FROM keys k JOIN read_parquet(?) v USING(ticker,session)
                WHERE v.session<? AND v.vwap>0 AND positive_grouped_activity AND NOT grouped_close_conflict
                QUALIFY count(*) OVER (PARTITION BY k.key)=1''',[[str(x) for x in paths],LOCK]).fetchall():
                vwap[key]=value
    totals=0
    for ticker,result in results.items():
        f=set(result.get('business_families',[]))
        found=common=0
        for arm in ('same_security','cross_security'):
            for row in result['arms'][arm]:
                bounds=dates[row['key']]
                source=[x for x in verified.get(row['cik'],[]) if bounds['lower']<=x['acceptance_at']<bounds['upper']]
                row['contemporaneous_source_event_evidence']=source
                row['unverified_sec_item_locators']=metadata[row['key']][:5]
                row['shares_verified_event_family']=any(x['family'] in f for x in source)
                row['aligned_vwap_for_diagnostic_only']=vwap.get(row['key'])
                found+=bool(source); common+=row['shares_verified_event_family']
        totals+=common
        result['business_comparability']={'source_verified_events_in_price_analogues':found,'matches_on_current_family':common,
          'metadata_locator_count':sum(len(r['unverified_sec_item_locators']) for arm in ('same_security','cross_security') for r in result['arms'][arm]),
          'research_interpretation':'Price-state reference only. An unmatched business family cannot be inferred from an SEC form tag.'}
    return {'chosen_price_episodes_checked':len(episodes),'historical_original_form4_files_checked':checks,
            'same_verified_family_across_candidates':totals,'historical_analogue_vwap_diagnostic_count':len(vwap),
            'unverified_form_locator_hits_unique_states':sum(bool(v) for v in metadata.values()),
            'state_clock':'Before the next scheduled XNYS open following the state close; filing acceptance remains a public clock proxy.'}
