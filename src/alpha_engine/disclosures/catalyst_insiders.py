"""Discover insider research candidates from already retained original Form 4s."""
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
import gzip
import re

import duckdb

from alpha_engine.insider.ownership_xml import parse_original
from alpha_engine.insider.rules import senior_officer, trading_plan_disclosed
from alpha_engine.insider.text_compare import normalize

MAX_ORIGINAL = 4 * 1024**2
COMMON = re.compile(r'\bcommon (?:stock|shares?)\b|\bordinary shares?\b', re.I)
OTHER = re.compile(r'\b(?:preferred|warrant|right|units?|option|restricted stock)\b', re.I)


def qualification(filing, owners, tx, stored_class):
    if tx['derivative'] or tx['code']!='P' or tx['direction']!='A':
        return 'not_nonderivative_code_p_purchase'
    if filing['form']!='4':
        return 'amendment_requires_original_line_reconciliation'
    if trading_plan_disclosed(filing,tx):
        return 'automatic_plan_identified'
    if stored_class in {'financing_related','compensation_related','private_purchase'}:
        return stored_class
    if stored_class!='verified_open_market_purchase':
        return 'code_p_lacks_explicit_open_market_evidence'
    if len(owners)!=1 or not owners[0][0] or tx['ownership']!='D':
        return 'direct_owner_unverified'
    if not tx['value'] or not tx['transaction_date'] or tx['equity_swap'] or not COMMON.search(tx['security_title'] or '') or OTHER.search(tx['security_title'] or ''):
        return 'common_title_date_or_cash_unverified'
    return 'verified_direct_open_market'


def xml_evidence(raw, row, tx, source):
    body = raw.decode('utf-8', errors='replace')
    candidates = list(re.finditer(r'<nonDerivativeTransaction(?:\s[^>]*)?>.*?</nonDerivativeTransaction>', body, re.S))
    index = int(tx['source_row'])-1
    needles = ([candidates[index]] if 0<=index<len(candidates) else [])
    needles += list(re.finditer(r'<reportingOwner(?:\s[^>]*)?>.*?</reportingOwner>', body, re.S))[:1]
    for key in tx['refs']:
        needles += list(re.finditer(r'<footnote\s+id=[\'"]'+re.escape(key)+r'[\'"][^>]*>.*?</footnote>', body, re.S))[:1]
    output = []
    for i, match in enumerate(needles, 1):
        # Reporting-person evidence is capped to the disclosed relationship block. Omit address fields from the packet.
        text = match[0]
        start, end = match.span()
        if text.startswith('<reportingOwner>'):
            rel = re.search(r'<reportingOwnerRelationship>.*?</reportingOwnerRelationship>', text, re.S)
            if not rel:
                continue
            start, end = start+rel.start(), start+rel.end()
            text = rel[0]
        flat = normalize(re.sub(r'</?([^<>\s]+)[^<>]*>', r' \1 ', text))
        output.append({'id': f"{row['accession']}:xml{i}:{start}", 'url': source['url'], 'container_url': source['url'],
                       'sha256': source['sha256'], 'start':start, 'end':end, 'document':row['accession']+'.txt',
                       'document_type':'4 XML', 'text':flat[:1150]})
    return output


def discover_insiders(settings, cutoff, dates, index, *, supplemental=()):
    if not dates and not supplemental:
        return [], {'status': 'no_verified_index_dates'}
    paths = settings.data_dir/'event_intelligence/insider.duckdb'
    if not paths.exists():
        return [], {'status':'local_insider_ledger_missing'}
    indexed = {r['accession']:r for r in index if r['form'] in {'4','4/A'}}
    extra = {r['accession']:r for r in supplemental}
    accessions = {**indexed, **extra}
    first,last = (min(dates),max(dates)) if dates else (None,None)
    with duckdb.connect(str(paths),read_only=True,config={'threads':1,'memory_limit':f'{settings.storage.memory_mib}MiB'}) as con:
        fields = con.execute('''SELECT f.source_id,f.accession, f.filing_date,f.first_seen_at,f.acceptance_at,
             s.file_path,s.source_url,s.sha256, coalesce(d.first_discovered_at,f.first_seen_at) AS discovered
             FROM filings f JOIN sources s USING(source_id) LEFT JOIN shadow_discoveries d USING(accession)
             WHERE s.kind='live' AND f.form IN ('4','4/A') AND f.first_seen_at<=? AND s.retrieved_at<=?
             AND (f.filing_date BETWEEN ? AND ? OR f.accession IN (SELECT unnest(?::VARCHAR[])))
             ORDER BY f.first_seen_at,f.source_id''',[cutoff,cutoff,first,last,list(extra)])
        originals = [dict(zip((x[0] for x in fields.description),r,strict=True)) for r in fields.fetchall()]
        stored = defaultdict(dict)
        for sid, ordinal, derivative, label in con.execute('''SELECT source_id,source_row,derivative,classification FROM transactions
              WHERE source_id IN (SELECT unnest(?::VARCHAR[]))''',[[r['source_id'] for r in originals]]).fetchall():
            stored[sid][str(ordinal),derivative] = label
    counts = Counter()
    events, unique, coverage = [], set(), {}
    for r in originals:
        if r['accession'] not in accessions:
            counts['local_original_outside_verified_index_accessions'] += 1
            continue
        if r['accession'] in unique:
            counts['local_same_accession_receipt_repeated'] += 1
            continue
        unique.add(r['accession'])
        if r['accession'] in extra:
            r['discovered']=datetime.fromisoformat(str(extra[r['accession']]['discovery_at']))
        src = {'url':r['source_url'],'sha256':r['sha256'],'path':r['file_path'],'observed_at':r['first_seen_at'],'kind':'ownership_submission'}
        if urlsplit(src['url']).netloc!='www.sec.gov':
            counts['unverified_row_url'] += 1
            coverage[r['accession']]='ownership_source_unverified'
            continue
        changes = []
        try:
            with gzip.open(Path(src['path']),'rb') as f:
                raw = f.read(MAX_ORIGINAL+1)
            if len(raw)>MAX_ORIGINAL or sha256(raw).hexdigest()!=src['sha256']:
                raise ValueError('Source digest or size mismatch')
            filing, owners, notes, transactions = parse_original(raw, r['accession'])
            if (filing['acceptance_at'],filing['filing_date'])!=(r['acceptance_at'],r['filing_date']):
                raise ValueError('Original date does not match transaction lineage')
        except (OSError, ValueError, SyntaxError):
            counts['original_validation_failed'] += 1
            coverage[r['accession']]='ownership_source_unverified'
            events.append({'cik':None,'issuer':None,'accession':r['accession'],'form':accessions[r['accession']]['form'],
                           'filed':r['filing_date'],'discovery_at':r['discovered'],'acceptance_at':r['acceptance_at'],
                           'first_local_observation':r['first_seen_at'],'sources':[src],'symbols':[],'status':'unevaluable',
                           'reasons':['original_validation_failed'],'changes':[],'evidence':[]})
            continue
        coverage[r['accession']]='ownership_examined'
        counters = Counter()
        refs = []
        seen_lines = set()
        for tx in transactions:
            kind = qualification(filing, owners, tx, stored[r['source_id']].get((tx['source_row'],tx['derivative'])))
            counters[kind] += 1
            if kind=='not_nonderivative_code_p_purchase':
                continue
            owner = owners[0] if len(owners)==1 else (None, None, None, None)
            fingerprint = (filing['issuer_cik'],owner[0],tx['security_title'],tx['transaction_date'],tx['shares'],tx['price'])
            if fingerprint in seen_lines:
                counters['duplicate_same_transaction_in_filing'] += 1
                continue
            seen_lines.add(fingerprint)
            sources = xml_evidence(raw,r,tx,src) if not tx['derivative'] else []
            refs.extend(sources)
            before = tx['shares_before_inferred']
            ratio = float(tx['shares']/before) if before and tx['shares'] and tx['ownership']=='D' and len(transactions)==1 else None
            changes.append({'status':kind,'owner_cik':owner[0],'owner_name':owner[1],'owner_title':owner[3], 'relationship':owner[2],
                            'senior_officer':senior_officer(owner[3]),'shares':tx['shares'],'price':tx['price'],'cash_value':tx['value'],
                            'ownership':tx['ownership'],
                            'disclosed_shares_after':tx['shares_after'],'inferred_before':before,'share_increase_fraction':ratio,
                            'trade_date':tx['transaction_date'],'security_title':tx['security_title'],
                            'transaction_key': [str(x) for x in fingerprint], 'reference_ids':[x['id'] for x in sources]})
        counts.update(counters)
        events.append({'cik':filing['issuer_cik'],'issuer':filing['issuer_name'],'symbols':[filing['ticker']] if filing['ticker'] else [],
                       'accession':r['accession'],'form':filing['form'],'filed':r['filing_date'],'discovery_at':r['discovered'],
                       'acceptance_at':r['acceptance_at'],'first_local_observation':r['first_seen_at'],'sources':[src],
                       'reasons':list(counters) or ['no_transaction_rows'],'changes':changes,'evidence':refs})

    observed = defaultdict(dict)
    for e in sorted(events, key=lambda r:(r['acceptance_at'] or cutoff, r['accession'])):
        if 'status' in e:
            continue
        accepted = e['acceptance_at']
        if not accepted or accepted>cutoff:
            e['status']='unevaluable'; e['reasons'].append('no_qualified_acceptance_clock'); continue
        eligible = [x for x in e['changes'] if x['status']=='verified_direct_open_market']
        active = observed[e['cik']]
        new = [x for x in eligible if tuple(x['transaction_key']) not in active]
        for p in new:
            active[tuple(p['transaction_key'])] = (accepted,p,e['accession'],e['sources'],e['evidence'])
        nearby = [x for x in active.values() if 0<=(accepted-x[0]).total_seconds()<=14*86400]
        distinct = {m[1]['owner_cik'] for m in nearby}
        cluster = len(distinct)>=2 and sum((x[1]['cash_value'] for x in nearby),Decimal(0))>=100_000 and bool(new)
        significant = any(x['cash_value']>=(50_000 if x['senior_officer'] else 100_000) or
                          ((x['share_increase_fraction'] or 0)>=.25 and x['cash_value']>=25_000) for x in new)
        if cluster:
            for _,_,acc,sources,evidence in nearby:
                if acc!=e['accession']:
                    e['sources'].extend(s for s in sources if s not in e['sources'])
                    e['evidence'].extend(x for x in evidence if x not in e['evidence'])
        e['cluster'] = {'distinct_owners':len(distinct),'represented_purchases':len(nearby),'qualifies':cluster,
                        'within_calendar_days':14,'source_accessions':sorted({x[2] for x in nearby})}
        e['status'] = ('research_worthy' if significant or cluster else 'rejected' if eligible and not new else
                       'incomplete' if any(x['status'] in {'verified_direct_open_market','code_p_lacks_explicit_open_market_evidence',
                                                           'direct_owner_unverified','amendment_requires_original_line_reconciliation'} for x in e['changes']) else 'rejected')
        if eligible and not new:
            e['reasons'].append('duplicate_already_observed_execution')
    return events, {'indexed_distinct':len(indexed),'local_originals_in_window':len(originals),
                    'matched_original_accessions':len(unique & indexed.keys()),
                    'incremental_originals_examined':len(unique - indexed.keys()),'transaction_reason_counts':dict(counts),
                    'coverage_by_accession':coverage,
                    'latest_local_acceptance':max((r['acceptance_at'] for r in originals if r['acceptance_at']),default=None)}
