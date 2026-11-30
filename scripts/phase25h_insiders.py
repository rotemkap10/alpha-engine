"""Reconstruction of Form 4 evidence and explicit public-date dispositions."""
from collections import Counter, defaultdict
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
import gzip
import json
import re

import duckdb
import pyarrow as pa

from alpha_engine.disclosures.catalyst_insiders import qualification
from alpha_engine.insider.ownership_xml import header_value, parse_original
from alpha_engine.insider.rules import COMPENSATION, FINANCING, NEGATED_OPEN, NY, OPEN, PRIVATE
from alpha_engine.insider.rules import behavior, senior_officer, trading_plan_disclosed
from phase23_insider import OWNERSHIP_FIELDS, records

START = date(2016, 1, 1)
LOCK = date(2023, 1, 1)
USD = re.compile(r'\bUSD\b|\b(?:U\.?S\.?|United States)\s+dollars\b', re.I)
FOREIGN = re.compile(r'\b(?:CAD|AUD|EUR|GBP|JPY|Canadian dollars|euros|British pounds)\b', re.I)
FILE_STAGES = (
    ('non_derivative', 'NOT derivative'), ('code_p', "transaction_code='P'"),
    ('direct', "direct_indirect='D'"), ('original_form4', "form='4'"),
    ('acquisition_positive_reported_price_and_shares', "acquisition_disposition='A' AND shares>0 AND price>0 AND value>0"),
    ('valid_reported_transaction_date', "transaction_date BETWEEN DATE '2016-01-01' AND filing_date"),
    ('common_title_no_swap', r"NOT coalesce(equity_swap,false) AND regexp_matches(coalesce(security_title,''),'(?i)\b(common|ordinary)\b')"),
    ('explicit_open_market_linked_documented', "len(evidence_footnote_ids)>0 AND classification='verified_open_market_purchase'"),
    ('single_attributed_reporting_owner', 'n_owner=1 AND n_attributed=1'),
    ('not_structured_plan_flag_and_economic_fingerprint', 'NOT coalesce(plan_10b5_1,false) AND economic_fingerprint IS NOT NULL'),
)


def line_waterfall(db):
    prefix = []
    projections = ["count(*) AS raw_development_lines"]
    for key, valid in FILE_STAGES:
        prefix.append(f'({valid})')
        projections.append(f"count_if({' AND '.join(prefix)}) AS {key}")
    counts = records(db, f"""WITH o AS (
        SELECT source_id,accession,count(*) n_owner,count(owner_cik) n_attributed FROM owners GROUP BY 1,2
      ), base AS (
        SELECT t.*,f.form,f.filing_date,f.plan_10b5_1,o.n_owner,o.n_attributed
        FROM historical_filings f JOIN transactions t USING(source_id,accession)
        LEFT JOIN o USING(source_id,accession)
        WHERE f.filing_date>=? AND f.filing_date<? AND f.form IN ('4','4/A')
      )
      SELECT {','.join(projections)} FROM base
    """, [START, LOCK])[0]
    all_lines = db.execute("""SELECT count(*) FROM transactions JOIN sources USING(source_id) WHERE kind='archive'""").fetchone()[0]
    last = all_lines
    waterfall = [{'stage': 'all_archive_lines_including_warmup_and_operation', 'remaining': last, 'excluded_at_this_stage': 0}]
    for stage, value in counts.items():
        waterfall.append({'stage': stage, 'remaining': value, 'excluded_at_this_stage': last-value})
        last = value
    return waterfall


def structured_history(db):
    lines = records(db, OWNERSHIP_FIELDS, ['2013-01-01'])
    count_before_years = sum(r['classification']=='verified_open_market_purchase' and r['transaction_date']>=START
                             for r in lines)
    corrections = records(db, """SELECT DISTINCT f.issuer_cik cik,o.owner_cik,t.economic_fingerprint,
                                                f.available_at,f.filing_date,f.original_submission_date
       FROM historical_filings f JOIN owners o USING(source_id,accession) JOIN transactions t USING(source_id,accession)
       WHERE f.form='4/A' AND f.filing_date>=? AND t.transaction_code='P' AND NOT t.derivative
         AND o.owner_cik IS NOT NULL""", [START])
    by_owner = defaultdict(list)
    by_fp = defaultdict(list)
    for r in corrections:
        by_owner[r['cik'], r['owner_cik']].append(r)
        by_fp[r['cik'], r['owner_cik'], r['economic_fingerprint']].append(r)
    seen = set()
    histories = defaultdict(list)
    purchases = []
    removed = Counter()
    for r in lines:
        owner = r['cik'], r['owner_cik']
        key = (*owner, r['economic_fingerprint'])
        include = r['classification']=='verified_open_market_purchase' and r['transaction_date']>=START
        if key in seen:
            if include:
                removed['later_duplicate_purchase_fingerprint'] += 1
            continue
        seen.add(key)
        ambiguity = any(a['available_at'] <= r['available_at'] for a in by_fp[key])
        histories[owner].append({'date': r['transaction_date'], 'available_at': r['available_at'], 'ambiguous': ambiguity})
        if include:
            if ambiguity:
                removed['already_visible_matching_amendment'] += 1
            else:
                purchases.append(r)
    if count_before_years - sum(removed.values()) != len(purchases):
        raise ValueError('Structured purchase waterfall does not reconcile')
    return histories, purchases, by_owner, count_before_years, dict(removed)


def original_records(app, db):
    reports = app.data_dir/'reports'
    load = lambda n: json.loads((reports/n).read_bytes())
    capture = load('phase19/capture.json')
    evidence = {}
    for r in load('phase4b/source_review.json')['cases']:
        if r.get('archive_file') and r.get('sha256'):
            evidence[r['accession']] = (r['issuer_cik'], Path(r['archive_file']), r['sha256'], r['url'])
    for r in capture['rows']:
        if 'ownership_bundle' in r['families'] and r['status']=='observed':
            h = r['source']['sha256']
            evidence[r['accession']] = (r['cik'], reports/'phase19/payloads'/f'{h}.gz', h, r['url'])
    for cik, accession, name, digest, url in db.execute("""SELECT f.issuer_cik,f.accession,s.file_path,s.sha256,s.source_url
        FROM filings f JOIN sources s USING(source_id)
        WHERE s.kind='historical_original' AND f.filing_date BETWEEN ? AND ?""", [START, LOCK]).fetchall():
        evidence.setdefault(accession, (cik, Path(name), digest, url))
    return evidence


def classification_for_original(filing, owners, tx):
    if any(re.search(pattern, tx['evidence']) for pattern in (PRIVATE, FINANCING, COMPENSATION, NEGATED_OPEN)):
        return 'ambiguous_purchase'
    label = 'verified_open_market_purchase' if tx['refs'] and re.search(OPEN, tx['evidence']) else 'ambiguous_purchase'
    return qualification(filing, owners, tx, label)


def administrative_date(filing, raw, bulk_days):
    """A cross-matched filed-as-of day remains administrative evidence."""
    accepted = filing['acceptance_at']
    official_accession = header_value(raw.decode('utf8', errors='replace'), 'ACCESSION NUMBER')
    if (official_accession==filing['accession'] and bulk_days=={filing['filing_date']} and accepted
            and accepted.astimezone(NY).date() <= filing['filing_date']):
        return filing['filing_date']
    return None


def inspect_originals(app, db, corrections):
    refs = original_records(app, db)
    old = json.loads((app.data_dir/'reports/phase19/reconstructed-events.json').read_bytes())
    frozen = {r['accession'] for r in old if r['family']=='insider' and r['status']=='source_verified' and r['positive']}
    rejected_p23 = '0001104659-22-072979'
    frozen.discard(rejected_p23)
    public_rows = records(db, """SELECT DISTINCT f.accession,f.issuer_cik,f.dissemination_at
        FROM filings f JOIN sources s USING(source_id)
        WHERE f.filing_date>=? AND f.filing_date<? AND f.dissemination_at IS NOT NULL
          AND f.dissemination_at<TIMESTAMPTZ '2023-01-01 00:00:00+00'
          AND s.kind<>'archive'""", [START, LOCK])
    # Historical master-index evidence is not fabricated from an archival submission header.
    # The retained index collector writes discoveries with an actual observation clock and a receipt digest.
    observed_indices = records(db, """SELECT accession,first_discovered_at,discovery_sha256 FROM shadow_discoveries
        WHERE discovery_kind='prior_master_reconciliation'
          AND first_discovered_at>=? AND first_discovered_at<?
    """, [START, LOCK])
    public = defaultdict(list)
    for r in public_rows:
        public[r['accession']].append((r['issuer_cik'], r['dissemination_at'].astimezone(NY).date(), 'recorded_public_dissemination'))
    for r in observed_indices:
        if r['discovery_sha256']:
            # Stamp the observed index date, not the underlying transaction date or an assumed earlier filing date.
            public[r['accession']].append((None, r['first_discovered_at'].astimezone(NY).date(), 'observed_public_master_index'))
    filing_days = defaultdict(set)
    for r in records(db, """SELECT accession,issuer_cik,filing_date FROM historical_filings
             WHERE accession IN (SELECT unnest(?::VARCHAR[])) AND form='4'""", [list(refs)]):
        filing_days[r['issuer_cik'], r['accession']].add(r['filing_date'])
    audit = Counter()
    candidates = []
    prior_positive_exclusions = {}
    for accession, (cik, path, digest, url) in sorted(refs.items()):
        with gzip.open(path,'rb') as stream:
            raw = stream.read(4*1024**2+1)
        if sha256(raw).hexdigest()!=digest:
            raise ValueError('An original insider digest does not match')
        filing, owners, _, transactions = parse_original(raw, accession)
        if filing['issuer_cik']!=cik or not START <= filing['filing_date'] < LOCK:
            audit['original_identity_outside_registered_scope']+=1
            continue
        rows = []
        reasons = Counter()
        for tx in transactions:
            issue = classification_for_original(filing, owners, tx)
            if issue=='verified_direct_open_market' and (tx['transaction_date']>filing['filing_date'] or not tx['refs']):
                issue = 'unreconciled_transaction_date_or_link'
            audit['original_line:'+issue] += 1
            reasons[issue] += 1
            if issue=='verified_direct_open_market':
                rows.append(tx)
        if accession==rejected_p23 and (rows or not any(trading_plan_disclosed(filing, tx) for tx in transactions)):
            raise ValueError('The corrected CytoSorbents Rule 10b5-1 case did not reproduce')
        if not rows:
            if accession in frozen:
                prior_positive_exclusions[accession] = {'original_line_dispositions':dict(reasons),
                    'reported_titles':[t['security_title'] for t in transactions], 'url':url}
            audit['filings_without_eligible_original_transaction'] +=1
            continue
        owner = owners[0]
        administrative = administrative_date(filing, raw, filing_days[cik, accession])
        dates = {day for matched, day, basis in public[accession] if matched in (cik, None) and day>=filing['filing_date']}
        visible = next(iter(dates)) if len(dates)==1 else None
        known_amendments = [a for a in corrections[cik,owner[0]] if a['original_submission_date']==filing['filing_date']]
        currency = [bool(USD.search(t['evidence'])) and not FOREIGN.search(t['evidence']) for t in rows]
        plan = 'affirmatively_unchecked_original_field' if filing['plan_10b5_1'] is False else 'unknown_checkbox_no_positive_text'
        candidates.append({
            'event_id': f'{cik}:{accession}', 'cik':cik,'accession':accession,'ticker':filing['ticker'],
            'form_symbol':filing['ticker'],'administrative_date':administrative,'publication_date':visible,
            'publication_basis':sorted({basis for matched, day, basis in public[accession] if day==visible and matched in (None,cik)}),
            'accepted_at':filing['acceptance_at'],'original_official_filing_date':filing['filing_date'],
            'owner_cik':owner[0], 'officer':bool(owner[6]),'director':bool(owner[5]),'ten_percent_owner':bool(owner[7]),
            'senior_executive':bool(owner[6] and senior_officer(owner[3])),'officer_title':owner[3],
            'original_qualifying_transaction_count':len(rows),'plan_status':plan,
            'economic_purchase_fingerprints':sorted({
                f"{t['transaction_date']}:{t['security_title'].strip().lower()}:{t['shares'].normalize()}:{t['price'].normalize()}"
                for t in rows}),
            'reported_numeric_purchase_value':str(sum(t['value'] for t in rows)),
            'explicit_USD_transaction_lines':sum(currency),
            'verified_USD_purchase_value':str(sum(t['value'] for t in rows)) if all(currency) else None,
            'prior_reported_direct_holding_supported_on_any_line':any(t['shares_before_inferred'] and t['shares_before_inferred']>0 for t in rows),
            'max_line_purchase_to_reported_prior_direct_holding':max(
                (float(t['shares']/t['shares_before_inferred'])
                 for t in rows if t['shares_before_inferred'] and t['shares_before_inferred']>0),default=None),
            'known_matching_amendment_dates':sorted({a['filing_date'] for a in known_amendments}),
            'already_positive_under_phase19_corrected':accession in frozen,
            'source_url':url, 'source_sha256':digest,
        })
    return candidates, {'retained_original_accessions_read':len(refs),
                        'original_Edgar_qualified_filing_candidates':len(candidates),
                        'corrected_phase19_positive_accessions_local':len(frozen & set(refs)),
                        'corroborated_administrative_date_candidates':sum(r['administrative_date'] is not None for r in candidates),
                        'verified_independent_public_date_candidates':sum(r['publication_date'] is not None for r in candidates),
                        'new_public_timing_records_from_ledger':len(public_rows),
                        'observed_historical_public_index_rows':len(observed_indices),
                        'cytosorbents_trading_plan_exclusion_reproduced':rejected_p23 in refs,
                        'prior_positive_excluded_by_separate_stricter_source_rule':prior_positive_exclusions,
                        'exact_line_and_source_dispositions':dict(audit)}


def audit_ownership(app):
    file = app.data_dir/'event_intelligence/insider.duckdb'
    with duckdb.connect(str(file),read_only=True,config={'threads':1,'memory_limit':'512MiB','max_temp_directory_size':'512MiB'}) as db:
        db.execute("SET TimeZone='UTC'")
        waterfall = line_waterfall(db)
        history, purchases, amendments, warm, exclude = structured_history(db)
        candidates, evidence = inspect_originals(app, db, amendments)
        db.register('p25h_linked_purchases', pa.Table.from_pylist([
            {k:r[k] for k in ('accession','economic_fingerprint')} for r in purchases]))
        linked = records(db, """SELECT t.accession,t.economic_fingerprint,t.source_row,f.plan_10b5_1,f.remarks,
                     string_agg(n.content,' ' ORDER BY n.footnote_id) AS evidence
           FROM p25h_linked_purchases p JOIN historical_filings f USING(accession)
           JOIN transactions t USING(source_id,accession,economic_fingerprint)
           LEFT JOIN footnotes n ON t.source_id=n.source_id AND t.accession=n.accession
                                 AND list_contains(t.evidence_footnote_ids,n.footnote_id)
           GROUP BY 1,2,3,4,5 ORDER BY 1,2,3
        """, [])
        plan_flags={(r['accession'],r['economic_fingerprint']) for r in linked if trading_plan_disclosed(r,r)}
        known_usd={(r['accession'],r['economic_fingerprint']) for r in linked if
                   USD.search(r['evidence'] or '') and not FOREIGN.search(r['evidence'] or '')}
    return waterfall, history, purchases, candidates, {
        'phase23_purchase_rows_before_seen_or_amendment_screen':warm,'phase23_as_of_dedup_exclusions':exclude,
        'phase23_eligible_purchase_proxy_lines_reproduced':len(purchases),
        'structured_lines_with_textual_plan_evidence_before_new_date_test':len(plan_flags),
        'linked_structured_lines_with_explicit_usd':len(known_usd), **evidence}
