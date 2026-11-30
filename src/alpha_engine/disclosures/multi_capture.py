"""Find recent SEC filings and hydrate a bounded multi-catalyst evidence sample."""
from collections import Counter
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from time import perf_counter
import json
import re

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.insider.rules import NY
from alpha_engine.insider.shadow import previous_sec_date, retain

from alpha_engine.insider.text_compare import FilingParser

from .agreements import bundle, checked
from .capture import BODY_LIMIT, FORMS, cover_url, index_rows, official_index, open_space, supplemental_links
from .catalyst_metrics import guidance_prose, operation_figures, operating_totals, outlook_figures, paired_guidance_table

PERIODIC = {'10-Q', '10-K'}
DISCOVERY_FORMS = FORMS | PERIODIC | {'4', '4/A'}
FUNDAMENTAL_ITEMS = re.compile(r'\b(?:2\.02|7\.01|8\.01)\b')
AGREEMENT_ITEM = re.compile(r'\b1\.01\b')
TRANSFER_CAP = 96_000_000


def original_coverage(archive, ownership, issuer_status):
    """Account for each accession once without treating unknown originals as exclusions."""
    statuses = {}
    by_accession = archive.get('issuer_collection', {})
    for item in archive['index_files']:
        accession = item['accession']
        if item['form'] in {'4', '4/A'}:
            status = ownership.get(accession, 'ownership_original_missing')
        else:
            status = issuer_status.get(accession, by_accession.get(accession, 'issuer_original_missing'))
        statuses[accession] = {'form': item['form'], 'status': status}
    counts = Counter(r['status'] for r in statuses.values())
    examined = sum(counts.get(k, 0) for k in ('issuer_examined','ownership_examined'))
    return {'by_accession': statuses, 'counts': dict(counts),
            'outside_detector_forms': archive.get('outside_detector_forms'),
            'complete': examined == len(statuses) and bool(archive.get('indexes'))
                and all(r.get('source') for r in archive['indexes'])}


def days_before(now, days):
    day = now.astimezone(NY).date()
    dates = []
    for _ in range(days):
        day = previous_sec_date(day)
        dates.append(day)
    return dates


def latest_legacy(root):
    indexes, documents = {}, {}
    for p in sorted(root.glob('capture-*.json')):
        receipt = json.loads(p.read_text())
        indexes.update({x['source']['url']: x['source'] for x in receipt['indexes'] if x.get('source')})
        documents.update({(r['cik'], r['accession']): r for r in receipt['rows'] if r['sources']})
    return indexes, documents


def acquire(settings, root, *, days=5, limit=44, mode='demonstration', network=True, retained_master=False):
    if not 1 <= days <= 5 or not 0 <= limit <= 60 or mode not in {'demonstration', 'prospective'}:
        raise ValueError('Use at most five SEC dates and 60 new document attempts')
    open_space(root)
    start = perf_counter()
    now = datetime.now(UTC)
    dates = days_before(now, days)
    phase14 = root.parent/'phase14'
    old_index, old_docs = latest_legacy(phase14)
    payloads = root/'payloads'
    payloads.mkdir(exist_ok=True, mode=0o700)
    receipts = root/'receipts'
    receipts.mkdir(exist_ok=True, mode=0o700)
    budget = RequestBudget(min(2, settings.sec_requests_per_second), 130)
    client = HttpClient('sec', sec_contact('.env'), HttpSettings(timeout=14, attempts=1), budget,
                        DiskCache(payloads, 0, budget), max_bytes=BODY_LIMIT) if network else None
    errors = Counter()

    def retrieve(url):
        path = receipts/(sha256(url.encode()).hexdigest()+'.json')
        if path.exists():
            src = json.loads(path.read_text())
            return checked(root, src), src
        if url in old_index:
            return checked(phase14, old_index[url]), {**old_index[url], 'archive': 'phase14'}
        if client is None:
            raise ProviderError('offline_source_unavailable', 'Source unavailable in local cache')
        if budget.counters.download_bytes+BODY_LIMIT+1 > TRANSFER_CAP:
            raise ProviderError('phase_transfer_ceiling', 'Phase SEC transfer budget reached', stop=True)
        raw, observed = client.get(url)
        retain(payloads, raw, observed.payload_sha256)
        src = {'url': url, 'bytes': len(raw), 'sha256': observed.payload_sha256, 'observed_at': observed.retrieved_at}
        save_json(path, src)
        return raw.decode('utf-8', errors='replace'), src

    found, outside, indexes, stop = {}, {}, [], None
    for day in dates:
        try:
            url=official_index(day)
            shadow=None
            if retained_master and url not in old_index and not (receipts/(sha256(url.encode()).hexdigest()+'.json')).exists():
                from .daily_operations import shadow_index, shadow_index_body
                shadow=shadow_index(settings.data_dir,day,now)
            if shadow:
                body,src=shadow_index_body(settings.data_dir,shadow),shadow
            else:
                body,src=retrieve(url)
            all_rows = index_rows(body, day, None) if retained_master else index_rows(body, day, DISCOVERY_FORMS)
            rows = [r for r in all_rows if r['form'] in DISCOVERY_FORMS]
            outside.update({r['accession']:r['form'] for r in all_rows if r['form'] not in DISCOVERY_FORMS})
            indexes.append({'day': day, 'counts': dict(Counter(r['form'] for r in rows)), 'source': src})
            found.update({(r['cik'], r['accession']): r for r in rows})
        except ProviderError as exc:
            errors[exc.code] += 1
            indexes.append({'day': day, 'status': exc.code})
            if exc.stop:
                stop = exc.code
                break
    candidates = {k: r for k, r in found.items() if r['form'] in FORMS | PERIODIC}
    hydrated = {}
    issuer_collection = {}
    with Store(settings.data_dir, settings.batch_size, resources=settings.storage, read_only=True) as db:
        items = {(c, a): i or '' for c, a, i in db.db.execute('''SELECT cik,accession,items FROM filings
           WHERE provider='sec' AND accession IN (SELECT unnest(?::VARCHAR[])) AND retrieved_at<=?''',
           [[r['accession'] for r in candidates.values()], now]).fetchall()}
    for key, row in candidates.items():
        row['local_metadata_items'] = items.get(key)
        row['sample_stratum'] = 'multi_catalyst'
        if key in old_docs:
            hydrated[key] = {**row, 'archive': 'phase14', 'sources': old_docs[key]['sources'], 'status': 'reused_original'}
    # Spread targeted Item 2.02 and commercial work across dates. Reserve space for untagged filings on new dates.
    pools = []
    for day in dates:
        remaining = [r for k, r in candidates.items() if date.fromisoformat(r['filed'])==day and k not in hydrated]
        hashed = sorted(remaining, key=lambda r: sha256(f"phase15/{r['accession']}".encode()).digest())
        preferred = [r for r in hashed if FUNDAMENTAL_ITEMS.search(r['local_metadata_items'] or '')]
        priority = [r for r in preferred if '2.02' in r['local_metadata_items']]
        agreements = [r for r in hashed if AGREEMENT_ITEM.search(r['local_metadata_items'] or '') and r not in preferred]
        remainder = [r for r in hashed if r not in preferred and r not in agreements and r['form'] in FORMS]
        periodic = [r for r in hashed if r['form'] in PERIODIC]
        ordered = priority[:7]+agreements[:2]+remainder[:4]+[r for r in preferred if r not in priority][:3]+periodic[:1]
        if retained_master:
            included = {r['accession'] for r in ordered}
            for row in priority+agreements+preferred+periodic+remainder:
                if row['accession'] not in included:
                    ordered.append(row)
                    included.add(row['accession'])
        pools.append(ordered)
    ordered = [pool[i] for i in range(max(map(len, pools), default=0)) for pool in pools if i<len(pool)]
    missing = []

    def read_row(row):
        nonlocal stop
        url = row['submission_url']
        refs = []
        failures = []
        try:
            if cached(url) and not cached(url, cover=False):
                raise ProviderError('payload_too_large', 'Use the cached index')
            _, src = retrieve(url)
            refs = [{**src, 'kind': 'submission'}]
        except ProviderError as exc:
            if exc.code=='payload_too_large':
                try:
                    cover = cover_url(url)
                    html, src = retrieve(cover)
                    refs.append({**src, 'kind': 'filing_index'})
                    preferred = 'EX-10' if AGREEMENT_ITEM.search(row['local_metadata_items'] or '') else 'EX-99'
                    for kind, name, link in supplemental_links(cover, html.encode(), primary_forms=FORMS | PERIODIC, preferred_exhibit=preferred):
                        try:
                            _, src = retrieve(link)
                            refs.append({**src, 'kind': kind, 'name': name})
                        except ProviderError as inner:
                            errors[inner.code] += 1
                            failures.append(inner.code)
                            if inner.stop:
                                stop = inner.code
                                break
                except ProviderError as inner:
                    errors[inner.code] += 1
                    failures.append(inner.code)
                    if inner.stop:
                        stop = inner.code
            else:
                errors[exc.code] += 1
                failures.append(exc.code)
                if exc.stop:
                    stop = exc.code
        return {**row, 'archive': 'phase15', 'sources': refs, 'source_errors': failures,
                'status': 'captured' if refs else 'original_unavailable'}

    def cached(url, cover=True):
        choices = [url, cover_url(url)] if cover else [url]
        return any((receipts/(sha256(u.encode()).hexdigest()+'.json')).exists() for u in choices)

    if retained_master:
        existing=[r for r in candidates.values() if cached(r['submission_url'])]
        ordered=existing+[r for r in ordered if r not in existing]

    for row in ordered:
        key = row['cik'], row['accession']
        has_cache = cached(row['submission_url'])
        if key in hydrated:
            continue
        if not has_cache:
            if stop or not network or len(missing)>=limit:
                issuer_collection[row['accession']]=('deferred_after_provider_stop' if stop else
                    'issuer_original_missing_local_only' if not network else 'deferred_document_budget')
                continue
            missing.append(key)
        hydrated[key] = read_row(row)
        if hydrated[key]['source_errors']:
            issuer_collection[row['accession']]='issuer_collection_failed'

    incremental,deferred=[],0
    if retained_master:
        from .continuous_discovery import pending_handoff, postclose_handoff
        incremental,deferred=pending_handoff(settings.data_dir,now)
        if not postclose_handoff(now):
            indexed={a for _,a in found}
            held=[r for r in incremental if r['accession'] in indexed]
            deferred+=len(incremental)-len(held)
            incremental=held
    # One already-published comparison filing per targeted issuer. The period and basis must still match in the detector.
    baseline = []
    targeted = set()
    ops_targeted = set()
    if not stop:
        with Store(settings.data_dir, settings.batch_size, resources=settings.storage, read_only=True) as db:
            comparisons={**{(r['cik'],r['accession']):r for r in incremental if r.get('sources')},**hydrated}
            for row in comparisons.values():
                cik = row['cik']
                if stop or (cik in targeted and cik in ops_targeted) or not row['sources'] or row['form'] not in FORMS:
                    continue
                archive = root.parent/row['archive']
                _, exhibits, _, accepted, _ = bundle(row, archive, prefer_earnings=True)
                if not accepted:
                    continue
                purposes = set()
                for exhibit in exhibits:
                    if not exhibit['document_type'].startswith('EX-99'):
                        continue
                    blocks = FilingParser(exhibit['text']).blocks
                    figures, locators = outlook_figures(exhibit, blocks)
                    if figures and locators and not (guidance_prose(exhibit, blocks) or paired_guidance_table(exhibit, blocks)):
                        purposes.add('guidance')
                    if any(x['previous'] is not None and x['reported_growth']>=.15 for x in operation_figures(exhibit,blocks)+operating_totals(exhibit,blocks)):
                        purposes.add('operations')
                for purpose in sorted(purposes):
                    population = targeted if purpose=='guidance' else ops_targeted
                    if cik in population or len(population)>=(7 if purpose=='guidance' else 4) or stop:
                        continue
                    older,newer = (150,0) if purpose=='guidance' else (400,330)
                    prior = db.query('''SELECT accession,filed_date,document_url FROM filings WHERE provider='sec' AND cik=?
                  AND accession<>? AND acceptance_at<? AND acceptance_at>=? AND retrieved_at<=? AND form='8-K'
                  AND regexp_matches(coalesce(items,''),'(^|[^0-9])2[.]02([^0-9]|$)') ORDER BY acceptance_at DESC LIMIT 1''',
                      [cik,row['accession'],accepted-timedelta(days=newer),accepted-timedelta(days=older),now])
                    if not prior:
                        continue
                    p = prior[0]
                    population.add(cik)
                    key = cik,p['accession']
                    if key in hydrated:
                        baseline.append({**hydrated[key],'baseline_purpose':purpose}); continue
                    if not p['document_url'] or not p['document_url'].startswith('https://www.sec.gov/Archives/edgar/data/'):
                        continue
                    url = p['document_url'].rsplit('/', 1)[0]+f"/{p['accession']}.txt"
                    if not network and not cached(url):
                        continue
                    baseline.append({**read_row({'cik':cik,'name':row['name'],'form':'8-K','filed':p['filed_date'].isoformat(),
                                              'accession':p['accession'],'local_metadata_items':'2.02',
                                              'sample_stratum':'known_earlier_issuer_earnings','submission_url':url}), 'baseline_purpose':purpose})
    receipt = {'mode': mode, 'started_at': now, 'finished_at': datetime.now(UTC), 'indexes': indexes,
               'forms': dict(Counter(r['form'] for r in found.values())), 'index_entry_count': len(found),
               'unique_index_accessions': len({r[1] for r in found}), 'index_files': list(found.values()),
               'rows': list(hydrated.values()), 'baseline_rows': baseline, 'attempted_new_documents': len(missing), 'errors': dict(errors),
               'stop_reason': stop, 'http': asdict(budget.counters), 'runtime_s': round(perf_counter()-start, 3),
               'peak_rss_bytes': peak_rss_bytes()}
    if retained_master:
        receipt.update(issuer_collection=issuer_collection,
                       incremental=incremental,incremental_deferred=deferred,
                       outside_detector_forms=dict(Counter(v for k,v in outside.items() if k not in {a for _,a in found})))
    path = root/f"capture-{now:%Y%m%dT%H%M%S%fZ}.json"
    save_json(path, receipt)
    return path
