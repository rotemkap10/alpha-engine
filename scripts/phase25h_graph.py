"""Measure wider filing metadata support on the sealed, dated Phase 11 graph only."""
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import date
import json

import pyarrow.parquet as pq

from alpha_engine.data.storage import Store
from alpha_engine.insider.rules import NY
from phase11b_coverage import source_receipts
from phase24_formation import exact_seconds, quarter

LOCK = date(2023, 1, 1)


def measure_graph(app):
    original, verification = source_receipts()
    root = app.data_dir/'reports'
    prior = json.loads((root/'phase11b/coverage.json').read_bytes())
    graph = pq.read_table(root/'phase11/b_graph.parquet', columns=[
        'snapshot','cik','peer_cik','source_accession','peer_accession',
    ]).to_pylist()
    windows = defaultdict(lambda: defaultdict(set))
    for r in graph:
        windows[r['snapshot']][r['peer_cik']].add(r['cik'])
    dates = sorted(windows)
    if dates[-1]>=LOCK:
        raise ValueError('Unexpected held-out graph snapshot')
    peer_issuers = {r['peer_cik'] for r in graph}
    with Store(app.data_dir, app.batch_size, resources=app.storage, read_only=True) as db:
        earnings = db.query("""SELECT cik,accession,acceptance_at,acceptance_raw
            FROM filings WHERE provider='sec' AND form='8-K'
              AND filed_date>=DATE '2020-01-01' AND filed_date<DATE '2023-01-01'
              AND cik IN (SELECT unnest(?::BIGINT[]))
              AND regexp_matches(items,'(^|[^0-9])2[.]02([^0-9]|$)')
            ORDER BY acceptance_at,accession
        """, [sorted(peer_issuers)])
    hits = Counter()
    years = Counter()
    focal_links = 0
    per_accession = {}
    focal = set()
    for row in earnings:
        if not exact_seconds(row):
            continue
        at = row['acceptance_at'].astimezone(NY).date()
        if at >= LOCK:
            continue
        i = bisect_left(dates, at)-1
        if i<0:
            continue
        neighbors = windows[dates[i]][row['cik']]
        if neighbors:
            hits[quarter(at)]+=1
            years[at.year]+=1
            focal_links+=len(neighbors)
            focal.update(neighbors)
            per_accession[row['accession']]=len(neighbors)
    verified_pairs = set()
    for r in json.loads((root/'phase19/reconstructed-events.json').read_bytes()):
        # A source-supported positive dealing requires a documented pair, not a common SIC or an exhibit reference.
        if r['family']=='commercial' and r['status']=='source_verified' and r['positive']:
            verified_pairs.add(r['id'])
    return {
        'prior_original_remains_failed':not original['gate_passed'],'prior_revised_gate_passed':prior['gate_passed'],
        'prior_revised_gate':prior['revised_gate'],'prior_trigger_rows':prior['mature']['triggers'],
        'prior_graph_receipt_verification':verification,'frozen_graph_rows':len(graph),'snapshot_count':len(dates),
        'snapshot_first':dates[0],'snapshot_last':dates[-1],'distinct_graph_peers':len(peer_issuers),
        'distinct_graph_focals':len({r['cik'] for r in graph}),
        'distinct_focal_to_peer_pairs':len({(r['cik'],r['peer_cik']) for r in graph}),
        'graph_annual_source_accessions':len({r[key] for r in graph for key in ('source_accession','peer_accession')}),
        'exact_clock_source_event_accessions_on_strictly_earlier_snapshot':len(per_accession),
        'source_accessions_by_quarter':dict(hits),'source_accessions_by_year':dict(years),
        'focal_issuers_with_metadata_neighbors':len(focal),'focal_to_source_event_links_before_other_screens':focal_links,
        'largest_number_of_focals_sharing_one_source_event':max(per_accession.values(),default=0),
        'phase19_verified_positive_commercial_relationship_records':len(verified_pairs),
        'new_network_blocker_resolved':False,'future_realized_filing_exclusion_used':False,
        'scope':'Metadata reach only. No new response screens, new edges, economic causality or matched controls.',
        'forward_returns_read':0,'short_volume_rows_read':0,'network_model_fits':0,
    }
