from datetime import UTC, date, datetime, timedelta
import gzip
from hashlib import sha256
import json

import duckdb
import exchange_calendars
import pytest

from alpha_engine.data.normalization import as_of
from alpha_engine.disclosures.agreements import amounts, analyze, classify, item_section
from alpha_engine.disclosures.capture import select_rows
from alpha_engine.disclosures.context import paper_windows
from alpha_engine.disclosures.journal import Journal, digest
from alpha_engine.disclosures.semantic import Budget, build_packet, import_response, prepare
from alpha_engine.disclosures.workflow import materiality, matured, record_decision, score_candidate, settle


def test_section_skips_linked_toc_and_other_items():
    html = '<p><a href="#body">Item 1.01 Agreement</a></p><p id="body">Item 1.01</p>'
    html += '<p>We executed a distribution agreement with a customer.</p><p>Item 2.01 Acquisition</p>'
    html += '<p>Outside the agreement, the buyer also signed a merger agreement.</p>'
    assert [x.text for x in item_section(html)] == ['We executed a distribution agreement with a customer.']


@pytest.mark.parametrize(('text', 'expected'), [
    ('The firm entered a Commercial Supply Agreement with ABC. It automatically renews.', 'commercial_candidate'),
    ('It signed a non-binding term sheet for a customer contract.', 'rejected'),
    ('The amended At-the-Market Sales Agreement permits it to issue and sell shares.', 'rejected'),
    ('The issuer entered into a Share Purchase Agreement to sell a division.', 'rejected'),
    ('The company has not entered into a binding power offtake agreement.', 'rejected'),
])
def test_scope_of_agreements(text, expected):
    assert classify([text])[0] == expected


def test_currency_and_multiyear_comparison_labels():
    evidence = [{'id': 'E1', 'text': 'Minimum payment US$12 million per year. Total contract value USD 48 million. Up to $60 million.'}]
    figures = amounts(evidence)
    assert [(p['amount'], p['kind'], p['currency']) for p in figures] == [
        ('12000000', 'guaranteed_minimum', 'USD'), ('48000000', 'stated_total', 'USD'), ('60000000', 'maximum_potential', 'dollar_currency_unspecified')]
    context = materiality(figures, {'usd': {'ttm_revenue': 24_000_000}}, 'issuer_buys_or_procures')
    assert context['comparisons'][1]['contract_amount_to_historical_ttm_revenue'] == 2
    assert context['comparison_basis'] == 'commitment scale only, issuer is purchaser'
    assert amounts([{'id': 'E2', 'text': 'The aggregate purchase price was $600,000.'}])[0]['currency'] == 'dollar_currency_unspecified'


def test_capture_selects_known_item_and_controls_within_daily_bound():
    rows = [{'filed': date(2026, 11, i), 'cik': n, 'accession': f'acc{n}'} for i in (23, 24) for n in range(1, 11)]
    known = {(r['cik'], r['accession']): '1.01,9.01' for r in rows if r['cik'] <= 4}
    sample = select_rows(rows, known, 8)
    assert sample == select_rows(list(reversed(rows)), known, 8)
    assert len(sample) == 8
    assert sum(r['sample_stratum'] == 'locally_tagged_item_1_01' for r in sample) == 6


def example_bundle(root, accession):
    content = '''<SEC-HEADER>
<ACCEPTANCE-DATETIME>20261124160223
ACCESSION NUMBER: %s
CONFORMED SUBMISSION TYPE: 8-K
ITEM INFORMATION: Entry into a Material Definitive Agreement
</SEC-HEADER>
<DOCUMENT>
<TYPE>8-K
<FILENAME>main.htm
<TEXT><p>Item 1.01</p><p>On November 24 the company entered into a supply agreement with Counterparty.</p>
<p>The company has agreed to purchase a minimum quantity per year for an initial term of eight years.</p></TEXT>
</DOCUMENT>''' % accession
    url = f'https://www.sec.gov/Archives/edgar/data/1/{accession.replace("-", "")}/{accession}.txt'
    raw = content.encode()
    key = sha256(raw).hexdigest()
    (root / 'payloads').mkdir(exist_ok=True)
    (root / 'payloads' / (key + '.gz')).write_bytes(gzip.compress(raw))
    return {'cik': 1, 'name': 'Example', 'accession': accession, 'form': '8-K', 'filed': '20261124', 'sample_stratum': 'fixture',
            'submission_url': url, 'sources': [{'kind': 'submission', 'sha256': key, 'url': url, 'bytes': len(raw),
                                                'observed_at': '2026-11-25T02:00:00+00:00'}]}


def test_retained_source_trace_and_same_issuer_duplicate(tmp_path):
    one = analyze(example_bundle(tmp_path, '0000000001-26-000001'), tmp_path)
    assert one['agreement_direction']['status'] == 'issuer_buys_or_procures'
    assert one['terms']['duration']['evidence'] == ['S2']
    assert one['item_1_01'] and one['native_item_tag']
    one['event_id'] = '1:first'
    ctx = type('Context', (), {'cutoff': datetime(2026, 11, 26, tzinfo=UTC)})()
    two = score_candidate(example_bundle(tmp_path, '0000000001-26-000002'), tmp_path, ctx, [one], 'demonstration', None)
    assert two['duplicates_event_id'] == one['event_id']
    assert two['research_decision'] == 'rejected'
    assert two['evidence'][0]['url'].endswith('/main.htm')


def test_journal_detects_changed_entry_and_truncated_tail(tmp_path):
    with Journal(tmp_path) as journal:
        assert journal.append([('candidate', 'one', {'review': 'abstain'}), ('candidate', 'two', {'review': 'reject'})]) == 2
        assert journal.append([('candidate', 'two', {'review': 'recommend'})]) == 0
    path = tmp_path / 'journal.jsonl'
    original = path.read_text()
    path.write_text(original.replace('abstain', 'changed'))
    with pytest.raises(ValueError, match='changed'):
        with Journal(tmp_path):
            pass
    path.write_text(original.splitlines()[0] + '\n')
    with pytest.raises(ValueError, match='shorter'):
        with Journal(tmp_path):
            pass


def candidate(mode='demonstration', event='1:example'):
    now = datetime.now(UTC) - timedelta(minutes=5)
    mkt = dict(price_vendor='alpaca', latest_session='2026-11-25', latest_source_sha256='1'*64, latest_close=10,
               median_20_session_dollar_volume=4_000_000, market_cap_preference='unknown', recent_returns={},
               pre_acceptance_5_session=None, first_full_session_after_acceptance_reaction=None, reaction_clock='sec acceptance proxy')
    return dict(event_id=event, form='8-K', cik=1, issuer='Example', accession='example', discovery_at=now,
                information_cutoff=now, acceptance_at=now, first_local_observation=now, mode=mode,
                identity={'ticker': 'TEST', 'security_id': 'sid'}, research_decision='shortlisted', market_context=mkt,
                financial_context={'status': 'unknown'}, amounts=[], source_receipts=[{'sha256': '1'*64}],
                evidence=[{'id': 'S1', 'url': 'https://www.sec.gov/example', 'document_type': '8-K', 'text': 'Signed supplier agreement.'}])


def test_packet_budget_cache_and_manual_import(tmp_path):
    one = candidate()
    with Journal(tmp_path) as journal:
        journal.append([('candidate', 'first', one), ('candidate', 'second', candidate(event='1:second'))])
    budget = Budget(events_per_day=1)
    first = prepare(tmp_path, one['event_id'], budget)
    assert prepare(tmp_path, one['event_id'], budget)['key'] == first['key']
    with pytest.raises(ValueError, match='daily or monthly'):
        prepare(tmp_path, '1:second', budget)
    packet = json.loads(open(first['record_path']).read())['packet']
    result = packet['response_template']
    result['packet_sha256'] = first['packet_sha256']
    result['what_changed'] = [{'text': 'The issuer signed a supplier agreement.', 'evidence_ids': ['INVALID']}]
    result['counter_thesis'] = [{'text': 'Revenue may remain unchanged.', 'evidence_ids': []}]
    result['assumptions_and_unknowns'] = [{'text': 'Unknown economics.', 'evidence_ids': []}]
    response_path = tmp_path / 'response.json'
    response_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match='evidence reference'):
        import_response(tmp_path, first['key'], response_path)
    result['what_changed'][0]['evidence_ids'] = ['S1']
    response_path.write_text(json.dumps(result))
    assert import_response(tmp_path, first['key'], response_path)['response_sha256'] == digest(result)
    assert import_response(tmp_path, first['key'], response_path)['response_sha256'] == digest(result)


def test_packet_keeps_amount_and_context_beyond_excerpt_prefix():
    row = candidate()
    row['amounts'] = [{'source': 'S1', 'verbatim': '$30,000,000'}]
    row['evidence'][0]['text'] += ' preceding text' * 60 + ' a capacity reservation prepayment of $30,000,000 made by the buyer.'
    quote = build_packet(row, Budget())['filing_evidence'][0]['text']
    assert 'capacity reservation prepayment of $30,000,000 made by the buyer' in quote


def test_demonstration_and_unmatured_selection_cannot_reach_price_queries(tmp_path):
    now = datetime.now(UTC)
    demo = candidate()
    eligible = candidate('prospective', '1:next')
    with Journal(tmp_path) as journal:
        journal.append([('candidate', 'demo', demo), ('candidate', 'next', eligible)])
    with pytest.raises(ValueError, match='prospective'):
        record_decision(tmp_path, demo['event_id'], 'selected', 'Demonstration', now)
    selection = record_decision(tmp_path, eligible['event_id'], 'selected', 'Freeze decision', now)
    assert matured(selection, now) == {}
    assert settle(None, tmp_path, now)['mark_rows_read'] == 0
    due = datetime.fromisoformat(selection['paper_windows']['20']['maturity_at'])
    assert set(matured(selection, due)) == {'20'}


def test_paper_entry_and_maturity_count_exchange_sessions():
    cal = exchange_calendars.get_calendar('XNYS')
    after_early_close = datetime(2026, 11, 27, 18, 1, tzinfo=UTC)
    w = paper_windows(cal, after_early_close)
    assert w['20']['entry'] == '2026-11-30'
    assert len(cal.sessions_in_range(w['20']['entry'], w['20']['exit'])) == 21
    assert len(cal.sessions_in_range(w['40']['entry'], w['40']['exit'])) == 41


def test_as_of_resolves_cutoff_eligible_local_filing_before_ranking():
    with duckdb.connect() as con:
        con.execute("""CREATE TABLE sec_normalized_v1(cik INT, accession VARCHAR, version_id INT,
          metric VARCHAR, period_kind VARCHAR, fiscal_year INT, fiscal_quarter INT,
          verified_available_at TIMESTAMPTZ, acceptance_proxy_at TIMESTAMPTZ)""")
        con.execute("""INSERT INTO sec_normalized_v1 VALUES
          (1, 'earlier', 1, 'revenue', 'quarter', 2026, 1, NULL, '2026-05-01 20:00:00+00'),
          (1, 'newer', 2, 'revenue', 'quarter', 2026, 1, NULL, '2026-06-01 20:00:00+00')""")
        con.execute("CREATE TABLE filings(cik INT, accession VARCHAR, provider VARCHAR, retrieved_at TIMESTAMPTZ)")
        con.execute("INSERT INTO filings VALUES (1, 'earlier', 'sec', '2026-05-02 12:00:00+00'), (1, 'newer', 'sec', '2026-07-02 12:00:00+00')")
        store = type('Store', (), {'query': staticmethod(lambda sql, args: con.execute(sql, args).fetchall())})()
        cutoff = datetime(2026, 6, 30, tzinfo=UTC)
        assert as_of(store, cutoff, cik=1, allow_acceptance_proxy=True)[0][1] == 'newer'
        assert as_of(store, cutoff, cik=1, allow_acceptance_proxy=True, require_local_filing_receipt=True)[0][1] == 'earlier'


def test_settlement_uses_bounded_matured_windows_once(tmp_path, monkeypatch):
    import alpha_engine.disclosures.workflow as workflow

    clock = datetime.now(UTC)
    old = clock - timedelta(days=90)
    start = (old + timedelta(days=1)).date()
    end = (old + timedelta(days=30)).date()
    windows = {'20': {'entry': start, 'exit': end, 'maturity_at': (clock-timedelta(days=1)).isoformat()},
               '40': {'entry': start, 'exit': end, 'maturity_at': (clock+timedelta(days=1)).isoformat()}}
    frozen = dict(event_id='1:next', status='selected', paper_windows=windows, decision_at=old,
                  ticker='TEST', security_id='sid', cik=1, cost_bps=75)
    with Journal(tmp_path) as journal:
        journal.append([('decision', 'selection', frozen)])

    class FixtureContext:
        def __init__(self, settings, now):
            assert now == clock

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def identity(self, cik, tickers):
            return {'security_id': 'sid'}

        def action_dates(self, identity):
            return set()

        def series(self, ticker, security_id, begin, finish, *, alpaca_only):
            assert (begin, finish, alpaca_only) == (start, end, True)
            return {'alpaca': {start: {'open': 10, 'digest': '1'*64},
                               end: {'open': 12 if ticker == 'TEST' else 11, 'digest': '2'*64}}}

    monkeypatch.setattr(workflow, 'Context', FixtureContext)
    assert settle(None, tmp_path, clock)['settled'] == 1
    assert settle(None, tmp_path, clock)['due'] == 0
    with Journal(tmp_path) as journal:
        result, = journal.values('outcome')
        assert result['horizon'] == 20
        assert result['net_minus_iwm'] == pytest.approx(.0925)
