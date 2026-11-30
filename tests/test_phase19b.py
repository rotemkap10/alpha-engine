from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
import json

import pytest


@pytest.fixture
def helpers(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import phase19b_sources
    from phase19b_standalone import origin_gaps

    return phase19b_sources, origin_gaps


def test_only_indexed_original_sec_primary_filing_urls_are_admitted(helpers):
    sources, _ = helpers
    root = 'https://www.sec.gov/Archives/edgar/data/123/000000012322000001/'
    args = (123, '0000000123-22-000001')
    assert sources.original_url(root + 'filing-20220630.htm', *args)
    assert not sources.original_url(root + 'filing-index.html', *args)
    assert not sources.original_url(root + 'filing.htm?view=1', *args)
    assert not sources.original_url(root.replace('www.sec.gov', 'www.sec.gov.example.com') + 'filing.htm', *args)
    assert not sources.original_url(root.replace('/123/', '/124/') + 'filing.htm', *args)


def test_candidate_locator_requires_compatible_prior_original_and_marks_it_as_projection(helpers):
    sources, _ = helpers
    policy = json.loads(Path('config/phase19_event_hybrid_v1.json').read_text())
    now = {'cik': 123, 'accession': '0000000123-22-000001', 'amount': Decimal(12_000_000),
           'period_end': date(2022, 9, 30), 'acceptance_at': datetime(2022, 11, 1, tzinfo=UTC)}
    old = {**now, 'amount': Decimal(10_000_000), 'accession': '0000000123-21-000001',
           'period_end': date(2021, 9, 30), 'acceptance_at': datetime(2021, 11, 1, tzinfo=UTC)}
    pool = {(123, 8090): now, (123, 8086): old}
    projected, missing = sources.candidates(pool, {old['accession']}, set(), policy)[0]
    assert projected['reason'] == 'locator_projection_only'
    assert missing == [now]
    assert sources.candidates(pool, set(), {projected['id']}, policy) == []
    pool[123, 8086] = {**old, 'amount': Decimal(9_999_999)}
    assert sources.candidates(pool, set(), set(), policy) == []


def test_financial_gap_inventory_preserves_known_slots(helpers):
    _, origin_gaps = helpers
    listing = {'cik': 123, 'fiscal_slot': 8091, 'available_original_fiscal_slots': {'revenue': {'8090': {}}, 'operating_income': {}},
               'missing_primary_fields_before': ['gaap_operating_margin']}
    assert origin_gaps({'rows': [listing]}) == {(123, 8090): {'operating_income'}}
