from datetime import UTC, date, datetime
from pathlib import Path
import json

import pytest


@pytest.fixture
def phase19(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import phase19_events
    import phase19_formation

    policy = json.loads(Path('config/phase19_event_hybrid_v1.json').read_text())
    return phase19_events, phase19_formation, policy


@pytest.mark.parametrize(('second', 'match'), [(29, True), (30, False), (-30, True), (-31, False)])
def test_notes_clock_reconciliation_keeps_original_edgar_seconds(phase19, second, match):
    from datetime import timedelta

    events, _, _ = phase19
    notes = datetime(2021, 8, 4, 20, 15, tzinfo=UTC)
    edgar = notes + timedelta(seconds=second)
    checked, delta = events.rpo_clock(notes, edgar, reconcile_minutes=True)
    assert delta == second
    assert checked == (edgar if match else None)
    assert events.rpo_clock(notes, edgar, reconcile_minutes=False)[0] is None
    assert events.rpo_clock(notes + timedelta(seconds=5), edgar, reconcile_minutes=True)[0] is None


def test_reaction_clock_skips_shortened_session_and_requires_a_strictly_later_open(phase19):
    events, formation, policy = phase19
    cases = [
        ('2022-11-24T17:00:00+00:00', date(2022, 11, 28)),
        ('2022-11-28T14:30:00+00:00', date(2022, 11, 29)),
        ('2022-11-28T14:29:59+00:00', date(2022, 11, 28)),
        ('2022-12-01T16:00:00+00:00', date(2022, 12, 2)),
    ]
    _, _, rows = formation.build_roster([
        events.event('guidance', 'earnings_release', i, str(i), t, 'source_verified', 'fixture')
        for i, (t, _) in enumerate(cases)
    ], policy)
    assert [row['decision_session'] for row in rows] == [want for _, want in cases]
    assert rows[0]['decision_at'] == datetime(2022, 11, 28, 21, 15, tzinfo=UTC)
    assert rows[0]['horizons']['20']['pre_boundary']
    assert not rows[3]['horizons']['20']['pre_boundary']
    assert not rows[0]['horizons']['40']['pre_boundary']


def test_availability_cannot_inherit_machine_timezone(phase19):
    events, _, _ = phase19
    with pytest.raises(ValueError, match='explicit timezone'):
        events.at('2022-11-28T14:30:00')


def test_insider_cluster_requires_distinct_original_owners_visible_at_cutoff(phase19):
    events, formation, policy = phase19
    examples = [
        ('2022-08-05T20:10:00+00:00', 123, 'source_verified'),
        ('2022-08-08T20:14:00+00:00', 165, 'source_verified'),
        ('2022-08-08T20:16:00+00:00', 165, 'source_verified'),
        ('2022-08-08T20:20:00+00:00', 185, 'unverified'),
    ]
    _, _, rows = formation.build_roster([
        events.event('insider', 'form4', 42, str(i), t, status, 'fixture', disclosure={'owner_cik': owner})
        for i, (t, owner, status) in enumerate(examples)
    ], policy)
    assert [row['visible_distinct_owners_within_5_decision_sessions'] for row in rows] == [1, 2, 2]


def test_nonoverlapping_windows_do_not_double_count_dates_or_shared_boundaries(phase19):
    _, formation, _ = phase19
    days = [date(2022, 5, d) for d in (1, 2, 10, 11, 20, 21)]
    windows = [(0, 2), (0, 2), (1, 3), (2, 4), (3, 5)]
    assert formation.disjoint([
        {'horizons': {'20': {'entry': days[start], 'exit': days[end]}}} for start, end in windows
    ]) == 2
    assert formation.kish([3, 1]) == 1.6
