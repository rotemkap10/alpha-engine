from calendar import monthrange
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from alpha_engine.features.business_forecast import slot
from alpha_engine.features.fundamental_surprise import (
    calculate_issuer, history_expectation, robust_center_scale, standardized_surprise,
)


@pytest.fixture
def policy():
    import json
    return json.loads(Path('config/phase25_fundamental_surprise_v1.json').read_bytes())


def original(year, q, metric, value):
    month = q * 3
    end = date(year, month, monthrange(year, month)[1])
    return {'cik': 1, 'fiscal_year': year, 'fiscal_quarter': q, 'metric': metric,
            'version_id': f'{year}:{q}:{metric}', 'accession': f'{year}:{q}',
            'unit': 'USD', 'concept': metric, 'value': Decimal(str(value)), 'period_start': date(year, month-2, 1),
            'period_end': end, 'available_at': datetime.combine(end, datetime.min.time(), UTC) + timedelta(days=30)}


@pytest.fixture
def time_series():
    values = {}
    for year in range(2015, 2022):
        for q in (1, 2, 3, 4):
            revenue = 100_000_000 * 1.1 ** (year - 2015)
            for metric, value in (('revenue', revenue), ('gross_profit', revenue * .4),
                                  ('operating_income', -.03 * revenue), ('operating_cash_flow', -.1 * revenue)):
                row = original(year, q, metric, value)
                values[metric, slot(row)] = row
    return values


def test_prior_only_expectation_preserves_losses_and_affine_operating_leverage(policy, time_series):
    t = 2020 * 4 + 3
    baseline_revenue = float(time_series['revenue', t]['value'])
    time_series['operating_income', t]['value'] = Decimal(str(baseline_revenue * .05))
    released, issue = history_expectation(time_series, time_series['revenue', t], policy['models_of_expectation'])
    assert issue is None
    assert released['metrics']['revenue']['economic_expectation'] == pytest.approx(baseline_revenue)
    op = released['metrics']['operating_income']
    assert op['economic_expectation'] == pytest.approx(-baseline_revenue * .03)
    assert op['surprise'] == pytest.approx(.08)
    assert op['volume_adjusted_leverage'] == pytest.approx(.08)
    assert released['latest_predictor_available_at'] < released['cutoff']
    assert time_series['revenue', t]['version_id'] not in released['predictor_version_ids']


def test_cutoff_equality_and_incompatible_metric_are_rejected(policy, time_series):
    t = 2020 * 4 + 3
    current = time_series['revenue', t]
    other = time_series['revenue', t-2]
    other['available_at'] = datetime.combine(current['period_end'], datetime.min.time(), UTC)
    time_series['operating_cash_flow', t]['period_start'] -= timedelta(days=180)
    output, issue = history_expectation(time_series, current, policy['models_of_expectation'])
    assert issue is None
    assert other['version_id'] not in output['predictor_version_ids']
    assert 'operating_cash_flow' not in output['metrics']
    time_series['revenue', t-4]['available_at'] = other['available_at']
    assert history_expectation(time_series, current, policy['models_of_expectation'])[1] == 'prior_cutoff_or_revenue_floor'


def test_issuer_mad_history_is_mature_and_scale_is_bounded(policy, time_series):
    datasets, _ = calculate_issuer({1: time_series}, policy['models_of_expectation'])
    assert datasets[-1]['metrics']['revenue']['robust_issuer_z'] == pytest.approx(0.)
    assert datasets[-1]['metrics']['revenue']['known_error_count'] <= 12
    assert robust_center_scale([0., 0., 0.], 4, .02) is None
    center, scale = robust_center_scale([1., 1., 1., 1.], 4, .02)
    assert center == 1. and scale == .02
    assert standardized_surprise(-100., center, scale, 5.) == -5.


@pytest.fixture
def release_parser(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import phase25_releases as releases
    return releases


def table(header):
    return f"""<table><tr><th>{header}</th></tr>
    <tr><th>June 30, 2022</th><th>2021</th></tr>
    <tr><td>Total revenue</td><td>$</td><td>212,000</td><td>102,000</td></tr>
    <tr><td>Gross profit</td><td>$</td><td>86,000</td><td>52,000</td></tr>
    <tr><td>Operating income (loss)</td><td>$</td><td>(2,500)</td><td>10,000</td></tr>
    </table>"""


def test_exhibit_explicit_quarter_currency_and_signed_value(release_parser):
    parser = release_parser
    header = 'Three Months Ended — U.S. dollars in thousands'
    data = parser.statement_candidates(parser.StatementDocument(table(header)), date(2022, 6, 30))
    assert data['revenue'][0]['amount'] == 212_000_000
    assert data['revenue'][0]['rounding_half_width'] == 500
    assert data['gross_profit'][0]['amount'] == 86_000_000
    assert data['operating_income'][0]['amount'] == -2_500_000
    for invalid in ('Nine Months Ended — USD in thousands', 'Three Months Ended — CAD in thousands',
                    'Three Months Ended — non-GAAP in thousands', 'Three Months Ended'):
        assert not parser.statement_candidates(parser.StatementDocument(table(invalid)), date(2022, 6, 30))
    assert not parser.statement_candidates(parser.StatementDocument(table(header)), date(2021, 6, 30))


def test_printed_values_require_rounding_agreement_and_do_not_rescale(release_parser):
    parser = release_parser
    printed = {'amount': Decimal('163000000'), 'rounding_half_width': Decimal('50000')}
    assert parser.reconcile_release([printed], {'value': Decimal('163000012')})[1] is None
    assert parser.reconcile_release([printed], {'value': Decimal('163')})[1] == 'usd_scale_period_or_accounting_value_disagrees'
    alt = dict(printed, amount=Decimal('127000000'))
    assert parser.reconcile_release([printed, alt], {'value': Decimal('163000000')})[1] == 'conflicting_credible_printed_lines'


def test_market_schedule_separates_publicity_from_entry_and_keeps_holdout_closed(monkeypatch, policy):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from phase25_market import event_windows

    def public(case, day):
        return {'event_id': case, 'cik': 1 if case == 'spring' else 2, 'release_date': day,
                'clock_basis': 'source_corroborated_public_minute_end',
                'conservative_available_at': datetime.combine(day, datetime.min.time(), UTC) + timedelta(hours=15)}

    results, censors, days = event_windows([public('spring', date(2022, 4, 25)),
                                            public('late', date(2022, 12, 12))], policy)
    (spring,) = results
    assert spring['entry_session'] > spring['release_date']
    assert spring['entry_at'] > spring['conservative_available_at'] + timedelta(minutes=30)
    assert spring['exit_index'] - spring['entry_index'] == 20
    assert days[spring['exit_index']] < spring['hold_maturity_at'].date() < date(2023, 1, 1)
    assert spring['latest_momentum_session'] < spring['entry_session']
    assert censors == {'maturity_touches_holdout': 1}


def test_sector_effective_date_uses_completed_new_york_filing_day(monkeypatch, policy):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import numpy as np
    import phase25_accounting as accounting

    cutoff = datetime(2022, 4, 30, tzinfo=UTC)
    def dated_codes(ciks, days):
        # At 00 UTC it is April 29 in New York. April 30's class is still unavailable.
        return {1: np.array([73 if day < cutoff.date() else 36 for day in days])}, []
    monkeypatch.setattr(accounting, 'dated_industry', dated_codes)
    row = {'cik': 1, 'cutoff': cutoff}
    accounting.add_sector_baseline([row], {1: {}}, policy['models_of_expectation'])
    assert row['dated_sic2'] == 73
