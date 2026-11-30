from datetime import date, datetime, timedelta, timezone
from math import sqrt
from random import Random

import pytest

from alpha_engine.features.fundamentals import EPS_UNKNOWN, PROXY, VERIFIED, compute_fundamentals


DAY = timedelta(days=1)
METRIC_CONCEPTS = {
    "diluted_eps": ("EarningsPerShareDiluted",),
    "revenue": ("Revenues",),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss",),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "capital_expenditures": ("PaymentsToAcquirePropertyPlantAndEquipment",),
    "free_cash_flow": ("NetCashProvidedByUsedInOperatingActivities", "PaymentsToAcquirePropertyPlantAndEquipment"),
    "cash": ("CashAndCashEquivalentsAtCarryingValue",),
    "debt": ("LongTermDebt",),
    "equity": ("StockholdersEquity",),
}


def fiscal_period(index):
    year, slot = 2018 + index // 4, index % 4
    quarter_ends = [(3, 31), (6, 30), (9, 30), (12, 31)]
    month, day = quarter_ends[slot]
    return year, slot + 1, date(year, month - 2, 1), date(year, month, day)


def row(metric, index, value, *, edit=None, clock=None, verified=False, **overrides):
    year, quarter, start, end = fiscal_period(index)
    accession = f"original-{index}"
    if clock is None:
        clock = datetime.combine(end + timedelta(days=20), datetime.min.time(), timezone.utc)
    instant = metric in {"cash", "debt", "equity"}
    data = dict(
        cik=1, period_kind="quarter", fiscal_year=year, fiscal_quarter=quarter,
        period_start=None if instant else start, period_end=end, metric=metric, value=value,
        unit="USD/shares" if metric == "diluted_eps" else "USD",
        method="reported_instant" if instant else "reported_standalone",
        input_concepts=METRIC_CONCEPTS[metric], calendar_accession=accession,
        accession=edit or accession, vintage="later_comparative" if edit else "current_period",
        verified_available_at=clock if verified else None, acceptance_proxy_at=clock,
        version_id=f"{metric}-{index}-{edit or 'original'}",
    )
    return data | overrides


def history(snapshots, feature, index):
    year, quarter, _, _ = fiscal_period(index)
    return [snapshot for snapshot in snapshots if (snapshot.fiscal_year, snapshot.fiscal_quarter) == (year, quarter)
            and feature in snapshot.values]


def last(snapshots, feature, index):
    return history(snapshots, feature, index)[-1].values[feature]


def eps_sample(values, *, verified=False):
    return [row("diluted_eps", index, value, verified=verified) for index, value in enumerate(values)]


def verified_event(fact):
    return dict(
        event_id="verified-release", period_end=fact["period_end"], accession=fact["accession"],
        announcement_at=fact["verified_available_at"], announcement_precision="second",
        announcement_method="issuer_release", announcement_confidence="verified",
        availability_at=fact["verified_available_at"], availability_method="documented_public_release",
        availability_confidence="verified", source_url="fixture:issuer_release",
    )


def test_fundamental_math_and_lineage():
    inputs = []
    for i in range(8):
        revenue = 25 * i + 100
        values = dict(revenue=revenue, net_income=10 + i, operating_income=20 + 3 * i,
                      operating_cash_flow=30 + 2 * i, capital_expenditures=8 + i, free_cash_flow=22 + i,
                      cash=50, debt=80, equity=160, diluted_eps=i + 1)
        inputs.extend(row(metric, i, value) for metric, value in values.items())
    features = compute_fundamentals(inputs, mode="exploratory")
    final = features[-1]
    assert final.availability_classification == PROXY
    assert last(features, "revenue_yoy_growth", 7) == pytest.approx(100 / 175)
    assert last(features, "revenue_yoy_change", 7) == 100
    assert last(features, "revenue_acceleration", 7) == pytest.approx(100 / 175 - 100 / 150)
    assert last(features, "net_income_yoy_growth", 7) == pytest.approx(4 / 13)
    assert last(features, "diluted_eps_yoy_change", 7) == 4
    assert last(features, "diluted_eps_yoy_growth", 7) == 1
    assert last(features, "earnings_acceleration", 7) == 0
    assert last(features, "free_cash_flow_yoy_growth", 7) == pytest.approx(4 / 25)
    assert last(features, "operating_margin", 7) == pytest.approx(41 / 275)
    assert last(features, "operating_margin_yoy_change", 7) == pytest.approx(41 / 275 - 29 / 175)
    assert last(features, "net_margin", 7) == pytest.approx(17 / 275)
    assert last(features, "net_margin_yoy_change", 7) == pytest.approx(17 / 275 - 13 / 175)
    assert last(features, "free_cash_flow_margin", 7) == pytest.approx(29 / 275)
    assert last(features, "net_debt", 7) == 30
    assert last(features, "debt_to_equity", 7) == 0.5
    assert last(features, "quarterly_operating_cash_flow", 7) == 44
    assert last(features, "quarterly_capital_expenditure", 7) == 15
    assert last(features, "quarterly_free_cash_flow", 7) == 29
    assert last(features, "ttm_revenue", 7) == 950
    assert last(features, "ttm_net_income", 7) == 62
    assert last(features, "ttm_operating_cash_flow", 7) == 164
    assert last(features, "ttm_capital_expenditures", 7) == 54
    assert last(features, "ttm_free_cash_flow", 7) == 110
    assert last(features, "trailing_four_quarter_diluted_eps_sum", 7) == 26
    assert final.provenance["revenue_yoy_change"] == ("revenue-7-original", "revenue-3-original")
    assert final.flags["diluted_eps_yoy_change"] == (EPS_UNKNOWN, PROXY)
    assert final.feature_clocks["revenue_yoy_change"] == PROXY


def test_negative_cash_flow_growth_and_ratios():
    rows = [row("revenue", 0, 20), row("revenue", 4, 1e-10), row("net_income", 4, 20),
            row("net_income", 0, -10), row("free_cash_flow", 4, -10), row("free_cash_flow", 0, 10),
            row("debt", 4, 10), row("equity", 4, -2)]
    result = compute_fundamentals(rows, mode="exploratory")[-1]
    assert result.values["net_margin"] is None
    assert "small_denominator" in result.flags["net_margin"]
    assert "nonpositive_denominator" in result.flags["net_income_yoy_growth"]
    assert "negative_current_growth_input" in result.flags["free_cash_flow_yoy_growth"]
    assert "nonpositive_denominator" in result.flags["debt_to_equity"]
    assert result.values["quarterly_free_cash_flow"] == -10


def test_quarter_geometry_missing_invalid_and_alternative_concepts():
    rows = [row("revenue", i, 10 * i) for i in (0, 1, 3)]
    rows.extend((row("revenue", 4, 100, input_concepts=("RevenueFromContractWithCustomerExcludingAssessedTax",)),
                 row("diluted_eps", 4, 4, method="same_filing_ytd_difference"),
                 row("net_income", 3, 4, period_start=date(2018, 8, 1))))
    features = compute_fundamentals(rows, mode="exploratory")
    fourth = history(features, "ttm_revenue", 3)[-1]
    assert fourth.values["ttm_revenue"] is None
    assert fourth.flags["ttm_revenue"] == ("missing_quarter_or_metric",)
    fourth = history(features, "net_margin", 3)[-1]
    assert fourth.values["net_margin"] is None
    year = history(features, "revenue_yoy_change", 4)[-1]
    assert year.values["revenue_yoy_change"] is None
    assert "incompatible_accounting_basis" in year.flags["revenue_yoy_change"]
    assert "no_original_earnings_observation" in history(features, "sue", 4)[-1].flags["sue"]


def test_fundamental_future_comparative_does_not_rewrite_prior_vintages():
    first = row("revenue", 0, 100)
    current = row("revenue", 4, 130)
    correction_clock = current["acceptance_proxy_at"] + DAY
    revise_base = row("revenue", 0, 120, edit="late", clock=correction_clock)
    spontaneous_duplicate = row("revenue", 0, 100, edit="duplicate", clock=correction_clock - timedelta(seconds=1))
    baseline = compute_fundamentals([first, current], mode="exploratory")
    expanded = compute_fundamentals([current, revise_base, first, spontaneous_duplicate], mode="exploratory")
    assert [point for point in expanded if point.available_at < correction_clock] == baseline
    assert last(baseline, "revenue_yoy_growth", 4) == pytest.approx(0.3)
    revised = history(expanded, "revenue_yoy_growth", 4)[-1]
    assert revised.values["revenue_yoy_growth"] == pytest.approx(10 / 120)
    assert revised.provenance["revenue_yoy_growth"] == ("revenue-4-original", "revenue-0-late")


def test_same_filing_balance_requires_compatible_accounting_vintages():
    originals = [row("cash", 0, 5), row("debt", 0, 10), row("equity", 0, 20)]
    edit_clock = originals[0]["acceptance_proxy_at"] + DAY
    revision = [row("cash", 0, 5, edit="revision", clock=edit_clock),
                row("debt", 0, 12, edit="revision", clock=edit_clock)]
    updated = compute_fundamentals(originals + revision, mode="exploratory")
    assert last(updated, "net_debt", 0) == 7
    assert "incompatible_balance_sheet_vintage" in history(updated, "debt_to_equity", 0)[-1].flags["debt_to_equity"]


def test_sue_independent_reference_and_future_perturbation():
    eps = [0.2, 0.3, 0.1, 0.8, 0.65, 0.62, 0.55, 0.2, 0.72, 0.13, 0.44, -0.20, -0.14]
    rows = eps_sample(eps)
    final_clock = rows[-1]["acceptance_proxy_at"]
    computed = compute_fundamentals(rows, mode="exploratory")
    sue = history(computed, "sue", 12)[-1]
    changes = [eps[q] - eps[q - 4] for q in range(4, 12)]
    mean = sum(changes) / len(changes)
    std = sqrt(sum((change - mean) ** 2 for change in changes) / (len(changes) - 1))
    assert sue.values["sue"] == pytest.approx((eps[12] - eps[8]) / std, rel=1e-12)
    assert sue.event["historical_sample_std"] == pytest.approx(std)
    assert sue.event["vintage"] == "initial_report"
    assert sue.event["clock_basis"] == PROXY
    assert sue.available_at == final_clock
    assert len(sue.provenance["sue"]) == 13
    assert all(last(computed, "sue", i) is None for i in range(12))

    # Concurrent comparative EPS may change the fiscal snapshot, but must not enter
    # this release's historical baseline. A following release-time change is a revision.
    concurrent = row("diluted_eps", 8, 99.0, edit="same-clock", clock=final_clock)
    later_prior = row("diluted_eps", 9, -900.0, edit="later-history", clock=final_clock + DAY)
    current_revision = row("diluted_eps", 12, -0.04, edit="revised", clock=final_clock + 2 * DAY)
    impacted = compute_fundamentals(rows + [concurrent, later_prior, current_revision], mode="exploratory")
    revised_sues = history(impacted, "sue", 12)
    assert revised_sues[0].values["sue"] == sue.values["sue"]
    assert revised_sues[0].provenance["sue"] == sue.provenance["sue"]
    assert revised_sues[-1].event["vintage"] == "revised_report"
    assert revised_sues[-1].event["expected_eps"] == 99
    assert revised_sues[-1].available_at > sue.available_at
    shuffled = rows + [concurrent, later_prior, current_revision, concurrent]
    Random(42).shuffle(shuffled)
    assert compute_fundamentals(shuffled, mode="exploratory") == impacted


@pytest.mark.parametrize("lookback", [2, 8])
def test_sue_requires_full_contiguous_history_and_nonzero_sample_scale(lookback):
    rows = eps_sample(list(range(lookback + 5)))
    computed = compute_fundamentals(rows, mode="exploratory", sue_lookback=lookback)
    end = history(computed, "sue", lookback + 4)[-1]
    assert "unstable_sue_scale" in end.flags["sue"]
    assert end.event["minimum_eps_quarters"] == lookback + 5
    missing = compute_fundamentals(rows[:1] + rows[2:], mode="exploratory", sue_lookback=lookback)
    end = history(missing, "sue", lookback + 4)[-1]
    assert "insufficient_pre_event_eps_quarters" in end.flags["sue"]


def test_strict_mode_isolates_availability_and_unverified_eps_comparability():
    inputs = eps_sample([i * i / 100 for i in range(13)], verified=True)
    release = verified_event(inputs[-1])
    verified = compute_fundamentals(inputs, mode="strict", events=[release], comparable_eps=True)
    sue = history(verified, "sue", 12)[-1]
    assert sue.values["sue"] is not None
    assert sue.event["clock_basis"] == VERIFIED
    assert sue.event["announcement_at"] == sue.available_at
    assert sue.provenance["sue"][0] == "diluted_eps-12-original"
    unverified_splits = compute_fundamentals(inputs, mode="strict", events=[release])
    assert EPS_UNKNOWN in history(unverified_splits, "sue", 12)[-1].flags["sue"]
    untimed = compute_fundamentals(inputs, mode="strict", comparable_eps=True)
    assert "unverified_earnings_event_clock" in history(untimed, "sue", 12)[-1].flags["sue"]
    main_clock = inputs[1]["verified_available_at"]
    mixed = inputs[:1] + [inputs[1] | dict(verified_available_at=None)] + inputs[2:]
    assert not any(point.available_at == main_clock for point in
                   compute_fundamentals(mixed, mode="strict", events=[release], comparable_eps=True))
    assert last(compute_fundamentals(mixed, mode="strict", events=[release], comparable_eps=True), "sue", 12) is None


def test_known_split_blocks_incompatible_eps_windows():
    inputs = eps_sample([i * i / 100 for i in range(13)])
    computed = compute_fundamentals(inputs, mode="exploratory", split_sessions=[date(2020, 5, 1)])
    assert "known_split_in_eps_window" in history(computed, "sue", 12)[-1].flags["sue"]
    assert "known_split_in_eps_window" in history(computed, "diluted_eps_yoy_change", 12)[-1].flags["diluted_eps_yoy_change"]
    comparable = compute_fundamentals(inputs, mode="exploratory", split_sessions=[date(2020, 5, 1)],
                                      comparable_eps=True)
    assert last(comparable, "sue", 12) is not None


def test_later_comparative_cannot_be_an_original_sue_event():
    inputs = eps_sample([i * i / 100 for i in range(12)])
    inputs.append(row("diluted_eps", 12, 5, edit="only-comparative"))
    feature = history(compute_fundamentals(inputs, mode="exploratory"), "sue", 12)[-1]
    assert feature.values["sue"] is None
    assert feature.event is None
    assert "no_original_earnings_observation" in feature.flags["sue"]


def test_new_split_evidence_invalidates_eps_without_rewriting_earlier_snapshots():
    inputs = eps_sample([i * i / 100 for i in range(13)])
    evidence_at = inputs[-1]["acceptance_proxy_at"] + DAY
    split = date(2020, 5, 1)
    baseline = compute_fundamentals(inputs, mode="exploratory")
    revised = compute_fundamentals(inputs, mode="exploratory", split_events=[(split, evidence_at)])
    assert [snapshot for snapshot in revised if snapshot.available_at < evidence_at] == baseline
    split_sue = history(revised, "sue", 12)[-1]
    assert split_sue.available_at == evidence_at
    assert split_sue.values["sue"] is None
    assert split_sue.event["vintage"] == "corporate_action_revision"
    assert split_sue.event["split_sessions"] == [split]
    change = history(revised, "diluted_eps_yoy_change", 12)[-1]
    assert change.available_at == evidence_at
    assert "known_split_in_eps_window" in change.flags["diluted_eps_yoy_change"]


def test_selective_sue_computation_matches_full_catalog():
    inputs = eps_sample([i * i / 100 for i in range(13)])
    inputs += [row("revenue", index, 100 + index) for index in range(13)]
    exhaustive = compute_fundamentals(inputs, mode="exploratory")
    selective = compute_fundamentals(inputs, mode="exploratory", features=["sue"])
    assert all(set(snapshot.values) == {"sue"} for snapshot in selective)
    for sample in selective:
        reference = next(snapshot for snapshot in exhaustive if "sue" in snapshot.values
                         and (snapshot.period_end, snapshot.available_at) == (sample.period_end, sample.available_at))
        assert sample.values["sue"] == reference.values["sue"]
        assert sample.provenance.get("sue") == reference.provenance.get("sue")
        assert sample.event == reference.event


def test_coordinated_comparative_rescaling_excludes_cross_scale_eps_without_lookahead():
    inputs = eps_sample([0.2 + i * i / 100 for i in range(13)])
    before = compute_fundamentals(inputs, mode="exploratory")
    revision_clock = inputs[-1]["acceptance_proxy_at"] + DAY
    changes = [row("diluted_eps", index, inputs[index]["value"] / 4, edit="common-release", clock=revision_clock)
               for index in (11, 12)]
    after = compute_fundamentals(inputs + changes, mode="exploratory")
    assert [sample for sample in after if sample.available_at < revision_clock] == before
    revised = history(after, "sue", 12)[-1]
    assert revised.values["sue"] is None
    assert revised.event["vintage"] == "revised_report"
    assert "suspect_eps_scale_discontinuity" in revised.flags["sue"]
    assert "diluted_eps-11-common-release" in revised.provenance["sue"]
    assert "suspect_eps_scale_discontinuity" in history(after, "diluted_eps_yoy_change", 12)[-1].flags["diluted_eps_yoy_change"]
    ordinary_revision = compute_fundamentals(inputs + changes[-1:], mode="exploratory")
    assert last(ordinary_revision, "sue", 12) is not None


def test_known_split_between_reporting_period_and_filing_blocks_revised_eps():
    inputs = eps_sample([i * i / 100 for i in range(13)])
    original_clock = inputs[-1]["acceptance_proxy_at"]
    review = original_clock + timedelta(days=90)
    split = original_clock.date() + timedelta(days=30)
    revision = row("diluted_eps", 12, 0.72, edit="post-split", clock=review)
    findings = compute_fundamentals(inputs + [revision], mode="exploratory",
                                    split_events=[(split, original_clock + timedelta(days=30))])
    assert history(findings, "sue", 12)[0].values["sue"] is not None
    assert "known_split_in_eps_window" in history(findings, "sue", 12)[-1].flags["sue"]


def test_current_sue_input_changes_numerator_without_changing_historical_scale():
    inputs = eps_sample([i * i / 100 for i in range(13)], verified=True)
    release = verified_event(inputs[-1])
    flags = dict(mode="strict", comparable_eps=True, events=[release], features=["sue"])
    baseline = compute_fundamentals(inputs, **flags)[-1]
    changed = compute_fundamentals(inputs[:-1] + [inputs[-1] | {"value": 100.0}], **flags)[-1]
    assert changed.event["historical_sample_std"] == baseline.event["historical_sample_std"]
    assert changed.event["expected_eps"] == baseline.event["expected_eps"]
    assert changed.values["sue"] != baseline.values["sue"]
    bad_precision = release | {"announcement_precision": "day"}
    unavailable = compute_fundamentals(inputs, **(flags | {"events": [bad_precision]}))[-1]
    assert unavailable.values["sue"] is None
    assert "unverified_earnings_event_clock" in unavailable.flags["sue"]
