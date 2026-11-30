from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from alpha_engine.data.normalization import as_of, materialize, normalize_issuer
from alpha_engine.data.storage import Store

JAN, MAR, JUN, DEC = map(date.fromisoformat, ("2024-01-01", "2024-03-31", "2024-06-30", "2024-12-31"))
APR = date(2024, 4, 1)
MAY = datetime(2024, 5, 5, 20, tzinfo=timezone.utc)
AUG = datetime(2024, 8, 5, 20, tzinfo=timezone.utc)
FEB = datetime(2025, 2, 5, 20, tzinfo=timezone.utc)
LATER = datetime(2025, 8, 5, 20, tzinfo=timezone.utc)


def filing(accession, end, accepted, fp, form="10-Q", availability=None):
    return dict(cik=42, accession=accession, period_end=end, acceptance_at=accepted,
                availability_at=availability, fy=end.year, fp=fp, form=form)


def fact(tag, value, start, end, doc, *, unit="USD", identifier=None):
    return dict(cik=42, observation_id=identifier or f"{doc['accession']}:{tag}:{start}:{end}:{unit}",
                concept=tag, unit=unit, period_start=start, period_end=end, value_raw=str(value),
                accession=doc["accession"], form=doc["form"], filing_end=doc["period_end"],
                acceptance_at=doc["acceptance_at"], availability_at=doc["availability_at"])


def find(rows, metric, quarter, *, kind="quarter"):
    return [row for row in rows if row["metric"] == metric and row["fiscal_quarter"] == quarter
            and row["period_kind"] == kind]


def test_standalone_eps_only_and_safe_ytd_provenance():
    q1, q2, year = [filing(*args) for args in (("one", MAR, MAY, "Q1"), ("two", JUN, AUG, "Q2"),
                                               ("annual", DEC, FEB, "FY", "10-K"))]
    operating = "NetCashProvidedByUsedInOperatingActivities"
    capex = "PaymentsToAcquirePropertyPlantAndEquipment"
    eps = "EarningsPerShareDiluted"
    raw = [
        fact(operating, 120, JAN, MAR, q1),
        fact(operating, 120, JAN, MAR, q2),
        fact(operating, 290, JAN, JUN, q2),
        fact(capex, 20, JAN, MAR, q2),
        fact(capex, 60, JAN, JUN, q2),
        fact(eps, 1, JAN, MAR, q1, unit="USD/shares"),
        fact(eps, 2.1, JAN, JUN, q2, unit="USD/shares"),
        fact(eps, 5, JAN, DEC, year, unit="USD/shares"),
    ]
    _, rows, diag = normalize_issuer(42, [q1, q2, year], raw)
    operating_q2, = find(rows, "operating_cash_flow", 2)
    assert Decimal(operating_q2["value"]) == 170
    assert operating_q2["period_start"] == APR
    assert operating_q2["input_observation_ids"] == [raw[2]["observation_id"], raw[1]["observation_id"]]
    assert operating_q2["acceptance_proxy_at"] == AUG
    assert operating_q2["verified_available_at"] is None
    q2_fcf, = find(rows, "free_cash_flow", 2)
    assert Decimal(q2_fcf["value"]) == 130 and len(q2_fcf["input_observation_ids"]) == 4
    assert not find(rows, "diluted_eps", 2) and not find(rows, "diluted_eps", 4)
    assert Decimal(find(rows, "diluted_eps", 4, kind="annual")[0]["value"]) == 5
    assert any(row["reason"] == "missing_fiscal_slots" for row in diag)
    raw.pop(1)
    assert not find(normalize_issuer(42, [q1, q2], raw)[1], "operating_cash_flow", 2)


def test_conflicts_currency_and_debt_definition():
    q1 = filing("one", MAR, MAY, "Q1")
    raw = [
        fact("Revenues", 50, JAN, MAR, q1),
        fact("Revenues", 51, JAN, MAR, q1, identifier="conflict"),
        fact("SalesRevenueNet", 60, JAN, MAR, q1, unit="EUR"),
        fact("LongTermDebtCurrent", 2, None, MAR, q1),
        fact("LongTermDebtNoncurrent", 7, None, MAR, q1),
        fact("EntityCommonStockSharesOutstanding", 200, date(2024, 3, 1), MAR, q1, unit="shares"),
    ]
    _, rows, diag = normalize_issuer(42, [q1], raw)
    assert not find(rows, "revenue", 1) and not find(rows, "shares_outstanding", 1)
    assert Decimal(find(rows, "debt", 1)[0]["value"]) == 9
    assert any(row["reason"] == "conflicting_same_filing_values" for row in diag)


def test_materialization_vintages_and_atomic_retry(tmp_path):
    initial = filing("one", MAR, MAY, "Q1")
    next_year = filing("later", date(2025, 3, 31), LATER, "Q1")
    with Store(tmp_path) as store:
        db = store.db
        for doc, value in ((initial, 100), (next_year, 80)):
            db.execute("""INSERT INTO filings
                (cik,accession,provider,form,filed_date,period_end,acceptance_at,source_url,retrieved_at,ingested_at)
                VALUES (42,?,'sec','10-Q',?,?,?, 'https://data.sec.gov', ?, ?)""",
                [doc["accession"], doc["acceptance_at"].date(), doc["period_end"], doc["acceptance_at"], MAY, MAY])
            end = doc["period_end"]
            for label, start, observed, n in ((doc["accession"], date(end.year,1,1),end,1),
                                              (doc["accession"]+"-original",JAN,MAR,value)):
                if label == "one":
                    continue
                db.execute("""INSERT INTO fundamental_facts
                    (observation_id,cik,provider,taxonomy,concept,unit,value_raw,period_start,period_end,
                     fiscal_year,fiscal_period,accession,source_url,retrieved_at,ingested_at)
                    VALUES (?,42,'sec','us-gaap','Revenues','USD',?,?,?,?,'Q1',?,'https://data.sec.gov',?,?)""",
                    [label, str(n), start, observed, end.year, doc["accession"], MAY, MAY])
        materialize(store, [42])
        original = as_of(store, AUG, allow_acceptance_proxy=True, cik=42)
        assert len(original) == 1 and original[0]["value"] == 100
        assert original[0]["clock_basis"] == "sec_acceptance_proxy"
        assert as_of(store, AUG) == []
        assert as_of(store, MAY, allow_acceptance_proxy=True) == []
        late = as_of(store, datetime(2025, 8, 6, tzinfo=timezone.utc), allow_acceptance_proxy=True)
        assert late[0]["value"] == 80 and late[0]["vintage"] == "later_comparative"
        before = db.execute("SELECT version_id FROM sec_normalized_v1 ORDER BY version_id").fetchall()
        with pytest.MonkeyPatch.context() as patch:
            def fail(*args):
                raise RuntimeError("interrupted writing")
            patch.setattr(store, "relation", fail)
            with pytest.raises(RuntimeError, match="interrupted"):
                materialize(store, [42])
        assert db.execute("SELECT version_id FROM sec_normalized_v1 ORDER BY version_id").fetchall() == before
        materialize(store, [42])
        assert db.execute("SELECT version_id FROM sec_normalized_v1 ORDER BY version_id").fetchall() == before


def test_derivation_waits_for_fiscal_calendar_dependency():
    prior_q1 = filing("late-calendar", MAR, LATER, "Q1", availability=LATER)
    q2 = filing("two", JUN, AUG, "Q2", availability=AUG)
    concept = "NetCashProvidedByUsedInOperatingActivities"
    raw = [fact(concept, 120, JAN, MAR, q2), fact(concept, 290, JAN, JUN, q2)]
    _, rows, _ = normalize_issuer(42, [q2, prior_q1], raw)
    current, = find(rows, "operating_cash_flow", 2)
    assert current["verified_available_at"] == current["acceptance_proxy_at"] == LATER
    assert current["calendar_dependency_accessions"] == ["two", "late-calendar"]
