"""SEC Form 13F clock, historical identity, and manager-vintage guards."""
from datetime import date, datetime, timezone

import pytest

from alpha_engine.features.ownership_archive import value_scale
from alpha_engine.features.ownership_evidence import explicit_event_date, parse_official_list
from alpha_engine.features.ownership_pilot import manager_snapshots, report_chain, schedule, statutory_deadline


def filing(accession, sequence=0, kind=None, *, submitted=10, report_type="13F HOLDINGS REPORT"):
    return {
        "accession": accession,
        "manager_cik": 1,
        "manager_number": "028-101",
        "filing_date": date(2018, 5, submitted),
        "filed_on": date(2018, 5, submitted),
        "report_period": date(2018, 3, 31),
        "cover_period": date(2018, 3, 31),
        "acceptance_at": datetime(2018, 5, submitted, 14, tzinfo=timezone.utc),
        "report_type": report_type,
        "submission_type": "13F-HR/A" if kind else "13F-HR",
        "is_amendment": "Y" if kind else "N",
        "amendment_number": sequence or None,
        "amendment_type": kind,
        "included_manager_count": 0,
        "confidential_omitted": "N",
        "confidential_release": None,
        "confidential_release_date": None,
        "summary_entries": 1,
        "summary_value": 10500,
    }


@pytest.mark.parametrize("original,rolled", [(date(2018,9,30),date(2018,11,14)),
                                              (date(2020,9,30),date(2020,11,16)),
                                              (date(2014,12,31),date(2015,2,17))])
def test_deadline_rolls_over_federal_holidays_and_weekends(original,rolled):
    assert statutory_deadline(original)==rolled


def test_filing_date_controls_historical_value_unit():
    assert value_scale(date(2022,12,31))==1000
    assert value_scale(date(2023,1,2))==1000
    assert value_scale(date(2023,1,3))==1


def test_pdf_parser_rejects_preferred_deleted_and_bad_checksum():
    layout="\n".join([
        "037833 10 0  APPLE INC                 COM",
        "594918 10 4  MICROSOFT CORPORATION     COM             DELETED",
        "037833 10 1  APPLE INC                 COM",
        "037833 10 0  APPLE INC                 PFD",
    ])
    assert parse_official_list(layout)=={"037833100":{("APPLE","unqualified_common")}}


def test_schedule_13g_explicit_date_formats_and_weekend_quarter_anchor():
    dates=(date(2017,12,31),date(2017,12,29))
    assert explicit_event_date("12/31/2017 (Date of event which requires filing of this statement)",dates)
    assert explicit_event_date("DATE OF EVENT: December 29, 2017",dates)
    assert not explicit_event_date("DATE OF EVENT: February 13, 2018",dates)
    assert not explicit_event_date("Issued December 31, 2017 without a stated event date",dates)


def test_restatement_replaces_active_additions_before_later_supplement():
    original=filing("first")
    new=filing("add",1,"NEW HOLDINGS",submitted=11)
    redo=filing("restates",2,"RESTATEMENT",submitted=12)
    later=filing("later",3,"NEW HOLDINGS",submitted=13)
    reason,active=report_chain([original,new,redo,later])
    assert reason is None
    assert [a["accession"] for a in active]==["restates","later"]
    assert report_chain([original,redo])[0]=="amendment_chain_ambiguous"


def test_asof_cutoff_ignores_late_amendments_but_missing_clock_blocks_earlier_report():
    q=date(2018,3,31)
    timing=schedule([q],1)
    assert timing[q]["decision_session"]==date(2018,6,1)
    assert timing[q]["cutoff"].date()==date(2018,5,31)
    original=filing("a")
    late=filing("b",1,"RESTATEMENT",submitted=31)
    quality={f["accession"]:{"rows":1,"raw_value":10500,"long_share_rows":1,"exact_repeat_rows":0}
             for f in (original,late)}
    clock={f["accession"]:{"acceptance_at":f["acceptance_at"],"filed_on":f["filed_on"]} for f in (original,late)}
    selected,_=manager_snapshots([original,late],clock,timing,quality,{},set())
    assert [v["accession"] for v in next(iter(selected[q].values()))]==["a"]
    missing,_=manager_snapshots([original,late],{},timing,quality,{},set())
    assert not missing[q]


def test_manager_with_link_to_standalone_is_ineligible():
    q=date(2018,3,31)
    main=filing("a")
    notice={**filing("b",report_type="13F NOTICE"),"manager_cik":2,"manager_number":"028-102","submission_type":"13F-NT"}
    clock={f["accession"]:{"acceptance_at":f["acceptance_at"],"filed_on":f["filed_on"]} for f in (main,notice)}
    selected,report=manager_snapshots([main,notice],clock,schedule([q],1),{},{"b":[{"manager_cik":1,"manager_number":None}]},set())
    assert not selected[q]
    assert report[q]["exclusions"]["explicit_other_manager_relationship"]==1
