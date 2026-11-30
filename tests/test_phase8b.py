"""Historical institutional identity and date controls."""
from datetime import date

from alpha_engine.features.ownership_recovery import blocking_action, issue_class, listed_code, make_admission, parse_direct


def test_class_crosswalk_distinguishes_lettered_common_stock_and_depositary_receipts():
    assert issue_class("SHS CL A")=="class a"
    assert issue_class("Class B voting Common Stock")=="class b"
    assert issue_class("Ordinary shares")=="unqualified_common"
    assert issue_class("SPONSORED ADR")=="depositary"
    assert issue_class("Preferred Class A Units") is None


def test_official_code_with_multiple_share_class_claims_is_never_a_unique_match():
    q=date(2020,3,31)
    lists={q:{"037833100":{("ISSUER","class a","CL A"),("ISSUER","class b","CL B")}}}
    assert not listed_code(lists,q,"037833100","class a")


def test_original_requires_correct_subject_cik_and_waits_on_filename_timezone_match():
    original=b"""<SEC-HEADER>
<ACCEPTANCE-DATETIME>20200214123000
SUBJECT COMPANY:
 CENTRAL INDEX KEY: 0000320193
FILED BY:
 CENTRAL INDEX KEY: 0000000020
</SEC-HEADER>
<DOCUMENT>
SCHEDULE 13G
Name of issuer: APPLE INC.
Common Stock (Title Of Class Of Securities)
037833100 (CUSIP Number)
12/31/2019 (Date of Event Which Requires Filing of This Statement)
CHECK THE APPROPRIATE BOX
</DOCUMENT>"""
    outcome=parse_direct(original,320193,"2020-02-14T17:30:00+00:00")
    assert outcome["claims"]==[{"cusip":"037833100","kind":"unqualified_common"}]
    assert outcome["event_date"]==date(2019,12,31)
    assert not parse_direct(original,20,"2020-02-14T17:30:00+00:00")["claims"]
    assert not parse_direct(original,320193,"2020-02-14T16:30:00+00:00")["claims"]


def test_identifier_changing_split_and_corporate_reassignment_block_continuity():
    day=date(2020,6,11)
    event={"kind":"reverse_splits","day":day,"old":"399473107","new":"399473206"}
    assert blocking_action([event],date(2020,3,31),date(2020,6,30),"399473206")
    same={**event,"old":"399473206"}
    assert not blocking_action([same],date(2020,3,31),date(2020,6,30),"399473206")
    merger={**same,"kind":"cash_mergers"}
    assert blocking_action([merger],date(2020,3,31),date(2020,6,30),"399473206")


def test_one_cusip_claiming_two_classes_cannot_be_verified_in_the_shared_quarter():
    prior,current=date(2020,3,31),date(2020,6,30)
    candidate={"prior_report":prior,"report":current,"action_cusip":"037833100","advisory_codes":[]}
    maps={current:{"a":{**candidate,"kind":"class a"},"b":{**candidate,"kind":"class b"}}}
    admitted,_,validated,conflicts=make_admission(maps,{current:{}},True)
    assert not admitted[current] and not validated[current] and len(conflicts)==2
