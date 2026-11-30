from datetime import date, datetime, timedelta
from decimal import Decimal

import numpy as np

from alpha_engine.features.earnings_pilot import NY
from alpha_engine.features.pead_actions import classify_records
from alpha_engine.features.pead_evidence import ReleaseDocument, balanced_sample, earlier_clock, eps_candidates
from alpha_engine.features.pead_quality import ARMS, classify_window, plan_window, readiness_gate, recompute_sue
from alpha_engine.features.regimes import HOLDOUT_START
from alpha_engine.features.source import grid
from alpha_engine.features.study import build_folds, load_protocol


def eps_table(heading, first_date, second_date, label="Diluted", current="(0.05)"):
    return ReleaseDocument(f"""
        <table>
          <tr><th>{heading}</th><th>{first_date}</th><th>{second_date}</th></tr>
          <tr><td>Earnings per share</td></tr>
          <tr><td>{label}</td><td>$</td><td>{current}</td><td>$</td><td>4.12</td></tr>
        </table>
    """)


def test_eps_requires_first_current_quarter_column_and_rejects_adjusted():
    period = date(2021,6,30)
    valid = eps_table("Three months ended", "June 30 2021", "June 30 2020")
    assert Decimal(eps_candidates(valid,period)[0]["value"])==Decimal("-0.05")
    wrong_day = eps_table("Three months ended", "March 31 2021", "June 30 2021")
    assert not eps_candidates(wrong_day,period)
    assert not eps_candidates(eps_table("Six months ended","June 30 2021","June 30 2020"),period)
    assert not eps_candidates(eps_table("Three months ended","June 30 2021","June 30 2020","Adjusted diluted"),period)


def test_public_clock_needs_matching_eps_and_date():
    when = datetime(2022,8,3,9,9,tzinfo=NY)
    row = {"item_acceptance_at":when,"sec_acceptance_proxy_at":when+timedelta(days=3)}
    facts = {"archive_verified":True,"release_date":when.date(),"index_filing_day":when.date(),
             "eps_values":[{"value":"0.72"}]}
    confidence = {"at":"2022-08-03T09:00:00-04:00","date":"2022-08-03","quarter_eps":"0.72"}
    earlier, basis = earlier_clock(row,facts,confidence,Decimal(".72"))
    assert earlier==when.replace(minute=1) and basis=="source_corroborated_minute_end"
    clock, basis = earlier_clock(row,facts,{**confidence,"quarter_eps":"0.71"},Decimal(".72"))
    assert clock==when and basis=="exhibit_backed_sec_acceptance_proxy"
    clock, basis = earlier_clock(row,facts,{**confidence,"at":"2022-08-03T09:30:00-04:00",
                                           "quarter_eps":"0.71"},Decimal(".72"))
    assert clock==when.replace(minute=31) and basis=="exhibit_backed_sec_acceptance_proxy"
    facts["eps_values"].append({"value":"0.96"})
    assert earlier_clock(row,facts,confidence,Decimal(".72"))[0] is None


def test_future_release_date_never_uses_pre_release_sec_acceptance():
    accept = datetime(2022,7,22,17,53,tzinfo=NY)
    release = date(2022,7,25)
    row = {"item_acceptance_at":accept,"sec_acceptance_proxy_at":accept+timedelta(days=12)}
    facts = {"archive_verified":True,"release_date":release,"index_filing_day":release,"eps_values":[{"value":"0.79"}]}
    cutoff, _ = earlier_clock(row,facts,None,Decimal(".79"))
    assert cutoff==datetime(2022,7,26,tzinfo=NY)


def quarter(position, end, start, clock, value):
    return {"metric":"diluted_eps", "fiscal_year":position//4, "fiscal_quarter":position%4+1, "period_kind":"quarter",
            "period_start":start,"period_end":end,"unit":"USD/shares","value":value,"accession":f"a{position}",
            "calendar_accession":f"a{position}","method":"reported_standalone","vintage":"current_period",
            "version_id":str(position),"verified_available_at":None,"acceptance_proxy_at":clock,
            "input_concepts":["EarningsPerShareDiluted"]}


def test_sue_recomputed_with_release_value_and_prior_vintages_only():
    def period_end(position):
        first = (0,3,6,9)[position%4]+1
        end_year = position//4 + int(first==10)
        return date(end_year,(first+2)%12+1,1)-timedelta(days=1)
    prior = []
    start = 2018*4
    for i in range(13):
        pos = start+i
        end = period_end(pos)
        clock = datetime.combine(end+timedelta(days=28),datetime.min.time(),NY)
        prior.append(quarter(pos,end,period_end(pos-1)+timedelta(days=1),clock,Decimal(i*i)/100))
    current = prior.pop()
    cutoff = current["acceptance_proxy_at"]-timedelta(days=10)
    event = {**current,"item_accession":"early-8k"}
    value, deps, _ = recompute_sue(prior,current,event,cutoff,"exhibit_backed_sec_acceptance_proxy")
    assert value is not None and np.isfinite(value)
    assert deps[0]["version_id"].startswith("phase3d:exhibit:early-8k")
    assert deps[0]["available_at"]==cutoff
    revised = {**prior[-1],"value":Decimal("99.9"),"version_id":"too-late",
               "acceptance_proxy_at":cutoff,"vintage":"comparative"}
    replay = recompute_sue([*prior,revised,current],current,event,cutoff,"exhibit_backed_sec_acceptance_proxy")
    assert replay[:2]==(value,deps)
    assert len(deps)==13


def test_screen_preserves_legacy_and_reports_evidenced_exits_as_missing():
    entry, exit_ = date(2021,5,3), date(2021,6,15)
    observed = ("eligible","eligible",[],[])
    placeholder = ("eligible","exit_zero_or_unknown_volume",["exit_zero_or_unknown_volume"],[])
    compare = classify_window(placeholder,observed,[],entry,exit_)
    assert compare[:2]==("eligible","exit_zero_or_unknown_volume")
    compare = classify_window(observed,observed,[(exit_,"spin_off")],entry,exit_)
    assert compare[:2]==("eligible","unresolved_action_or_halt_on_path")
    assert compare[3]==["spin_off"]


def test_inference_fails_for_pairs_without_enough_same_day_observations():
    protocol,_ = load_protocol()
    cal = grid(date(2016,11,25),HOLDOUT_START)
    policy = {"inference_gate":dict(minimum_matched_events=2,minimum_rankable_dates_per_clock=1,minimum_issuers=2,
        minimum_occupied_30_session_blocks_per_clock=1,minimum_names_per_rank_date=5,minimum_names_per_quantile_date=10)}
    day = date(2021,8,3)
    rows = [{"cik":i,"A_sue":float(i),"B_sue":float(i),"A_validation_fold_mask":8,"B_validation_fold_mask":8,
             "A_decision_session":day,"B_decision_session":day,**{f"{a}_status":"eligible" for a in ARMS}} for i in range(2)]
    ready = readiness_gate(rows,cal,policy)
    assert ready["matched"]==2 and not ready["passed"]
    assert ready["failed_criteria"]==["A_rankable_dates","B_rankable_dates"]
    folds = build_folds(protocol,cal[0])
    assert plan_window(date(2022,12,15),cal,folds)[1:]==(None,None,0,0)


def test_sample_outcome_independent_and_distinct_issuers():
    rows = [{"event_id":str(i),"cik":i%4,"decision_session":date(2022,1,4),"periodic_form":"10-K",
             "metadata_lag_days":None if i%2 else 4,"prior_assets":0,"irrelevant_label":0} for i in range(12)]
    sampled = balanced_sample(rows.copy(),4,"fixed")
    again = balanced_sample([{**r,"irrelevant_label":123} for r in rows[::-1]],4,"fixed")
    assert [r["event_id"] for r in sampled]==[r["event_id"] for r in again]
    assert len({r["cik"] for r in sampled})==4


def test_mixed_merger_requires_exact_terms_and_counterparty():
    case = {"type":"cash_stock_merger","symbols":["WORK","CRM"],"day":"2021-07-21","ratio":0.0776,"amount":26.79}
    action = {"effective_date":case["day"],"acquiree_symbol":"WORK","acquirer_symbol":"CRM","cash_rate":26.79,
              "acquirer_rate":0.0776,"acquiree_rate":1}
    assert classify_records(case,{"stock_and_cash_mergers":[action]})==[action]
    assert classify_records(case,{"stock_and_cash_mergers":[{**action,"cash_rate":26}]})==[]
