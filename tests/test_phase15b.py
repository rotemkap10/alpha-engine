from datetime import UTC, datetime
from pathlib import Path
import importlib.util


spec = importlib.util.spec_from_file_location('phase15b_test',Path(__file__).resolve().parents[1]/'scripts/run_phase15b.py')
phase15b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase15b)


def test_observation_maturity_and_prior_outcome_registration():
    cases = [{'ticker':'DEMO','observation_windows':{'20':{'maturity_at':'2026-12-30T14:30:00+00:00'},
                                                 '40':{'maturity_at':'2027-01-29T14:30:00+00:00'}}}]
    assert phase15b.outstanding(cases,[],datetime(2026,12,30,14,29,tzinfo=UTC))==[]
    eligible = phase15b.outstanding(cases,[],datetime(2026,12,30,14,30,tzinfo=UTC))
    assert len(eligible)==1 and eligible[0][1]==20
    mature = phase15b.outstanding(cases,[{'ticker':'DEMO','horizon_sessions':20}],datetime(2027,1,29,14,30,tzinfo=UTC))
    assert len(mature)==1 and mature[0][1]==40
