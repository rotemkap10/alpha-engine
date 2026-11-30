from datetime import date, timedelta
from unittest.mock import Mock

import numpy as np
import pytest

from alpha_engine.features.analogue_outcomes import distribution, dtw, evaluate_episode, mean_sensitivity, summarize
from alpha_engine.disclosures.context import Context
from alpha_engine.features.analogue_search import Library, distances
from alpha_engine.features.analogue_state import development_files, policy, state_rows, window_indexes
from alpha_engine.features.source import grid


def test_development_library_and_longest_outcome_enforce_boundary(tmp_path):
    cache=tmp_path/'development/daily'
    cache.mkdir(parents=True)
    allowed=cache/'2022-12.parquet'
    allowed.touch()
    assert development_files(tmp_path)==[allowed]
    (cache/'2023-01.parquet').touch()
    with pytest.raises(ValueError,match='pre-holdout'):
        development_files(tmp_path)
    days,_,index=grid(date(2022,10,1),date(2023,1,9))
    assert days[window_indexes(index[date(2022,10,31)],40,days)[-1]]==date(2022,12,30)
    assert window_indexes(index[date(2022,11,1)],40,days) is None


def test_state_uses_only_trailing_marks_and_explicit_action_exclusions():
    p,_=policy()
    rng=np.random.default_rng(16)
    bm=150*np.exp(np.cumsum(rng.normal(0,.01,100)))
    close=30*np.exp(np.cumsum(rng.normal(0,.02,100)))
    volume=rng.uniform(100_000,200_000,100)
    minutes=np.ones(100)
    blocked=np.zeros(100,dtype=bool)
    t=74
    initial=state_rows(close,volume,minutes,bm,[t],blocked,p)
    assert initial[0].tolist()==[t] and initial[1].shape==(1,5)
    close[t+1:]=np.nan
    volume[t+1:]=0
    bm[t+1:]*=15
    blocked[t+1:]=True
    after=state_rows(close,volume,minutes,bm,[t],blocked,p)
    np.testing.assert_array_equal(initial[1],after[1])
    np.testing.assert_array_equal(initial[2],after[2])
    blocked[t-3]=True
    assert state_rows(close,volume,minutes,bm,[t],blocked,p)[3]['anchors_blocked_actions']==1


def test_descriptive_price_series_does_not_project_open_marks():
    context=Context.__new__(Context)
    context.db=Mock()
    context.db.query.return_value=[]
    context.recent=date(2026,11,25)
    context.days=[context.recent,date(2026,11,27)]
    context.cutoff=date(2026,11,28)
    context.alpaca=['supplemental']
    context.massive=['monthly']
    context.series('S','issue',include_open=False)
    assert len(context.db.query.call_args_list)==3
    assert all('session,close,volume' in c.args[0] for c in context.db.query.call_args_list)
    context.db.reset_mock()
    context.series('S','issue')
    assert all('session,open,close,volume' in c.args[0] for c in context.db.query.call_args_list)


def test_distance_and_issuer_or_calendar_concentration_filter_admission():
    p,_=policy()
    library=Library.__new__(Library)
    library.p=p
    library.cik=np.array([1,1,2,3,1,1,4])
    library.t=np.array([0,5,1,10,50,101,150])
    days,_,_=grid(date(2019,1,2),date(2020,1,1))
    class ArrowDate:
        def __init__(self,value): self.value=value
        def as_py(self): return self.value
    library.table={'state':[ArrowDate(days[t]) for t in library.t]}
    matrix=np.zeros((7,5)); matrix[:,0]=[0,.04,.06,.08,.1,.12,2.6]
    d,m,coord=distances(matrix,np.zeros(5),np.eye(5))
    np.testing.assert_allclose(d,m)
    assert d[-1] < p['radius'] < coord[-1]
    same,diag=library.nearest(np.array([0,1,4,5]),d,coord,same=True)
    assert same==[0,4,5] and diag['spacing_rejections_visited']==1
    cross,diag=library.nearest(np.arange(7),d,coord,same=False)
    assert cross==[0,3,4]
    assert diag['concentration_rejections_visited']==2


def test_outcomes_keep_missing_separate_from_zero_and_require_dated_identity():
    p,_=policy()
    days=tuple(date(2021,1,1)+timedelta(days=i) for i in range(90))
    t=22
    row={'ticker':'S','cik':8,'t':t,'segment':'8:S'}
    marks={(ticker,day):(px,px*1.04,px*.98,px,'digest') for i,day in enumerate(days)
           for ticker,px in [('S',20+i/10),('IWM',100.)]}
    span={'8:S':(days[0],days[44],8,'figi','S')}
    known_dividends={'S':{days[25]}}
    receipts={'8:S':[(days[0],days[44],'identity')]}
    context=days,{},({},known_dividends,{},{}),set(),receipts
    del marks['S',days[31]]
    result=evaluate_episode(row,marks,span,context,p)
    assert result['source_identity_snapshot_sha256']=='identity'
    short=result['outcomes']['5']
    assert (short['entry'],short['exit'],short['maturity'])==(days[23],days[28],days[29])
    assert short['gross']==pytest.approx(22.8/22.3-1)
    assert short['net']['75']==pytest.approx(short['gross']-.0075)
    assert short['mae']<0<short['mfe'] and short['cash_dividend_dates_excluded']==[days[25]]
    assert result['outcomes']['10']['reason']=='missing_asset_mark_or_unresolved_halt_or_delisting'
    assert 'gross' not in result['outcomes']['10']
    assert result['outcomes']['40']['reason']=='identity_segment_ended_or_terminal_economics_unavailable'


def test_small_samples_and_dependence_diagnostics_are_explicit():
    p,_=policy()
    rows=[{'cik':j//2,'t':j*22,'state':(date(2019,1,1)+timedelta(days=j*31)).isoformat(),
           'market_regime':'low'} for j in range(14)]
    values=[j*.01-.07 for j in range(14)]
    assert mean_sensitivity(rows[:9],values[:9],p) is None
    assert mean_sensitivity(rows,values,p)==mean_sensitivity(rows,values,p)
    bounds=mean_sensitivity(rows,values,p)['q025_q975_of_mean']
    assert bounds[0]<distribution(values)['mean']<bounds[1]
    assert distribution([-.02,0,.02])['positive_frequency']==pytest.approx(1/3)
    assert summarize([],5,p)['status']=='insufficient_comparability_or_independent_windows'
    assert dtw([0,.02,.04],[0,.02,.04],2)==0.
