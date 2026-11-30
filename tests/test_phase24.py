from datetime import date, datetime
from pathlib import Path
import json

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import phase24_formation as formation

    return formation,json.loads(Path('config/phase24_filing_reaction_v1.json').read_text())


def filing(phase,cik,accession,t,form='8-K',items='2.02,9.01'):
    when=datetime.fromisoformat(t)
    return {'cik':cik,'accession':accession,'acceptance_at':when,'acceptance_raw':t,
            'filed_date':when.date(),'form':form,'items':items,'payload_sha256':'a'*64,'source_url':phase.NS+'fixture'}


def test_primary_clock_and_earliest_episode_precede_off_hours_filter(study):
    phase,p=study
    rows=[filing(phase,1,'intraday-earnings','2022-12-05T16:00:00+00:00'),
          filing(phase,1,'later-periodic','2022-12-05T22:00:00+00:00','10-Q'),
          filing(phase,2,'friday-close','2022-12-02T21:00:00+00:00','10-K'),
          filing(phase,3,'early-close-target','2022-11-23T22:00:00+00:00'),
          filing(phase,4,'last-session','2022-12-29T22:00:00+00:00'),
          filing(phase,5,'other-items','2022-12-05T22:00:00+00:00','8-K','12.02,9.01')]
    roster,info=phase.anchors(rows,phase.calendar(),p)
    assert len(roster)==1
    case=roster[0]
    assert case['accession']=='friday-close' and case['prev_session']==date(2022,12,2)
    assert case['decision_session']==date(2022,12,5)
    assert case['maturity_at'].date()==date(2022,12,6)
    assert case['trail_start']<case['prev_session']<case['decision_session']
    assert info['deduplicated_issuer_episodes']==4
    assert info['clock_and_duplicate_exclusions']=={
        'issuer_episode_repeat':1,'inside_regular_session_or_at_open':1,
        'shortened_bordering_session':1,'event_or_maturity_boundary':1}


def test_precise_receipt_before_holdout_requires_matching_clock_and_source(study):
    phase,_=study
    r=filing(phase,1,'original','2022-08-08T21:05:12+00:00')
    assert phase.accepted(r)
    assert not phase.accepted({**r,'acceptance_raw':'2022-08-08T21:05+00:00'})
    assert not phase.accepted({**r,'acceptance_raw':'2022-08-08T21:05:10+00:00'})
    assert not phase.accepted({**r,'acceptance_raw':'2022-13-08T21:05:12+00:00'})
    assert phase.exact_seconds({**r,'source_url':'other source'})
    assert not phase.accepted({**r,'source_url':'other source'})
    assert not phase.accepted(filing(phase,1,'later','2023-01-03T21:05:12+00:00'))


def test_market_formation_rejects_non_session_duplicate_and_reaction_marks(study,tmp_path):
    phase,_=study
    def bar(day,valid=True):
        return {'ticker':'ABC','session':date.fromisoformat(day),'close':30.0,'high':31.0,'low':29.0,'volume':1000.0,
                'valid_ohlcv':valid,'valid_window_start':True,'source_sha256':'a'*64}
    source=tmp_path/'2022-12.parquet'
    pq.write_table(pa.Table.from_pylist([bar('2022-12-01'),bar('2022-12-01',False),bar('2022-12-02'),
                                      bar('2022-12-03'),bar('2022-12-05')]),source)
    sessions=[date(2022,12,d) for d in (1,2,5)]
    with duckdb.connect() as db:
        db.register('trading_days',pa.table({'session':sessions}))
        db.execute('CREATE TEMP TABLE conflicts(ticker VARCHAR,session DATE)')
        phase.stage_bars(db,[str(source)],[{'ticker':'ABC','trail_start':date(2022,12,1),'prev_session':date(2022,12,4)}])
        assert db.execute('SELECT session FROM p24_trailing ORDER BY session').fetchall()==[(date(2022,12,2),)]


def test_nominal_count_cannot_open_labels_when_effective_calendar_support_is_low(study):
    phase,p=study
    train=[{'decision_session':date(2020,1,15),'maturity_at':datetime.fromisoformat('2020-01-16T14:30:00+00:00'),
            'cik':k,'target_index':2} for k in range(1200)]
    test=[]
    for year in (2021,2022):
        for i,mo in enumerate((2,5,8,11)):
            for k in range(400):
                day=date(year,mo,13)
                test.append({'decision_session':day,'maturity_at':datetime(year,mo,14),
                             'target_index':(4*(year-2020)+i)*63,'cik':k})
    samples=train+test
    result=phase.readiness(samples,{'continuous_dated_identity':len(samples)},
                           {'exact_raw_archive_sample_matches':72,'raw_archive_sample_cases':72},p)
    assert result['validation_events']==3200 and result['validation_issuers']==400
    assert [k for k,v in result['checks'].items() if not v]==['effective_coverage']
    assert result['effective_information_proxy']==8 and not result['pass']
