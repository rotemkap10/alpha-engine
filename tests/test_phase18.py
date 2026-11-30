from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
import json

import numpy as np
import pytest

from alpha_engine.disclosures.business_research import register_business, reviewed_sources, settle_business, supplementary
from alpha_engine.disclosures.journal import Journal
from alpha_engine.disclosures.valuation import reverse, scenario, simulate, trailing_metrics
from alpha_engine.features.business_evaluation import check_clock, fit_transform, transform
from alpha_engine.features.business_forecast import first_reports, same_quarter


def test_original_first_period_and_scope_alignment():
    cutoff=datetime(2022,8,1,tzinfo=UTC)
    a={'metric':'revenue','fiscal_year':2022,'fiscal_quarter':2,'value':Decimal(20),'concept':'Revenues','unit':'USD',
       'period_start':date(2022,4,1),'period_end':date(2022,6,30),'available_at':cutoff}
    late={**a,'value':Decimal(88),'available_at':cutoff+timedelta(days=30)}
    assert first_reports([late,a])=={('revenue',8089):a}
    prior={**a,'period_start':date(2021,4,1),'period_end':date(2021,6,30)}
    assert same_quarter(a,prior)
    assert not same_quarter(a,{**prior,'concept':'SalesRevenueNet'})
    assert not same_quarter(a,{**prior,'period_start':date(2021,1,1)})


def test_holdout_and_transformation_are_strict():
    stop=datetime(2023,1,1,tzinfo=UTC)
    row=dict(zip(('latest_predictor_proxy','issued_at','published_proxy','matures_at'),
                 ((stop-timedelta(days=d)).isoformat() for d in (50,49,2,1)),strict=True))
    check_clock(row,stop)
    with pytest.raises(ValueError,match='2023'):
        check_clock({**row,'matures_at':stop.isoformat()},stop)
    train=np.array([[0,1,2,3,np.nan,-1,0,1,0],[1,2,3,4,-1,0,0,0,1],[2,3,4,5,0,1,0,1,0]])
    p=fit_transform(train)
    a=transform([[100,200,100,100,np.nan,-10,1,0,0]],p)
    assert a.shape==(1,11) and a[0,-2]==1 and np.isfinite(a).all()
    assert p['median'][4]==-.5


def test_earnings_and_ev_reverse_val_and_correlated_sampling():
    case={'sales_b':10.,'margin':.1,'interest_b':.1,'other_b':-.1,'tax':.25,'shares_b':.1,'pe':10,'ev_ebitda':8,'da_b':.2}
    y=scenario(case,.2)
    assert y['net_income_b']==pytest.approx(.6) and y['earnings_basis_price']==pytest.approx(60)
    r=reverse(y['earnings_basis_price'],[case]*3,.2,8)
    assert r['earnings'][0]['required_margin_by_sales']['10.0']==pytest.approx(.1)
    re=reverse(y['enterprise_basis_price'],[case]*3,.2,8)
    assert re['enterprise'][0]['required_revenue_by_margin_b']['0.1']==pytest.approx(10)
    assert simulate([case]*3,.2,draws=100)['quantiles']['earnings_basis_price']['p10_p50_p90']==pytest.approx([60]*3)
    assert trailing_metrics(40,{'trailing_gaap_eps':-1})['trailing_gaap_pe'] is None


def test_source_is_day_buffered_and_supplement_has_original_provenance():
    ref={'kind':'issuer_release','published':'2026-11-24','url':'https://example.org/returns','location':'Statements','finding':'Reported official results.'}
    config={'evidence':[ref],'reported_quarters':[{'year':2026,'quarter':3,'start':'2026-07-01','end':'2026-09-30',
             'sales_b':1.4,'operating_b':-.2,'concept':'Revenues','source':0}]}
    assert not supplementary(config,datetime(2026,11,24,20,tzinfo=UTC),123)
    a,b=supplementary(config,datetime(2026,11,25,1,tzinfo=UTC),123)
    assert a['available_at']==datetime(2026,11,25,tzinfo=UTC)
    assert b['value']==-200000000 and b['document_url']==ref['url']
    with pytest.raises(ValueError,match='HTTPS'):
        reviewed_sources({'evidence':[{**ref,'url':'file:///tmp/private'}]},datetime(2026,11,25,tzinfo=UTC))


def test_business_ledger_idempotence_and_guidance_correction(tmp_path):
    now=datetime(2026,11,28,tzinfo=UTC)
    forecast={'status':'forecast','reconstructed_pre_disclosure':False,'target_slot':1,'model_version':'registered',
              'baseline_revenue_usd':150,'guidance':{'usd_range':[130,160]}}
    event={'cik':15,'ticker':'DEMO','event_id':'source'}
    with Journal(tmp_path/'ledger') as j:
        assert register_business(j,event,forecast,now)==1
        for _ in range(2):
            assert register_business(j,event,{**forecast,'guidance':{'usd_range':[145,145]}},now)==0
        assert len(j.values('business_forecast'))==len(j.values('business_guidance_correction'))==1
        assert not j.values('observation_registration') and not j.values('business_actual')


def test_later_reviewed_original_settles_business_only(tmp_path,monkeypatch):
    from alpha_engine.disclosures import business_research
    monkeypatch.setattr(business_research,'originals',lambda *a,**kw:[])
    issued=datetime(2026,11,28,tzinfo=UTC)
    revised=datetime(2027,2,8,tzinfo=UTC)
    forecast={'status':'forecast','reconstructed_pre_disclosure':False,'target_slot':8107,'model_version':'registered',
              'baseline_revenue_usd':150e6,'target_period':'FY2026 Q4','denominator_start':date(2025,10,1),
              'denominator_end':date(2025,12,31),'denominator_concept':'Revenues'}
    source={'kind':'issuer_release','published':'2027-02-05','url':'https://example.org/results','location':'GAAP results','finding':'Reported results.'}
    fact={'year':2026,'quarter':4,'start':'2026-10-01','end':'2026-12-31','sales_b':.25,'operating_b':-.025,'concept':'Revenues','source':0}
    evidence={'DEMO':{'evidence':[source],'reported_quarters':[fact]}}
    with Journal(tmp_path/'journal') as j:
        assert register_business(j,{'cik':15,'ticker':'DEMO','event_id':'source'},forecast,issued)==1
        assert settle_business(j,None,issued,evidence)==0
        assert settle_business(j,None,revised,evidence)==1
        assert settle_business(j,None,revised,evidence)==0
        result=j.values('business_actual')[0]
        assert result['status']=='observed_original' and result['actual_revenue_usd']==250e6 and result['actual_margin']==-.1
        assert not j.values('observation_outcome')
