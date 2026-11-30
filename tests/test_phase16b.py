from datetime import date, timedelta
from types import SimpleNamespace
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from alpha_engine.features.analogue_forecast import Distribution, eligible_donors, estimate, mixture_weights, reference_roster, score_one
from alpha_engine.features.analogue_state import BASIS_START
from alpha_engine.features.research_universe import LOCK
from alpha_engine.features.source import grid

ROOT=Path(__file__).resolve().parents[1]
P=json.loads((ROOT/'config/phase16b_distribution_v1.json').read_text())


def test_empirical_crps_matches_weighted_pairs_and_support():
    dist=Distribution.empirical([.3,-.2,.1],[1,3,2])
    y=.04
    brute=dist.weights@abs(dist.values-y)-.5*np.sum(np.outer(dist.weights,dist.weights)*abs(dist.values-dist.values[:,None]))
    assert dist.crps(y)==pytest.approx(brute)
    assert Distribution.empirical([.2],[1]).crps(.05)==pytest.approx(.15)
    assert dist.quantiles([0,.49,.5,.51,1]).tolist()==[-.2,-.2,-.2,.1,.3]
    assert dist.positive()==pytest.approx(.5)
    with pytest.raises(ValueError,match='positive weights'):
        Distribution.empirical([.2],[0])


def test_strict_chronology_and_query_and_issuer_exclusions():
    t=np.array([57,58,50,48,47,101])
    cik=np.array([1,2,3,6,5,7])
    lib=SimpleNamespace(eligible=np.arange(6),t=t,cik=cik)
    excluded=np.array([False,False,False,True,False,False])
    assert eligible_donors(lib,{'t':100,'cik':3},excluded,P).tolist()==[0,4]


def test_roster_spacing_and_block_concentration_are_seeded():
    t=np.arange(160)
    cik=np.arange(160)%32
    lib=SimpleNamespace(t=t,cik=cik,identifier=lambda i:{'t':int(t[i]),'cik':int(cik[i])})
    sample=lambda:reference_roster(lib,np.arange(160),np.random.default_rng(5),P)
    rows=sample()
    assert rows==sample()
    for r in rows:
        assert sum(j['t']//42==r['t']//42 for j in rows)<=P['reference_block_cap']
        assert all(abs(r['t']-j['t'])>=42 for j in rows if j['cik']==r['cik'] and j!=r)


def episodes(start,count):
    return [{'key':str(i+start),'t':(i+start)*42,'cik':i+start,'market_regime':'middle',
             'state':(date(2020,1,1)+timedelta(days=(i+start)*7)).isoformat(),'euclidean_rms':i/10}
            for i in range(count)]


def test_shrinkage_mixes_empirical_support_and_abstains_without_reference():
    analogues=episodes(0,12)
    base=episodes(12,24)
    broad=episodes(36,25)
    kernel,mix,_,n,share=mixture_weights(analogues,base,P,1)
    assert mix.sum()==pytest.approx(1.)
    assert mix[:12].sum()==pytest.approx(n/(n+P['prior_strength']))
    assert mix[:12]==pytest.approx(share*kernel)
    assert kernel[0]>kernel[-1]
    labels={row['key']:{'20':{'status':'observed_price_only','gross':value,'relative':value}}
            for group,value in ((analogues,.10),(base,-.05),(broad,.025)) for row in group}
    roster={'neighbors':analogues,'regime_volatility':base,'unconditional':broad}
    result=estimate(roster,labels,20,P,1)
    model=result['models']['analogue_shrunk']['relative']
    assert np.dot(model['values'],model['weights'])==pytest.approx(share*.10+(1-share)*(-.05))
    scores=score_one(result['models'],{'gross':0,'relative':0},P)
    assert scores['analogue_shrunk']['relative']['brier_positive']==pytest.approx(share**2)
    labels[base[0]['key']]['20']={'status':'censored','reason':'fixture_missing'}
    failed=estimate(roster,labels,20,P,1)
    assert failed['reasons']==['insufficient_regime_volatility_support']
    assert failed['support']['regime_volatility']['censors']=={'fixture_missing':1}


def test_registered_seal_rejects_changed_roster_and_same_day_maturity(tmp_path):
    spec=importlib.util.spec_from_file_location('test_phase16b_runner',ROOT/'scripts/run_phase16b.py')
    runner=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    days,_,_=grid(BASIS_START,LOCK)
    query={'key':'q','cik':1,'t':158,'state':days[158]}
    donor={'key':'candidate','cik':2,'t':115,'state':days[115]}
    roster={'query':query,'neighbors':[donor],'unconditional':[],'regime_volatility':[]}
    runner.verify_roster([roster],P)
    donor.update(t=116,state=days[116])
    with pytest.raises(ValueError,match='chronology'):
        runner.verify_roster([roster],P)
    runner.seal(tmp_path,'sample',{'example':1},{'registration':'test'})
    runner.check(tmp_path,'sample',{'registration':'test'})
    (tmp_path/'sample.json').write_text('{}')
    with pytest.raises(ValueError,match='changed'):
        runner.check(tmp_path,'sample',{'registration':'test'})
