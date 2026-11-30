from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
import json

import pytest

from alpha_engine.disclosures.catalyst_insiders import qualification
from alpha_engine.disclosures.catalyst_metrics import Figure, dated_operating_levels, fiscal_period, operation_figures, outlook_figures, paired_guidance_table, revision
from alpha_engine.disclosures.journal import Journal
from alpha_engine.disclosures.multi_audit import import_audit, prepare_audit, sample
from alpha_engine.disclosures.multi_workflow import FAMILIES, operations, priority
from alpha_engine.disclosures.workflow import record_decision
from alpha_engine.insider.text_compare import FilingParser


def doc(html):
    return {'text':html,'sha256':'1'*64,'url':'https://www.sec.gov/docs/source.htm','document':'source.htm','offset':10,'document_type':'EX-99.1'}


def test_fiscal_clock_and_compatible_revision():
    assert fiscal_period('Full Year FY27 Guidance')=='FY2027'
    assert fiscal_period('Fiscal 2027 fourth quarter ending January 31, 2027')=='FY2027Q4'
    assert fiscal_period('FY 2027 first quarter and full-year outlook') is None
    old=Figure('diluted_eps','adjusted','FY2027','USD',1,2,'issuer_consolidated',())
    assert revision(old,replace(old,low=1.5))==('narrowed',pytest.approx(1/6))
    assert revision(old,old)==('reiterated',0)
    assert revision(old,replace(old,low=1.5,high=2.5))==('raised',pytest.approx(1/3))
    for other in (replace(old,basis='reported'),replace(old,period='FY2027Q4'),replace(old,currency='CAD'),replace(old,scope='segment')):
        assert revision(old,other)==('incompatible',None)


def test_actual_earnings_table_cannot_become_guidance():
    html='''<p>Raises Full Year Fiscal 2027 Outlook</p><p>Third Quarter Highlights</p>
        <p>•Adjusted EBITDA of $311.7 million</p>
        <p>Fiscal 2027 Annual Outlook</p><table><tr><td>Fiscal Year Ending January 30, 2027</td></tr>
        <tr><td>Contract revenues</td><td>$7.66 billion to $7.73 billion</td></tr></table>
        <p>Fourth Quarter Fiscal 2027 Outlook</p><table><tr><td>Non-GAAP Adjusted EBITDA</td><td>$204 million to $218 million</td></tr></table>
        <p>Use of Non-GAAP Financial Measures</p><table><tr><td>Net sales</td><td>$22.9 million</td></tr></table>'''
    figures,_=outlook_figures(doc(html), FilingParser(html).blocks)
    assert [(f.metric,f.period,f.low,f.high) for f in figures]==[('revenue','FY2027',7.66e9,7.73e9),('ebitda','FY2027Q4',204e6,218e6)]


def test_previous_current_columns_preserve_unit_and_accounting_basis():
    html='''<p>Guidance Summary</p><p>(in billions, except percentages and per share amounts)</p>
        <p>Full-Year Guidance</p><table><tr><td>FY27 Previous</td><td>FY27 Updated (% Y/Y)</td></tr>
        <tr><td>Revenue</td><td>$</td><td>192.0</td><td>$</td><td>202.0</td><td>78</td><td>%</td></tr>
        <tr><td>GAAP diluted EPS</td><td>$</td><td>24.37</td><td>$</td><td>28.24</td></tr>
        <tr><td>Non-GAAP diluted EPS</td><td>$</td><td>25.50</td><td>$</td><td>29.68</td></tr></table>'''
    pairs=paired_guidance_table(doc(html),FilingParser(html).blocks)
    assert [(old.basis,old.low,new.high) for old,new in pairs]==[('reported',192e9,202e9),('reported',24.37,28.24),('adjusted',25.5,29.68)]
    mixed=html.replace('FY27 Updated','FY28 Updated')
    assert paired_guidance_table(doc(mixed),FilingParser(mixed).blocks)==[]


def test_operating_prior_rounded_value_and_changed_comparative():
    html='''<p>Quarterly Results</p><p>Dollars in millions, except per share amounts</p><table>
        <tr><td>October 31, 2026</td><td>October 25, 2025</td><td>% Change</td></tr>
        <tr><td>Total Backlog</td><td>$</td><td>12,911</td><td>$</td><td>8,222</td><td>57.0</td><td>%</td></tr></table>'''
    earlier='<p>Record backlog of $8.2 billion as of October 25, 2025</p>'
    data={'operations':operation_figures(doc(html),FilingParser(html).blocks)}
    old=dated_operating_levels(doc(earlier),FilingParser(earlier).blocks)
    prior={'operations':[],'operating_levels':old,'accession':'older','acceptance_at':datetime(2025,11,25,tzinfo=UTC)}
    result=operations(data,[prior])
    assert result['status']=='research_worthy'
    assert result['observations'][0]['previous_original']['matches_new_report_comparative']
    old[0]['current']=7e9
    assert operations(data,[prior])['status']=='incomplete'


@pytest.mark.parametrize(('change','expected'), [
    ({},'verified_direct_open_market'),
    ({'derivative':True},'not_nonderivative_code_p_purchase'),
    ({'code':'A'},'not_nonderivative_code_p_purchase'),
    ({'ownership':'I'},'direct_owner_unverified'),
    ({'evidence':'10b5-1 plan automatic purchase'},'automatic_plan_identified'),
])
def test_form4_deterministic_rejections(change, expected):
    tx={'derivative':False,'code':'P','direction':'A','evidence':'purchased in the open market', 'ownership':'D',
        'value':Decimal('148685.68'),'transaction_date':True,'equity_swap':False,'security_title':'Common Stock',**change}
    filing={'form':'4','plan_10b5_1':False,'remarks':None}
    assert qualification(filing,[(12,'Reported Director','Director',None)],tx,'verified_open_market_purchase')==expected


def candidate(i, family):
    return {'event_id':f'{i}:accession','accession':str(i),'issuer':f'Example {i}','cik':i,'filing_url':'https://www.sec.gov/docs/source.htm',
            'candidate_status':'research_worthy','research_decision':'shortlisted','market_context':{},
            'families':[{'family':family,'status':'research_worthy','reasons':[],'observations':[]}],'evidence':[]}


def test_priority_never_counts_one_company_twice():
    event=candidate(1,'guidance_revision')
    other={**event,'event_id':'1:second','accession':'second'}
    assert len(priority([event,other,candidate(2,'insider_buying')]))==2


def test_audit_blinds_labels_and_reconciles_review_receipt(tmp_path):
    events=[candidate(i,f) for i,f in enumerate(FAMILIES*9)]
    assert len(sample(events))==24
    assert [r['event_id'] for r,_,_ in sample(events)]==[r['event_id'] for r,_,_ in sample(list(reversed(events)))]
    path=tmp_path/'discovery.json'
    path.write_text(json.dumps({'candidates':events}))
    metadata=prepare_audit(tmp_path,path)
    packet=json.loads(Path(metadata['packet']).read_text())
    assert all('machine_status' not in r for r in packet['cases'])
    c=packet['cases'][0]
    answer={'packet_sha256':metadata['packet_sha256'],'reviewer':'fixture reviewer','independent_human_attestation':True,
            'cases':[{'case_id':c['case_id'],'label':'supported','elapsed_seconds':180,'source_url':c['source_urls'][0],
                      'source_location_or_quote':'fixture verified original'}]}
    response=tmp_path/'fixture_response.json'; response.write_text(json.dumps(answer))
    assert json.loads(import_audit(tmp_path,response).read_text())['broad_label_agreements']==1
    answer['cases'][0]['source_url']='https://unsupported.example'
    response.write_text(json.dumps(answer))
    with pytest.raises(ValueError,match='source-supported'):
        import_audit(tmp_path,response)


def test_phase15_selection_rejects_stale_prices_and_freezes_costs(tmp_path):
    t=datetime.now(UTC)
    row=candidate(1,'guidance_revision')
    row.update(phase=15,mode='prospective',information_cutoff=t-timedelta(minutes=1),acceptance_at=t-timedelta(minutes=4),
               first_local_observation=t-timedelta(minutes=2),discovery_at=t-timedelta(minutes=3),source_receipts=[],
               identity={'ticker':'TEST','security_id':'id'},cost_grid_bps=[40,75,150],
               market_context={'latest_session':'2026-11-24','last_completed_session':'2026-11-25'})
    with Journal(tmp_path) as journal:
        journal.append([('candidate','stale',row)])
    with pytest.raises(ValueError,match='latest completed equity session'):
        record_decision(tmp_path,row['event_id'],'selected','Explicit approval',t)
    row['market_context']['latest_session']='2026-11-25'
    with Journal(tmp_path) as journal:
        journal.append([('candidate','fresh',row)])
    decision=record_decision(tmp_path,row['event_id'],'selected','Explicit approval',t)
    assert decision['cost_grid_bps']==[40,75,150]
    assert set(decision['paper_windows'])=={'20','40'}
