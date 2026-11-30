from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from alpha_engine.data.providers.sec import parse_facts
from alpha_engine.disclosures.catalyst_insiders import qualification
from alpha_engine.insider.ownership_xml import parse_original
from alpha_engine.insider.rules import trading_plan_disclosed


def test_cytosorbents_linked_footnote_disqualifies_with_no_checkbox():
    form=b"""ACCESSION NUMBER: 0001104659-22-072979
FILED AS OF DATE: 20220621
<ACCEPTANCE-DATETIME>20220621163054
<ownershipDocument>
<documentType>4</documentType><issuer><issuerCik>1175151</issuerCik></issuer>
<reportingOwner><reportingOwnerId><rptOwnerCik>1442786</rptOwnerCik></reportingOwnerId></reportingOwner>
<nonDerivativeTable><nonDerivativeTransaction>
<securityTitle><value>Common Stock</value></securityTitle>
<transactionDate><value>2022-06-16</value></transactionDate>
<transactionCoding><transactionCode>P</transactionCode></transactionCoding>
<transactionAmounts><transactionShares><value>2221</value></transactionShares>
<transactionPricePerShare><value>1.85</value><footnoteId id="F1"/></transactionPricePerShare>
<transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode></transactionAmounts>
<ownershipNature><directOrIndirectOwnership><value>D</value></directOrIndirectOwnership></ownershipNature>
</nonDerivativeTransaction></nonDerivativeTable>
<footnotes><footnote id="F1">These were open market purchases made pursuant to a trading plan adopted by the reporting person that is intended to comply with Rule 10b5-1(c).</footnote></footnotes>
</ownershipDocument>"""
    filing,owners,footnotes,[tx]=parse_original(form,'0001104659-22-072979')
    assert filing['plan_10b5_1'] is None and tx['value']==Decimal('4108.85')
    assert tx['refs']==['F1'] and trading_plan_disclosed(filing,tx)
    assert qualification(filing,owners,tx,'verified_open_market_purchase')=='automatic_plan_identified'
    unlinked={**tx,'refs':[],'evidence':'An open market purchase.'}
    assert qualification(filing,owners,unlinked,'verified_open_market_purchase')=='verified_direct_open_market'
    assert not trading_plan_disclosed(filing,{**tx,'evidence':'These purchases were not made pursuant to a Rule 10b5-1 trading plan.'})
    assert not trading_plan_disclosed(filing,{**tx,'evidence':'The rules include Rule 10b5-1(c).'})
    assert trading_plan_disclosed({**filing,'plan_10b5_1':True},unlinked)


@pytest.fixture
def correction(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import phase23_source_corrections
    return phase23_source_corrections


def filing(amount,scale=''):
    return f'''<xbrli:context id="AsOf2021-03-31"><xbrli:entity><xbrli:identifier>0000889348</xbrli:identifier></xbrli:entity>
      <xbrli:period><xbrli:instant>2021-03-31</xbrli:instant></xbrli:period></xbrli:context>
      <xbrli:unit id="USD"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>
      The amount allocated to the remaining performance obligations was approximately $<span>
      <ix:nonFraction name="us-gaap:RevenueRemainingPerformanceObligation" contextRef="AsOf2021-03-31" unitRef="USD" {scale}>{amount}</ix:nonFraction>
      million</span>.'''


def test_cpi_keeps_archived_raw_amount_and_reconciles_narrative_only_for_exact_fact(correction):
    raw=[{'val':163,'accn':'0001387131-21-012246','end':'2021-03-31','filed':'2021-12-27'}]
    facts={'us-gaap':{correction.TAG:{'units':{'USD':raw}}}}
    (fact,)=parse_facts(889348,facts,date(2021,1,1),date(2023,1,1))
    assert fact.value_raw=='163'
    mismatch=correction.scale_conflict(filing(163),'2021-03-31')
    assert mismatch['raw_usd']==163 and mismatch['narrative_usd']==163_000_000
    data={'fact_usd':fact.value_raw,'cik':fact.cik,'accession':fact.accession,'period':fact.period_end,'unit':fact.unit}
    after=correction.exact_amount(data,cik=889348,accession=fact.accession,period='2021-03-31',
                                  raw_usd=mismatch['raw_usd'],narrative_usd=mismatch['narrative_usd'])
    assert data['fact_usd']==after['fact_usd']=='163' and 'reported_narrative_usd' not in data
    assert after['reported_narrative_usd']=='163000000'
    policy={'minimum_rpo_denominator_usd':10_000_000}
    assert correction.growth(Decimal(127_000_000),Decimal(after['reported_narrative_usd']),policy)==pytest.approx(Decimal('-.22085889570552147239'))
    with pytest.raises(ValueError,match='does not match'):
        correction.exact_amount(data,cik=889348,accession=fact.accession,period='2020-03-31',
                                raw_usd=Decimal(163),narrative_usd=Decimal(163_000_000))
    assert correction.scale_conflict(filing(163,'scale="6"'),'2021-03-31') is None
    assert correction.scale_conflict(filing(163).replace('million','dollars'),'2021-03-31') is None
    assert correction.scale_conflict(filing(163).replace('</xbrli:entity>','<xbrli:segment/></xbrli:entity>'),'2021-03-31') is None


def test_scale_diagnostic_only_flags_and_handles_overstatement(correction):
    aar=correction.scale_conflict(filing(750,'scale="9"'),'2021-03-31')
    assert aar['raw_usd']==750_000_000_000 and aar['narrative_usd']==750_000_000
    event={'accession':'fixture','current':{'fact_usd':'750000000000'},'prior':{'fact_usd':'1000000000'}}
    _,flags=correction.rpo_outliers([event])
    assert len(flags)==1 and flags[0]['current']['fact_usd']=='750000000000'
