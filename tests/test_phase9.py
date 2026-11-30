"""Regression checks for research clocks and known mathematical paths."""
from datetime import date

import numpy as np

from alpha_engine.features.phase9_price import excursions, model, trailing, trend
from alpha_engine.features.phase9_text import allocate, similarity, trigram_counts, verified_in_source
from alpha_engine.features.return_labels import Adjustment, Window
from alpha_engine.insider.text_compare import FilingParser


def test_event_residual_uses_only_complete_pre_event_ols_sample():
    market = np.tile([-0.02, 0.01, -0.01, 0.03],15)
    stock = .001 + 1.25*market + np.tile([.009,-.006,.012,-.003,.006],12)
    design = np.column_stack((np.ones(60),market))
    alpha,beta = np.linalg.lstsq(design,stock,rcond=None)[0]
    residual = stock-design@[alpha,beta]
    sigma = np.sqrt(sum(residual**2)/58)
    for outcome in (-.08,.09):
        z, b, _, s, _, valid = model(stock[None,:],market[None,:],np.array([outcome]),np.array([-.009]))
        assert valid[0]
        assert np.isclose(b[0],beta)
        assert np.isclose(s[0],sigma)
        assert np.isclose(z[0],(outcome-alpha+beta*.009-residual.mean())/sigma)
    assert not model(stock[None,:],np.zeros((1,60)),np.array([.01]),np.array([.01]))[-1][0]


def test_trailing_slice_excludes_event_and_regression_reproduces_log_trend():
    time = np.arange(100)
    log_price = 1.2+.02*time
    p = trailing(log_price,np.array([80]),60)
    assert p[0,-1]==log_price[79]
    slope,r_squared,err = trend(p)
    assert np.isclose(slope[0],.02)
    assert np.isclose(r_squared[0],1)
    assert np.isclose(err[0],0)


def test_excursion_applies_split_only_inside_hold_and_handles_missing_marks():
    days = [date(2022,9,d) for d in (1,2,6,7,8)]
    ix = dict(zip(days,range(5)))
    window = Window(days[0],2,days[1],days[3],days[4])
    splits = [Adjustment(days[2],("fixture",),2.)]
    a,b = excursions(window,splits,[(90,105),(52,60)],days,ix,100)
    assert np.isclose(a,-.10)
    assert np.isclose(b,.20)
    assert excursions(window,splits,[(90,105),None],days,ix,100)==(None,None)


def test_normalized_trigram_similarity_skips_hidden_and_nested_table_text():
    markup = """<p>Revenues improved to $500 million.</p>
        <table><tr><td><p>Eight invisible table terms</p></td></tr></table>
        <p style="display:none">Hidden content should disappear from scoring.</p>"""
    left,n,spans = trigram_counts(FilingParser(markup).blocks)
    right,m,_ = trigram_counts(FilingParser("<p>Revenues improved to $600 million.</p>").blocks)
    assert n==m==5 and len(spans)==1
    assert similarity(left,right)==1
    different,_,_ = trigram_counts(FilingParser("<p>Operating cash advanced for local outlets.</p>").blocks)
    assert similarity(left,different)==0


def test_original_source_audit_reads_nested_inline_fiscal_period_tag():
    html = """<ix:nonnumeric name="dei:documentperiodenddate">December 31,
        <ix:nonnumeric name="dei:documentfiscalyearfocus">2021</ix:nonnumeric></ix:nonnumeric>
        <ix:nonnumeric name="dei:entitycentralindexkey">00001234</ix:nonnumeric>
        <ix:nonnumeric name="dei:documenttype">10-K</ix:nonnumeric>
        <ix:nonnumeric name="dei:documentfiscalperiodfocus">FY</ix:nonnumeric>
        <p>Item 7. Management's Discussion and Analysis</p>
        <p>The company saw changes in operations during the year.</p>
        <p>Item 7A. Market Risk</p>"""
    start = html.index("Item 7.")
    end = html.index("Item 7A.")
    result = verified_in_source(html,{"cik":1234,"form":"10-K","period_end":"2021-12-31"},
                               {"heading_span":[start,start+6],"next_heading_span":[end,end+7],"included_spans":[]})
    assert result["same_cik_form_period_by_source_tags"]
    assert result["section_boundary_from_original"]
    fields = FilingParser(html).fields
    assert "".join(fields["dei:documentperiodenddate"][0]).split()[-1]=="2021"


def test_text_composite_allocates_top_fifth_before_censoring():
    rows = [{"event":date(2022,5,2),"security_id":str(i),"momentum":float(i),"text_stability":1.,
             "path_60":i!=4} for i in range(5)]
    weighted = allocate(rows)
    assert np.isclose(sum(r["weight_D"] for r in weighted),1)
    assert np.isclose(weighted[-1]["weight_D"],1)
    assert not weighted[-1]["path_60"]
