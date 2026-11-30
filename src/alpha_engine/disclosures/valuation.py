"""Source-dated valuation arithmetic and editable, joint financial scenarios."""
import math

import numpy as np


def ratio(numerator,denominator):
    if numerator is None or denominator is None or denominator<=0:
        return None
    return numerator/denominator


def net_debt(values):
    debt,cash=values.get('debt_b'),values.get('cash_b')
    return debt-cash if debt is not None and cash is not None else None


def trailing_metrics(price,x):
    shares=x.get('equity_shares_b'); eq=price*shares if shares else None; debt=net_debt(x)
    ev=eq+debt if eq is not None and debt is not None else None
    if ev is not None and x.get('ev_additions_b') is not None:
        ev+=x['ev_additions_b']
    fcf=x.get('trailing_fcf_b'); sales=x.get('trailing_revenue_b'); op=x.get('trailing_operating_income_b')
    income=x.get('trailing_net_income_b'); ebitda=x.get('trailing_ebitda_b')
    if ebitda is None and op is not None and x.get('trailing_da_b') is not None:
        ebitda=op+x['trailing_da_b']
    yoy=ratio(sales,x.get('previous_revenue_b'))
    share_change=ratio(shares,x.get('prior_equity_shares_b'))
    return {'dated_equity_value_b':eq,'simplified_enterprise_value_b':ev,'net_debt_b':debt,
            'trailing_gaap_pe':ratio(price,x.get('trailing_gaap_eps')),'trailing_adjusted_pe':ratio(price,x.get('trailing_adjusted_eps')),
            'management_forward_gaap_pe':ratio(price,x.get('guidance_gaap_eps')),
            'management_forward_adjusted_pe':ratio(price,x.get('guidance_adjusted_eps')),
            'enterprise_to_trailing_revenue':ratio(ev,sales),'enterprise_to_guidance_revenue':ratio(ev,x.get('guidance_annual_revenue_b')),
            'enterprise_to_trailing_ebitda':ratio(ev,ebitda),'trailing_fcf_yield':ratio(fcf,eq),
            'trailing_revenue_growth':yoy-1 if yoy is not None else None,'trailing_operating_margin':ratio(op,sales),
            'ocf_to_net_income':ratio(x.get('trailing_ocf_b'),income),'fcf_to_net_income':ratio(fcf,income),
            'net_dilution':share_change-1 if share_change is not None else None,'trailing_ebitda_basis_b':ebitda}


def validate_cases(cases):
    if len(cases)!=3:
        raise ValueError('Provide exactly three joint scenarios')
    for case in cases:
        for k in ('sales_b','margin','interest_b','other_b','tax','shares_b','pe','ev_ebitda','da_b'):
            if not math.isfinite(case[k]):
                raise ValueError('All scenario inputs must be finite')
        if min(case['sales_b'],case['shares_b'],case['pe'],case['ev_ebitda'])<=0 or not 0<=case['tax']<1:
            raise ValueError('Invalid positive denominator or statutory tax rate')


def scenario(x,debt):
    ebit=x['sales_b']*x['margin']
    pretax=ebit+x['other_b']-x['interest_b']
    taxes=max(pretax,0.)*x['tax']
    income=pretax-taxes
    eps=income/x['shares_b']
    value=(ebit+x['da_b'])*x['ev_ebitda']
    return {'operating_income_b':ebit,'pretax_income_b':pretax,'tax_b':taxes,'net_income_b':income,'eps':eps,
            'earnings_basis_price':eps*x['pe'] if eps>0 else None,
            'enterprise_basis_price':(value-debt)/x['shares_b'] if debt is not None and value>debt and ebit+x['da_b']>0 else None}


def reverse(price,cases,debt,prior_revenue):
    fixed=cases[1]; sales=sorted({c['sales_b'] for c in cases}); margins=sorted({c['margin'] for c in cases})
    pe=[]
    for multiple in sorted({c['pe'] for c in cases}):
        eps=price/multiple
        required_ebit=eps*fixed['shares_b']/(1-fixed['tax'])+fixed['interest_b']-fixed['other_b']
        pe.append({'multiple':multiple,'required_eps':eps,'required_margin_by_sales':{str(s):required_ebit/s for s in sales}})
    ev=[]
    if debt is not None:
        for multiple in sorted({c['ev_ebitda'] for c in cases}):
            required_ebit=(price*fixed['shares_b']+debt)/multiple-fixed['da_b']
            required_sales={str(m):required_ebit/m for m in margins if m>0 and required_ebit>0}
            ev.append({'multiple':multiple,'required_margin_by_sales':{str(s):required_ebit/s for s in sales},
                       'required_revenue_by_margin_b':required_sales,
                       'required_growth_by_margin':{m:r/prior_revenue-1 for m,r in required_sales.items()} if prior_revenue else {}})
    return {'earnings':pe,'enterprise':ev,'fixed_inputs':{k:fixed[k] for k in ('shares_b','tax','interest_b','other_b','da_b')}}


def simulate(cases,debt,*,seed=171809,draws=4000):
    if not 100<=draws<=10000:
        raise ValueError('Use 100 to 10,000 scenario draws')
    rng=np.random.default_rng(seed)
    positions=rng.triangular(0,1,2,draws)
    # A common adverse/base/favorable factor keeps the declared economic dependencies intact.
    keys=('sales_b','margin','interest_b','other_b','tax','shares_b','pe','ev_ebitda','da_b')
    terms={k:np.interp(positions,[0,1,2],[c[k] for c in cases]) for k in keys}
    sales,margin,interest,other,tax,shares,pe,ev_multiple,da=(terms[k] for k in keys)
    ebit=sales*margin; pt=ebit+other-interest; eps=(pt-np.maximum(pt,0)*tax)/shares
    values={'earnings_basis_price':np.where(eps>0,eps*pe,np.nan)}
    if debt is not None:
        price=((ebit+da)*ev_multiple-debt)/shares
        values['enterprise_basis_price']=np.where((price>0)&(ebit+da>0),price,np.nan)
    summary={}
    for name,items in values.items():
        ok=items[np.isfinite(items)]
        summary[name]={'valid_draws':len(ok),'undefined_draws':draws-len(ok),
                       'p10_p50_p90':np.quantile(ok,[.1,.5,.9]).tolist() if len(ok) else None}
    return {'draws':draws,'seed':seed,'basis':'Assumed triangular joint scenario factor. Quantiles are conditional valuation sensitivities.',
            'quantiles':summary}


def value_company(price,inputs):
    values=inputs.get('observed',{}); multiples=trailing_metrics(price,values)
    cases=inputs.get('scenarios'); output={'observed_metrics':multiples,'data_context':inputs.get('valuation_basis')}
    if cases:
        validate_cases(cases)
        debt=inputs.get('scenario_net_debt_b',net_debt(values))
        output.update(scenarios=[{'inputs':c,**scenario(c,debt)} for c in cases],
                      reverse=reverse(price,cases,debt,values.get('trailing_revenue_b')),
                      simulation=simulate(cases,debt),scenario_net_debt_b=debt)
    if inputs.get('runway'):
        c=inputs['runway']; liquid=c['starting_cash_and_securities_b']-c['known_subsequent_payment_b']
        equity=price*values['equity_shares_b']
        output['runway']={'starting_after_known_payment_b':liquid,'months_at_assumed_quarterly_burn':{
            str(b):3*max(0,liquid-c['cash_reserve_b'])/b for b in c['quarterly_burn_b']},
            'market_equity_less_illustrative_liquidity_b':equity-liquid,'assumptions':c}
    return output


def cash_scenarios(price, assumption):
    """Value three explicit annual equity-cash cases and reverse the reference case."""
    if not math.isfinite(price) or price<=0 or not isinstance(assumption.get('fiscal_period'),str):
        raise ValueError('Cash scenarios require a verified positive price and a fiscal period')
    cases = assumption['cases']
    names = ('downside','reference','upside')
    if tuple(c.get('name') for c in cases) != names:
        raise ValueError('Use ordered downside, reference and upside cash assumptions')
    fields = ('revenue_b','operating_margin','operating_cash_to_ebit','capex_b','starting_cash_b','minimum_cash_b',
              'new_debt_b','debt_repayments_b','new_equity_proceeds_b','starting_shares_b','incremental_shares_b','price_to_fcf')
    results = []
    for case in cases:
        if any(type(case.get(k)) not in (float,int) or not math.isfinite(case[k]) for k in fields):
            raise ValueError('Cash assumption requires every finite input in its declared units')
        if (min(case[k] for k in ('revenue_b','starting_shares_b','price_to_fcf')) <= 0
                or min(case[k] for k in fields if k!='operating_margin') < 0 or not -1 <= case['operating_margin'] <= 1
                or case['new_equity_proceeds_b'] > 0 and case['incremental_shares_b'] == 0):
            raise ValueError('Cash assumptions have incompatible units, dilution or denominator signs')
        ebit = case['revenue_b']*case['operating_margin']
        ocf = ebit*case['operating_cash_to_ebit']
        fcf = ocf-case['capex_b']
        shares = case['starting_shares_b']+case['incremental_shares_b']
        end_cash = case['starting_cash_b']+fcf+case['new_debt_b']-case['debt_repayments_b']+case['new_equity_proceeds_b']
        gap = max(0.,case['minimum_cash_b']-end_cash)
        value = fcf*case['price_to_fcf']/shares if fcf>0 and not gap else None
        results.append({'name':case['name'],'inputs':{k:case[k] for k in fields},'operating_income_b':ebit,
                        'operating_cash_flow_b':ocf,'free_cash_flow_b':fcf,'ending_cash_b':end_cash,'unfunded_cash_gap_b':gap,
                        'diluted_shares_b':shares,'implied_equity_value_per_share':value})
    ref = results[1]; inputs = ref['inputs']; shares = ref['diluted_shares_b']
    required = price*shares/inputs['price_to_fcf']
    margin, conv = inputs['operating_margin'],inputs['operating_cash_to_ebit']
    required_ocf = required+inputs['capex_b']
    prices = [r['implied_equity_value_per_share'] for r in results if r['implied_equity_value_per_share'] is not None]
    return {'availability_at':assumption['available_at'],'fiscal_period':assumption['fiscal_period'],
            'scope':'issuer_consolidated','unit':'USD','basis':'illustrative_annual_equity_cash_cases',
            'cases':results,'defined_case_price_low_high':[min(prices),max(prices)] if prices else None,
            'reverse_reference':{'required_fcf_b':required,'required_ocf_b':required_ocf,
                 'required_revenue_b':ratio(required_ocf,margin*conv),
                 'required_operating_margin':ratio(required_ocf,inputs['revenue_b']*conv)},
            'reference_mechanical_price_sensitivity':{
                 'one_percentage_point_operating_margin':inputs['revenue_b']*.01*conv*inputs['price_to_fcf']/shares,
                 'one_percentage_point_ocf_to_ebit':ref['operating_income_b']*.01*inputs['price_to_fcf']/shares,
                 'one_hundred_million_more_capex':-.1*inputs['price_to_fcf']/shares,
                 'one_percent_more_diluted_shares':ref['implied_equity_value_per_share']/1.01-ref['implied_equity_value_per_share']
                     if ref['implied_equity_value_per_share'] is not None else None}}
