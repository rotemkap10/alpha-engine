"""Compact local decision dossiers with source context and explicit assumption tables."""
from alpha_engine.features.analogue_report import fmt


def dollars(value):
    return 'unavailable' if value is None else f'${value/1e9:,.3f}B'


def simple_report(out):
    if out['status']!='forecast':
        return 'Unavailable. '+out['reason'].replace('_',' ')+'.'
    x=out['baseline_margin']; guidance=out.get('guidance'); learned=out.get('learned')
    sections=[f'{out["target_period"]} revenue persistence projects **{dollars(out["baseline_revenue_usd"])}** at **{fmt(out["baseline_growth"])} YoY** on a {dollars(out["denominator_usd"])} prior comparable-quarter denominator. '+
              (f'GAAP operating-margin persistence is {fmt(x)}. ' if x is not None else '')+
              ('A qualified learned model supplies a separate research estimate. ' if learned else 'The registered study advanced zero learned models. ')+
              'No calibrated company-specific interval. The archived out-of-fold revenue baseline residual P10–P90 is **'+
              ' to '.join(fmt(z,'pp') for z in out['historical_baseline_residual_q10_q90'])+'** across the entire eligible historical panel.']
    if guidance:
        low,high=guidance['usd_range']
        g=f'a midpoint of {dollars(low)}' if low==high else f'{dollars(low)}–{dollars(high)}'
        section=f'Issuer guidance for the same fiscal quarter is {g}. Its midpoint is {out["gap_from_guidance_midpoint_usd"]/1e9:+.2f}B versus persistence. This is a model-to-management difference. [Issuer guidance]({guidance["source"]})'
        sections.append(section)
    if learned:
        sections.extend(f'{k} learned estimate {fmt(v["prediction"])} using {v["model"]}.' for k,v in learned.items())
    return '\n\n'.join(sections)


def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join('---' for _ in header)+' |']+
                     ['| '+' | '.join(str(x) for x in r)+' |' for r in rows])


def valuation_report(value):
    sections=[value.get('data_context') or 'Normalized financial context is incomplete.']
    m=value.get('observed_metrics',{}); observed=[]
    for key,n in m.items():
        if n is None:
            continue
        units='B' if key.endswith('_b') else '%' if key.endswith(('yield','growth','margin','dilution')) else '×'
        rendered=(f'${n:,.2f}B' if units=='B' else f'{n:.1%}' if units=='%' else f'{n:.2f}×')
        observed.append(f'{key.removesuffix("_b").replace("_"," ")} {rendered}')
    if observed:
        sections.append('**Observed-input arithmetic**  '+'. '.join(observed)+'.')
    if value.get('scenarios'):
        q=value['scenarios']
        sections.append(table(['Case','Revenue','Op. margin','Net income','Diluted EPS','Assumed P/E','P/E sensitivity','EV sensitivity'],[
            [label,f'${s["inputs"]["sales_b"]:.2f}B',fmt(s['inputs']['margin']),f'${s["net_income_b"]:.2f}B',f'${s["eps"]:.2f}',
             f'{s["inputs"]["pe"]:.0f}×',f'${s["earnings_basis_price"]:.2f}' if s['earnings_basis_price'] is not None else '—',
             f'${s["enterprise_basis_price"]:.2f}' if s['enterprise_basis_price'] is not None else '—']
            for label,s in zip(('Adverse','Central','Favorable'),q,strict=True)]))
        fixed=value['reverse']['fixed_inputs']; r=value['reverse']['earnings']; sales=list(r[0]['required_margin_by_sales'])
        sections.append('To equal the observed quote, hold the central diluted share count, tax, interest and other income assumptions fixed. '
                        f'These are {fixed["shares_b"]*1000:.1f}M shares, tax {fixed["tax"]:.0%}, interest ${fixed["interest_b"]:.3f}B and other pretax ${fixed["other_b"]:.3f}B.')
        sections.append(table(['Assumed P/E','Required EPS',*[f'Margin at ${s}B' for s in sales]],
            [[f'{v["multiple"]:g}×',f'${v["required_eps"]:.2f}',*[f'{n:.1%}' for n in v['required_margin_by_sales'].values()]] for v in r]))
        ev=value['reverse']['enterprise']; debt=value['scenario_net_debt_b']
        if ev:
            sections.append(f'Enterprise method holds net debt at ${debt:.3f}B and D&A at ${fixed["da_b"]:.3f}B. Growth sensitivity by operating margin is in the numerical appendix.')
            sections.append(table(['Assumed EV/EBITDA',*[f'Revenue at {float(x):.1%} margin' for x in ev[0]['required_revenue_by_margin_b']]],
                    [[f'{item["multiple"]:g}×',*[f'${x:.2f}B' for x in item['required_revenue_by_margin_b'].values()]] for item in ev]))
        for method,z in value['simulation']['quantiles'].items():
            if z['p10_p50_p90']:
                sections.append(f'4,000 assumed joint scenarios, {method.replace("_"," ")} P10/P50/P90 '
                    +'/'.join(f'${a:.2f}' for a in z['p10_p50_p90'])+'. Assumption sensitivities carry no statistical share-price probabilities.')
    if value.get('runway'):
        w=value['runway']; values=w['months_at_assumed_quarterly_burn']
        sections.append(f'After the known payment, the illustrative starting cash and securities balance is ${w["starting_after_known_payment_b"]:.3f}B. '
                        f'At the stated reserve, the burn scenarios imply '+', '.join(f'{a:.1f} months at ${float(k)*1000:g}M per quarter' for k,a in values.items())+'. '
                        f'The dated equity estimate exceeds illustrative liquidity by ${w["market_equity_less_illustrative_liquidity_b"]:.2f}B. That difference places no probability on approval or commercial success.')
    return '\n\n'.join(s for s in sections if s)


def build_packet(event,details,config,prior_dir,quant_link):
    from .economic_intelligence import report_lines

    t=event['ticker']; old=prior_dir/'phase15b/packets'/f'{t}.md'
    if event.get('cohort') and old.is_file():
        title,body=old.read_text().rstrip().split('\n',1)
        body=title+'\n\n*Phase 15B filing review. The updated external evidence and expectation comparisons follow below.*\n'+body
    else:
        family=', '.join(x['family'].replace('_',' ') for x in event.get('families',[]))
        body=f'# {event["issuer"]} ({t})\n\n**Catalyst** {family}. {event.get("thesis","")}\n\n'
        body+='\n'.join(f'- [Original disclosure {i}]({r["url"]})' for i,r in enumerate(event.get('source_receipts',[])[:5],1) if r.get('url'))
    blocks=[body,'## Decision and external evidence',config.get('decision','Review the new disclosure and primary evidence.'),
            '**Strongest counter-thesis.** '+config.get('risk',' '.join(event.get('counter_thesis',[])) or 'Commercial execution and price attribution remain unresolved.'),
            '**Open evidence requests.** '+config.get('missing','Obtain official earnings materials, prior guidance and any timestamped expectations.' )]
    for x in details['external']:
        blocks.append(f'{x["finding"]} [{x["kind"].replace("_"," ")} · {x["location"]}]({x["url"]})')
    if lines := report_lines(details.get('economic_assessment')):
        blocks.extend(['## Economic assessment','\n'.join(f'- {x}' for x in lines[:6])])
    blocks.extend(['## Business forecast, guidance and valuation','**Current outlook**  '+simple_report(details['forecast']),
            '**Reconstructed pre-disclosure baseline**  '+simple_report(details['pre_disclosure']),
            'A pre-disclosure baseline uses the conservative start of the indexed disclosure day. Later documents and subsequent price marks are excluded from that reconstruction.'])
    actual=details.get('subsequently_reported_business')
    if actual:
        blocks.append(f'Subsequently reported comparable revenue was **{dollars(actual["reported_revenue_usd"])}**. Its difference from the pre-disclosure baseline was **{actual["difference_from_pre_disclosure_baseline_usd"]/1e9:+.2f}B**. [Original figure]({actual["source"]["document_url"]})')
    blocks.extend(['### Valuation sensitivity',valuation_report(details['valuation'])])
    blocks.extend(['## Price, historical risk and review',details['quant_summary'],
                   'Phase 16B found inconclusive incremental 20-session price forecasting skill. The analogue distribution remains descriptive research context.',
                   f'[Price chart, analogue examples and matched historical controls]({quant_link})' if quant_link else 'A compatible analogue report is unavailable.',
                   'For human review, verify the catalyst and its previous disclosure, identify the highest-value missing source, and record one falsifiable checkpoint.'])
    content='\n\n'.join(blocks)+'\n'
    if len(content.encode())>18000:
        raise ValueError(f'Packet for {t} exceeds the 18 KB local evidence budget')
    return content
