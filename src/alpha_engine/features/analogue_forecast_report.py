"""Extend the Phase 16A local reports with conditional distributions and validation."""
from html import escape

from .analogue_report import CSS, fmt, table

LABELS={'unconditional':'Expanding unconditional','regime_volatility':'Market regime and stock volatility',
        'analogue_raw':'Distance-weighted analogue','analogue_shrunk':'Shrunk analogue'}


def diagnostic_line(diag):
    primary=diag['horizons']['20']; secondary=diag['horizons']['40']
    if diag['primary_skill_gate_passed']:
        conclusion='The exploratory diagnostic met its registered incremental scoring criterion. Independent generalization and calibration remain unverified.'
    else:
        conclusion='The registered diagnostic did not establish incremental forecasting skill. Treat these estimates as descriptive research context.'
    return f'{conclusion} Paired eligible queries: {primary["paired"]} at 20 sessions and {secondary["paired"]} at 40.'


def result_rows(v):
    for model,targets in v['models'].items():
        for target,x in targets.items():
            u='pp' if target=='relative' else 'pct'; q=x['quantiles']
            yield [LABELS[model],target,fmt(x['mean'],u),fmt(q['0.5'],u),
                   ' / '.join(fmt(q[k],u) for k in ('0.1','0.25','0.75','0.9')),
                   f'{x["positive_frequency"]:.1%}',f'{x["downside_frequency"]:.1%}',
                   ' to '.join(fmt(e,u) for e in x['mean_sensitivity_95'])]


def supplemental_html(ticker,estimates,audit,diag,costs):
    cross=audit['cross_selected_distances']; screen=audit['cross_screen']; own=audit['own_nearest']
    current=f'{screen["within_radius"]:,} of {audit["cross_eligible"]:,} cross-issuer states pass both fixed distance gates. '
    current+=f'The 36-state cap stopped retrieval after concentration controls. Selected RMS distances range from {cross["min"]:.3f} through {cross["max"]:.3f}, with median {cross["median"]:.3f}. '
    if own:
        current+=f'The nearest compatible same-class point before the distance gates was {own["state"]}, RMS {own["distance"]:.3f}, largest standardized coordinate {own["max_coordinate"]:.3f}. Zero passed both gates.'
    else:
        current+='The dated share class has zero eligible pre-2023 states.'
    parts=['<section><h2>Phase 16B conditional distributions</h2>',f'<p>{escape(diagnostic_line(diag))}</p>',f'<p>{escape(current)}</p>',
           '<p>Gross and IWM-relative returns summarize compatible price-only opens. P10–P90 measures dispersion. The resampled range concerns the estimated mean. Positive and downside frequencies describe the historical mixture.</p>']
    for h,v in estimates.items():
        parts.append(f'<h3>{h} sessions</h3>')
        parts.append(table(['Historical sample','Selected','Observed','Issuers','42-session blocks'],
                      [[LABELS.get(k,'Price-state neighbours'),x['selected'],x['observed'],x['issuer_count'],x['calendar_blocks_42_sessions']] for k,x in v['support'].items()]))
        if v['status']=='abstain':
            parts.append('<p>Estimator abstains. '+escape(', '.join(x.replace('_',' ') for x in v['reasons']))+'.</p>')
            continue
        parts.append(f'<p>The analogue weight is {v["analogue_mixture_weight"]:.1%}. Its effective pseudo-count is {v["effective_pseudo_n"]:.1f}. The remainder comes from the market-regime and volatility reference.</p>')
        parts.append(table(['Distribution','Return basis','Mean','Median','P10 / P25 / P75 / P90','Above zero','At or below −10%','Mean sensitivity'],result_rows(v)))
        parts.append(table(['Modeled round-trip cost','Shrunk gross mean after costs','Shrunk median after costs'],
                           [[f'{b} bp',fmt(v['models']['analogue_shrunk']['gross']['mean']-b/10000),
                             fmt(v['models']['analogue_shrunk']['gross']['quantiles']['0.5']-b/10000)] for b in costs]))
    parts.append('<p>Historical comparisons leave the business thesis inconclusive. The original catalyst evidence, counter-evidence, five-year context and individual archive examples are below.</p></section>')
    return ''.join(parts)


def supplemental_packet(estimates,audit,diag):
    lines=['## Phase 16B conditional historical distribution','',diagnostic_line(diag),'']
    d=audit['cross_selected_distances']
    lines.append(f'The cross-search stops at 36 concentration-controlled matches. Selected RMS range {d["min"]:.3f}–{d["max"]:.3f}. Zero same-share-class matches. Source-verified business matches remain absent. The business thesis and its counter-evidence above require separate diligence.')
    lines.append('')
    for h,v in estimates.items():
        if v['status']=='abstain':
            lines.append(f'- {h} sessions. Estimator abstained due to '+', '.join(x.replace('_',' ') for x in v['reasons'])+'.')
            continue
        outcomes=v['models']; raw=outcomes['analogue_raw']; m=outcomes['analogue_shrunk']; base=outcomes['regime_volatility']
        gross=m['gross']; r=m['relative']; low,high=r['mean_sensitivity_95']
        lines.append(f'- {h} sessions. Shrunk mean {fmt(gross["mean"])} gross and {fmt(r["mean"],"pp")} vs IWM. Unshrunk relative mean {fmt(raw["relative"]["mean"],"pp")}, matched reference {fmt(base["relative"]["mean"],"pp")}. Gross median {fmt(gross["quantiles"]["0.5"])}. Relative mean sensitivity {fmt(low,"pp")} to {fmt(high,"pp")}. Gross mean at 75 bp modeled cost {fmt(gross["mean"]-.0075)}.')
    return '\n'.join(lines)+'\n'


def render(root,prior,estimates,audit,diag,costs):
    directory=root/'reports'; packets=directory/'packets'; packets.mkdir(parents=True,exist_ok=True)
    source=prior/'verified'
    items=[]; combined=['# Phase 16B company research packets','',diagnostic_line(diag),'']
    for ticker,data in estimates.items():
        original=(source/f'{ticker}.html').read_text()
        before,after=original.split('<h2>Dated price history</h2>',1)
        page=before+supplemental_html(ticker,data,audit[ticker],diag,costs)+'<h2>Dated price history</h2>'+after
        (directory/f'{ticker}.html').write_text(page)
        text=(source/'packets'/f'{ticker}.md').read_text().rstrip()+'\n\n'+supplemental_packet(data,audit[ticker],diag)
        (packets/f'{ticker}.md').write_text(text)
        combined.append(text)
        items.append(f'<li><a href="{ticker}.html">{ticker}</a> · <a href="packets/{ticker}.md">research packet</a></li>')
    all_packets=directory/'PHASE_16B_RESEARCH_PACKETS.md'
    all_packets.write_text('\n\n---\n\n'.join(combined))
    index=directory/'index.html'
    index.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
                     f'<title>Phase 16B company reports</title><style>{CSS}</style><body><h1>Conditional distributions</h1>'
                     f'<p>{escape(diagnostic_line(diag))}</p><ul>{"".join(items)}</ul>'
                     f'<p><a href="{all_packets.name}">All six research packets</a></p></body></html>')
    return {'index':str(index),'combined_packets':str(all_packets),'candidate_reports':len(items)}
