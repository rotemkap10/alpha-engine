"""Self-contained local charts and compact evidence additions for manual dossiers."""
from datetime import date
from html import escape
import json
import math

import numpy as np

from .analogue_outcomes import ARMS
from .analogue_search import Library, distances, smallest
from .analogue_state import regime

LABELS={'same_security':'Same security analogues','cross_security':'Cross-security analogues',
        'same_security_unconditional':'Unconditional same-security reference','same_date_liquidity':'Same-date liquidity peers',
        'same_date_market_and_volatility':'Market and volatility controls','simple_momentum':'Simple momentum controls'}
FEATURES={'residual_shock_5':'Five-session standardized residual shock','relative_momentum_60_skip5':'60-session relative momentum, five-session skip',
          'log_volatility_20':'20-session annualized realized volatility','log_volume_5_over_20':'Recent / prior volume rate',
          'drawdown_60':'60-session drawdown'}
CSS='''
body{max-width:1100px;margin:36px auto;padding:0 18px;background:#f6f8fa;color:#172532;font:15px/1.52 system-ui,sans-serif}
h1{font-size:2.1rem;margin-bottom:.3rem} h2{margin-top:32px} h3{margin-bottom:5px} a{color:#1556a7}
p{max-width:86ch} .chart,details{background:white;border:1px solid #d7dee4;border-radius:10px;padding:14px;margin:12px 0}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:13px}.chart{margin:0}
canvas{width:100%;height:230px;display:block} table{width:100%;border-collapse:collapse;background:#fff;margin:12px 0}
td,th{border-bottom:1px solid #e1e6ea;text-align:right;padding:7px 8px;font-variant-numeric:tabular-nums} td:first-child,th:first-child{text-align:left}
.scroll{overflow-x:auto} .fine{color:#475968} summary{cursor:pointer;font-weight:600} .legend{font-size:.86rem;color:#475968}
'''
JS='''
function draw(canvas,s){
 const dpr=window.devicePixelRatio||1,w=Math.max(300,canvas.clientWidth),h=230;
 canvas.width=w*dpr;canvas.height=h*dpr;const c=canvas.getContext('2d');c.scale(dpr,dpr);
 const left=60,right=w-14,top=12,bottom=h-34; const all=s.lines.flatMap(x=>x.points).concat(s.band?s.band.map(x=>[x[0],x[1]]).concat(s.band.map(x=>[x[0],x[2]])):[]).filter(x=>x[1]!=null);
 if(!all.length){c.fillStyle='#475968';c.font='14px system-ui';c.fillText('Insufficient compatible marks',20,35);return;}
 const xmin=Math.min(...all.map(x=>x[0])),xmax=Math.max(...all.map(x=>x[0]));const ymin=Math.min(...all.map(x=>x[1])),ymax=Math.max(...all.map(x=>x[1]));
 const ylow=ymin-(ymax-ymin||1)*.06,yhigh=ymax+(ymax-ymin||1)*.06;
 const X=x=>left+(x-xmin)/(xmax-xmin||1)*(right-left),Y=y=>bottom-(y-ylow)/(yhigh-ylow)*(bottom-top);
 const label=(x,mode)=>mode==='date'?new Date(x*86400000).toISOString().slice(0,7):String(Math.round(x));
 c.font='11px system-ui';c.fillStyle='#475968';c.textAlign='right';
 for(let i=0;i<=4;i++){const y=ylow+(yhigh-ylow)*i/4;c.strokeStyle='#e1e6ea';c.beginPath();c.moveTo(left,Y(y));c.lineTo(right,Y(y));c.stroke();c.fillText(s.unit==='price'?'$'+y.toFixed(1):(100*y).toFixed(1)+'%',left-7,Y(y)+3);}
 c.textAlign='center';for(let i=0;i<=4;i++){const x=xmin+(xmax-xmin)*i/4;c.fillText(label(x,s.unit==='price'?'date':''),X(x),bottom+19);}
 if(s.band&&s.band.length){c.fillStyle='#d6e8f7';c.beginPath();s.band.forEach(([x,l],i)=>i?c.lineTo(X(x),Y(l)):c.moveTo(X(x),Y(l)));[...s.band].reverse().forEach(([x,l,u])=>c.lineTo(X(x),Y(u)));c.closePath();c.fill();}
 s.lines.forEach(line=>{c.beginPath();c.strokeStyle=line.color;c.lineWidth=line.width||1;let started=false,last;
  line.points.forEach(([x,y])=>{if(y==null){started=false;return;}if(started)c.lineTo(X(x),Y(y));else c.moveTo(X(x),Y(y));started=true;last=[x,y];});c.stroke();
  if(s.unit==='price'&&last){c.beginPath();c.fillStyle=line.color;c.arc(X(last[0]),Y(last[1]),2.7,0,2*Math.PI);c.fill();}
 });
}
const specs=JSON.parse(document.getElementById('plot-data').textContent);
const observer=new ResizeObserver(entries=>entries.forEach(e=>draw(e.target,specs[e.target.id])));
document.querySelectorAll('canvas').forEach(e=>observer.observe(e));
'''


def fmt(value,style='pct'):
    if value is None:
        return '—'
    if style=='pct':
        return f'{value:+.2%}'
    if style=='money':
        return f'${value:,.0f}'
    if style=='pp':
        return f'{100*value:+.2f} pp'
    return f'{value:.3f}'


def dates_chart(history):
    lines={'massive':[],'alpaca':[]}
    previous=None
    for row in history:
        day=date.fromisoformat(str(row['session'])); x=(day-date(1970,1,1)).days
        for vendor in lines:
            values=lines[vendor]
            if vendor!=row['vendor']:
                if values and values[-1][1] is not None:
                    values.append([x,None])
                continue
            if previous and ((day-previous[0]).days>4 or row['ticker']!=previous[1] or row['break']):
                values.append([x,None])
            values.append([x,float(row['close'])])
        previous=day,row['ticker']
    return {'unit':'price','lines':[{'points':pl,'color':'#174f80' if vend=='massive' else '#aa511e','width':1.7} for vend,pl in lines.items()]}


def trailing_chart(rows,current):
    def line(log,color,width):
        return {'points':[[j-20,float(np.expm1(a))] for j,a in enumerate(log)],'color':color,'width':width}
    output=[line(x['formation_path_20_log'],'#a7becd',1) for x in rows[:12] if x['formation_path_20_log'] is not None]
    if current.get('trajectory_20_log'):
        output.append(line(current['trajectory_20_log'],'#203d6e',2.6))
    return {'unit':'return','lines':output}


def forward_chart(rows):
    data=[r['longest_complete_forward_open_path'] for r in rows if r['outcomes']['40']['status']=='observed_price_only']
    if len(data)<5:
        return {'unit':'return','lines':[]}
    a=np.array([r['asset_price_return'] for r in data]); m=np.array([r['iwm_price_return'] for r in data]); x=range(a.shape[1])
    lows,mid,high=np.quantile(a,[.1,.5,.9],axis=0)
    lines=[{'points':list(zip(x,path['asset_price_return'],strict=True)),'color':'#a7becd','width':1}
           for path in data[:4]]
    lines.extend([{'points':list(zip(x,mid.tolist(),strict=True)),'color':'#205c94','width':2.6},
                  {'points':list(zip(x,np.median(m,axis=0).tolist(),strict=True)),'color':'#ab5618','width':2}])
    return {'unit':'return','lines':lines,'band':[[int(i),float(lows[i]),float(high[i])] for i in x]}


def table(headers,rows):
    def cells(v,tag):
        return ''.join(f'<{tag}>{escape(str(i))}</{tag}>' for i in v)
    return '<div class="scroll"><table><thead><tr>'+cells(headers,'th')+'</tr></thead><tbody>'+''.join('<tr>'+cells(row,'td')+'</tr>' for row in rows)+'</tbody></table></div>'


def horizon_rows(r):
    for h,x in r.items():
        v=x.get('gross',{}); m=x.get('iwm',{}); relative=x.get('relative',{}); net=x.get('net',{}); e=x.get('mae') or {}; f=x.get('mfe') or {}
        q=x.get('relative_mean_uncertainty') or {}; band=q.get('q025_q975_of_mean',[])
        yield [h,x['observed'],x['selected'],fmt(v.get('mean')),fmt(v.get('median')),fmt(v.get('positive_frequency')),
               ' / '.join(fmt(v.get(k)) for k in ('q10','q25','q75','q90')),
               ' / '.join(fmt(v.get(f'frequency_le_minus_{n}pct')) for n in (5,10)),fmt(m.get('median')),fmt(relative.get('median'),'pp'),
               ' / '.join(fmt(net.get(k,{}).get('mean')) for k in ('40','75','150')),
               fmt(e.get('median')),fmt(f.get('median')),' … '.join(fmt(z,'pp') for z in band) if band else '—']


def closest_rejected(l,u):
    c=u['current']; f=c.get('figi')
    if not f or 'features' not in c:
        return []
    m=l.eligible[(l.figi[l.eligible]==f)&(l.cik[l.eligible]==c['identity']['cik'])]
    if not len(m):
        return []
    x=(np.array([c['features'][x] for x in l.p['predictors']])-l.med)/l.scale
    d,_,cd=distances(l.calibrated,x,l.inverse)
    asked=[i for i in smallest(m,d) if d[i]>l.p['radius'] or cd[i]>l.p['coordinate_radius']]
    return [(l.identifier(i)['state'],fmt(d[i],'n'),fmt(cd[i],'n')) for i in asked[:3]]


def feature_rows(c,p):
    raw=c.get('features',{})
    for k in p['predictors']:
        x=raw.get(k)
        if x is None:
            converted='unavailable'
        elif k in ('drawdown_60','relative_momentum_60_skip5'):
            converted=fmt(math.expm1(x))
        elif k=='log_volatility_20':
            converted=f'{math.exp(x):.2%}'
        elif k=='log_volume_5_over_20':
            converted=f'{math.exp(x):.2f}×'
        else:
            converted=f'{x:+.2f} σ'
        yield [FEATURES[k],converted,fmt(x,'n')]


def quantitative_reading(result):
    h=result['distributions']['cross_security']['20']; b=result.get('business_comparability',{})
    paired=result['matched_paired_comparisons']['same_date_market_and_volatility']['20']
    relative=h.get('relative'); interval=(paired.get('calendar_and_analogue_issuer_mean_sensitivity') or {}).get('q025_q975_of_mean')
    if not relative:
        return 'Inconclusive. The compatible price sample fell below the reporting floor.'
    line=f'At 20 sessions the observed median versus IWM was {fmt(relative["median"],"pp")}.'
    if interval:
        line+=f' The mean gap against same-date volatility peers had a sensitivity range of {fmt(interval[0],"pp")} to {fmt(interval[1],"pp")}.'
    if not b.get('matches_on_current_family'):
        line+=' No admitted price episode had a source-verified match to the current catalyst. The analogue evidence is inconclusive for the business thesis.'
    else:
        line+=' Review the source-verified catalyst matches separately. The price-state cohort alone leaves the business thesis inconclusive.'
    return line


def html_report(ticker,result,p,near):
    c=result['current']; name=escape(result['issuer'] or ticker); hist=c.get('price_history',[])
    cross=result['arms']['cross_security']; same=result['arms']['same_security']; traces={}
    chunks=[f'<nav><a href="index.html">Phase 16A reports</a> · <a href="packets/{ticker}.md">Manual research packet</a></nav>',
            f'<h1>{name} · {ticker}</h1>',f'<p class="fine">State {escape(str(c.get("session")))} · {escape(c.get("vendor","unavailable"))} · FIGI {escape(str(c.get("figi")))} · information cutoff {escape(str(c.get("cutoff","unavailable")))}</p>',
            '<p>Historical distributions condition on the frozen price-state rules and complete eligible marks. They describe a reused development period through 2022. No forecast probability, trade, or held-out outcome is implied.</p>',
            '<h2>Dated price history</h2>',f'<p>{len(hist):,} bars. {escape(str(hist[0]["session"])) if hist else "Unavailable"} through {escape(str(hist[-1]["session"])) if hist else "unavailable"}. These closes supply descriptive current context, including post-2022 dates. The chart shows raw, unadjusted prices and breaks at known actions or longer coverage gaps. Massive is blue and the Alpaca tail is orange.</p>']
    def chart(key,s,title,description):
        traces[key]=s
        return f'<div class="chart"><h3>{escape(title)}</h3><canvas id="{key}" role="img" aria-label="{escape(title)}"></canvas><p class="legend">{escape(description)}</p></div>'
    chunks+=[chart('history',dates_chart(hist),'Daily close','Raw observed prices on the supported share-class path.'),'<h2>Current state and match evidence</h2>',
             table(['Variable','Interpretable level','Raw coordinate'],feature_rows(c,p))]
    if c.get('context'):
        g=c['context']; vwap=c.get('vwap_diagnostic') or {}
        chunks.append(f'<p>Latest raw close ${c["state_close"]:,.2f}. Trailing 20-session momentum {fmt(math.expm1(g["simple_momentum_log_20"]))}. Dollar-volume median {fmt(g["median_dollar_volume"],"money")}. IWM volatility {g["market_volatility"]:.1%} ({regime(g["market_volatility"],p)} regime). Last aligned Massive VWAP displacement {fmt(vwap.get("close_minus_vwap_fraction"))} on {escape(str(vwap.get("session","unknown")))}. VWAP and liquidity support interpretation without increasing the primary distance dimension.</p>')
    sensitivity=result.get('engineering',{})
    overlap=sensitivity.get('unconstrained_top12_euclidean_mahalanobis_overlap')
    variant=sensitivity.get('vendor_and_date_sensitivity',{}).get('massive')
    if overlap is not None:
        chunks.append(f'<p>Euclidean and regularized Mahalanobis shared {overlap} of the unconstrained top 12 cross matches.</p>')
    if variant:
        day=escape(str(variant['state_session']))
        chunks.append(f'<p>The alternative Massive state on {day} shared {variant["cross_key_overlap"]} of {variant["cross_selected"]} selected cross episodes with the primary state. This comparison combines vendor and date differences.</p>')
    e=result['eligibility']; chunks.append(f'<p>Same share class eligible states {e["same"]:,}, admitted {len(same)}. Distinct-issuer eligible cross states {e["cross"]:,}, admitted {len(cross)}. Distances are per-coordinate standardized RMS. Both the composite and individual coordinate thresholds apply.</p>')
    if near:
        chunks.append('<h3>Closest excluded same-class states</h3><p>These are predictor-only boundary examples. They did not enter the nearest-neighbor outcome distribution.</p>')
        chunks.append(table(['State date','Euclidean RMS','Largest coordinate'],near))
    elif not same:
        chunks.append('<p>The compatible dated same-security library cannot supply an admitted example.</p>')
    for label,rows in (('Same-security examples',same),('Cross-security examples',cross)):
        if rows:
            chunks.append(f'<h3>{label}</h3>')
            chunks.append(table(['Ticker','Historical state','CIK','Share class','Regime','Euclidean RMS','Mahalanobis RMS','Secondary DTW'],
                  [[r['ticker'],r['state'],r['cik'],r['figi'],r['market_regime'],fmt(r['euclidean_rms'],'n'),fmt(r['mahalanobis_rms'],'n'),fmt(r.get('bounded_secondary_dtw_rms_log'),'n')] for r in rows[:12]]))
    chunks.append('<h2>Trajectory and outcome windows</h2><div class="charts">')
    chunks.append(chart('same_state',trailing_chart(same,c),'Same-class formation','Current in dark blue. Historical examples appear only when admitted. X is sessions relative to state.'))
    chunks.append(chart('cross_state',trailing_chart(cross,c),'Cross-security formation','Current in dark blue. Up to twelve admitted paths in gray. X is sessions relative to state.'))
    chunks.append(chart('same_forward',forward_chart(same),'Same-class forward opens','Complete 40-session cohort only. Gray examples, blue median and 10–90% band, orange IWM median.'))
    chunks.append(chart('cross_forward',forward_chart(cross),'Cross-security forward opens','Complete 40-session cohort only. Gray examples, blue median and 10–90% band, orange IWM median.'))
    chunks.append('</div><h2>Descriptive distributions and comparators</h2><p>Entry is the first open after the historical state close. Mark endpoints plus the following maturity session precede January 2023. Gross returns exclude dividends. Modeled net columns subtract the declared round-trip basis points from observed gross paths. Intraday excursions use vendor highs and lows and the exit opening mark. The final column reweights the mean benchmark-relative outcome by calendar and issuer dependence. The outcome band above instead shows dispersion of observed paths.</p>')
    for key in ARMS:
        d=result['distributions'].get(key,{})
        if not d:
            continue
        chunks.append(f'<details{" open" if key in ARMS[:2] else ""}><summary>{LABELS[key]}</summary>')
        chunks.append(table(['Sessions','Observed','Selected','Gross mean','Gross median','Positive','P10 / P25 / P75 / P90','≤−5% / ≤−10%','IWM median','Relative median','Net means 40 / 75 / 150','Median MAE','Median MFE','Relative mean sensitivity'],horizon_rows(d)))
        chunks.append(table(['Sessions','Distinct issuers','Dates','Weeks','42-session blocks','IWM volatility regimes','Censors'],
            [[h,x['dependence']['issuer_count'],x['dependence']['date_count'],x['dependence']['week_count'],x['dependence']['calendar_blocks_42_sessions'],
              ', '.join(f'{k} {v}' for k,v in sorted(x['dependence']['regime_counts'].items())) or '—',
              ', '.join(f'{k.replace("_"," ")} {v}' for k,v in x['censors'].items()) or 'none'] for h,x in d.items()]))
        chunks.append('</details>')
    paired=result['matched_paired_comparisons']
    chunks.append('<h3>Paired controls</h3><p>At the same historical state date, use the average compatible control return for each analogue. Each row compares 20 and 40 sessions in the mutually observed sample.</p>')
    chunks.append(table(['Control','20-session pairs','20-session mean relative gap','40-session pairs','40-session mean relative gap'],
        [[LABELS[k],d['20']['paired_analogue_count'],fmt((d['20']['relative_difference'] or {}).get('mean'),'pp'),
          d['40']['paired_analogue_count'],fmt((d['40']['relative_difference'] or {}).get('mean'),'pp')] for k,d in paired.items()]))
    b=result.get('business_comparability',{})
    chunks.append('<h2>Business thesis and quantitative reading</h2>')
    chunks.append(f'<p>{escape(result.get("business_thesis") or "No thesis was stored with the discovery record.")}</p>')
    if result.get('business_counter_thesis'):
        chunks.append('<ul>'+''.join(f'<li>{escape(c)}</li>' for c in result['business_counter_thesis'])+'</ul>')
    chunks.append(f'<p>Verified same-family business matches {b.get("matches_on_current_family",0)}. Unverified SEC form-category locators {b.get("metadata_locator_count",0)}. {escape(quantitative_reading(result))}</p>')
    chunks.append('<p class="fine">Missing vendor marks, split or nonroutine action risk, and unresolved terminal economics are reported as censors. Current SEC and Massive identity mappings are dated records with archival vintage limitations. The data lack certified historical fills, total-return marks and an independently tested probability model.</p>')
    sources=result.get('headline_sources',[])
    if sources:
        chunks.append('<p>'+' · '.join(f'<a href="{escape(r["url"],quote=True)}">Original source {i}</a>' for i,r in enumerate(sources,1) if r.get('url','').startswith('https://www.sec.gov/'))+'</p>')
    script=json.dumps(traces,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{ticker} historical analogues</title><style>{CSS}</style></head><body>'+''.join(chunks)+
            f'<script id="plot-data" type="application/json">{script}</script><script>{JS}</script></body></html>')


def packet_section(ticker,r):
    e=r['eligibility']; rows=r['distributions']['cross_security']; x=rows['20']; y=rows['40']; p=r['matched_paired_comparisons']['same_date_market_and_volatility']['20']
    paths=r['arms']['cross_security']; closest=paths[0]['euclidean_rms'] if paths else None
    c=r['current']; s=c.get('session','unavailable')
    lines=['## Historical analogue reference','',f'Latest market state {s}. All analogue outcome windows matured before January 2023. Dated same-class eligible weekly states {e["same"]}. Admitted nearest same-security examples {len(r["arms"]["same_security"])}. Cross-security examples selected {len(paths)}. Closest Euclidean RMS {fmt(closest,"n")}.','']
    for label,v in ((20,x),(40,y)):
        if v.get('gross'):
            a=v['gross']; rel=v['relative']; dep=v['dependence']
            lines.append(f'- {label} sessions, {v["observed"]} observed across {dep["issuer_count"]} issuers and {dep["calendar_blocks_42_sessions"]} time blocks. Gross median {fmt(a["median"])}, relative median vs IWM {fmt(rel["median"],"pp")}, gross P10 / P90 {fmt(a["q10"])} / {fmt(a["q90"])}.')
        else:
            lines.append(f'- {label} sessions. Insufficient comparable observed outcomes.')
    if p['relative_difference']:
        lines.append(f'- The 20-session mean gap versus same-date volatility controls was {fmt(p["relative_difference"]["mean"],"pp")} on {p["paired_analogue_count"]} paired states.')
    lines.extend(['',quantitative_reading(r),'','These are price-only reference distributions. The historical frequency has no calibrated forecast interpretation.',''])
    return '\n'.join(lines)


def render_all(settings,work,p):
    d=json.loads((work/'results.json').read_text()); r=d['results']; l=Library(work.parent/'formation.parquet',p)
    packets=work/'packets'; packets.mkdir(exist_ok=True)
    aggregate=['# Phase 16A business and quantitative research packets','','Original Phase 15B artifacts remain available. Each section below includes local historical market context at the research cutoff.','']
    index=[]
    for ticker,result in r.items():
        if not ticker.isascii() or not ticker.replace('.','').replace('-','').isalnum():
            raise ValueError('Unsupported ticker in local report filename')
        near=closest_rejected(l,result) if not result['arms']['same_security'] else []
        (work/f'{ticker}.html').write_text(html_report(ticker,result,p,near))
        original=settings.data_dir/'reports/phase15b/packets'/f'{ticker}.md'
        if d['mode']=='phase15b_demo' and original.exists():
            text=original.read_text().rstrip()
        else:
            text=f'# {result["issuer"]} ({ticker})\n\n{result.get("business_thesis") or "Review issuer sources and verify economic terms."}\n\n'+'\n'.join(f'- [SEC source]({s["url"]})' for s in result['headline_sources'] if s.get('url','').startswith('https://www.sec.gov/'))
        text+='\n\n'+packet_section(ticker,result)
        (packets/f'{ticker}.md').write_text(text)
        aggregate.append(text.replace('# ','## ',1))
        index.append(f'<li><a href="{ticker}.html">{escape(ticker)} · {escape(result["issuer"] or ticker)}</a> · <a href="packets/{ticker}.md">manual packet</a></li>')
    combined=work/'PHASE_16A_RESEARCH_PACKETS.md'; combined.write_text('\n\n---\n\n'.join(aggregate)+'\n')
    page=work/'index.html'
    page.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Phase 16A reports</title><style>{CSS}</style></head><body><h1>Historical analogue reports</h1><p>Current price context with pre-2023 historical outcome references.</p><ul>{"".join(index)}</ul><p><a href="{combined.name}">All updated research packets</a></p></body></html>')
    return {'index':str(page),'combined_packets':str(combined),'candidate_reports':len(index)}
