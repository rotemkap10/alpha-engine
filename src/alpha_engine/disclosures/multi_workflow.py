"""Merge commercial, guidance, operating and ownership evidence into a daily research report."""
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from itertools import islice
from pathlib import Path
from time import perf_counter
import json
import re

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.insider.text_compare import FilingParser

from .agreements import analyze, bundle, evidence, inline_symbols
from .capture import FORMS, cover_url, open_space
from .catalyst_controls import matches
from .catalyst_insiders import discover_insiders
from .catalyst_metrics import SIGNIFICANT, compatible, dated_operating_levels, excerpt, guidance_prose, operation_figures, operating_totals, outlook_figures, paired_guidance_table, revision
from .context import Context, MIN_DOLLAR, clock, paper_windows
from .economic_intelligence import ANNUAL_SALES, ECONOMIC_CONTEXT
from .journal import Journal, digest
from .multi_capture import original_coverage
from .semantic import prepare
from .workflow import as_num, followup_queue, score_candidate

FAMILIES = ('commercial_agreement','guidance_revision','business_acceleration','insider_buying')
ORDER = {'high_priority':0,'research_worthy':1,'incomplete':2,'unevaluable':3,'rejected':4}
GRID = [40,75,150]
VERSION = 'phase15-v3'


def distinct(rows, keys):
    result = {}
    for row in rows:
        result.setdefault(tuple(row[k] for k in keys),row)
    return list(result.values())


def row_root(root,row):
    if row['archive'] not in {'phase14','phase15'}:
        raise ValueError('Unknown source archive')
    return root.parent/row['archive']


def earnings(row, root):
    if not row['sources']:
        return None
    primary, exhibits, _, accepted, _ = bundle(row,row_root(root,row),prefer_earnings=True)
    docs = [d for d in exhibits if d['document_type'].startswith('EX-99')]
    if not docs and primary:
        docs = [primary]
    figures, pairs, operating, levels, locators, economic = [], [], [], [], [], []
    for doc in docs:
        blocks = FilingParser(doc['text']).blocks
        current, keywords = outlook_figures(doc, blocks)
        figures.extend(current)
        locators.extend(keywords)
        pairs.extend(paired_guidance_table(doc,blocks)+guidance_prose(doc,blocks))
        operating.extend(operation_figures(doc,blocks)+operating_totals(doc,blocks))
        levels.extend(dated_operating_levels(doc,blocks))
        for i,b in enumerate(blocks):
            if 'consolidated statement' not in b.text.lower():
                continue
            end=min(i+20,len(blocks)-1)
            if ANNUAL_SALES.match(' '.join(x.text for x in blocks[i:end+1])):
                economic.append(excerpt(doc,blocks,i,end))
        economic.extend(evidence(doc,b,f"{doc['sha256'][:12]}:{doc['offset']+b.start}") for b in islice(
            (b for b in blocks if not b.navigation_link and ECONOMIC_CONTEXT.search(b.text)), 10))
    return {'acceptance_at':accepted,'document_available':bool(docs),'symbols':inline_symbols(primary['text']) if primary else [],'operating_levels':levels,
            'figures':figures,'pairs':pairs,'operations':operating,'locators':locators[:12],'economic_evidence':economic[:12],
            'source_receipts':row['sources'],'accession':row['accession'],'first_local_observation':min(r['observed_at'] for r in row['sources'])}


def guidance(data, priors):
    if not data:
        return None
    pairs = [(a,b,'explicit_previous_current_in_same_release',None) for a,b in data['pairs']]
    prior_rows = [p for p in priors if p.get('baseline_purpose')=='guidance']
    latest = max(prior_rows,key=lambda p:p['acceptance_at'],default=None)
    direct = {(b.metric,b.basis,b.period,b.currency,b.scope) for _,b,_,_ in pairs}
    if latest:
        for new in data['figures']:
            if (new.metric,new.basis,new.period,new.currency,new.scope) in direct:
                continue
            matched = [old for old in latest['figures'] if compatible(old,new)]
            if len({(x.low,x.high) for x in matched})==1:
                pairs.append((matched[0],new,'original_earlier_issuer_release_same_period',latest['accession']))
    records, refs = [], []
    for old,new,source,accession in pairs:
        result, change = revision(old,new)
        if result=='incompatible':
            continue
        ref = distinct([*old.evidence,*new.evidence],('sha256','start','end'))
        refs.extend(ref)
        records.append({'metric':new.metric,'accounting_basis':new.basis,'fiscal_period':new.period,'currency':new.currency,'scope':new.scope,
                        'prior_range':[old.low,old.high],'new_range':[new.low,new.high], 'midpoint_revision_fraction':change,
                        'comparison':result,'prior_source_basis':source,'prior_accession':accession,
                        'evidence_ids':[r['id'] for r in ref]})
    keys=('metric','accounting_basis','fiscal_period','currency','scope')
    bucket = defaultdict(list)
    for r in records:
        bucket[tuple(r[k] for k in keys)].append(r)
    for values in bucket.values():
        if len({tuple(r['prior_range']+r['new_range']) for r in values})>1:
            for r in values:
                r['comparison']='conflicting_values_in_sources'
    labels = {r['comparison'] for r in records}
    if 'raised' in labels and not labels & {'lowered','conflicting_values_in_sources'}:
        status,reasons = 'research_worthy',['comparable_issuer_guidance_raised']
    elif 'raised' in labels or 'conflicting_values_in_sources' in labels:
        status,reasons = 'incomplete',['mixed_or_conflicting_guidance_needs_source_review']
    elif records:
        status,reasons = 'rejected',['no_comparable_upward_revision']
    elif data['figures'] or data['locators']:
        status,reasons = 'incomplete',['prior_guidance_or_compatible_period_unit_definition_unverified']
    else:
        return None
    formations = [{'metric':f.metric,'period':f.period,'basis':f.basis,'currency':f.currency,
                   'range':[f.low,f.high],'evidence_ids':[x['id'] for x in f.evidence]} for f in data['figures'][:8]]
    refs += [e for f in data['figures'][:8] for e in f.evidence]+data['locators'][:4]
    return {'family':'guidance_revision','status':status,'reasons':reasons,'observations':records,'reported_outlook':formations,
            'evidence':distinct(refs,('sha256','start','end')),'prior_accessions':sorted({r['prior_accession'] for r in records if r['prior_accession']}),
            'materiality':'Issuer guidance midpoint revision where comparable. No analyst expectation data is used.',
            'risks':['Changes can reflect FX, acquisitions, timing, unusual gains or adjustments. The midpoint is the issuer outlook.',
                     'Demand surprises and market expectations remain unverified.']}


def operations(data, priors):
    if not data or not data['operations']:
        return None
    output, refs, prior_accessions = [], [], set()
    for metric in sorted({r['metric'] for r in data['operations']}):
        candidates = [x for x in data['operations'] if x['metric']==metric]
        dated = [x for x in candidates if x['previous'] is not None and x['dates']]
        r = {**(dated[0] if dated else candidates[0])}
        if dated and len({(x['current'],x['previous'],tuple(x['dates'])) for x in dated})>1:
            r['comparison']='conflicting_values_in_sources'
        elif dated and r['reported_growth']>=SIGNIFICANT:
            r['comparison']='material_reported_yoy_growth'
        elif dated:
            r['comparison']='below_operating_growth_screen'
        else:
            r['comparison']='unverified_prior_amount_or_fiscal_window'
        evidence = r.pop('evidence')
        r['previous_original'] = None
        for p in priors:
            earlier = [x for x in p['operations']+p['operating_levels'] if r['dates'] and x['dates'] and x['dates'][0]==r['dates'][-1] and x['metric']==metric
                       and x['currency']==r['currency'] and x['basis']==r['basis']]
            if earlier and r['previous'] is not None:
                x = earlier[0]
                r['previous_original'] = {'accession':p['accession'],'reported_value':x['current'],'accepted_at':p['acceptance_at'],
                                          'basis':'exact comparative or contemporaneous rounded issuer figure, within 0.5 percent',
                                          'matches_new_report_comparative':abs(x['current']/r['previous']-1)<.005 if r['previous']>0 else False}
                if not r['previous_original']['matches_new_report_comparative']:
                    r['comparison']='prior_release_disagrees_with_current_comparative'
                evidence += x['evidence']
                prior_accessions.add(p['accession'])
                break
        r['evidence_ids'] = [e['id'] for e in evidence]
        refs.extend(evidence)
        output.append(r)
    statuses = {r['comparison'] for r in output}
    if statuses=={'below_operating_growth_screen'}:
        status='rejected'
    elif 'material_reported_yoy_growth' in statuses and not statuses&{'conflicting_values_in_sources','prior_release_disagrees_with_current_comparative'}:
        status='research_worthy'
    else:
        status='incomplete'
    return {'family':'business_acceleration','status':status,'reasons':sorted(statuses),'observations':output,
            'evidence':distinct(refs,('sha256','start','end')),'prior_accessions':sorted(prior_accessions),
            'materiality':'Comparison of like-labeled reported operating balances. Acceleration of underlying demand and sales conversion are separate questions.',
            'risks':['Inspect acquisitions, project cancellations, currency, conversion timing, definition and financing requirements.',
                     'Bookings, backlog and RPO have different recognition and enforceability.']}


def commercial(row, root, context, prior, mode, discovered):
    if row['form'] not in FORMS or not row['sources']:
        return None, None
    ap = row_root(root,row)
    d = analyze(row,ap)
    if not d['item_1_01']:
        return None,None
    d = score_candidate(row,ap,context,prior,mode,discovered)
    rank = {'shortlisted':'research_worthy','abstained':'incomplete','rejected':'rejected','unevaluable':'unevaluable'}
    status = rank[d['research_decision']]
    return {'family':'commercial_agreement','status':status,'reasons':d['reasons'],'observations':{'amounts':d['amounts'],
             'commercial_types':d.get('commercial_types',[]),'direction':d.get('agreement_direction'),'terms':d['terms']},
            'prior_accessions':[p['accession'] for p in d.get('prior_item_1_01_accessions_for_comparison',[])],
            'evidence':d['evidence'],'materiality':d.get('materiality'),
            'risks':d.get('counter_thesis',[])},d


def packet_amounts(evidence):
    output = []
    for e in evidence:
        matches = re.findall(r'(?:\$\s*\d[\d,]*(?:\.\d+)?(?:\s+(?:billion|million|thousand))?|[-+]?\d+(?:\.\d+)?\s*%)',e['text'],re.I)
        output.extend({'source':e['id'],'verbatim':m} for m in matches[:3])
    return output[:45]


def combine(base, families, context, mode, known_demo):
    statuses = [f['status'] for f in families]
    status = min(statuses,key=ORDER.get)
    accepted = clock(base['acceptance_at'])
    identity = {}; market = {}; finance = {}; short = None; insider_context = None
    reasons = []
    if status!='rejected' and accepted and accepted<=context.cutoff and base.get('cik'):
        identity = context.identity(base['cik'],base.get('symbols',[]))
        market = context.market(identity,accepted)
        finance = context.finance(base['cik'])
        if identity['status']=='eligible_identity':
            short=context.short_interest(identity['ticker'])
            insider_context=context.latest_insider_source(base['cik'])
        if identity['status']!='eligible_identity':
            status='unevaluable'; reasons.append(identity['status'])
        elif market['status']!='eligible_market':
            status='incomplete'; reasons.append(market['status'])
        elif market['latest_close']<5 or market['median_20_session_dollar_volume']<MIN_DOLLAR:
            status='incomplete' if status in {'research_worthy','incomplete'} else status
            reasons.append('liquidity_or_price_floor_fails_paper_compatibility')
        if market.get('latest_session') and market['latest_session']<market['last_completed_session']:
            reasons.append('market_data_lags_latest_completed_session')
        if not finance.get('usd',{}).get('ttm_revenue'):
            reasons.append('comparable_local_ttm_revenue_missing')
    elif status!='rejected':
        status='unevaluable'; reasons.append('acceptance_or_identity_unavailable')
    primary = [f for f in families if f['status']=='research_worthy']
    same_close = market.get('latest_session') and market['latest_session']==market['last_completed_session']
    if status=='research_worthy' and same_close and len(primary)>=2:
        status='high_priority'
    evidence = distinct([e for f in families for e in f['evidence']],('sha256','start','end'))
    checked = [f['family'] for f in families]
    thesis = 'Confirm whether '+', '.join(x.replace('_',' ') for x in checked)+' can change expected cash flows or operating risk.'
    counter = list(dict.fromkeys(r for f in families for r in f['risks']))
    dossier_status = 'shortlisted' if status in {'research_worthy','high_priority'} else 'abstained' if status=='incomplete' else status
    if base.get('event_id') in known_demo and mode=='prospective':
        status,dossier_status='incomplete','abstained'; reasons.append('already_observed_as_demonstration')
    return {**base,'phase':15,'mode':mode,'families':[{k:v for k,v in f.items() if k!='evidence'} for f in families],
            'candidate_status':status,'research_decision':dossier_status,'information_cutoff':context.cutoff,'identity':identity,
            'market_context':market,'financial_context':finance,'short_interest_context':short,'insider_source_context':insider_context,
            'missing_evidence':reasons,'evidence':evidence,'amounts':packet_amounts(evidence),'thesis':thesis,
            'counter_thesis':counter,'novelty':'Check earlier issuer guidance, original accession and related economic disclosures.',
            'expectations':'Use issuer disclosures. Independent analyst consensus is unknown.',
            'business_checkpoints':['Verify the contemporary prior disclosure and track the next issuer report for persistence, conversion and realized economics.'],
            'invalidation_conditions':['A source correction, unchanged prior economics, nonrecurring accounting effects or failed conversion would weaken the thesis.'],
            'benchmark':'IWM','round_trip_bps':75,'cost_grid_bps':GRID,'paper_windows':paper_windows(context.calendar,context.cutoff) if dossier_status=='shortlisted' else None}


def cited_base(row, data, indexes, priors):
    archive = row['archive']
    sources = [{**s,'archive':archive} for s in row['sources']]
    for p in priors:
        sources += [{**s,'archive':p['archive']} for s in p['source_receipts']]
    return {'cik':row['cik'],'issuer':row['name'],'accession':row['accession'],'event_id':f"{row['cik']}:{row['accession']}",
            'form':row['form'],'filing_date':row['filed'],'filing_url':cover_url(row['submission_url']),
            'discovery_at':row.get('discovery_at') or indexes.get(date.fromisoformat(row['filed']).isoformat()),
            'symbols':data['symbols'] if data else [],
            'acceptance_at':data['acceptance_at'] if data else None,'first_local_observation':data['first_local_observation'] if data else None,
            'public_clock_basis':'SEC acceptance proxy; independent initial release time unverified',
            'economic_evidence':data.get('economic_evidence',[]) if data else [],
            'source_receipts':distinct(sources,('sha256',))}


def issuer_event(row,text,root,context,prior,baselines,indexes,mode,known_demo):
    before=[p for p in baselines if text['acceptance_at'] and p['acceptance_at']<text['acceptance_at']]
    discovered=row.get('discovery_at') or indexes.get(date.fromisoformat(row['filed']).isoformat())
    agreement, legacy = commercial(row,root,context,prior,mode,discovered)
    if legacy:
        prior.append(legacy)
        if (mode=='preliminary' and legacy['filing_status']=='commercial_candidate'
                and not legacy.get('duplicates_event_id')):
            agreement['source_economic_candidate']=True
    families=[x for x in (agreement,guidance(text,before),operations(text,before)) if x]
    if not families:
        return None
    base=cited_base(row,text,indexes,before)
    base['prior_item_1_01_accessions_for_comparison']=legacy.get('prior_item_1_01_accessions_for_comparison',[]) if legacy else []
    if legacy:
        base.update({k:legacy[k] for k in ('economic_fingerprint','economic_normalized_text','item_1_01') if k in legacy})
    return combine(base,families,context,mode,known_demo)


def ownership_event(e,context,mode,known_demo):
    base={'event_id':f"{e['cik']}:{e['accession']}",'cik':e['cik'],'issuer':e['issuer'],'accession':e['accession'],
          'form':e['form'],'filing_url':cover_url(e['sources'][0]['url']),'filing_date':e['filed'],
          'symbols':e['symbols'],'discovery_at':e['discovery_at'],'acceptance_at':e['acceptance_at'],
          'first_local_observation':e['first_local_observation'],'source_receipts':e['sources'],
          'public_clock_basis':'SEC acceptance proxy and first local observation; trade date is excluded from availability'}
    family={'family':'insider_buying','status':e['status'],'reasons':e['reasons'],'observations':e['changes'],'evidence':e['evidence'],
            'cluster':e.get('cluster'),'materiality':'Disclosed cash purchase and attributable holdings. Purchase history significance is unknown.',
            'risks':['Purchases may be routine or reflect an insider’s personal incentives. Check openness of market, prior behavior, dilution and related filings.']}
    return combine(base,[family],context,mode,known_demo)


def points(event):
    for f in event['families']:
        kind=f['family']
        if kind=='guidance_revision':
            for x in f['observations'][:6]:
                low,high=x['prior_range']; n,h=x['new_range']; pc=x['midpoint_revision_fraction']
                yield f"{x['fiscal_period']} {x['metric'].replace('_',' ')} ({x['accounting_basis']}) from {low:,.2f}–{high:,.2f} to {n:,.2f}–{h:,.2f}. Midpoint change {f'{pc:+.2%}' if pc is not None else 'unknown'}."
        elif kind=='business_acceleration':
            for x in f['observations']:
                yield (f"Reported {x['metric'].replace('_',' ')} {as_num(x['current'])}, prior {as_num(x['previous'])}, "
                       f"year-over-year change {x['reported_growth']:+.2%}. {x['scope_review']}")
        elif kind=='insider_buying':
            for x in f['observations']:
                if x['status']=='verified_direct_open_market':
                    yield f"{x['owner_name']} ({x['owner_title'] or x['relationship'] or 'unresolved role'}) purchased {x['shares']:,} shares at {x['price']} on {x['trade_date']}. Cash value {x['cash_value']:,.2f}."
        else:
            subjects=f['observations'].get('commercial_types',[])
            if subjects:
                direction=f['observations'].get('direction') or {}
                yield f"{', '.join(x.replace('_',' ') for x in subjects).capitalize()}. Role {direction.get('status','unverified').replace('_',' ')}. Review the earlier economic terms and contract qualifications."


def priority(events, earlier_reviewed=None):
    earlier_reviewed = earlier_reviewed or set()
    def key(r):
        m=r['market_context']; confirmed=sum(f['status']=='research_worthy' for f in r['families'])
        return ORDER[r['candidate_status']],r['event_id'] in earlier_reviewed,-confirmed,m.get('market_cap_preference')!='within_preferred_range',r['issuer'] or '',r['accession']
    seen=set(); output=[]
    for event in sorted(events,key=key):
        if event['research_decision']=='shortlisted' and event['cik'] not in seen:
            seen.add(event['cik']); output.append(event)
    return output


def render_report(result):
    lines = ['# Alpha Engine daily catalyst intelligence','',
             f"Mode **{result['mode']}**. Information cutoff `{result['cutoff']}`. Latest completed filing day `{result['latest_sec_day']}`.",
             '', '## Market scan','',
             f"{result['unique_index_accessions']:,} unique SEC accessions in scope. {result['reviewed_original_filings']:,} originals reviewed. "
             f"{result['unique_companies']} issuers across the detector records. {result['new_vs_phase14']} event records are new relative to Phase 14.",
             f"Unique events by final status {', '.join(str(v)+' '+k.replace('_',' ') for k,v in result['event_status_counts'].items())}.", '',
             '| Family | Rejected | Incomplete | Unevaluable | Research-worthy | High priority |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for name,d in result['by_family'].items():
        lines.append('| '+name.replace('_',' ')+' | '+' | '.join(str(d.get(s,0)) for s in ('rejected','incomplete','unevaluable','research_worthy','high_priority'))+' |')
    lines += ['', '## Most interesting candidates','']
    if not result['primary']:
        lines += ['No candidate met the shortlist requirements in this bounded run.','']
    for r in result['primary']:
        m = r['market_context']
        post=m.get('first_full_session_after_acceptance_reaction')
        pre=m.get('pre_acceptance_5_session')
        market_clock = f"{post['asset']:+.2%}, {(post['asset_minus_iwm']*100):+.2f} pp versus IWM over {post['from']} to {post['to']}" if post else 'unavailable at cutoff'
        before = f"{pre['asset']:+.2%}" if pre else 'unavailable at cutoff'
        fin = r['financial_context'].get('usd',{})
        lines += [f"### {r['issuer']} ({r['identity'].get('ticker','unresolved')})",'',
                  f"{', '.join(f['family'].replace('_',' ') for f in r['families'])}. Priority {r['candidate_status'].replace('_',' ')}.", '']
        lines += ['- '+x for x in points(r)]
        lines += [f"- Latest close {as_num(m.get('latest_close'))} on {m.get('latest_session','unknown')}. Median daily dollar volume {as_num(m.get('median_20_session_dollar_volume'))}.",
                  f"- Trailing five-session move before acceptance {before}. First full session reaction window {market_clock}. Original news time is unverified.",
                  f"- Local financial baseline as of {r['financial_context'].get('latest_revenue_period','unknown')}. TTM revenue {as_num(fin.get('ttm_revenue'))}; cash {as_num(fin.get('cash'))}; debt {as_num(fin.get('debt'))}.",
                  f"- {r['expectations']}", *[f"- Counter-evidence to check. {x}" for x in r['counter_thesis'][:3]],
                  f"- Missing evidence. {', '.join(x.replace('_',' ') for x in r['missing_evidence']) or 'see the source and thesis checks'}.",
                  '- Research horizon 20 sessions, with 40 sessions as a diagnostic.', '',
                  ' · '.join(f"[SEC source {i}]({url})" for i,url in enumerate(dict.fromkeys([r['filing_url']]+[e['url'] for e in r['evidence']]),1)), '']
    lines += ['## Existing thesis updates','']
    lines += [f"- {r['event_id']} has a later {r['form']} with a retained local metadata receipt. [SEC filing]({r['document_url']})" for r in result['followups']]
    if not result['followups']:
        lines += ['No newly observed same-issuer update was queued.','']
    return '\n'.join(lines)+'\n'


def run(settings, root, receipt_path, *, packets=True, retain_changed_only=False):
    start=perf_counter(); open_space(root)
    archive=json.loads(Path(receipt_path).read_text())
    if archive['mode'] not in {'prospective','demonstration'}:
        raise ValueError('Use a Phase 15 capture receipt')
    cutoff=datetime.now(UTC)
    dates=[date.fromisoformat(x['day']) for x in archive['indexes'] if x.get('source')]
    key=Path(receipt_path).stem.removeprefix('capture-')
    if not re.fullmatch(r'\d{8}T\d{12}Z',key):
        raise ValueError('Use the original Phase 15 capture filename')
    path=root/f'discovery-{key}-{VERSION}.json'
    if path.exists():
        return path
    journal_root=root.parent/'phase14'
    idx={x['day']:x['source']['observed_at'] for x in archive['indexes'] if x.get('source')}
    baselines=defaultdict(list)
    for row in archive.get('baseline_rows',[]):
        b=earnings(row,root)
        if b and b['acceptance_at']:
            baselines[row['cik']].append({**b,'archive':row['archive'],'baseline_purpose':row.get('baseline_purpose')})
    incremental=archive.get('incremental',[])
    ownership=[r for r in incremental if r['form'] in {'4','4/A'}]
    clock_by_accession={r['accession']:r['discovery_at'] for r in incremental}
    indexed={r['accession'] for r in archive['index_files']}
    originals={(r['cik'],r['accession']):r for r in archive['rows']}
    for row in incremental:
        if row['form'] not in {'4','4/A'}:
            item=(row['cik'],row['accession'])
            if not originals.get(item,{}).get('sources'):
                originals[item]=row
    insiders, insider_audit=discover_insiders(settings,cutoff,dates,archive['index_files'],supplemental=ownership)
    op=[]; diagnostics=Counter(); issuer_status={}
    with Journal(journal_root) as journal, Context(settings,cutoff) as context:
        seen = {r['event_id'] for r in journal.values('candidate')}
        seen_before_phase15 = {r['event_id'] for r in journal.values('candidate') if r.get('phase')!=15}
        known_demo={r['event_id'] for r in journal.values('candidate') if r['mode']=='demonstration'}
        earlier_reviewed={r['event_id'] for r in journal.values('decision') if r.get('phase')!=15 or r['status']=='selected'}
        prior=[r for r in journal.values('candidate') if r.get('economic_fingerprint')]
        for row in sorted(originals.values(),key=lambda r:(r['filed'],r['accession'])):
            if seen_at:=clock_by_accession.get(row['accession']):
                row={**row,'discovery_at':seen_at}
            text=earnings(row,root)
            if text is None:
                diagnostics['source_unavailable']+=1
                continue
            field='filing_originals_reparsed' if row['accession'] in indexed else 'incremental_originals_reparsed'
            diagnostics[field]+=1
            issuer_status[row['accession']]=('issuer_examined' if text['acceptance_at'] and text['document_available']
                and not row.get('source_errors') else 'issuer_source_incomplete')
            diagnostics['has_extracted_guidance_outlook_fields']+=bool(text['figures'] or text['pairs'])
            event=issuer_event(row,text,root,context,prior,baselines[row['cik']],idx,archive['mode'],known_demo)
            if event is None:
                diagnostics['no_supported_detector_evidence']+=1
            else:
                if event['accession'] not in indexed and event['accession'] in clock_by_accession:
                    event['discovery_scope']='incremental_edgar_supplement'
                op.append(event)
        for e in insiders:
            event=ownership_event(e,context,archive['mode'],known_demo)
            if event['accession'] not in indexed and event['accession'] in clock_by_accession:
                event['discovery_scope']='incremental_edgar_supplement'
            op.append(event)
        op=distinct(op,('event_id',))
        controls=matches(context,op)
        def fingerprint(row):
            return digest({k:row.get(k) for k in ('event_id','mode','families','candidate_status','missing_evidence','source_receipts')})
        previous={r['event_id']:fingerprint(r) for r in journal.values('candidate') if r.get('phase')==15} if retain_changed_only else {}
        entries=[('candidate',f'{VERSION}:{key}:{r["event_id"]}',r) for r in op
                 if not retain_changed_only or previous.get(r['event_id'])!=fingerprint(r)]
        added=journal.append(entries)
    main=priority(op,earlier_reviewed)[:5]
    payloads=[]; packet_failures=[]
    if packets:
        for candidate in main:
            try:
                payloads.append(prepare(journal_root,candidate['event_id']))
            except ValueError as exc:
                packet_failures.append({'event_id':candidate['event_id'],'reason':str(exc)})
    by_family={f:Counter() for f in FAMILIES}
    for r in op:
        for f in r['families']:
            by_family[f['family']][f['status']]+=1
    outcomes = {'cohort_clock':cutoff,'formation_only':True,'cost_grid_bps':GRID,'primary_sessions':20,'diagnostic_sessions':40,
                'all_eligible_by_family':{f:[r['event_id'] for r in op if any(t['family']==f and t['status']=='research_worthy' for t in r['families'])] for f in FAMILIES},
                'otherwise_comparable_rejected_abstained':[r['event_id'] for r in op if r['candidate_status'] in {'incomplete','rejected'} and r['market_context'].get('status')=='eligible_market'],
                'matched_market_controls_plan':'Freeze same-decision XNYS peers by dated SIC group and closest log 20-day dollar volume. Require same vendor mark quality, holdout independence, and surviving valid action basis. Record exclusions and unmatched cases.',
                'matched_market_controls':controls,
                'single_prompt_comparison_plan':'Run independent blinded dossiers for the same public filings, measure evidence validity and human review time, then compare matured samples if future authorized.',
                'paper_gate':'Explicit human approval of a fresh prospective event only. Demonstrations excluded.'}
    outcome_path = root/f'comparison-plan-{key}-{VERSION}.json'
    save_json(outcome_path,outcomes)
    result={'version':VERSION,'mode':archive['mode'],'source_receipt':str(receipt_path),'cutoff':cutoff,'latest_sec_day':max(dates,default=None),
            'unique_index_accessions':archive['unique_index_accessions'],'index_entry_count':archive['index_entry_count'],
            'incremental_originals_available':len(incremental),
            'incremental_originals_deferred':archive.get('incremental_deferred',0),
            'reviewed_original_filings':diagnostics['filing_originals_reparsed']+insider_audit.get('matched_original_accessions',0),
            'unique_companies':len({r['cik'] for r in op if r['cik']}),'new_to_journal':sum(r['event_id'] not in seen for r in op),
            'new_vs_phase14':sum(r['event_id'] not in seen_before_phase15 for r in op),
            'event_status_counts':dict(Counter(r['candidate_status'] for r in op)), 'by_family':by_family,
            'diagnostics':diagnostics,'insider_audit':insider_audit,
            'original_coverage':original_coverage(archive,insider_audit.get('coverage_by_accession',{}),issuer_status),
            'candidates':op,'primary':main,'packet_receipts':payloads,
            'packet_failures':packet_failures,'journal_entries_added':added,'comparison_plan':str(outcome_path),
            'followups':followup_queue(settings,journal_root),'runtime_ai_calls':0,'incremental_usd':0,
            'runtime_s':round(perf_counter()-start,3),'peak_rss_bytes':peak_rss_bytes()}
    report_path=root/f'daily-{key}-{VERSION}.md'
    report_path.write_text(render_report(result))
    result['daily_report']=str(report_path)
    save_json(path,result)
    return path
