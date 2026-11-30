"""Historical business-event reconstruction with explicit evidence and missingness."""
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from xml.etree.ElementTree import ParseError
import gzip
import json
import re

import duckdb

from alpha_engine.data.storage import Store
from alpha_engine.disclosures.agreements import analyze, bundle, checked
from alpha_engine.disclosures.catalyst_metrics import guidance_prose, operation_figures, operating_totals, outlook_figures, paired_guidance_table, dated_operating_levels
from alpha_engine.disclosures.multi_workflow import guidance, operations
from alpha_engine.insider.ownership_xml import parse_original
from alpha_engine.insider.rules import senior_officer, trading_plan_disclosed
from alpha_engine.insider.text_compare import FilingParser

START=date(2019,1,1)
LOCK=date(2023,1,1)
FAMILIES=('guidance','acceleration','commercial','insider')


def at(value):
    stamp=value if isinstance(value,datetime) else datetime.fromisoformat(str(value))
    if stamp.tzinfo is None:
        raise ValueError('Availability timestamps require an explicit timezone')
    return stamp.astimezone(UTC)


def in_scope(value):
    return value is not None and START<=at(value).date()<LOCK


def event(family,subtype,cik,accession,published,status,reason,**fields):
    return {'id':sha256(f'{family}:{subtype}:{cik}:{accession}'.encode()).hexdigest()[:24],
            'family':family,'subtype':subtype,'cik':cik,'accession':accession,'acceptance_at':published,
            'filed':str(published)[:10] if published else fields.pop('filed',None),'status':status,'reason':reason,
            'positive':False,'magnitude':None,'business_scale':None,'prior_known':False,'acquisition_scope_missing':True,
            **fields}


def rpo_clock(notes_time, edgar_time, *, reconcile_minutes):
    notes, edgar = at(notes_time), at(edgar_time)
    delta = (edgar-notes).total_seconds()
    if delta == 0 or (reconcile_minutes and notes.second == notes.microsecond == 0 and -30 <= delta <= 29):
        return edgar, delta
    return None, delta


def rpo_pairs(settings,facts,p,*,reconcile_minutes=True,periodic=None):
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as db:
        audits=db.query('''SELECT f.cik,f.accession,f.period_end,try_cast(f.value_raw AS DECIMAL(38,8)) amount,
                  f.observation_id,f.payload_sha256,d.acceptance_at,d.payload_sha256 filing_sha256
            FROM fundamental_facts f JOIN filings d USING(cik,accession,provider)
            WHERE f.provider='sec' AND f.taxonomy='us-gaap' AND f.concept='RevenueRemainingPerformanceObligation'
              AND f.unit='USD' AND f.period_start IS NULL AND f.period_end=d.period_end
              AND d.form IN ('10-K','10-Q') AND d.acceptance_at IS NOT NULL AND d.acceptance_at<?
              AND f.filed_date>=? AND f.payload_sha256 IS NOT NULL AND d.payload_sha256 IS NOT NULL
              AND try_cast(f.value_raw AS DECIMAL(38,8)) IS NOT NULL''',[LOCK,date(2018,1,1)])
    match=defaultdict(list)
    for a in audits:
        match[a['cik'],a['accession'],str(a['period_end'])].append(a)
    extension, local_audit = original_rpo_facts(facts,match,periodic or {})
    bins=defaultdict(list); reconciliation=Counter(); deltas=Counter()
    for r in [*facts,*extension]:
        if r['form'] not in ('10-K','10-Q'):
            continue
        check=match.get((r['cik'],r['accession'],str(r['period'])),[])
        values={x['amount'] for x in check}; clocks={at(x['acceptance_at']) for x in check}
        source=None; exact=None; delta=None
        if len(clocks)==1 and values=={Decimal(r['fact_usd'])}:
            exact,delta=rpo_clock(r['acceptance_at'],next(iter(clocks)),reconcile_minutes=reconcile_minutes)
            deltas[delta]+=1
            if exact:
                source=min(check,key=lambda x:x['observation_id'])
        reason=('reconciled' if exact and delta else 'exact') if source else (
            'no_local_accession_period' if not check else 'conflicting_value' if values!={Decimal(r['fact_usd'])} else 'conflicting_clock')
        reconciliation[reason]+=1
        entry={**r,'secondary':source}
        if reconcile_minutes:
            entry.update(notes_accepted_minute=r['acceptance_at'] if r.get('zip_path') else None, precise_acceptance_at=exact,
                         precision_delta_seconds=delta, secondary_status=reason)
        bins[r['cik'],r['slot']].append(entry)
    selection={}; conflicts=0
    for key,group in bins.items():
        if len({str(r['period']) for r in group})!=1:
            conflicts+=1;continue
        timestamp=lambda r: at(r.get('precise_acceptance_at') or r['acceptance_at'])
        earliest=min(map(timestamp,group))
        choices=[r for r in group if timestamp(r)==earliest]
        if len({(r['accession'],r['fact_usd']) for r in choices})!=1:
            conflicts+=1;continue
        selection[key]=choices[0]
    output=[]
    for (cik,pos),cur in sorted(selection.items()):
        if not in_scope(cur['acceptance_at']):
            continue
        prior=selection.get((cik,pos-4)); issue=cur.get('precise_acceptance_at') or cur['acceptance_at']
        common={'issuer':cur['issuer'],'current':cur,'prior':prior,'sources':[cur['source_url']]+([prior['source_url']] if prior else []),
                'evidence_basis':'SEC as-filed notes NUM/SUB or retained inline original and exact SEC CompanyFacts/accession cross-check',
                'clock_basis':'Seconds from SEC submissions, independently checked against the notes clock when available. Earlier issuer publication unknown.'}
        if not prior:
            status,reason,ratio='unevaluable','prior_same_fiscal_quarter_not_in_retained_notes',None
        elif not (330<=(date.fromisoformat(str(cur['period']))-date.fromisoformat(str(prior['period']))).days<=400
                   and at(prior.get('precise_acceptance_at') or prior['acceptance_at'])<at(issue) and Decimal(prior['fact_usd'])>=p['minimum_rpo_denominator_usd']):
            status,reason,ratio='rejected','period_or_denominator_incompatible',None
        else:
            ratio=float(Decimal(cur['fact_usd'])/Decimal(prior['fact_usd'])-1)
            status,reason=('source_verified','consolidated_reported_rpo_same_tag_same_fiscal_quarter') if cur['secondary'] and prior['secondary'] else (
                'unverified','companyfacts_value_or_acceptance_missing_or_different')
        # A notes-only clock is preserved in evidence and cannot qualify as precise public availability.
        published=cur.get('precise_acceptance_at') if reconcile_minutes else issue
        output.append(event('acceleration','rpo',cik,cur['accession'],published,status,reason,filed=cur['filed'] if 'filed' in cur else str(issue)[:10],**common,
                            positive=ratio is not None and ratio>=p['positive_business_acceleration_minimum'],
                            prior_known=prior is not None,magnitude=ratio,business_scale=float(Decimal(cur['fact_usd']))))
    return output,{'notes_fraction_cross_checkable_current':sum(bool(r['secondary']) for r in selection.values()),
                   'original_distinct_fiscal_slots':len(selection),'excluded_conflicting_slots':conflicts,
                   'amendment_rows_retained_as_sources_only':sum(r['form'].endswith('/A') for r in facts),
                   'secondary_source_status':dict(reconciliation),'observed_notes_to_edgar_seconds':dict(sorted(deltas.items())),
                   'retained_inline_source_extension':local_audit}


def original_rpo_facts(native,match,periodic):
    from verify_phase18 import attr, filed_values

    known={(r['cik'],r['accession']) for r in native}; facts=[]; audit=Counter(); excluded=[]
    for cik,accession,period in sorted(match):
        proof=periodic.get((cik,accession))
        if not proof or (cik,accession) in known:
            continue
        def reject(reason):
            audit[reason]+=1
            excluded.append({'cik':cik,'accession':accession,'period':period,'reason':reason,
                             'source_url':proof['source_url'],'sha256':proof['sha256']})
        references=match[cik,accession,period]
        clocks={at(x['acceptance_at']) for x in references}; amounts={x['amount'] for x in references}
        if clocks!={at(proof['acceptance_at'])} or len(amounts)!=1 or min(amounts)<0:
            reject('input_clock_or_value_conflict')
            continue
        with gzip.open(proof['path'],'rb') as file:
            raw=file.read(12*1024**2+1)
        if len(raw)>12*1024**2:
            reject('local_document_size_limit')
            continue
        if sha256(raw).hexdigest()!=proof['sha256']:
            raise ValueError('A retained periodic source differs from its digest')
        html=raw.decode('utf8',errors='replace'); fields=defaultdict(set)
        for tag in re.finditer(r'<ix:nonnumeric\b([^>]*)>\s*([^<]+?)\s*</ix:nonnumeric>',html,re.I):
            name=(attr(tag[1],'name') or '').casefold()
            if name in ('dei:documentfiscalyearfocus','dei:documentfiscalperiodfocus','dei:entityregistrantname'):
                fields[name].add(tag[2].strip())
        audit['parsed_original']+=1
        fy=fields['dei:documentfiscalyearfocus']; fp=fields['dei:documentfiscalperiodfocus']
        periods={'FY':3} if proof['form']=='10-K' else {'Q1':0,'Q2':1,'Q3':2}
        if len(fy)!=1 or not re.fullmatch(r'20\d\d',next(iter(fy))) or len(fp)!=1 or next(iter(fp)) not in periods:
            reject('inline_dei_fiscal_slot_unverified')
            continue
        values=filed_values(html,'RevenueRemainingPerformanceObligation',None,period)
        if values!=amounts:
            reject('inline_consolidated_fact_missing_or_conflicting')
            continue
        audit['admitted_inline_original']+=1
        facts.append({'cik':cik,'accession':accession,'form':proof['form'],'period':period,'acceptance_at':next(iter(clocks)),
                      'slot':int(next(iter(fy)))*4+periods[next(iter(fp))],'fact_usd':str(next(iter(values))),
                      'issuer':min(fields['dei:entityregistrantname'],default=None),'source_url':proof['source_url'],
                      'inline_original_sha256':proof['sha256'],'inline_original_path':str(proof['path']),
                      'taxonomy':'us-gaap','dimension_hash':'inline_consolidated_nonsegment_context'})
    return facts,{'counts':dict(audit),'excluded_originals':excluded}


def earnings_documents(settings):
    root=settings.data_dir/'reports/phase3d_pead_v1'; answer={}; reasons=Counter()
    with (root/'timing_evidence.jsonl').open() as fd:
        for line in fd:
            r=json.loads(line); receipt=r['archive_receipts']; filing=receipt.get('candidate_accession'); when=r['item_acceptance_at']
            exhibit=receipt.get('exhibit')
            if not r['archive_verified'] or not exhibit or not filing or not when or not date(2018,7,1)<=at(when).date()<LOCK:
                reasons['no_exhibit_with_accepted_clock']+=1;continue
            path=root/exhibit['file']; src=exhibit['payload_sha256']; raw=path.read_bytes()
            if sha256(raw).hexdigest()!=src:
                raise ValueError('Local earnings exhibit digest mismatch')
            answer[filing]={'cik':r['cik'],'accession':filing,'accepted':when,'primary_clock_source':receipt['index']['source_url'],
                            'docs':[{'document':path.name,'document_type':'EX-99','url':exhibit['source_url'],'sha256':src,
                                     'text':raw.decode('utf8',errors='replace'),'offset':0}],
                            'receipt':{'kind':'retained_exhibit','path':str(path),'sha256':src}}
    return answer,reasons


def read_bundle(root,row):
    ref=row['source']; raw=checked(root,ref)
    # Require explicit exact original identity and UTC-normalized filing date in the wrapper.
    header=raw.split('<DOCUMENT>',1)[0]
    reported=re.search(r'(?im)^\s*ACCESSION NUMBER:\s*([^\s]+)',header)
    form=re.search(r'(?im)^\s*CONFORMED SUBMISSION TYPE:\s*([^\s]+)',header)
    ciks={int(i) for i in re.findall(r'(?im)^\s*CENTRAL INDEX KEY:\s*(\d+)\b',header)}
    if not reported or reported[1]!=row['accession'] or not form or form[1]!=row['form'] or row['cik'] not in ciks:
        raise ValueError('Original submission identity is unverified')
    entry={**row,'name':row.get('issuer'),'sources':[ref],'sample_stratum':'historical_stratified_probe',
           'submission_url':row['url'],'local_metadata_items':row.get('items')}
    return entry,bundle(entry,root,prefer_earnings='earnings_bundle' in row['families'])


def hydrate_earnings(root,local,capture):
    docs=dict(local); rejects=[]
    for r in capture['rows']:
        if 'earnings_bundle' not in r['families']:
            continue
        def reject(reason):
            return [event(family,subtype,r['cik'],r['accession'],r.get('acceptance_at'),'unevaluable',reason,
                          sources=[r['url']],filed=r['filed']) for family,subtype in
                    [('guidance','earnings_release'),('acceleration','earnings_operating_metric')]]
        if r['status']!='observed':
            rejects.extend(reject(r['status']));continue
        try:
            _,(primary,exhibits,tag,accepted,_)=read_bundle(root,r)
            if not accepted or accepted!=at(r['acceptance_at']):
                raise ValueError('Original acceptance differs from submissions metadata')
            releases=[d for d in exhibits if d['document_type'].startswith('EX-99')]
            if not releases:
                raise ValueError('Original earnings exhibit missing')
        except (ValueError,KeyError) as e:
            rejects.extend(reject(str(e)));continue
        docs[r['accession']]={'cik':r['cik'],'accession':r['accession'],'accepted':accepted,'primary_clock_source':r['url'],
                               'docs':releases,'receipt':r['source']}
    return docs,rejects


def extract_earnings(row):
    out={'accession':row['accession'],'acceptance_at':at(row['accepted']),'figures':[],'locators':[],
         'pairs':[],'operations':[],'operating_levels':[],'baseline_purpose':'guidance'}
    for doc in row['docs']:
        blocks=FilingParser(doc['text']).blocks
        values,locators=outlook_figures(doc,blocks)
        out['figures'].extend(values); out['locators'].extend(locators)
        out['pairs'].extend(paired_guidance_table(doc,blocks)+guidance_prose(doc,blocks))
        out['operations'].extend(operation_figures(doc,blocks)+operating_totals(doc,blocks))
        out['operating_levels'].extend(dated_operating_levels(doc,blocks))
    return out


def guidance_and_operations(docs):
    by=defaultdict(list); output=[]
    for r in docs.values():
        by[r['cik']].append((r,extract_earnings(r)))
    for cik,seq in by.items():
        seq.sort(key=lambda t:t[1]['acceptance_at'])
        for i,(row,current) in enumerate(seq):
            t=current['acceptance_at']; acc=row['accession']
            if not in_scope(t):
                continue
            predecessors=[other for _,other in seq[:i] if timedelta(days=1)<=t-other['acceptance_at']<=timedelta(days=370)]
            near=[a for a in predecessors if t-a['acceptance_at']<=timedelta(days=135)]
            g=guidance(current,near); o=operations(current,list(reversed(predecessors)))
            src=[row['primary_clock_source'],*(doc['url'] for doc in row['docs'])]
            details={'sources':src,'current_document_receipt':row['receipt'],'evidence_basis':'original historical earnings exhibit','clock_basis':'SEC acceptance proxy'}
            comparisons=g['observations'] if g else []
            raised=[r for r in comparisons if r['comparison']=='raised' and r['prior_accession']]
            if not raised and g:
                # A same-release comparison is useful evidence but cannot replace a chronologically earlier original.
                without_direct={**current,'pairs':[]}
                fresh=guidance(without_direct,near)
                if fresh and fresh['status']=='research_worthy':
                    g=fresh; raised=[r for r in g['observations'] if r['comparison']=='raised' and r['prior_accession']]
            verified=bool(raised and g['status']=='research_worthy')
            previous=[{'accession':x['accession'],'accepted':x['acceptance_at']} for x in near
                      if x['accession'] in {r['prior_accession'] for r in raised}]
            magn=max((r['midpoint_revision_fraction'] for r in raised if r['midpoint_revision_fraction'] is not None),default=None)
            prior_sources={x['url'] for x in (g or {}).get('evidence',[])}
            guide_details={**details,'sources':sorted(set(src)|prior_sources)}
            output.append(event('guidance','earnings_release',cik,acc,t,'source_verified' if verified else 'unverified' if g else 'rejected',
               'original_earlier_comparable_guidance' if verified else 'no_verified_earlier_comparable_upward_revision',
               positive=verified,magnitude=magn,prior_known=bool(previous),prior_guidance=previous,
               disclosure=g,future_only_bridge_usd=None,**guide_details))
            ops=o['observations'] if o else []
            qualifying=[a for a in ops if o['status']=='research_worthy' and a['comparison']=='material_reported_yoy_growth'
                        and (a['previous_original'] or {}).get('matches_new_report_comparative')]
            output.append(event('acceleration','earnings_operating_metric',cik,acc,t,'source_verified' if qualifying else 'unverified' if o else 'rejected',
                  'original_prior_same_basis_operating_comparison' if qualifying else 'no_verified_comparable_earlier_operating_metric',
                  positive=bool(qualifying),magnitude=max((a['reported_growth'] for a in qualifying),default=None),
                  prior_known=bool(qualifying),disclosure=o,**{**details,'sources':sorted(set(src)|{x['url'] for x in (o or {}).get('evidence',[])})}))
    return output,{'parsed_earnings_exhibits':sum(len(r['docs']) for r in docs.values()),'parsed_earnings_accessions':len(docs)}


def commercial_events(root,capture):
    output=[]
    for r in capture['rows']:
        if 'commercial_bundle' not in r['families']:
            continue
        t=r.get('acceptance_at'); p=None
        if r['status']!='observed':
            status,reason='unevaluable',r['status']
        else:
            try:
                entry,(primary,exhibits,item,accepted,day)=read_bundle(root,r)
                if not accepted or accepted!=at(t):
                    raise ValueError('Original acceptance differs from submissions metadata')
                p=analyze(entry,root)
                compact=' '.join(x['text'] for x in p['evidence'] if x['document_type'] in ('8-K','8-K/A'))
                seller=bool(re.search(r'\b(?:company|registrant) (?:will|(?:has )?agreed to|shall) (?:provide|deliver|sell|supply|manufacture)\b',compact,re.I))
                if r['form']!='8-K':
                    status,reason='rejected','amendment_retained_separately'
                elif p['filing_status']=='rejected' or p.get('agreement_direction',{}).get('status')=='issuer_buys_or_procures':
                    status,reason='rejected','original_disclosure_exclusion_or_procurement'
                elif p['filing_status']=='commercial_candidate' and p['native_item_tag'] and seller and p['terms']['binding_status']['evidence']:
                    status,reason='source_verified','original_item_1_01_binding_supplier_role'
                else:
                    status,reason='unverified','seller_binding_or_materiality_unresolved'
            except (ValueError,KeyError) as e:
                status,reason='unevaluable',str(e)
        qualified={Decimal(x['amount']) for x in (p or {}).get('amounts',[]) if x['kind']=='guaranteed_minimum' and x['currency']=='USD'}
        guaranteed=float(next(iter(qualified))) if status=='source_verified' and len(qualified)==1 else None
        output.append(event('commercial','item_1_01',r['cik'],r['accession'],t,status,reason,
             sources=[r['url']],disclosure=p,prior_known=False,positive=status=='source_verified',business_scale=guaranteed,
             evidence_basis='original complete submission',clock_basis='SEC original filing acceptance proxy'))
    return output


def ownership_events(settings,root,capture):
    candidates=[]; data=settings.data_dir
    for r in capture['rows']:
        if 'ownership_bundle' in r['families']:
            candidates.append(r)
    with duckdb.connect(str(data/'event_intelligence/insider.duckdb'),read_only=True,config={'threads':1,'memory_limit':'384MiB'}) as con:
        for cik,acc,form,day,url,sha,path in con.execute('''SELECT f.issuer_cik,f.accession,f.form,f.filing_date,s.source_url,s.sha256,s.file_path
              FROM filings f JOIN sources s USING(source_id) WHERE s.kind='historical_original'
              AND f.filing_date>=? AND f.filing_date<? AND f.form IN ('4','4/A')''',[START,LOCK]).fetchall():
            candidates.append({'cik':cik,'accession':acc,'form':form,'filed':day,'url':url,'sha256':sha,'path':path,'status':'observed'})
    result=[]
    for r in candidates:
        status=r['status']; proof=None; reason=status; t=None
        quality=[]; excluded_plans=[]
        if status=='observed':
            try:
                if r.get('path'):
                    with gzip.open(r['path'],'rb') as f:
                        raw=f.read(4*1024**2+1)
                    if sha256(raw).hexdigest()!=r['sha256']:
                        raise ValueError('Historical ownership digest mismatch')
                else:
                    ref=r['source']
                    with gzip.open(root/'payloads'/(ref['sha256']+'.gz'),'rb') as f:
                        raw=f.read(4*1024**2+1)
                    if sha256(raw).hexdigest()!=ref['sha256'] or len(raw)!=ref['bytes']:
                        raise ValueError('Historical ownership digest mismatch')
                filing,owners,notes,txs=parse_original(raw,r['accession']); t=filing['acceptance_at']
                if filing['issuer_cik']!=r['cik'] or filing['form']!=r['form'] or not in_scope(t):
                    raise ValueError('Original Form 4 identity or acceptance mismatches the declared scope')
                for tx in txs:
                    text=tx['evidence']; prev=tx['shares_before_inferred']; tx_day=tx['transaction_date']
                    if (tx['code']=='P' and tx['direction']=='A' and not tx['derivative'] and tx['ownership']=='D'
                        and tx['value'] and tx['value']>0 and tx_day is not None and tx_day<=t.date()
                        and re.search(r'\bopen[ -]market\b',text) and not re.search(r'private|subscription|placement|not an open',text)
                        and re.search(r'\b(?:common|ordinary)\b',tx['security_title'] or '',re.I)):
                        evidence={**tx,'purchase_pct_of_pretrade_direct_shares':float(tx['shares']/prev) if prev and prev>0 else None,
                                  'quoted_linked_footnotes':[notes[k] for k in tx['refs'] if k in notes]}
                        if trading_plan_disclosed(filing,tx):
                            excluded_plans.append(evidence)
                        else:
                            quality.append(evidence)
                if r['form']=='4/A':
                    status,reason='rejected','amendment_retained_separately'
                elif len(owners)!=1 or not owners[0][0]:
                    status,reason='unverified','owner_or_joint_beneficial_attribution_unresolved'
                elif not quality and (filing['plan_10b5_1'] or excluded_plans):
                    status,reason='rejected','trading_plan_disclosed'
                elif not quality:
                    status,reason='rejected','no_explicit_compatible_open_market_purchase_or_trading_plan'
                else:
                    status,reason='source_verified','direct_purchase_with_explicit_original_open_market_footnote'
                role=owners[0] if len(owners)==1 else None
                proof={'filing':filing,'owner_cik':role[0] if role else None,'officer_title':role[3] if role else None,
                       'senior_executive':bool(role and role[6] and senior_officer(role[3])),
                       'director':bool(role and role[5]),'transactions':quality,
                       'excluded_trading_plan_transactions':excluded_plans,'sha256':sha256(raw).hexdigest()}
            except (KeyError,ValueError,ParseError) as e:
                status,reason='unevaluable',str(e)
        else:
            status='unevaluable'
        total=sum(float(x['value']) for x in quality)
        result.append(event('insider','form4',r['cik'],r['accession'],t,status,reason,prior_known=False,
                    positive=status=='source_verified',magnitude=max((x['purchase_pct_of_pretrade_direct_shares'] for x in quality if x['purchase_pct_of_pretrade_direct_shares'] is not None),default=None),
                    business_scale=total or None,disclosure=proof,sources=[r['url']],filed=r['filed'],
                    evidence_basis='original EDGAR ownership submission',clock_basis='SEC original acceptance proxy, distinct from transaction date'))
    return result


def unique_events(rows):
    output=[]; seen=set(); insider_seen=set(); commercial_seen=set()
    for r in sorted(rows,key=lambda x:(at(x['acceptance_at']) if x['acceptance_at'] else datetime.max.replace(tzinfo=UTC),x['id'])):
        if r['id'] in seen:
            continue
        seen.add(r['id']); detail=r.get('disclosure') or {}
        if r['family']=='commercial' and detail.get('economic_fingerprint'):
            h=detail['economic_fingerprint']
            if h in commercial_seen and r['status']=='source_verified':
                r={**r,'status':'rejected','reason':'duplicate_prior_original_agreement','positive':False}
            if r['status']=='source_verified':
                commercial_seen.add(h)
        if r['family']=='insider' and r['status']=='source_verified':
            lines={(r['cik'],detail['owner_cik'],x['transaction_date'],str(x['shares']),str(x['price'])) for x in detail['transactions']}
            if lines & insider_seen:
                r={**r,'status':'unverified','reason':'duplicate_or_mixed_original_transaction_lines','positive':False}
            insider_seen.update(lines)
        output.append(r)
    return output


def independent_periodic_check(root,capture,structured,local,sample_limit,seed):
    from verify_phase18 import filed_values

    wanted={a['accession']:a for row in structured for a in (row.get('current'),row.get('prior')) if a}
    results=[]
    captured=set()
    for r in capture['rows']:
        if 'periodic_crosscheck' not in r['families']:
            continue
        expected=wanted[r['accession']]; values=set(); captured.add(r['accession'])
        if r['status']=='observed':
            try:
                _,(primary,_,_,accepted,_) = read_bundle(root,r)
                if not primary or not accepted or not expected['precise_acceptance_at'] or accepted!=at(expected['precise_acceptance_at']):
                    status='original_clock_or_primary_unavailable'
                else:
                    values=filed_values(primary['text'],'RevenueRemainingPerformanceObligation',None,str(expected['period']))
                    status='exact_original_inline_match' if values=={Decimal(expected['fact_usd'])} else 'original_inline_value_unverified_or_conflicting'
            except (ValueError,KeyError) as err:
                status=str(err)
        else:
            status=r['status']
        results.append({'accession':r['accession'],'url':r['url'],'status':status,'native_value':expected['fact_usd'],
                        'inline_candidate_values':[str(x) for x in sorted(values)],'period':expected['period'],
                        'submission_sha256':(r.get('source') or {}).get('sha256'),'origin':'bounded_submission'})
    seen=set(captured); extra=defaultdict(list)
    for r in structured:
        if r['status']!='source_verified' or not r['positive']:
            continue
        for expected in (r['current'],r['prior']):
            acc=expected['accession']; proof=local.get((expected['cik'],acc))
            if proof and expected.get('zip_path') and acc not in seen:
                extra[at(proof['acceptance_at']).year].append((expected,proof))
                seen.add(acc)
    ranked=[sorted(group,key=lambda x:sha256((seed+x[0]['accession']).encode()).digest()) for _,group in sorted(extra.items())]
    sample=[group[i] for i in range(sample_limit) for group in ranked if i<len(group)][:sample_limit]
    for expected,proof in sample:
        with gzip.open(proof['path'],'rb') as file:
            raw=file.read(12*1024**2+1)
        if len(raw)>12*1024**2 or sha256(raw).hexdigest()!=proof['sha256']:
            raise ValueError('Historical periodic sample exceeds the bounded size or differs from its receipt')
        values=filed_values(raw.decode('utf8',errors='replace'),'RevenueRemainingPerformanceObligation',None,str(expected['period']))
        exact_clock=at(proof['acceptance_at'])==at(expected['precise_acceptance_at'])
        status='exact_original_inline_match' if exact_clock and values=={Decimal(expected['fact_usd'])} else 'original_inline_value_or_clock_mismatch'
        results.append({'accession':expected['accession'],'url':proof['source_url'],'status':status,'native_value':expected['fact_usd'],
                        'inline_candidate_values':[str(x) for x in sorted(values)],'period':expected['period'],
                        'submission_sha256':proof['sha256'],'origin':'retained_periodic_original'})
    return {'case_counts':dict(Counter(r['status'] for r in results)),'cases':results}
