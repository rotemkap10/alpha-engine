"""Source-bounded business outlooks and prospective settlement through the existing journal."""
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from urllib.parse import urlsplit

from alpha_engine.features.business_forecast import first_reports, fiscal_label, originals, origin_features, same_quarter, slot
from .journal import Journal, digest

KINDS={'issuer_release','authorized_transcript','earnings_presentation','sec_original','reported_consensus','competitor_release'}


def reviewed_sources(config, cutoff):
    refs=config.get('evidence',[])
    if len(refs)>8 or not isinstance(refs,list):
        raise ValueError('Use up to eight externally reviewed sources per candidate')
    for r in refs:
        url=urlsplit(r['url'])
        if (url.scheme!='https' or not url.hostname or url.username or url.password or r['kind'] not in KINDS
                or len(r['url'])>400 or not 1<=len(r['finding'])<=600 or not 1<=len(r['location'])<=160):
            raise ValueError('External source requires a bounded HTTPS receipt and a reviewed finding')
    return [r for r in refs if date.fromisoformat(r['published'])<cutoff.date()]


def supplementary(config,cutoff,cik):
    answer=[]; evidence=reviewed_sources(config,cutoff)
    if len(config.get('reported_quarters',[]))>12:
        raise ValueError('Use at most twelve externally reviewed quarterly source rows')
    for r in config.get('reported_quarters',[]):
        source=config['evidence'][r['source']]
        if source not in evidence or source['kind'] not in {'issuer_release','sec_original'}:
            continue
        day=date.fromisoformat(source['published']); at=datetime.combine(day+timedelta(days=1),time.min,UTC)
        end=date.fromisoformat(r['end']); start=date.fromisoformat(r['start'])
        if not (end<=day and 69<=(end-start).days<=109 and 1<=r['quarter']<=4):
            raise ValueError('Reviewed quarter has an invalid period or publication day')
        for metric,key in (('revenue','sales_b'),('operating_income','operating_b')):
            if key not in r:
                continue
            entry={'cik':cik,'metric':metric,'fiscal_year':r['year'],'fiscal_quarter':r['quarter'],'period_start':start,
                   'period_end':end,'value':Decimal(str(r[key]))*Decimal(10**9),'unit':'USD','concept':r['concept'] if metric=='revenue' else 'OperatingIncomeLoss',
                   'available_at':at,'document_url':source['url'],'accession':source['url'],'filing_receipt_sha256':None,
                   'clock_basis':'issuer release public day buffered to next UTC midnight','comparative_only':r.get('comparative_only',False)}
            answer.append({**entry,'version_id':digest(entry)})
    return answer


def compatible_guidance(config,cutoff,pos):
    item=config.get('quarter_guidance')
    if not item or item['year']*4+item['quarter']-1!=pos:
        return None
    source=config['evidence'][item['source']]
    if source not in reviewed_sources(config,cutoff):
        return None
    values=item['sales_b']
    return {'usd_range':[float(x)*1e9 for x in values],'source':source['url'],'publication_date':source['published']}


def evidence_row(row):
    return {k:row.get(k) for k in ('version_id','metric','fiscal_year','fiscal_quarter','available_at','document_url',
            'accession','filing_receipt_sha256','raw_payload_sha256','clock_basis','comparative_only')}


def outlook(db,cik,cutoff,config,p,trial_root,result,*,reconstruction=False):
    facts=first_reports(originals(db,cutoff,cik,receipt_cutoff=None if reconstruction else cutoff)+supplementary(config,cutoff,cik))
    pos=max((t for (m,t),r in facts.items() if m=='revenue' and r['available_at']<cutoff),default=None)
    if pos is None:
        return {'status':'unavailable','reason':'no original revenue quarter'}
    formed,reason=origin_features(facts,pos,cutoff,p,latest_end=150)
    if reason:
        return {'status':'unavailable','reason':reason,'latest_period':fiscal_label(pos),'target_period':fiscal_label(pos+1)}
    timed_receipt='' if reconstruction else 'AND retrieved_at<=?'
    args=[cik,formed['origin']['period_end']+timedelta(days=60),cutoff]
    if not reconstruction:
        args.append(cutoff)
    newer=db.query(f'''SELECT accession FROM filings WHERE cik=? AND provider='sec' AND form IN ('10-K','10-Q')
                    AND period_end>=? AND acceptance_at<? {timed_receipt} LIMIT 1''',args)
    if newer:
        return {'status':'unavailable','reason':'a later periodic filing exists without comparable normalized revenue'}
    method=result['targets']['revenue'].get('strongest_baseline')
    if method not in formed['revenue_baselines']:
        return {'status':'unavailable','reason':'registered study did not select a supported baseline'}
    growth=formed['revenue_baselines'][method]; base=float(formed['prior']['value']); quarterly=base*(1+growth); t=pos+1
    guide=compatible_guidance(config,cutoff,t); margin=formed['margin_baselines'].get('persistence'); learned={}
    choice=result.get('eligible_deployment_models',{})
    if choice:
        from .deployment import available_forecasts
        learned=available_forecasts(choice,formed,trial_root,cutoff,p)
    return {'status':'forecast','fiscal_year':t//4,'fiscal_quarter':t%4+1,'target_slot':t,'target_period':fiscal_label(t),
            'cutoff':cutoff,'reconstructed_pre_disclosure':reconstruction,'method':method,'model_version':p['version'],
            'baseline_growth':growth,'baseline_revenue_usd':quarterly,'all_revenue_baselines':formed['revenue_baselines'],
            'baseline_margin':margin,'denominator_usd':base,'denominator_start':formed['prior']['period_start'],
            'denominator_end':formed['prior']['period_end'],'denominator_concept':formed['prior']['concept'],
            'latest_reported_revenue_usd':float(formed['origin']['value']),'interval':None,
            'historical_baseline_residual_q10_q90':result['targets']['revenue']['metrics'][method]['residual_q10_q90'],
            'guidance':guide,'gap_from_guidance_midpoint_usd':sum(guide['usd_range'])/2-quarterly if guide else None,
            'learned':learned,'sources':[evidence_row(r) for r in formed['used']]}


def business_forecast_record(event,forecast,recorded):
    if forecast['status']!='forecast' or forecast['reconstructed_pre_disclosure']:
        return None
    key=f"{event['cik']}:{forecast['target_slot']}:{forecast['model_version']}"
    return {**forecast,'forecast_key':key,'recorded_at':recorded,'event_id':event['event_id'],
            'cik':event['cik'],'ticker':event['ticker'],'published_actual':None}


def register_business(journal,event,forecast,recorded):
    record=business_forecast_record(event,forecast,recorded)
    if not record:
        return 0
    key=record['forecast_key']
    prior=next((r for r in journal.values('business_forecast') if r['forecast_key']==key),None)
    if prior:
        guidance=forecast.get('guidance')
        if guidance and guidance!=prior.get('guidance'):
            correction={'forecast_key':key,'recorded_at':recorded,'prior_record_sha256':digest(prior),
                        'guidance':guidance,'reason':'Refine the separately recorded issuer guidance from the reviewed original source. The forecast remains frozen.'}
            journal.append([('business_guidance_correction',f'guidance:{key}:{digest(guidance)}',correction)])
        return 0
    return journal.append([('business_forecast',f'forecast:{key}',record)])


def reported_after(db,cik,previous,cutoff,config):
    if previous['status']!='forecast':
        return None
    facts=first_reports(originals(db,cutoff,cik,receipt_cutoff=cutoff)+supplementary(config,cutoff,cik))
    result=facts.get(('revenue',previous['target_slot']))
    if not result or result['available_at']<=previous['cutoff'] or result['concept']!=previous['denominator_concept']:
        return None
    basis={'period_start':previous['denominator_start'],'period_end':previous['denominator_end'],
           'concept':previous['denominator_concept'],'unit':'USD'}
    if not same_quarter(result,basis):
        return None
    value=float(result['value'])
    return {'reported_revenue_usd':value,'difference_from_pre_disclosure_baseline_usd':value-previous['baseline_revenue_usd'],
            'reported_growth':value/previous['denominator_usd']-1,'source':evidence_row(result)}


def settle_business(journal,db,cutoff,evidence=None):
    events=[]; cache={}
    evidence=evidence or {}
    existing={x['forecast_key'] for x in journal.values('business_actual')}
    for r in journal.values('business_forecast'):
        k=r['forecast_key']; cik=r['cik']; target=r['target_slot']
        if k in existing:
            continue
        key=(cik,target)
        if key not in cache:
            manual=supplementary(evidence.get(r['ticker'],{}),cutoff,cik)
            actual=originals(db,cutoff,cik,receipt_cutoff=cutoff,target=(target//4,target%4+1))
            cache[key]=first_reports(actual+[x for x in manual if not x['comparative_only'] and slot(x)==target])
        realized=cache[key].get(('revenue',target))
        if realized is None:
            continue
        publication=realized['available_at']; record_clock=datetime.fromisoformat(r['recorded_at'])
        former={'period_start':date.fromisoformat(r['denominator_start']),'period_end':date.fromisoformat(r['denominator_end']),
                'concept':r['denominator_concept'],'unit':'USD'}
        valid=record_clock<publication<cutoff and same_quarter(realized,former) and float(realized['value'])>=0
        op=cache[key].get(('operating_income',target))
        paired=(op and op['accession']==realized['accession'] and record_clock<op['available_at']<cutoff
                and (op['period_start'],op['period_end'],op['unit'],op['concept'])==(
                    realized['period_start'],realized['period_end'],'USD','OperatingIncomeLoss') and float(realized['value'])>0)
        actual={'forecast_key':k,'ticker':r['ticker'],'target_period':r['target_period'],'settled_at':cutoff,
                'status':'observed_original' if valid else 'censored_comparability_or_publication_clock',
                'actual_revenue_usd':float(realized['value']) if valid else None,
                'actual_margin':float(op['value']/realized['value']) if valid and paired else None,
                'published_proxy':publication,'source':evidence_row(realized),'margin_source':evidence_row(op) if paired else None,
                'original_period_start':realized['period_start'],'original_period_end':realized['period_end'],
                'original_concept':realized['concept'],'original_unit':realized['unit'],
                'original_revenue_value':str(realized['value']) if valid else None,
                'original_operating_income_value':str(op['value']) if valid and paired else None}
        events.append(('business_actual',f'actual:{k}',actual))
    return journal.append(events)
