"""Produce source-review packets and outcome-blind first-order research receipts."""
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from pathlib import Path
from time import perf_counter
import fcntl
import json
import shutil

import exchange_calendars

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.disclosures.context import clock
from alpha_engine.disclosures.daily_operations import enforce_collected_only, ensure_disk
from alpha_engine.disclosures.journal import Journal
from alpha_engine.disclosures.prospective_hybrid import load_policy
from alpha_engine.disclosures.prospective_references import policy as reference_policy
from alpha_engine.features.analogue_library import archive, connect, sha
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.insider.operations import publish
from phase11b_coverage import source_receipts
from phase23_history import LOCK, business_metadata, predictor_liquidity, price_metadata
from phase23_insider import inventory

POLICY=Path('config/phase23_first_order_v1.json')


def load(path):
    return json.loads(path.read_bytes())


def support(groups):
    return {str(key):{'events':len(values),'incomplete':sum(values),'incomplete_fraction':sum(values)/len(values)}
            for key,values in sorted(groups.items(),key=lambda item:str(item[0]))}


def thirds(values):
    ranked=sorted(values.values())
    if len(ranked)<3:
        return {key:'unclassified' for key in values}
    lo,hi=ranked[len(ranked)//3],ranked[2*len(ranked)//3]
    return {key:'low' if v<=lo else 'mid' if v<=hi else 'high' for key,v in values.items()}


def diagnose(settings,rows,cover,events,prior):
    cal=exchange_calendars.get_calendar('XNYS',start='2018-08-01',end='2023-01-01')
    market=predictor_liquidity(settings,[{'id':r['event_id'],'day':date.fromisoformat(r['decision_session']),
                                'ticker':(r['dated_identity'] or {}).get('ticker')} for r in rows],cal,20)
    rpo={r['id']:float(r['current']['fact_usd']) for r in events if r['positive'] and r['status']=='source_verified'}
    scale=thirds(rpo); liquidity=thirds({i:l for i,(n,l,_) in market.items() if n==20})
    _,_,reference,_=archive(settings)
    files=[str(reference/f'membership_{i}.parquet') for i in (2019,2020,2021,2022)]
    with connect(settings) as db:
        inactive={f for f, in db.execute("""SELECT DISTINCT share_class_figi FROM read_parquet(?)
          WHERE ref_session<? AND active_snapshot=false AND try_cast(substr(delisted_at_raw,1,10) AS DATE)<?
             AND share_class_figi IS NOT NULL""",[files,LOCK,LOCK]).fetchall()}
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as db:
        cap_rows=db.query("""SELECT count(*) AS coverage_rows,count(DISTINCT security_id) AS securities
                             FROM historical_security_market_cap WHERE session>=? AND session<?""",[date(2020,1,1),LOCK])[0]
    groups=defaultdict(lambda:defaultdict(list)); essential=Counter(); missing=Counter(); status=Counter(); detail=[]
    sector_n=Counter(c['dated_sic_major_group'] for c in cover.values() if c['dated_sic_major_group'] is not None)
    for r in rows:
        i=r['event_id']; c=cover[i]; has=c['complete']; flags=[]; identity=r.get('dated_identity')
        if not c['current_originals'] or not c['prior_originals']:
            flags.append('missing_essential_original_event_evidence')
        if not c['preboundary']:
            flags.append('primary_price_maturity_crosses_holdout')
        if not c['dated_identity']:
            flags.append('essential_dated_security_identity_missing_or_ambiguous')
        m=r['market_status']; f=r['fundamentals']; nums=r.get('market') or {}
        if m=='prior_66_session_identity_span_unverified':
            flags.append('trailing_identity_not_contiguous')
        if m=='unavailable_compatible_trailing_marks':
            flags.append('missing_compatible_66_session_predictor_prices')
        market_reasons=r.get('market_gate_reasons') or {}
        if market_reasons.get('anchors_blocked_actions'):
            flags.append('action_or_halt_in_predictor_window')
        if market_reasons.get('anchors_below_liquidity_floor'):
            flags.append('price_or_liquidity_floor')
        if market_reasons.get('anchors_degenerate'):
            flags.append('degenerate_market_predictor')
        if not c['revenue_growth_persistence']:
            flags.append('revenue_growth_persistence_missing')
        if not c['gaap_operating_margin']:
            flags.append('GAAP_operating_margin_missing')
        if f['status']!='compatible_acceptance_proxy':
            flags.append('financial:'+f['status'])
        if not has:
            essential.update(flags)
            status.update([m])
        optional={'vwap':nums.get('vwap_displacement'),'valuation':f.get('valuation'),
                  'cash':f.get('cash'),'operating_cash_flow':f.get('operating_cash_flow')}
        missing.update(k for k,v in optional.items() if v is None)
        code=c['dated_sic_major_group']
        dimensions={'by_fiscal_quarter':c['fiscal_quarter'],'by_fiscal_year':c['fiscal_year'],
                    'by_calendar_quarter':c['calendar_quarter'],
                    'by_historical_sic_major_group':('unknown' if code is None else code if sector_n[code]>=8 else 'other (<8 each)'),
                    'by_reported_rpo_scale_proxy':scale.get(i,'unavailable'),
                    'by_separate_trailing_dollar_volume':liquidity.get(i,'unavailable'),
                    'by_pre2023_delisting_evidence':('unknown_issue' if not identity else
                        'vendor_dated_inactive' if identity['figi'] in inactive else
                        'reference_segment_ends_pre_boundary_without_vendor_delisting' if identity['identity_end']<str(LOCK) else
                        'no_preboundary_delisting_observed')}
        for k,v in dimensions.items():
            groups[k][v].append(not has)
        detail.append({'event_id':i,'cik':r['cik'],'complete':has,**dimensions,'blockers':flags})
    return {'positives':len(rows),'issuers':len({r['cik'] for r in rows}),'complete':sum(r['complete'] for r in detail),
            'incomplete':sum(not r['complete'] for r in detail),'incomplete_overlapping_blockers':essential,
            'market_status_among_incomplete':status,'optional_missing_all_positives':missing,
            'missingness_strata':{name:support(g) for name,g in groups.items()},
            'direct_verified_historical_cap_metadata':cap_rows,
            'prior_112_frozen_blockers':prior['overlapping_blockers'],'cases':detail}


def review_packet(data,root,journal):
    old=data/'reports/phase19'; supplemental=data/'reports/phase19b/desktop-review'
    p19=old/'INDEPENDENT_REVIEW_PACKET.json'; t19=old/'HUMAN_REVIEW_TEMPLATE.json'
    p19b=supplemental/'PHASE_19B_BLINDED_CASES.json'; t19b=supplemental/'PHASE_19B_REVIEW_TEMPLATE.json'
    bases=[(p19,t19,24),(p19b,t19b,12)]
    for packet,template,size in bases:
        b=load(packet); t=load(template)
        assert sha(packet)==t['packet_sha256'] and len(b['cases'])==len(t['cases'])==size
        assert [c['case'] for c in b['cases']]==[c['case'] for c in t['cases']]
    known={r['event_id']:r for r in journal.values('candidate') if r.get('families')}
    legacy=[r for r in journal.values('observation_registration') if r['cohort']=='phase15b-first-review-v1']
    lines=['# Alpha Engine · Independent Phase 23 source review','',
           'Review the historical cases first and keep your answers independent. The cases contain a mix of positive, negative and borderline evidence. Use the original filing and the quoted or transcribed passages. Record an ambiguity when the source is insufficient. Keep prices, future financial results and the prior machine labels out of your review.','',
           '## Historical source audit','',
           '- Open the [24 original blinded cases](../phase19b/desktop-review/Phase%2019%20-%20Blinded%20Review.md) and the [12 supplemental blinded RPO cases](../phase19b/desktop-review/Phase%2019B%20-%20RPO%20Source%20Review.md). Each pack has the original SEC document links and excerpts or local locators.',
           '- Save separate copies of the [24-case answer template](../phase19/HUMAN_REVIEW_TEMPLATE.json) and the [12-case answer template](../phase19b/desktop-review/PHASE_19B_REVIEW_TEMPLATE.json). In each copy record your reviewer name, all case IDs unchanged, supported / incorrect extraction / ambiguous or insufficient evidence, original source location, numeric value with units and period, earliest time with timezone, and notes on repeat disclosures or amended evidence.',
           '- For RPO verify the exact consolidated tag, comparable fiscal periods, positive denominator of at least USD 10 million, precise filing clock as a proxy, and the frozen growth threshold of 20%. Verify original current and original prior evidence. Consider whether a duplicated exhibit or two accessions are the same development. For other families check truly comparable guidance, which party earns contract revenue and whether it is binding, or a documented direct open-market Form 4 purchase and unique reporting owner.',
           '- Mark `independent_attestation` true only after independent verification. Return both completed JSON copies with the digest fields unchanged. Unanswered cases and critical source, period, clock, scope or duplicate errors keep the gate closed. Both original packs need at least 90% agreement and no critical errors. Numerical feasibility is assessed separately.',
           '', '## Six live pilot cases · separate from the blinded gate','',
           'Independently label category, novelty, materiality and whether the source meets the same frozen detector definition. Note disagreement and unknowns with SEC excerpts or locators. For a timestamp use an independently sourced public timestamp if available, otherwise identify SEC acceptance as a proxy.']
    prompt = ('Verify the comparable fiscal periods, accounting scope, business direction, binding terms, '
              'and dated ownership or financing evidence as applicable.')
    for record in legacy:
        t=record['ticker']; r=known[record['event_id']]
        refs=dict.fromkeys([r.get('filing_url'),*(e.get('url') for e in r.get('evidence',[])[:6])])
        lines.extend(['',f'### {t} · {r["issuer"]}','',
             f'Accession `{r["accession"]}`. Recorded SEC acceptance proxy {r["acceptance_at"]}.', '', prompt,'',
             *[f'- [SEC source {j}]({url})' for j,url in enumerate((u for u in refs if u),1)]])
        quotes=[e for e in r.get('evidence',[]) if e.get('text')][:3]
        lines.extend(['',*[f"> {' '.join(e['text'].split())[:280]}" for e in quotes]])
    lines.extend(['','Use the [existing integrated dossiers](../phase18/dossiers/six-companies/index.html) only after independently submitting the source review.',''])
    publish(root/'HUMAN_REVIEW.md','\n'.join(lines))
    return {'historical_cases':24,'supplemental_cases':12,'live_pilot_cases':len(legacy),
            'independent_audit_complete':False,'packet_seals_verified':[sha(p19),sha(p19b)]}


def main():
    start=perf_counter()
    enforce_collected_only()
    app=load_settings(Path('config/settings.yaml')); data=app.data_dir
    if not ensure_disk(data):
        raise SystemExit('Phase 23 requires 20 GiB plus bounded scratch.')
    root=data/'reports/phase23'; root.mkdir(exist_ok=True,parents=True)
    with (root/'analysis.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=load(POLICY); study_start=p['development_start']
        assert p['exclusive_outcome_boundary']==str(LOCK)
        old=data/'reports/phase19'; previous=data/'reports/phase19b'
        required=[previous/name for name in ('feasibility.json','rpo-positive-features.json','rpo-events.json','positive-coverage.json','final-incomplete-audit.json')]
        pins={str(path):sha(path) for path in required}
        seal=root/'registration.json'
        fixed={'policy_sha256':sha(POLICY),'predecessor_digests':pins,'boundary_exclusive':str(LOCK),
               'status':'outcome_blind_metadata_routes_only'}
        if seal.exists():
            assert load(seal)['frozen_specification']==fixed
        else:
            save_json(seal,{'registered_at':datetime.now(UTC),'frozen_specification':fixed})
        payload,features,rpo,cover,prior=map(load,required)
        coverage={x['event_id']:x for x in cover['events']}
        assert len(features)==len(coverage)==295 and len({r['cik'] for r in features})==159
        assert not payload['numeric_gate_passed'] and not payload['outcome_access_authorized']
        assert not payload['development_forward_returns_read']
        assert len({(r['cik'],r['fiscal_year'],r['fiscal_quarter']) for r in coverage.values()})==295
        selected=[r for r in features if study_start<=r['decision_session']<str(LOCK)]
        events=load(old/'reconstructed-events.json')
        with Journal(data/'event_intelligence/phase14') as j:
            review=review_packet(data,root,j)
            journal={'rows':len(j.rows),'head':j.rows[-1]['digest']}
        gaps=diagnose(app,features,coverage,rpo,prior)
        save_json(root/'missingness.json',gaps)
        business=business_metadata(app,selected,coverage,p)
        save_json(root/'business-feasibility.json',business)
        price=price_metadata(app,selected,p)
        price['historical_match_cap_metadata']=gaps['direct_verified_historical_cap_metadata']
        save_json(root/'price-feasibility.json',price)
        insider=inventory(app,events,p)
        save_json(root/'insider-inventory.json',insider)
        _,prior_seals=source_receipts()
        saved_prospective=load(data/'reports/phase22/latest.json')
        active_at=clock(reference_policy()['activated_at'])
        cal=exchange_calendars.get_calendar('XNYS')
        done={r['session'] for path in (data/'reports/phase21/runs').glob('*.json')
            if path.name.endswith(('-collected.json','-manual.json')) and (r:=load(path)).get('status')=='complete'
            and cal.session_close(r['session']).to_pydatetime()>=active_at}
        report={'registered_policy_sha256':sha(POLICY),'audit':review,
                'analysis_A':'blocked','analysis_B':'blocked','historical_hybrid':'original_failed_gate_preserved',
                'journal':journal,'prior_research_digests_verified':prior_seals['prior_research_digests_verified'],
                'phase20_historical_pins_verified':len(load_policy(data)['prior_pins']),
                'business_numeric_gate':business['gate']['numeric_checks'],'price_numeric_gate':price['gate']['numeric_checks'],
                'phase22':{k:saved_prospective[k] for k in ('registered_events','mature_windows','usable_training_examples','business_pending','excluded_candidates_retained')},
                'phase23_references':saved_prospective.get('phase23_references'),
                'observed_post_activation_completed_sessions':len(done),
                'new_historical_targets_read':0,'historical_holdout_reads':0,'models_fit':0,
                'provider_requests':0,'paid_llm_calls':0,'additional_usd':0,'orders':0,
                'runtime_s':round(perf_counter()-start,3),'peak_rss_bytes':peak_rss_bytes(),
                'free_disk_bytes':shutil.disk_usage(data).free}
        save_json(root/'verification.json',report)
        print(json.dumps(report,indent=2,default=str))


if __name__=='__main__':
    main()
