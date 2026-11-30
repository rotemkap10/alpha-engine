"""Prepare blinded evidence for the existing review and new inline RPO admissions."""
from collections import defaultdict
from hashlib import sha256
import gzip
import re

from alpha_engine.disclosures.agreements import checked
from alpha_engine.features.analogue_library import sha
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.insider.ownership_xml import parse_original
from alpha_engine.insider.text_compare import FilingParser
from phase19_events import earnings_documents, hydrate_earnings
from phase19_sources import load
from phase19b_sources import SEED


def snippets(text,key,limit=3):
    rx=re.compile(key,re.I)
    return [' '.join(block.text.split()[:25]) for block in FilingParser(text).blocks
            if not block.navigation_link and len(block.text)>35 and rx.search(block.text)][:limit]


def money_evidence(event):
    out=[]
    for name,key in [('Current filing extract','current'),('Earlier filing extract','prior')]:
        r=event.get(key)
        if not r:
            continue
        loc=f"{r['member']} row {r['row_number']}" if r.get('zip_path') else 'consolidated inline XBRL context'
        out.append(f"{name} · {loc} · RevenueRemainingPerformanceObligation · {r['period']} · USD {r['fact_usd']} · {r['source_url']}")
    return out


INSTRUCTIONS=[
    'Review each case against the linked original SEC filings. The quoted or transcribed excerpts are starting points.',
    'Check issuer and accession, first verifiable publication or SEC acceptance time, original versus amendment, metric definition, unit, scope and fiscal period.',
    'For guidance compare the actual earlier and updated disclosures. For RPO check consolidated scope and both fiscal periods. For commercial terms check binding status and which party earns revenue. For Form 4 check transaction code, ownership, footnotes and SEC acceptance separately from the trade date.',
    'Enter your own status for each case. Use supported, incorrect extraction, or ambiguous / insufficient evidence. Explain any disagreement, and flag a wrong issuer, source, amount, reporting period or clock explicitly.',
    'Copy the matching JSON template to a new file. Fill reviewer and the case fields, then set independent_attestation to true once your review is complete. Attach the completed JSON to this conversation or place it in the project for review.',
    'Keep stock returns and investment judgments out of this source review.'
]


def packet(title,cases):
    lines=[f'# {title}','',*['- '+i for i in INSTRUCTIONS],'']
    for c in cases:
        lines.extend([f'## {c["case"]} · {c["family"]} · CIK {c["issuer_cik"]}','',f'Accession `{c["accession"]}`.',''])
        for i,url in enumerate(c['source_links'],1):
            lines.append(f'- [Original source {i}]({url})')
        lines.append('')
        lines.extend(f'> {quote}' for quote in c['evidence'])
        if not c['evidence']:
            lines.append('Open the linked original to establish the relevant facts. No local excerpt is provided for this case.')
        lines.append('')
    return '\n'.join(lines)+'\n'


def original_review(root,old,settings):
    original=load(old/'INDEPENDENT_REVIEW_PACKET.json'); key=load(old/'review-machine-key.json'); template=load(old/'HUMAN_REVIEW_TEMPLATE.json')
    if key['packet_sha256']!=sha(old/'INDEPENDENT_REVIEW_PACKET.json') or template['packet_sha256']!=key['packet_sha256']:
        raise ValueError('Existing review packet seal changed')
    ids={c['case']:c['event_id'] for c in key['cases']}
    events={e['id']:e for e in load(old/'reconstructed-events.json')}
    capture=load(old/'capture.json'); docs,_=earnings_documents(settings)
    hydrated,_=hydrate_earnings(old,docs,{'rows':[r for r in capture['rows'] if r['accession'] in {c['accession'] for c in original['cases']}]})
    ownership={r['accession']:r for r in capture['rows'] if 'ownership_bundle' in r['families'] and r.get('source')}
    cases=[]
    for c in original['cases']:
        e=events[ids[c['case']]]; acc=c['accession']; evidence=[]
        if c['family']=='acceleration':
            evidence=money_evidence(e)
        elif c['family']=='guidance' and acc in hydrated:
            for d in hydrated[acc]['docs']:
                evidence.extend(snippets(d['text'],r'guidance|financial outlook|expects? (?:full|fiscal|net|revenue|sales)|outlook|forward-looking'))
                if not evidence:
                    evidence.extend(snippets(d['text'],r'net sales|revenues?|operating income|net income|earnings'))
        elif c['family']=='commercial':
            notes=(e.get('disclosure') or {}).get('evidence',[])
            evidence=[' '.join(n['text'].split()[:25]) for n in notes[:3]]
        elif c['family']=='insider' and acc in ownership:
            raw=checked(old,ownership[acc]['source']).encode('utf8')
            filing,_,_,transactions=parse_original(raw,acc)
            evidence=[f"Original SEC header acceptance · {filing['acceptance_at']}."] if filing['acceptance_at'] else []
            for tx in transactions[:3]:
                evidence.append(f"Original XML row {tx['source_row']} · {tx['transaction_date']} · transaction code {tx['code']} · ownership {tx['ownership']} · {tx['shares']} shares at {tx['price']}.")
                if tx['evidence']:
                    evidence.append(' '.join(tx['evidence'].split()[:25]))
        cases.append({**c,'evidence':evidence[:5]})
    review=root/'desktop-review';review.mkdir(exist_ok=True)
    (review/'Phase 19 - Blinded Review.md').write_text(packet('Phase 19 · Blinded source review',cases))
    # Preserve the exact original machine-readable case IDs and receipt hash.
    for name in ('INDEPENDENT_REVIEW_PACKET.json','HUMAN_REVIEW_TEMPLATE.json'):
        (review/name).write_bytes((old/name).read_bytes())
    return {'cases':len(cases),'local_excerpts_for_cases':sum(bool(c['evidence']) for c in cases)}


def targeted_review(root,events,previous_ids,acquired,excluded):
    pool=defaultdict(list)
    for e in events:
        if e['id'] in previous_ids or e['status']!='source_verified':
            continue
        inputs=(e['current'],e.get('prior') or {})
        channel='acquired' if any((s.get('cik'),s.get('accession')) in acquired for s in inputs) else 'local'
        pool[channel].append(e)
    cases=[]; key=[]
    for channel,limit in [('acquired',6),('local',3)]:
        ranked=sorted(pool[channel],key=lambda e:sha256((SEED+e['id']).encode()).digest())
        for e in ranked[:limit]:
            case=f'P19B-{len(cases)+1:02d}'
            cases.append({'case':case,'family':'RPO','accession':e['accession'],'issuer_cik':e['cik'],'source_links':e['sources'],'evidence':money_evidence(e)})
            key.append({'case':case,'event_id':e['id'],'extraction_status':e['status'],'positive':e['positive']})
    excluded=sorted(excluded,key=lambda r:sha256((SEED+r['accession']).encode()).digest())
    for r in excluded[:3]:
        case=f'P19B-{len(cases)+1:02d}'
        cases.append({'case':case,'family':'RPO','accession':r['accession'],'issuer_cik':r['cik'],'source_links':[r['source_url']],
                     'evidence':[f"Original filing report period in the SEC index · {r['period']}. Check context and fiscal tags in the document."]})
        key.append({'case':case,'extraction_status':r['reason']})
    review=root/'desktop-review'
    save_json(review/'PHASE_19B_BLINDED_CASES.json',{'cases':cases})
    digest=sha(review/'PHASE_19B_BLINDED_CASES.json')
    save_json(root/'targeted-review-machine-key.json',{'packet_sha256':digest,'cases':key})
    save_json(review/'PHASE_19B_REVIEW_TEMPLATE.json',{'packet_sha256':digest,'reviewer':None,'independent_attestation':False,
        'cases':[{'case':c['case'],'status':None,'source_location_or_quote':None,'acceptance_clock':None,
                  'clock_and_period_agree':None,'verified_facts':[],'notes':None} for c in cases]})
    (review/'Phase 19B - RPO Source Review.md').write_text(packet('Phase 19B · Blinded RPO source review',cases))
    return {'targeted_cases':len(cases),'packet_sha256':digest,'independently_reviewed':0}
