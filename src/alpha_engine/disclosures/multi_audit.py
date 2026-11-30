"""Prepare and reconcile an outcome-blind independent source review."""
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
import json

from alpha_engine.features.conditional_paths import save_json

from .journal import digest
from .multi_workflow import FAMILIES, ORDER

SEED = 'phase15-review-20261128-v1'
LABELS = ('supported','incomplete','irrelevant','unevaluable')
RUBRIC = {
    'commercial_agreement':'Check definitive commercial scope, buyer/seller role, financing, replacement and whether relevant terms were previously known.',
    'guidance_revision':'Check old versus new issuer guidance, fiscal slot, measurement basis and units. Require an upward comparable revision.',
    'business_acceleration':'Check the quoted definitions, amount, prior fiscal period, acquisition scope and any non-enforceable components.',
    'insider_buying':'Check the exact SEC action code, ownership path, title, date, amount, transaction notes, amendments and trading plan.'}


def audit_case_key(event, family):
    return event['event_id'],family['family']


def sample(events, size=24):
    cases = [(r,f) for r in events for f in r['families']]
    samples, keys = [], set()
    def add(row, family, sample_type):
        k = audit_case_key(row,family)
        if k not in keys:
            samples.append((row,family,sample_type))
            keys.add(k)
    def h(r,f):
        return sha256((SEED+'|'+r['event_id']+'|'+f['family']).encode()).digest()
    for family in FAMILIES:
        chance = [(r,f) for r,f in cases if f['family']==family]
        for r,f in sorted(chance,key=lambda pair:h(*pair))[:3]:
            add(r,f,'hash_sampled_within_family')
    challenge_pool = sorted(cases,key=lambda p:(ORDER[p[1]['status']],h(*p)))
    for family in FAMILIES:
        selected = 0
        for r,f in challenge_pool:
            if f['family']!=family or audit_case_key(r,f) in keys:
                continue
            add(r,f,'deliberate_supported_or_borderline')
            selected += 1
            if selected==3 or len(samples)==size:
                break
        if len(samples)==size:
            break
    for r,f in sorted(cases,key=lambda p:h(*p)):
        if len(samples)==size:
            break
        add(r,f,'hash_fill')
    return sorted(samples[:size],key=lambda p:h(*p[:2]))


def prepare_audit(root, discovery):
    path = Path(discovery)
    data = json.loads(path.read_text())
    public, machine = [], []
    for n, (row,family,selection) in enumerate(sample(data['candidates']),1):
        key=f'P15-{n:02}'
        urls=list(dict.fromkeys([row['filing_url']]+[e['url'] for e in row['evidence']]))
        figures=family['observations']
        ids={ref for change in figures for ref in change.get('evidence_ids',change.get('reference_ids',[]))} if isinstance(figures,list) else set()
        excerpts=sorted(row['evidence'],key=lambda e:e['id'] not in ids)
        public.append({'case_id':key,'issuer':row['issuer'],'accession':row['accession'],'family':family['family'],
                       'source_urls':urls,'task':RUBRIC[family['family']],
                       'excerpts':[{k:e[k] for k in ('id','url','text','sha256')} for e in excerpts[:8]]})
        machine.append({'case_id':key,'selection':selection,'event_id':row['event_id'],'family':family['family'],
                        'machine_status':family['status'],'machine_reasons':family['reasons']})
    pack={'review_task':'Independently review official sources without prices, outcomes or machine labels. Submit one disposition, source URL, quotation or location, and elapsed seconds per case.',
          'response_labels':LABELS, 'cases':public,'sample_seed':SEED,'discovery_sha256':sha256(path.read_bytes()).hexdigest()}
    pack['packet_sha256']=digest(pack)
    save_json(root/'independent_audit_packet.json',pack)
    save_json(root/'independent_audit_machine_key.json',{'packet_sha256':pack['packet_sha256'],'cases':machine})
    return {'case_count':len(public),'packet_sha256':pack['packet_sha256'],'selection':dict(Counter(x['selection'] for x in machine)),
            'packet':str(root/'independent_audit_packet.json'),'independent_human_labels_received':0}


def import_audit(root, response_path):
    packet = json.loads((root/'independent_audit_packet.json').read_text())
    machine = json.loads((root/'independent_audit_machine_key.json').read_text())
    with Path(response_path).open('rb') as stream:
        raw=stream.read(256_001)
    if len(raw)>256_000:
        raise ValueError('The review response exceeds its size cap')
    response = json.loads(raw)
    packet_hash = packet.pop('packet_sha256')
    if digest(packet)!=packet_hash or machine['packet_sha256']!=packet_hash or response.get('packet_sha256')!=packet_hash:
        raise ValueError('Review packet or machine key has changed')
    reviewer=response.get('reviewer')
    if not isinstance(reviewer,str) or not 2<=len(reviewer.strip())<=80 or response.get('independent_human_attestation') is not True:
        raise ValueError('The reviewer must supply an attribution and human-review attestation')
    cases = {x['case_id']:x for x in packet['cases']}
    submitted = {}
    for item in response.get('cases',[]):
        key=item.get('case_id'); seconds=item.get('elapsed_seconds'); note=item.get('source_location_or_quote','')
        if (key not in cases or key in submitted or item.get('label') not in LABELS or item.get('source_url') not in cases[key]['source_urls']
                or type(seconds) is not int or not 1<=seconds<=7200 or not isinstance(note,str) or not 1<=len(note.strip())<=1000):
            raise ValueError('Each case needs a unique ID, source-supported label and review time')
        submitted[key]=item
    expected = {'high_priority':'supported','research_worthy':'supported','incomplete':'incomplete','unevaluable':'unevaluable','rejected':'irrelevant'}
    rows = [{**r,'submitted_review':submitted[r['case_id']],
             'broad_label_agrees':expected[r['machine_status']]==submitted[r['case_id']]['label']}
            for r in machine['cases'] if r['case_id'] in submitted]
    if not rows:
        raise ValueError('No valid adjudications were supplied')
    report={'packet_sha256':packet_hash,'reviewer':reviewer,'time':datetime.now(UTC),'scope':'reviewer-attested; sample is purposive and stratified',
            'case_count':len(rows),'elapsed_seconds':sum(x['elapsed_seconds'] for x in submitted.values()),
            'broad_label_agreements':sum(x['broad_label_agrees'] for x in rows),'cases':rows}
    path=root/f'independent_audit_review-{digest(response)[:16]}.json'
    if not path.exists():
        save_json(path,report)
    return path
