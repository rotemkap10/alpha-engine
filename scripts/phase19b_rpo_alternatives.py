"""Inspect alternative RPO locators in sampled original filings without admitting labels."""
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import re

from alpha_engine.insider.text_compare import FilingParser
from phase19_events import at
from phase19b_sources import SEED


def inspect(receipts,standard_accessions):
    grouped=defaultdict(list)
    for r in receipts.values():
        wear=at(r['acceptance_at'])
        if wear.year>=2019 and r['accession'] not in standard_accessions:
            grouped[wear.year].append(r)
    rank=lambda r:sha256((SEED+':alternate:'+r['accession']).encode()).digest()
    pool=[r for _,group in sorted(grouped.items()) for r in sorted(group,key=rank)[:8]]
    totals=Counter(); cases=[]
    for r in pool:
        with gzip.open(r['path'],'rb') as f:
            body=f.read(12*1024**2+1)
        if len(body)>12*1024**2:
            totals['body_over_local_parse_cap']+=1
            continue
        if sha256(body).hexdigest()!=r['sha256']:
            raise ValueError('A sampled original does not match its SEC receipt')
        text=body.decode('utf8',errors='replace')
        tags=set(re.findall(r'<ix:nonfraction\b[^>]*?\bname=[\'"]([A-Za-z0-9_-]+:[A-Za-z0-9_]+)[\'"]',text,re.I))
        possible=sorted(t for t in tags if not t.casefold().startswith(('us-gaap:','dei:','srt:','ifrs-full:'))
                          and re.search(r'remainingperformanceobligations?|unsatisfiedperformance|unfulfilledperformance|backlog|bookings',t,re.I))
        standard=any(t.casefold()=='us-gaap:revenueremainingperformanceobligation' for t in tags)
        refs=[b for b in FilingParser(text).blocks if not b.navigation_link and len(b.text)>35
              and re.search(r'remaining performance obligations?|unsatisfied performance obligations?|\bbacklog\b|\bbookings\b',b.text,re.I)]
        totals.update({'parsed':1,'mentions_in_original_tables_or_prose':bool(refs),'standard_tag_seen':standard,
                       'issuer_extension_locator_seen':bool(possible)})
        cases.append({'accession':r['accession'],'cik':r['cik'],'document_url':r['source_url'],'source_digest':r['sha256'],
                      'custom_tag_locators':possible,'standard_tag_in_document':standard,
                      'source_clips':[' '.join(b.text.split()[:24]) for b in refs[:3]],
                      'admission':'locator_only_context_scope_period_and_distinct_prior_must_verify'})
    return {'scope':'Up to eight filings per year without an accession-matched standard consolidated locator. Selection used original metadata and a fixed hash.',
            'counts':dict(totals),'additional_verified_events_from_alternative_tags_or_tables':0,'cases':cases}
