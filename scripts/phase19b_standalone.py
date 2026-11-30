"""Check retained original financial statements for missing standalone quarterly inputs."""
from collections import Counter, defaultdict
from hashlib import sha256
import gzip

import pyarrow as pa

from alpha_engine.data.normalization import TAGS
from alpha_engine.data.storage import Store
from phase19_events import at
from verify_phase18 import filed_values


def origin_gaps(audit):
    needed=defaultdict(set)
    for row in audit['rows']:
        facts=row['available_original_fiscal_slots']
        revenue=facts['revenue']; income=facts['operating_income']
        pos=max(map(int,revenue),default=row['fiscal_slot'])
        for i in range(pos-7,pos+1):
            if str(i) not in revenue and 'revenue_growth_persistence' in row['missing_primary_fields_before']:
                needed[row['cik'],i].add('revenue')
        if str(pos) not in income and 'gaap_operating_margin' in row['missing_primary_fields_before']:
            needed[row['cik'],pos].add('operating_income')
    return needed


def inspect_originals(settings,audit,receipts):
    needed=origin_gaps(audit)
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as db:
        db.db.register('requested',pa.Table.from_pylist([{'cik':c,'slot':i} for c,i in sorted(needed)]))
        periods=db.query('''SELECT c.cik,m.slot,c.fiscal_year,c.fiscal_quarter,p.period_end+1 AS start,c.period_end AS stop,
             d.accession,d.form,d.acceptance_at,greatest(d.acceptance_at,pf.acceptance_at,
               coalesce(d.availability_at,d.acceptance_at),coalesce(pf.availability_at,pf.acceptance_at)) AS available_at
          FROM requested m JOIN sec_fiscal_calendar_v1 c ON c.cik=m.cik AND c.fiscal_year*4+c.fiscal_quarter-1=m.slot
          JOIN sec_fiscal_calendar_v1 p ON p.cik=m.cik AND p.fiscal_year*4+p.fiscal_quarter=m.slot
          JOIN filings d ON d.cik=c.cik AND d.accession=c.calendar_accession AND d.period_end=c.period_end AND d.provider='sec'
          JOIN filings pf ON pf.cik=p.cik AND pf.accession=p.calendar_accession AND pf.period_end=p.period_end AND pf.provider='sec'
          WHERE d.acceptance_at<TIMESTAMPTZ '2023-01-01' AND pf.acceptance_at<d.acceptance_at
            AND d.payload_sha256 IS NOT NULL AND pf.payload_sha256 IS NOT NULL
            AND ((d.form='10-K' AND c.fiscal_quarter=4) OR (d.form='10-Q' AND c.fiscal_quarter BETWEEN 1 AND 3))
            AND date_diff('day',p.period_end+1,c.period_end) BETWEEN 69 AND 109 ORDER BY c.cik,m.slot''')
    verified=[]; log=[]; counts=Counter(requested_distinct_fiscal_slots=len(needed),valid_original_calendar_slots=len(periods))
    for row in periods:
        proof=receipts.get((row['cik'],row['accession']))
        if not proof or at(proof['acceptance_at'])!=row['acceptance_at'] or proof['form']!=row['form']:
            continue
        counts['matching_local_origins']+=1
        with gzip.open(proof['path'],'rb') as f:
            body=f.read(12*1024**2+1)
        if len(body)>12*1024**2:
            counts['original_over_bounded_parser_limit']+=1
            continue
        if sha256(body).hexdigest()!=proof['sha256']:
            raise ValueError('A financial original differs from its receipt')
        text=body.decode('utf8',errors='replace')
        for metric in sorted(needed[row['cik'],row['slot']]):
            values={tag:filed_values(text,tag,str(row['start']),str(row['stop'])) for tag in TAGS[metric]}
            distinct=set().union(*values.values())
            status='original_standalone_unique' if len(distinct)==1 else 'original_standalone_unavailable_or_conflicting'
            counts[status]+=1
            log.append({'accession':row['accession'],'cik':row['cik'],'metric':metric,'status':status,
                        'range':[row['start'],row['stop']],'url':proof['source_url'],'digest':proof['sha256'],
                        'amounts':{k:[str(a) for a in sorted(v)] for k,v in values.items() if v}})
            if len(distinct)==1:
                concept=next(k for k in TAGS[metric] if values[k]); value=next(iter(distinct))
                token=sha256(f"{proof['sha256']}|{row['start']}|{row['stop']}|{concept}|{value}".encode()).hexdigest()
                verified.append({**row,'version_id':token,'concept':concept,'value':value,'metric':metric,'unit':'USD',
                    'period_start':row['start'],'period_end':row['stop'],'raw_payload_sha256':proof['sha256'],
                    'recovery_basis':'direct consolidated standalone GAAP quarter in original inline filing',
                    'document_url':proof['source_url']})
    return verified,{'counts':dict(counts),'checks':log}
