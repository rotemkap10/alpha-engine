"""Readiness checks shared by the manual daily entry point and its local-only dispatch."""
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
import gzip
import json
import re
import shutil
import sys

from alpha_engine.features.prospective_momentum import latest_recoverable_session
from alpha_engine.insider.rules import NY
from alpha_engine.insider.shadow import previous_sec_date
from .capture import official_index

MIN_FREE=20*2**30
DISPATCH_DELAY=timedelta(minutes=90)
UNATTENDED_RETRY_DELAY=timedelta(hours=1)


def load(path):
    return json.loads(Path(path).read_bytes())


def discovery_coverage(receipt):
    ownership=receipt['insider_audit']
    distinct=receipt['unique_index_accessions']
    return {
        'issuer': {'examined':receipt['diagnostics']['filing_originals_reparsed'],
                   'indexed':distinct-ownership['indexed_distinct']},
        'ownership': {'examined':ownership['matched_original_accessions'],'indexed':ownership['indexed_distinct']},
        'total': {'examined':receipt['reviewed_original_filings'],'indexed':distinct},
    }


def scheduled_session(now, calendar):
    """Evaluate in New York and reuse the wake-up tick for the latest closed session."""
    if now.tzinfo is None:
        raise ValueError('Daily dispatch requires a time zone')
    day=now.astimezone(NY).date()
    last=calendar.date_to_session(str(day),direction='previous')
    if now<calendar.session_close(last).to_pydatetime()+DISPATCH_DELAY:
        last=calendar.previous_session(last)
    # Wait for the newer session rather than starting an obsolete analysis after its close.
    if last.date()!=latest_recoverable_session(now):
        return None
    return last.date()


def sec_session(now):
    return previous_sec_date(now.astimezone(NY).date())


def authorized_session(now, calendar, activation):
    if now.astimezone(NY).hour<9:
        return None  # Allow the overnight SEC master build to finish and keep the existing morning lanes.
    session=scheduled_session(now,calendar)
    if session is not None and calendar.session_close(str(session)).to_pydatetime()>activation:
        return session
    return None


def unattended_retry(prior, now):
    finished=prior.get('finished_at') or prior['checked_at']
    if now-datetime.fromisoformat(finished)<UNATTENDED_RETRY_DELAY:
        return False
    result=prior.get('result',{})
    sec=result.get('sec_scope',{})
    if (sec.get('stop_reason') or prior.get('form4',{}).get('provider_stopped') or
            any(item.get('provider_stop') for item in result.get('market',{}).get('processed',[]))):
        return False
    if prior['status'] in ('running','stale_or_incomplete_market','market_session_changed_during_run'):
        return True
    if prior['status']=='sec_index_unavailable_or_provider_stopped':
        return set(sec.get('errors',{})) <= {'http_error','http_transient','connection'}
    if prior['status']!='complete' or sec.get('errors') or prior.get('form4',{}).get('network',{}).get('failed_requests'):
        return False
    coverage=prior.get('original_coverage',{}).get('counts',{})
    return any(coverage.get(k,0) for k in ('deferred_document_budget','ownership_original_missing'))


def retained_provider_stop(data, session, now):
    """Honor recorded stops from the existing collectors before starting another unattended pass."""
    market=data/'event_intelligence/prospective_momentum'/session/'daily_summary.json'
    if market.is_file():
        item=load(market)
        if item.get('provider_stop') and not item.get('bar_collection_complete'):
            return {'provider':'alpaca','reason':item['provider_stop']}
    if reason:=retained_shadow_stop(data,now):
        return {'provider':'sec','reason':reason}
    path=data/'reports/phase32/latest.json'
    if path.is_file():
        item=load(path)
        until=item.get('retry_at')
        if item.get('provider_stop') and (until is None or datetime.fromisoformat(until)>now):
            return {'provider':'sec','reason':item['provider_stop']}
    return None


def retained_shadow_stop(data, now):
    for name in ('daily','backfill'):
        path=data/'reports/phase4c'/f'{name}.json'
        if not path.is_file():
            continue
        item=load(path)
        if item.get('provider_stopped') and item.get('recorded_at'):
            recorded=datetime.fromisoformat(item['recorded_at'])
            if recorded.astimezone(NY).date()==now.astimezone(NY).date():
                return item['provider_stopped']
    return None


def market_readiness(data, now):
    session=latest_recoverable_session(now)
    root=data/'event_intelligence/prospective_momentum'
    def valid(day):
        base=root/str(day); file=base/'daily_summary.json'; parquet=base/'daily_bars.parquet'
        try:
            row=load(file)
            received=datetime.fromisoformat(row['observed_at'])
            if (row['session']!=str(day) or not row['bar_collection_complete'] or received>now
                or not row['target_names'] or row['target_names']!=row['observed_bars']
                or not {'IWM','SPY'}<=set(row['observed_benchmarks']) or not parquet.stat().st_size):
                return None
            return {k:row[k] for k in ('session','observed_at','observed_bars','positive_volume_bars','observed_benchmarks')}
        except (OSError,KeyError,TypeError,ValueError):
            return None
    latest=valid(session)
    previous=latest
    if not latest:
        for folder in sorted(root.glob('????-??-??'),reverse=True):
            if folder.name<=str(session) and (previous:=valid(folder.name)):
                break
    return {'target':str(session),'ready':latest is not None,'latest_success':previous}


def shadow_index(data,day,now):
    """Locate an unchanged original SEC master file retained by the approved Shadow collector."""
    root=data/'reports/phase4c'
    candidates=[root/'daily.json',root/'backfill.json',*sorted((root/'daily').glob('*/*.json'),reverse=True)]
    matches=[]; expected=official_index(day)
    for path in candidates:
        if not path.exists() or (path.parent!=root and path.parent.name<str(day)):
            continue
        for item in load(path).get('source_receipts',[]):
            if item.get('url')!=expected or not re.fullmatch(r'[a-f0-9]{64}',item.get('sha256','')):
                continue
            observed=datetime.fromisoformat(item['retrieved_at'])
            if observed<=now:
                matches.append((observed,item))
    for observed,item in sorted(matches,key=lambda x:x[0]):
        path=data/'raw/sec_insider_live'/f"{item['sha256']}.gz"
        if path.is_file():
            return {'url':expected,'sha256':item['sha256'],'observed_at':observed,'archive':'shadow_master'}
    return None


def shadow_index_body(data, receipt):
    digest=receipt['sha256']
    if not re.fullmatch(r'[a-f0-9]{64}',digest):
        raise ValueError('Invalid retained SEC master index identifier')
    with gzip.open(data/'raw/sec_insider_live'/f'{digest}.gz','rb') as f:
        raw=f.read(5*1024**2+1)
    if len(raw)>5*1024**2 or sha256(raw).hexdigest()!=digest:
        raise ValueError('Retained SEC master index failed verification')
    return raw


def cached_sec(data,day,now):
    url=official_index(day); phase15=data/'event_intelligence/phase15'
    phase15_path=phase15/'receipts'/f'{sha256(url.encode()).hexdigest()}.json'
    if phase15_path.exists():
        row=load(phase15_path)
        if row.get('url')==url and datetime.fromisoformat(row['observed_at'])<=now:
            return {'source':'phase15','observed_at':row['observed_at'],'sha256':row['sha256']}
    for f in sorted((data/'event_intelligence/phase14').glob('capture-*.json'),reverse=True):
        for r in load(f)['indexes']:
            row=r.get('source') or {}
            if row.get('url')==url and datetime.fromisoformat(row['observed_at'])<=now:
                return {'source':'phase14','observed_at':row['observed_at'],'sha256':row['sha256']}
    row=shadow_index(data,day,now)
    return {'source':'shadow_master','observed_at':str(row['observed_at']),'sha256':row['sha256']} if row else None


def input_signature(data, day):
    """Identify immutable SEC/price cache versions and append-only database changes."""
    def marker(p):
        try:
            s=p.stat()
            return str(p.relative_to(data)),s.st_size,s.st_mtime_ns
        except FileNotFoundError:
            return str(p.relative_to(data)),0,0
    candidates=[data/'processed/alpha.duckdb',data/'processed/alpha.duckdb.wal',data/'event_intelligence/insider.duckdb',
                data/'event_intelligence/insider.duckdb.wal',
                data/'event_intelligence/prospective_momentum'/day/'daily_summary.json',
                data/'event_intelligence/prospective_momentum'/day/'daily_bars.parquet',
                *sorted((data/'event_intelligence/phase14').glob('capture-*.json')),
                *sorted((data/'event_intelligence/phase15/receipts').glob('*.json'))]
    # Include the scope of manually supplied evidence used by the integrated daily command.
    h=sha256(json.dumps(list(map(marker,candidates))).encode())
    config=Path('config/phase18_company_evidence.json')
    if config.exists():
        h.update(config.read_bytes())
    return h.hexdigest()


def ensure_disk(path):
    return shutil.disk_usage(path).free>=MIN_FREE+256*1024**2


def enforce_collected_only():
    """Reject Python network operations and child processes in the local analysis stage."""
    def reject(event,args):
        if event in ('socket.connect','socket.getaddrinfo','socket.gethostbyname','socket.sendto','subprocess.Popen',
                     'os.system','os.posix_spawn','os.exec'):
            raise PermissionError('Collected-only analysis uses local files and databases')
    sys.addaudithook(reject)
