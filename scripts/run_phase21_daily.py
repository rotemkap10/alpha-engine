"""Run the existing Phase 20 pipeline with receipts, a stable report, and a local-only scheduler lane."""
from argparse import ArgumentParser
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
import fcntl
import json
import re
import subprocess
import sys

import exchange_calendars

from alpha_engine.config import load_settings
from alpha_engine.disclosures import daily_operations as ops
from alpha_engine.disclosures.context import clock
from alpha_engine.disclosures.journal import Journal
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.insider.operations import publish
from alpha_engine.insider.rules import NY
from phase21_storage import delta, snapshot
from run_phase22 import section as learning_section

ROOT=Path(__file__).resolve().parents[1]
REPORT='latest.md'
SETTINGS=Path('config/settings.yaml')


def child(*args):
    try:
        run=subprocess.run([sys.executable,*args],cwd=ROOT,capture_output=True,timeout=900)
    except subprocess.TimeoutExpired:
        return {'exit_code':124,'status':'child_timeout'}
    if run.returncode:
        return {'exit_code':run.returncode,'status':'child_failed','stderr_bytes':len(run.stderr)}
    try:
        return json.loads(run.stdout)
    except (UnicodeDecodeError,json.JSONDecodeError):
        return {'exit_code':1,'status':'invalid_child_receipt','stderr_bytes':len(run.stderr)}


def decision(previous, signature, *, lane, ready, sec):
    if previous.get('status')=='complete' and previous.get('finished_input_signature')==signature and ready and sec:
        return 'duplicate'
    if lane=='collected' and not ready:
        return 'stale_or_incomplete_market'
    if lane=='collected' and not sec:
        return 'sec_index_not_retained'
    return 'run'


def result_status(result, market):
    if result.get('operation_blocked'):
        return result['operation_blocked']
    if result.get('exit_code') or 'phase20' not in result:
        return result.get('status','integrated_child_failed')
    if not market['ready'] or result['market_readiness']['target']!=market['target']:
        return 'market_session_changed_during_run'
    return 'complete'


def refresh_learning(row):
    value=child('scripts/run_phase22.py','sync')
    row['learning']={k:value[k] for k in ('status','report','dataset_sha256','usable_training_examples',
                                        'new_registrations','new_financial_outcomes','new_business_resolutions',
                                        'provider_requests','as_of') if k in value}
    return value.get('status','invalid_learning_receipt')


def plain_report(markdown):
    """Format the daily report's headings, lists, links and tables for a text reader."""
    def inline(line):
        line=re.sub(r'\*\*(.+?)\*\*|`([^`]+)`',lambda m:m[1] or m[2],line)
        return re.sub(r'\[([^\]\n]+)\]\(((?:[^()\n]|\([^()\n]*\))+)\)',
                      lambda m:f'{m[1]} ({m[2]})',line)

    lines=[]; table=[]
    for line in markdown.split('\n'):
        if line.startswith('|') and line.endswith('|'):
            cells=[inline(cell.strip()) for cell in line[1:-1].split('|')]
            if not all(re.fullmatch(r':?-{3,}:?',cell) for cell in cells):
                table.append(cells)
            continue
        if table:
            widths=[max(map(len,column)) for column in zip(*table)]
            lines.extend('  '.join(cell.ljust(width) for cell,width in zip(row,widths)).rstrip() for row in table)
            table.clear()
        line=re.sub(r'^#{1,6} ', '', line)
        lines.append(inline(re.sub(r'^- ', '• ', line)))
    return '\n'.join(lines)


def render(root,row,*,as_of=None):
    result=row.get('result',{}); sec=row.get('sec_receipt') or {}; market=(row.get('market') or {}).get('latest_success') or {}
    lines=['# Alpha Engine daily research','',
           f"Status **{row['status'].replace('_',' ')}**. Lane **{row['lane']}**. Checked {row['checked_ny']}.",
           '', '## Refresh and coverage','',
        f"- Target market session {row['session']}. Last complete Alpaca session {market.get('session','unavailable')}, "
        f"retrieved {market.get('observed_at','unavailable')}. Bars {market.get('observed_bars','unavailable')}.",
        f"- Target completed SEC filing day {row['sec_day']}. Verified index source {sec.get('source','unavailable')}, "
        f"retrieved {sec.get('observed_at','unavailable')}.",
        f"- Company document receipts available for this scan {result.get('sec_scope',{}).get('sources_for_business_filings','unavailable')}.",
        f"- Shadow ownership refresh {row.get('form4',{}).get('status','unavailable')}. "
        f"New original Form 4s {row.get('form4',{}).get('actual_new_original_filings','unavailable')}."]
    if market and market['observed_bars']>market['positive_volume_bars']:
        lines.append(f"- Market bars without positive volume {market['observed_bars']-market['positive_volume_bars']}.")
    failures=row.get('form4',{}).get('network',{}).get('failed_requests',0)
    if failures:
        lines.append(f"- Failed requests in the Form 4 collection pass {failures}.")
    if stop:=row.get('form4',{}).get('provider_stopped'):
        lines.append(f"- SEC ownership provider stop · {stop}.")
    def count(errors):
        return ', '.join(f"{k} {v}" for k,v in errors.items())
    for note in row.get('warnings',[]):
        lines.append('- '+note)
    if row.get('lane')=='unattended':
        complete=row.get('original_coverage',{}).get('complete')
        lines.append(f"- Scheduled collection attempt {row['attempt']} of 2 for this pair of dates. "
                     f"Original collection {'complete' if complete else 'incomplete or unverified'}.")
    if rows:=result.get('sec_scope',{}).get('errors'):
        lines.append('- SEC source issues · '+count(rows)+'.')
    if rows:=result.get('targeted_financial_refresh'):
        faults={k:v.get('status') for k,v in rows.items() if isinstance(v,dict) and str(v.get('status','')).startswith('refresh_process_failed')}
        if faults:
            lines.append('- Targeted financial refresh was incomplete · '+count(faults)+'.')
    if gaps:=row.get('skipped_report_sessions'):
        lines.append('- Earlier sessions with no completed operational report · '+', '.join(gaps)+'.')
    lines.extend(['','## Prospective observation',''])
    if result.get('phase20'):
        d=ops.load(result['discovery_report'])
        if d.get('incremental_originals_available') or d.get('incremental_originals_deferred'):
            lines.append(f"- Intraday handoff originals {d['incremental_originals_available']}. "
                         f"Deferred by the daily cutoff or handoff limit {d['incremental_originals_deferred']}.")
        coverage=ops.discovery_coverage(d)
        for key,label in (('issuer','company filing'),('ownership','Form 4'),('total','total')):
            cell=coverage[key]
            lines.append(f"- {label.capitalize()} originals examined {cell['examined']} of {cell['indexed']} distinct indexed accessions.")
        if coverage['total']['examined']<coverage['total']['indexed']:
            lines.append('- The SEC index was available. Original-document coverage was partial.')
        if details:=d.get('original_coverage'):
            lines.append('- Original coverage decisions · '+count(details['counts'])+'.')
            if details.get('outside_detector_forms') is not None:
                lines.append(f"- Distinct filings outside the detector's supported forms {sum(details['outside_detector_forms'].values())}.")
        intake=result['phase20']
        lines.append(f"{d['new_to_journal']} newly discovered event IDs. "
                     f"{intake['new_registrations']} new prospective registrations.")
        lines.append(f"Candidate dispositions · {count(d['event_status_counts']) or 'none'}.")
        for family,dispositions in d['by_family'].items():
            lines.append(f"- {family.replace('_',' ').capitalize()} · {count(dispositions) or 'no detections'}.")
        if excluded:=intake['exclusions']:
            lines.append('- Prospective intake exclusions · '+count({k.replace('_',' '):v for k,v in excluded.items()})+'.')
        lines.append(f"New business outcomes {result['business_actuals_settled']}. "
                     f"New price outcomes {sum(result.get(k,{}).get('new_outcomes',0) for k in ('stock_observation_updates','original_six_observation_updates','phase20_price_observation_updates'))}.")
        ledger_root=root.parent.parent/'event_intelligence/phase14'
        # Report triage from the same prospective ledger, independently of whether there were fresh discoveries.
        with Journal(ledger_root) as ledger:
            cohort=result['phase20_price_observation_updates']['cohort']
            reviews=Counter(x['event_id'] for x in ledger.values('hybrid_arm_review') if x['cohort']==cohort)
            unfinished=[x for x in ledger.values('observation_registration') if x['cohort']==cohort and reviews[x['event_id']]<3]
            report_at=as_of or datetime.now(UTC)
            pending=[x for x in unfinished if clock(x['entry_at'])>report_at]
            outcomes=[x for x in ledger.values('observation_outcome') if x['cohort'] in
                      {result[k]['cohort'] for k in ('stock_observation_updates','original_six_observation_updates',
                                                    'phase20_price_observation_updates')}]
        lines.append(f"Review status checked {report_at.astimezone(NY).isoformat()}. "
                     f"Candidates awaiting isolated manual review before entry {len(pending)}. "
                     f"Candidates whose entry passed without three reviews {len(unfinished)-len(pending)}. "
                     f"Mature price observation records retained {len(outcomes)}, including {sum(x['status']=='censored' for x in outcomes)} censored.")
        if pending:
            lines.append('Awaiting review · '+', '.join(
                f"{x['ticker']} ({reviews[x['event_id']]}/3, due before {clock(x['entry_at']).astimezone(NY).isoformat()})"
                for x in pending)+'.')
        for observed in outcomes[-5:]:
            lines.append(f"- {observed['ticker']} · {observed['horizon_sessions']} sessions · {observed['status']}.")
        src=Path(result['phase20']['report'])
        # Embed the compact report once at the rolling path and resolve its original relative packet links.
        text=re.sub(r'\]\((?!https?://|/|#)([^)]+)\)',lambda m:']('+str(src.parent/m[1])+')',src.read_text())
        lines.extend(['',f"[Archived daily report]({src}) · [Shortlist dossiers]({result['index']}) · "
                           f"[Evaluation receipt]({result['phase20']['evaluation']})",'',text])
    else:
        lines.append('Analysis is waiting for eligible inputs. The last completed report remains available.')
        if old:=row.get('last_completed_report'):
            lines.append(f"[Last completed report]({old})")
    if learning:=row.get('learning'):
        lines.append('')
        if learning.get('status')=='complete':
            lines.extend(learning_section(ops.load(Path(learning['report']).with_suffix('.json'))))
        else:
            lines.extend(['## Prospective learning','','Local synchronization is pending. The next eligible daily run will retry.',''])
    lines.extend(['','Runtime AI calls 0. Additional cost $0. Paper selection requires human approval.',''])
    markdown='\n'.join(lines)
    publish(root/REPORT,markdown)
    publish((root/REPORT).with_suffix('.txt'),plain_report(markdown))


def skipped_sessions(root,session):
    days=sorted({ops.load(path)['session'] for path in (root/'runs').glob('*.json') if
                 (path.name.endswith(('-manual.json','-collected.json')) or '-unattended-' in path.stem)
                 and ops.load(path).get('status')=='complete'})
    if not days or days[-1]>=session:
        return []
    c=exchange_calendars.get_calendar('XNYS')
    return [str(x.date()) for x in c.sessions_in_range(days[-1],session)[1:-1]][-10:]


def operate(settings,lane,*,authorized_at=None):
    root=settings.data_dir/'reports/phase21'
    root.mkdir(parents=True,exist_ok=True)
    with (root/'operations.lock').open('a') as fd:
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return {'status':'another_daily_operation_running'}
        now=datetime.now(UTC); timer=perf_counter()
        market=ops.market_readiness(settings.data_dir,now); session=market['target']
        sec_day=ops.sec_session(now)
        if lane=='collected' and ops.scheduled_session(now,exchange_calendars.get_calendar('XNYS')) is None:
            return {'status':'waiting_for_after_close_window'}
        key=f'{session}-{sec_day}-{lane}'
        attempt=1
        interrupted=None
        if lane=='unattended':
            scheduled=ops.authorized_session(now,exchange_calendars.get_calendar('XNYS'),authorized_at)
            if str(scheduled)!=session:
                return {'status':'waiting_for_first_authorized_session'}
            first=root/'runs'/f'{key}-1.json'
            second=root/'runs'/f'{key}-2.json'
            first_row=ops.load(first) if first.exists() else {}
            if second.exists() or (first_row and not ops.unattended_retry(first_row,now)):
                known=second if second.exists() else first
                latest=root/'latest.json'
                if latest.exists() and ops.load(latest).get('record')==str(known):
                    cached=ops.load(known)
                    if cached['status']=='complete':
                        render(root,cached,as_of=now)
                return {'status':'unattended_attempt_already_recorded','record':str(known)}
            if first_row.get('status')=='running':
                interrupted=root/'runs'/f'{key}-1.capture-state.json'
            attempt=2 if first_row else 1
            key=f'{key}-{attempt}'
        record=root/'runs'/f'{key}.json'
        state=root/'runs'/f'{key}.capture-state.json'
        prior=ops.load(record) if record.exists() else {}
        sig=ops.input_signature(settings.data_dir,session)
        sec=ops.cached_sec(settings.data_dir,sec_day,now)
        manual=root/'runs'/f'{session}-{sec_day}-manual.json'
        if lane!='manual' and manual.exists() and decision(ops.load(manual),sig,lane=lane,ready=market['ready'],sec=sec)=='duplicate':
            row=ops.load(manual)
            if lane=='unattended':
                prior_coverage=row.get('original_coverage',{})
                if prior_coverage.get('complete'):
                    save_json(record,{**row,'lane':lane,'attempt':attempt,'reused_manual_receipt':str(manual)})
                    return {'status':'unchanged_already_completed_manually','record':str(record)}
            else:
                learning_status=refresh_learning(row)
                render(root,row)
                return {'status':'unchanged_already_completed_manually','session':session,'report':str(root/REPORT),
                        'learning_status':learning_status}
        verdict=decision(prior,sig,lane=lane,ready=market['ready'],sec=sec)
        if verdict=='duplicate':
            learning_status=refresh_learning(prior)
            render(root,prior)
            return {'status':'unchanged_already_completed','session':session,'record':str(record),'report':str(root/REPORT),
                    'learning_status':learning_status}
        capacity_ok=ops.ensure_disk(root)
        if not capacity_ok:
            verdict='disk_reserve'
        if verdict!='run' and prior.get('status')==verdict and prior.get('finished_input_signature')==sig:
            return {'status':verdict,'session':session,'report':str(root/REPORT)}
        last=root/'last-complete.json'
        row={'session':session,'sec_day':str(sec_day),'lane':lane,'attempt':attempt,'checked_at':now,'checked_ny':now.astimezone(NY).isoformat(),
             'market':market,'sec_receipt':sec,'started_input_signature':sig,'warnings':[],
             'last_completed_report':ops.load(last).get('report') if last.exists() else None,
             'resumed_after_interruption':bool(interrupted) or prior.get('status')=='running',
             'skipped_report_sessions':skipped_sessions(root,session)}
        if lane=='unattended' and verdict=='run' and (stop:=ops.retained_provider_stop(settings.data_dir,session,now)):
            verdict='retained_provider_stop'
            row['warnings'].append(f"The existing {stop['provider']} collector recorded {stop['reason']}. Unattended collection was held.")
        before=snapshot(ROOT)
        row['status']='running'
        save_json(record,row)
        if verdict=='run':
            resuming=bool(interrupted and interrupted.exists())
            if resuming:
                save_json(state,ops.load(interrupted))
                row['form4']={'status':'retained_interrupted_capture_checkpoint'}
            elif lane=='unattended' or (lane=='manual' and not ops.shadow_index(settings.data_dir,sec_day,now)):
                ownership=child('scripts/run_phase4c.py','backfill','--limit','40','--index-date',str(sec_day))
                row['form4']={k:ownership[k] for k in ('status','network','required_sources_ready','actual_new_original_filings',
                                 'original_document_backlog','provider_stopped') if k in ownership}
                if not ownership.get('required_sources_ready') and (lane=='manual' or ownership.get('exit_code') or
                       ownership.get('provider_stopped')):
                    verdict='sec_ownership_refresh_failed_or_stopped'
                    row['warnings'].append('The existing Form 4 collector reported incomplete SEC inputs. Integrated analysis was held.')
                elif not ownership.get('required_sources_ready'):
                    row['warnings'].append('The Shadow source checks are incomplete. Analysis requires a verified SEC master.')
            else:
                row['form4']={'status':'retained_master_and_available_originals' if ops.shadow_index(settings.data_dir,sec_day,now)
                              else 'available_local_originals_only'}
            if lane=='unattended' and verdict=='run' and not ops.ensure_disk(root):
                verdict='disk_reserve'
                row['warnings'].append('Integrated collection was held at the disk reserve after the ownership pass.')
            if verdict=='run':
                if not resuming and prior.get('status') not in ('running','integrated_child_failed','child_timeout','child_failed','invalid_child_receipt') and state.exists():
                    # A stale checkpoint can remain for audit. Start a distinct capture state if current local inputs changed.
                    state=state.with_name(f'{state.stem}-{sig[:12]}.json')
                args=['scripts/run_phase18.py','daily','--operation-state',str(state)]
                if lane=='collected':
                    args.append('--collected-only')
                    row['warnings'].append('Scheduled analysis uses verified local receipts. Missing original business filings or financial updates require the manual run.')
                if lane=='unattended':
                    args.extend(['--expected-market-session',session,'--expected-sec-day',str(sec_day),'--sec-limit','24'])
                result=child(*args)
                row['result']=result
                if d:=result.get('discovery_report'):
                    row['original_coverage']=ops.load(d).get('original_coverage',{})
                market=ops.market_readiness(settings.data_dir,datetime.now(UTC))
                row['market']=market
                verdict=result_status(result,market)
        row['status']=verdict
        row['sec_receipt']=ops.cached_sec(settings.data_dir,sec_day,datetime.now(UTC))
        row['finished_input_signature']=ops.input_signature(settings.data_dir,session)
        row['runtime_s']=round(perf_counter()-timer,3)
        row['finished_at']=datetime.now(UTC)
        row['cost_usd']=0; row['paid_llm_calls']=0
        row['report']=str(root/REPORT)
        if verdict=='complete':
            save_json(last,{'session':session,'report':row['result']['phase20']['report'],'record':str(record)})
            refresh_learning(row)
        render(root,row)
        after=snapshot(ROOT)
        row['storage_delta_before_final_receipt']=delta(before,after)
        row['storage_measurement_basis']='Per-file st_blocks*512 and logical lengths before the run and after report generation. Final run JSON serialization itself is excluded.'
        save_json(record,row)
        save_json(root/'latest.json',{'status':verdict,'report':str(root/REPORT),'record':str(record),
                                    'market_session':session,'sec_day':str(sec_day)})
        return {'status':verdict,'session':session,'record':str(record),'report':str(root/REPORT),
                'learning_status':row.get('learning',{}).get('status')}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('lane',nargs='?',default='manual',choices=('manual','collected','unattended','status'))
    parser.add_argument('--authorized-at',type=datetime.fromisoformat)
    args=parser.parse_args(); settings=load_settings(SETTINGS)
    if args.lane=='unattended' and (args.authorized_at is None or args.authorized_at.utcoffset() is None):
        parser.error('Unattended dispatch requires the activation time from the approved LaunchAgent configuration')
    if args.lane=='status':
        root=settings.data_dir/'reports/phase21'; latest=root/'latest.json'
        value=ops.load(latest) if latest.exists() else {'status':'no_daily_attempt_yet'}
    else:
        value=operate(settings,args.lane,authorized_at=args.authorized_at)
    print(json.dumps(value,indent=2))


if __name__=='__main__':
    main()
