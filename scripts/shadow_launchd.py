"""Dispatch the existing collectors and the approved integrated daily workflow."""
from argparse import ArgumentParser
from datetime import UTC, datetime, time
from pathlib import Path
from tempfile import TemporaryFile
import fcntl
import json
import os
import plistlib
import subprocess
import sys
from zoneinfo import ZoneInfo

LABEL = "com.alpha-engine.shadow-research"
ROOT = Path(__file__).resolve().parents[1]
OPERATION = ROOT/"data/event_intelligence/launchd"
NY = ZoneInfo("America/New_York")


def eligible(clock):
    if clock.tzinfo is None:
        raise ValueError("A timezone-aware clock is required")
    local = clock.astimezone(NY)
    if local.weekday() >= 5 or not time(8, 30) <= local.time() < time(9):
        return False
    import exchange_calendars
    return bool(exchange_calendars.get_calendar("XNYS").is_session(local.date().isoformat()))


def dispatch_job(clock):
    if eligible(clock):
        return "shadow"
    local = clock.astimezone(NY)
    daily = time(7,30)<=local.time()<time(8)
    decision = time(9,30)<=local.time()<time(9,45)
    recover = time(17)<=local.time()<time(17,30)
    if local.weekday()>=5 or not (daily or decision or recover):
        return None
    import exchange_calendars
    calendar = exchange_calendars.get_calendar("XNYS")
    day = local.date().isoformat()
    if not calendar.is_session(day):
        return None
    if daily:
        return "daily"
    if recover:
        return "recover"
    if calendar.previous_session(day).month!=local.month:
        return "decision"
    return None


def run_child(arguments, *, timeout=900):
    with TemporaryFile() as out, TemporaryFile() as err:
        try:
            code = subprocess.run([sys.executable,*arguments],cwd=ROOT,check=False,stdout=out,stderr=err,timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            code = 124
        def tail(file):
            size = file.seek(0,os.SEEK_END)
            file.seek(max(0,size-4096))
            return {"bytes":size,"tail":file.read().decode("utf8",errors="replace")}
        return {"exit_code":code,"stdout":tail(out),"stderr":tail(err)}


def dispatch_daily(authorized_at=None):
    now = datetime.now(UTC)
    job = dispatch_job(now)
    if job is None:
        from alpha_engine.disclosures.daily_operations import authorized_session, scheduled_session
        import exchange_calendars

        calendar=exchange_calendars.get_calendar("XNYS")
        session=scheduled_session(now,calendar)
        if session is not None:
            args=["scripts/run_phase21_daily.py","collected"]
            if authorized_at and authorized_session(now,calendar,authorized_at)==session:
                args=["scripts/run_phase21_daily.py","unattended","--authorized-at",authorized_at.isoformat()]
            result=run_child(args)
            if result["exit_code"]:
                from alpha_engine.insider.operations import publish
                publish(OPERATION/"analysis-failure.json",json.dumps({"observed_at":now.isoformat(),
                    "session":str(session),"exit_code":result["exit_code"],
                    "stdout_bytes":result["stdout"]["bytes"],"stderr_bytes":result["stderr"]["bytes"]},indent=2)+"\n")
        return
    path = OPERATION if job=="shadow" else OPERATION/job
    path.mkdir(parents=True, exist_ok=True)
    day = now.astimezone(NY).date()
    record = path/f"{day}.json"
    with (path/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if record.exists():
            return
        # Recheck the live clock after acquiring the lock.
        now = datetime.now(UTC)
        if dispatch_job(now)!=job or now.astimezone(NY).date() != day:
            return
        from alpha_engine.insider.operations import publish
        attempt = {"session": str(day), "dispatched_at_utc": now.isoformat(), "status": "dispatched"}
        publish(record, json.dumps(attempt, indent=2)+"\n")
        shadow_command = str(ROOT/"scripts/run_phase4c.py")
        market_command = str(ROOT/"scripts/run_phase6b_daily.py")
        commands = [[shadow_command,"daily","--sessions-only","--limit","40"]] if job=="shadow" else [[market_command,job]]
        if job=="recover":
            morning = OPERATION/f"{day}.json"
            receipt = json.loads(morning.read_text()) if morning.is_file() else {}
            report_path = ROOT/"data/reports/phase4c/daily.json"
            report = json.loads(report_path.read_text()) if report_path.is_file() else {}
            on_time = report.get("decision_session")==str(day) and report.get("status")=="on_time_recording"
            if receipt.get("collector_exit_code")!=0 or not on_time:
                commands.append([shadow_command,"backfill","--limit","40"])
        outcomes = [run_child(args) for args in commands]
        code = next((x["exit_code"] for x in outcomes if x["exit_code"]),0)
        attempt.update(status="exited", finished_at_utc=datetime.now(UTC).isoformat(),
                       collector_exit_code=code,children=outcomes)
        publish(record, json.dumps(attempt, indent=2)+"\n")
        if code:
            raise SystemExit(code)


def dispatch(authorized_at=None, discovery_at=None):
    if discovery_at is None:
        return dispatch_daily(authorized_at)
    from alpha_engine.disclosures.continuous_discovery import window

    now=datetime.now(UTC)
    if now<discovery_at or not window(now):
        return dispatch_daily(authorized_at)
    def discover():
        result=run_child(["scripts/run_phase32.py","scan"],timeout=240)
        if result["exit_code"]:
            from alpha_engine.insider.operations import publish
            publish(OPERATION/"discovery-failure.json",json.dumps({"observed_at":datetime.now(UTC).isoformat(),
                    "exit_code":result["exit_code"],"stderr_bytes":result["stderr"]["bytes"]},indent=2)+"\n")
    # Keep existing collection windows first. Supply the daily analysis with the latest handoff.
    if dispatch_job(now) is not None:
        try:
            dispatch_daily(authorized_at)
        finally:
            discover()
    else:
        discover()
        dispatch_daily(authorized_at)


def configuration(authorized_at=None, discovery_at=None):
    args=[str(ROOT/".venv/bin/python"), str(Path(__file__).resolve()), "dispatch"]
    if authorized_at is not None:
        args.extend(["--authorized-at",authorized_at.isoformat()])
    if discovery_at is not None:
        args.extend(["--discovery-authorized-at",discovery_at.isoformat()])
    return {
        "Label":LABEL, "ProgramArguments":args,
        "WorkingDirectory":str(ROOT), "RunAtLoad":True, "ProcessType":"Background",
        "StartCalendarInterval":[{"Minute":m} for m in (0,15,30,45)],
        "StandardOutPath":str(OPERATION/"collector.stdout.log"), "StandardErrorPath":str(OPERATION/"collector.stderr.log"),
    }


def install():
    OPERATION.mkdir(parents=True,exist_ok=True)
    target = Path.home()/"Library/LaunchAgents"/f"{LABEL}.plist"
    target.parent.mkdir(parents=True,exist_ok=True)
    data = plistlib.dumps(configuration())
    if target.exists():
        if target.read_bytes() != data:
            raise ValueError("A different local scheduler configuration already exists")
    else:
        with target.open("xb") as stream:
            stream.write(data)
        target.chmod(0o600)
    subprocess.run(["/usr/bin/plutil","-lint",str(target)],check=True)
    domain = f"gui/{os.getuid()}"
    job = f"{domain}/{LABEL}"
    subprocess.run(["/bin/launchctl","enable",job],check=True)
    status = subprocess.run(["/bin/launchctl","print",job],capture_output=True,check=False)
    if status.returncode:
        subprocess.run(["/bin/launchctl","bootstrap",domain,str(target)],check=True)
    subprocess.run(["/bin/launchctl","print",job],check=True)


def reload_job(target, previous, config):
    from alpha_engine.insider.operations import publish

    domain=f"gui/{os.getuid()}"
    job=f"{domain}/{LABEL}"

    def launch(*args):
        subprocess.run(["/bin/launchctl",*args],check=True,capture_output=True)

    launch("print",job)
    publish(target,plistlib.dumps(config).decode())
    unloaded=False
    try:
        subprocess.run(["/usr/bin/plutil","-lint",str(target)],check=True)
        launch("bootout",job)
        unloaded=True
        launch("bootstrap",domain,str(target))
        launch("print",job)
    except BaseException:
        publish(target,previous)
        if unloaded:
            subprocess.run(["/bin/launchctl","bootout",job],capture_output=True)
            launch("bootstrap",domain,str(target))
        raise


def installed():
    target=Path.home()/"Library/LaunchAgents"/f"{LABEL}.plist"
    content=target.read_text()
    actual=plistlib.loads(content.encode())
    args=actual.get("ProgramArguments",[])
    if args[:3]!=configuration()["ProgramArguments"] or len(args) not in {3,5,7}:
        raise ValueError("Expected the existing Alpha Engine LaunchAgent")
    research=datetime.fromisoformat(args[4]) if len(args)>=5 else None
    discovery=datetime.fromisoformat(args[6]) if len(args)==7 else None
    if any(t.utcoffset() is None for t in (research,discovery) if t) or actual!=configuration(research,discovery):
        raise ValueError("The installed Alpha Engine LaunchAgent configuration is unexpected")
    return target,content,research,discovery


def activate(*, discovery_only=False):
    """Modify the same protected LaunchAgent through the managed approval command."""
    from alpha_engine.disclosures.daily_operations import ensure_disk

    if not ensure_disk(ROOT):
        raise ValueError('The collection disk reserve is unavailable')
    target,previous,research,discovery=installed()
    if discovery_only and research is None:
        raise ValueError("Continuous discovery requires the existing approved daily configuration")
    recorded=discovery if discovery_only else research
    if recorded:
        print(json.dumps({"status":"already_configured","authorized_at":recorded.isoformat(),"job":LABEL}))
        return
    activated=datetime.now(UTC)
    config=configuration(research,activated) if discovery_only else configuration(activated)
    reload_job(target,previous,config)
    print(json.dumps({"status":"activated","authorized_at":activated.isoformat(),"job":LABEL,
                      "scope":"continuous_public_sec" if discovery_only else "daily_research"}))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("install","activate-research","activate-discovery","dispatch","check"))
    parser.add_argument("--at",type=datetime.fromisoformat)
    parser.add_argument("--authorized-at",type=datetime.fromisoformat)
    parser.add_argument("--discovery-authorized-at",type=datetime.fromisoformat)
    args = parser.parse_args()
    if any(t.utcoffset() is None for t in (args.authorized_at,args.discovery_authorized_at) if t):
        parser.error('Approved activation time must include a time zone')
    if args.command == "check":
        now = args.at or datetime.now(UTC)
        print(json.dumps({"new_york":now.astimezone(NY).isoformat(),"would_dispatch":eligible(now),"job":dispatch_job(now)}))
    elif args.command == "install":
        install()
    elif args.command == "activate-research":
        activate()
    elif args.command == "activate-discovery":
        activate(discovery_only=True)
    else:
        dispatch(args.authorized_at,args.discovery_authorized_at)


if __name__ == "__main__":
    main()
