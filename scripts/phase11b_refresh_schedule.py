"""Install and audit the finite, user-local Massive refresh calendar."""
from argparse import ArgumentParser
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import fcntl
import json
import os
import plistlib
import subprocess

from alpha_engine.features.conditional_paths import save_json
from phase11_massive_refresh import DOWNGRADE, NY, readiness
from shadow_launchd import ROOT, run_child

LABEL="com.alpha-engine.massive-subscription-refresh"
SHADOW="com.alpha-engine.shadow-research"
HOME_ZONE=ZoneInfo("Asia/Jerusalem")
REPORT=ROOT/"data/reports/phase11b/massive_schedule"
SLOTS=(
    ("nov30_release",datetime(2026,12,9,18,7,tzinfo=NY),"short_interest"),
    ("nov30_recovery",datetime(2026,12,10,2,7,tzinfo=NY),"short_interest"),
    ("dec15_release",datetime(2026,12,24,18,7,tzinfo=NY),"short_interest"),
    ("dec15_recovery",datetime(2026,12,25,2,7,tzinfo=NY),"short_interest"),
    ("final_market_reference",datetime(2026,12,26,13,7,tzinfo=NY),"all_due"),
    ("final_recovery",datetime(2026,12,26,16,7,tzinfo=NY),"all_due"),
)


def dispatch_window(now):
    if not now.tzinfo:
        raise ValueError("A timezone-aware clock is required")
    ny=now.astimezone(NY)
    if ny.date()>=DOWNGRADE:
        return None
    slot=next((job for job in reversed(SLOTS) if job[1]<=ny),None)
    if slot and ny<slot[1]+timedelta(hours=24):
        return slot
    return None


def configuration():
    local=[when.astimezone(HOME_ZONE) for _,when,_ in SLOTS]
    return {"Label":LABEL,"ProgramArguments":[str(ROOT/".venv/bin/python"),str(Path(__file__).resolve()),"dispatch"],
            "WorkingDirectory":str(ROOT),"RunAtLoad":True,"ProcessType":"Background",
            "StartCalendarInterval":[{"Month":d.month,"Day":d.day,"Hour":d.hour,"Minute":d.minute} for d in local],
            "StandardOutPath":str(REPORT/"collector.stdout.log"),"StandardErrorPath":str(REPORT/"collector.stderr.log")}


def install():
    if not Path("/etc/localtime").is_symlink() or not str(Path("/etc/localtime").resolve()).endswith(HOME_ZONE.key):
        raise RuntimeError("System timezone differs from the frozen local LaunchAgent calendar")
    if datetime.now(NY).date()>=DOWNGRADE:
        raise RuntimeError("The subscription refresh window has closed")
    REPORT.mkdir(parents=True,exist_ok=True,mode=0o700)
    target=Path.home()/"Library/LaunchAgents"/(LABEL+".plist")
    content=plistlib.dumps(configuration())
    if target.exists():
        if target.read_bytes()!=content:
            raise RuntimeError("A different LaunchAgent is already installed at the target")
    else:
        with target.open("xb") as f:
            target.chmod(0o600)
            f.write(content)
    domain=f"gui/{os.getuid()}"
    service=f"{domain}/{LABEL}"
    if subprocess.run(["launchctl","print",service],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode:
        subprocess.run(["launchctl","bootstrap",domain,str(target)],check=True)
    print(json.dumps(status(),indent=2))


def status():
    root=f"gui/{os.getuid()}"
    services={}
    for name in (LABEL,SHADOW):
        receipt=subprocess.run(["launchctl","print",f"{root}/{name}"],text=True,capture_output=True)
        services[name]={"loaded":receipt.returncode==0,"launchctl_return_code":receipt.returncode,
                        "calendar_registered":("calendarinterval" in receipt.stdout.lower() or
                            "calendarinterval" in receipt.stdout.replace(" ","").lower())}
    phase_file=Path.home()/"Library/LaunchAgents"/(LABEL+".plist")
    matching=phase_file.is_file() and plistlib.loads(phase_file.read_bytes())==configuration()
    return {"verified_at":datetime.now(HOME_ZONE).isoformat(),"managed_services":services,
            "installed_file_matches":matching,"installed_file":str(phase_file),
            "schedule":[{"id":name,"new_york":ts.isoformat(),"jerusalem":ts.astimezone(HOME_ZONE).isoformat(),
                         "scope":scope} for name,ts,scope in SLOTS],"expiry":DOWNGRADE.isoformat()}


def dispatch():
    now=datetime.now(NY)
    job=dispatch_window(now)
    if job is None:
        print(json.dumps({"status":"outside_refresh_windows","http_requests":0,"at":now.isoformat()}))
        return
    REPORT.mkdir(parents=True,exist_ok=True,mode=0o700)
    name,scheduled,scope=job
    destination=REPORT/(name+".json")
    with (REPORT/"dispatch.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        again=dispatch_window(datetime.now(NY))
        if destination.exists() or again!=job:
            return
        args=[str(ROOT/"scripts/phase11_massive_refresh.py"),"apply"]
        if scope=="short_interest":
            args.append("--short-only")
        observed=run_child(args)
        report={"job":name,"scheduled_at":scheduled.isoformat(),"started_at":now.isoformat(),
                "finished_at":datetime.now(NY).isoformat(),"scope":scope,"child":observed,"outcome_access":False}
        save_json(destination,report)
        print(json.dumps({"job":name,"exit_code":observed["exit_code"],"receipt":str(destination)}))
        if observed["exit_code"]:
            raise SystemExit(observed["exit_code"])


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("plan","status","install","dispatch"))
    p.add_argument("--as-of",help="Optional timezone-aware simulation time for the plan")
    opts=p.parse_args()
    if opts.as_of and opts.operation!="plan":
        p.error("Clock simulation is permitted only for the command that makes no requests")
    if opts.operation=="plan":
        now=datetime.fromisoformat(opts.as_of) if opts.as_of else datetime.now(HOME_ZONE)
        selected=dispatch_window(now)
        print(json.dumps({"clock":now.isoformat(),"selected_slot":selected[0] if selected else None,
                          "data_plan":readiness(now),"configuration":configuration()},indent=2))
    elif opts.operation=="status":
        print(json.dumps(status(),indent=2))
    elif opts.operation=="install":
        install()
    else:
        dispatch()


if __name__=="__main__":
    main()
