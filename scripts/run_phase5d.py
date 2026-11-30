"""Phase 5D recovery from official cover evidence and existing historical prices."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.sec_cover_archive import PERIODS, PILOT, SCAN_VERSION, acquire, load, scan_archive


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("stage", choices=("pilot", "download", "scan", "actions", "certify", "verify"))
    args.add_argument("--limit", type=int, default=100, choices=(100, 500, 1000, 3000))
    mode = args.parse_args()
    settings = load_settings(Path("config/settings.yaml"))
    root = settings.data_dir/"raw/phase5d_sec_notes"
    reports = settings.data_dir/"reports/phase5d"
    reports.mkdir(parents=True, exist_ok=True)
    clock = perf_counter()
    if mode.stage == "download":
        pilot = load(reports/f"sec_notes_{PILOT}.json")
        if not all(pilot["tag_counts"].get(t, 0) for t in ("TradingSymbol", "Security12bTitle", "SecurityExchangeName")):
            raise ValueError("SEC period did not establish cover-tag feasibility")
        if len({r["issuer_cik"] for r in pilot["observations"] if r["class"] != "other"}) < 100:
            raise ValueError("SEC period did not establish sample-scale coverage")
        for period in PERIODS:
            print(period, acquire(root, period)["bytes"], flush=True)
    elif mode.stage in ("pilot", "scan"):
        for period in (PILOT,) if mode.stage == "pilot" else PERIODS:
            target = reports/f"sec_notes_{period}.json"
            if not target.is_file() or load(target).get("version") != SCAN_VERSION:
                obj = scan_archive(root/f"{period}_notes.zip", load(root/f"{period}_receipt.json"))
                obj["peak_rss_bytes"] = peak_rss_bytes()
                save_json(target,obj)
                print(period,len(obj["observations"]),obj["tag_counts"],obj["runtime_seconds"],flush=True)
    else:
        from alpha_engine.features.historical_recovery import execute
        execute(settings, reports, mode.stage, mode.limit)
    print(f"runtime={perf_counter()-clock:.3f} peak_rss={peak_rss_bytes()}", flush=True)


if __name__ == "__main__":
    main()
