"""Local commands for feature computation and research inspection."""

from datetime import date, datetime
from pathlib import Path
import os

REGIME_COMMAND = "market-regime-audit"
STUDY_COMMAND = "phase3a-study"
LINEAR_COMMAND = "phase3b-linear"
ACTION_COMMAND = "phase3c-actions"
TIMING_COMMAND = "phase3c-earnings-timing"
MOMENTUM_COMMAND = "phase3c-momentum-readiness"
COMMANDS = ("build-features", "update-features", "feature-status", "feature-audit", "inspect-features", REGIME_COMMAND, STUDY_COMMAND, LINEAR_COMMAND,
            ACTION_COMMAND, TIMING_COMMAND, MOMENTUM_COMMAND)
WRITE_COMMANDS = COMMANDS[:2]
GROUPS = ("returns", "anomalies", "volume", "trend", "risk", "fundamental", "sue", "valuation")


def add_commands(commands, shared):
    for name in COMMANDS:
        cli = commands.add_parser(name, parents=[shared])
        if name in (LINEAR_COMMAND, ACTION_COMMAND):
            cli.add_argument("--output", type=Path, required=True, help="New local artifact directory")
            continue
        cli.add_argument("--memory-mib", type=int, help="DuckDB buffer budget (feature default 2304 MiB)")
        cli.add_argument("--threads", type=int, help="DuckDB worker count")
        cli.add_argument("--temp-limit-mib", type=int, help="DuckDB spill budget in MiB")
        if name in (TIMING_COMMAND, MOMENTUM_COMMAND):
            cli.add_argument("--output", type=Path, required=True, help="New local evidence directory")
            if name == TIMING_COMMAND:
                cli.add_argument("--fetch-sec", action="store_true", help="Fetch the bounded official filing indexes and exhibits")
            else:
                cli.add_argument("--batch-size", type=int, help="Bounded read batch and Parquet row group")
            continue
        if name == STUDY_COMMAND:
            cli.add_argument("--output", type=Path, required=True, help="New development Parquet, manifest and report prefix")
            cli.add_argument("--batch-size", type=int, help="Bounded read batch and Parquet row-group target")
            continue
        if name == REGIME_COMMAND:
            cli.add_argument("--start", type=date.fromisoformat, default=date(2016, 11, 25))
            cli.add_argument("--train-end", type=date.fromisoformat, default=date(2020, 1, 1))
            cli.add_argument("--holdout-start", type=date.fromisoformat, default=date(2023, 1, 1))
            cli.add_argument("--output", type=Path, required=True, help="New local context CSV and aggregate JSON prefix")
            continue
        if name == "feature-status":
            continue
        cli.add_argument("--batch-size", type=int, help="Maximum rows per feature write batch")
        cli.add_argument("--symbols", help="Comma-separated cohort tickers or stable security IDs")
        cli.add_argument("--start", type=date.fromisoformat, help="Inclusive session or fiscal period end")
        cli.add_argument("--end", type=date.fromisoformat, help="Exclusive session or fiscal period end")
        cli.add_argument("--mode", choices=("strict", "exploratory"), default="strict")
        cli.add_argument("--groups", help="Comma-separated feature groups. All groups by default.")
        cli.add_argument("--anomaly-windows", default="20,60", help="Comma-separated prior-session windows")
        cli.add_argument("--risk-windows", default="20,60", help="Comma-separated risk windows")
        cli.add_argument("--risk-minimum", type=int, help="Minimum paired observations within each contiguous segment")
        cli.add_argument("--atr-period", type=int, default=14)
        cli.add_argument("--sue-lookback", type=int, default=8)
        cli.add_argument("--numerical-floor", type=float, default=1e-9)
        cli.add_argument("--discontinuity-ratio", type=float, default=1.5)
        if name != "inspect-features":
            cli.add_argument("--max-securities", type=int, help="Maximum cohort equities. Benchmarks are additional.")
            cli.add_argument("--all-sec-issuers", action="store_true",
                             help="Use all eligible Phase 1D SEC issuers for fundamental groups")
        if name in WRITE_COMMANDS:
            cli.add_argument("--no-resume", action="store_true", help="Recompute the requested targets from source")
            cli.add_argument("--disk-floor-mib", type=int, default=8192,
                             help="Free-space reserve in addition to spill and estimated write space")
        if name == "feature-audit":
            cli.add_argument("--calculate", action="store_true", help="Compute all requested targets from source without storing feature rows")
            cli.add_argument("--output", type=Path, help="New report prefix for JSON, Markdown and security coverage CSV.GZ")
        if name == "inspect-features":
            cli.add_argument("--date", type=date.fromisoformat, required=True, help="Selected market session")
            cli.add_argument("--as-of", type=datetime.fromisoformat, help="Earliest decision timestamp with explicit UTC offset")
            cli.add_argument("--period-end", type=date.fromisoformat, help="Inspect a specific fiscal quarter")


def settings(args):
    from math import isfinite
    from alpha_engine.features.market import MarketSettings
    from alpha_engine.features.store import FeatureSpec

    requested = args.groups.split(",") if args.groups else GROUPS
    groups = tuple(sorted({name.strip() for name in requested}))
    if not groups or set(groups) - set(GROUPS):
        raise ValueError(f"Feature groups must be chosen from {', '.join(GROUPS)}")

    def windows(value):
        options = tuple(int(arg.strip()) for arg in value.split(","))
        if any(not 2 <= item <= 504 for item in options):
            raise ValueError("Each configurable market window must be between 2 and 504 sessions")
        return options

    if not 1 <= args.atr_period <= 504 or not 2 <= args.sue_lookback <= 40:
        raise ValueError("ATR period must be from 1 to 504 and SUE lookback must be from 2 to 40")
    if not isfinite(args.numerical_floor) or args.numerical_floor <= 0:
        raise ValueError("The numerical floor must be finite and positive")
    market = MarketSettings(windows(args.anomaly_windows), windows(args.risk_windows), args.risk_minimum,
                            args.atr_period, args.discontinuity_ratio)
    return FeatureSpec(args.mode, groups, market, args.sue_lookback, args.numerical_floor)


def dispatch(store, config, args):
    os.environ.setdefault("POLARS_MAX_THREADS", str(config.storage.threads))
    from alpha_engine.features.research import audit_features, feature_status, inspect
    from alpha_engine.features.source import as_aware, resolve_sec_targets, resolve_targets
    from alpha_engine.features.store import build

    if args.command == TIMING_COMMAND:
        from alpha_engine.features.earnings_pilot import run_timing

        return run_timing(store, config.data_dir, "config/phase3c_pilot_v1.json", "config/phase3c_release_evidence_v1.json",
                          args.output, fetch_sec=args.fetch_sec), 0
    if args.command == MOMENTUM_COMMAND:
        from alpha_engine.features.momentum_readiness import run_readiness

        return run_readiness(store, config.data_dir, "config/phase3c_momentum_v1.json", args.output), 0
    if args.command == STUDY_COMMAND:
        from alpha_engine.features.study import run_study

        return run_study(store, config.data_dir, args.output), 0
    if args.command == REGIME_COMMAND:
        from alpha_engine.features.regimes import audit_regimes

        return audit_regimes(store, config.data_dir, args.start, args.train_end, args.holdout_start, args.output), 0
    if args.command == "feature-status":
        return feature_status(store), 0
    spec = settings(args)
    start, end = config.start, config.end
    targets, benchmarks = resolve_targets(store, config.data_dir, args.symbols, getattr(args, "max_securities", None))
    issuer_targets = targets
    if getattr(args, "all_sec_issuers", False):
        if args.symbols or args.max_securities or not spec.fundamental_definitions:
            raise ValueError("--all-sec-issuers requires fundamental or SUE scope without an explicit target limit")
        issuer_targets = resolve_sec_targets(store, config.data_dir)
    if args.command in WRITE_COMMANDS:
        if args.disk_floor_mib < 0:
            raise ValueError("The disk floor must be nonnegative")
        return build(store, spec, targets, benchmarks, start, end, disk_floor=args.disk_floor_mib,
                     resume=not args.no_resume, operation=args.command, issuer_targets=issuer_targets), 0
    if args.command == "inspect-features":
        if len(targets) != 1 or not args.symbols:
            raise ValueError("Inspection requires --symbols with exactly one cohort ticker or security ID")
        if not start <= args.date < end:
            raise ValueError("The inspected date must be within the requested interval")
        cutoff = as_aware(args.as_of) if args.as_of else None
        return inspect(store, spec, targets[0], benchmarks, args.date, cutoff, args.period_end), 0
    return audit_features(store, spec, targets, benchmarks, start, end, args.calculate, args.output, issuer_targets=issuer_targets), 0
