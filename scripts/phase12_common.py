"""Pinned Phase 12 trial names, scope and artifact helpers."""
from pathlib import Path
import json
import shutil

from alpha_engine.features.conditional_paths import save_json
from massive_archive import file_hash
from phase11_data import ROOT as PRIOR
from phase11_outcomes import ledger

REG=Path("docs/PHASE_12_EXPERIMENT_REGISTRY.md")
TREND_PROTOCOL=Path("docs/PHASE_9_TREND_QUALITY_PROTOCOL.md")
ROOT=Path("data/reports/phase12")
A="Phase12_A_positioning"
B="Phase12_B_trend_quality"
COSTS=(0,40,75,150)
TERMINALS=(0,-.3,-1.)


def pinned_protocol(trial):
    rows=[json.loads(line) for line in (PRIOR/"trial_ledger.jsonl").read_text().splitlines()]
    row=next(r for r in rows if r["trial"]==trial and r["stage"]=="protocol_frozen")
    proof=row["evidence"]
    if proof["sha256"]!=file_hash(REG) or proof["phase9_trend_sha256"]!=file_hash(TREND_PROTOCOL):
        raise ValueError("Frozen Phase 12 registration no longer matches its original digest")
    ROOT.mkdir(mode=0o700,exist_ok=True)
    if shutil.disk_usage(".").free<20*2**30+100_000_000:
        raise RuntimeError("Phase 12 requires its 20 GiB disk reserve")
    return proof


def freeze_gate(trial,path,payload,eligible,protocol):
    save_json(path,payload)
    ledger(trial,"outcome_gate",{"passed":eligible,"coverage_sha256":file_hash(path),
                                "protocol_sha256":protocol["sha256"],"forward_returns_read_at_gate":0})
