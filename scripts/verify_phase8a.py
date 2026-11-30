"""Recompute registered breadth counts and check local 2018 13D/G discovery capacity."""
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import json
import shutil
import subprocess
import os

import duckdb
import pyarrow.parquet as pq

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.ownership_archive import digest_file

FORMS={"SC 13D","SC 13D/A","SC 13G","SC 13G/A","SCHEDULE 13D","SCHEDULE 13D/A","SCHEDULE 13G","SCHEDULE 13G/A"}
FROM="2017-10-01"
UNTIL="2019-02-28"


def discover(local_submissions, ciks):
    """Measure index presence only. This never reads any original filing body or prices."""
    seen={}
    with ZipFile(local_submissions) as archive:
        for cik in sorted(ciks):
            try:
                with archive.open(f"CIK{cik:010}.json") as handle:
                    entity=json.load(handle)
            except KeyError:
                continue
            manifests=entity.get("filings",{})
            def relevant(block):
                return {a for a,f,d in zip(block["accessionNumber"],block["form"],block["filingDate"],strict=True)
                        if f in FORMS and FROM<=d<UNTIL}
            hits=relevant(manifests["recent"])
            for shard in manifests.get("files",[]):
                if shard["filingTo"]<FROM or shard["filingFrom"]>=UNTIL:
                    continue
                with archive.open(shard["name"]) as handle:
                    hits.update(relevant(json.load(handle)))
            seen[cik]=len(hits)
    return {"first_filing_date":FROM,"exclusive_last_filing_date":UNTIL,
            "advisory_subject_ciks":len(ciks),"indexed_ciks":len(seen),
            "ciks_with_at_least_one_historical_13dg_entry":sum(n>0 for n in seen.values()),
            "ciks_with_at_least_two_historical_13dg_entries":sum(n>1 for n in seen.values()),
            "indexed_13dg_entries":sum(seen.values()),"verified_identity_mappings_from_index_alone":0}


def main():
    started=perf_counter()
    data=load_settings(Path("config/settings.yaml")).data_dir
    root=data/"reports/phase8a"
    artifacts=data/"processed/phase8a/pilot"
    raw=data/"raw/phase8a"
    r=json.loads((root/"pilot_results.json").read_text())
    register=json.loads((root/"pilot_registration.json").read_text())
    assert not r["numerical_price_outcomes_accessed"] and not r["holdout_prices_read"]
    assert digest_file(Path("config/phase8a_13f_v1.json"))==register["policy_sha256"]
    assert digest_file(Path("docs/PHASE_8A_EXPERIMENT_REGISTRY.md"))==register["registry_sha256"]
    for record in json.loads((root/"acquisition.json").read_text())["archives"]:
        archive=raw/(record["filing_archive"]+"_form13f.zip")
        assert digest_file(archive)==record["sha256"]
    members=defaultdict(set)
    for f in pq.read_table(artifacts/"active_filing_vintages.parquet").to_pylist():
        q=f["report_period"]
        cutoff=datetime.fromisoformat(r["snapshot_counts"][str(q)]["acceptance_proxy_cutoff"])
        assert f["acceptance_at"]<cutoff
        members[q].add(f["manager"])
    features=pq.read_table(artifacts/"breadth_coverage.parquet").to_pylist()
    assert len({(f["report_period"],f["security_id"]) for f in features})==len(features)
    for f in features:
        q,prior=f["report_period"],f["previous_period"]
        denominator=len(members[q]&members[prior])
        assert denominator==f["continuing_managers"] and 0<=f["n_current"]<=denominator and 0<=f["n_previous"]<=denominator
        assert f["n_current"]==f["n_persistent"]+f["n_new_reported"]
        assert f["n_previous"]==f["n_persistent"]+f["n_no_longer_reported"]
        assert f["breadth_change"]==(f["n_current"]-f["n_previous"])/denominator
        assert f["share_change_split_compatible"] is None
    # Independently count the paired, verified positive control from normalized position presence.
    by_report=defaultdict(set)
    controls={f["security_id"] for f in features if f["mapping_grade"]=="verified_dated"}
    with duckdb.connect(config={"threads":1}) as db:
        count,unique=db.execute("""SELECT count(*),count(DISTINCT (report_period, manager,cusip))
                                  FROM read_parquet(?)""",[str(artifacts/"standalone_candidate_positions.parquet")]).fetchone()
        for q,m,s in db.execute("""SELECT report_period,manager,security_id FROM read_parquet(?)
                 WHERE security_id IN (SELECT unnest(?::VARCHAR[]))""",
                [str(artifacts/"standalone_candidate_positions.parquet"),list(controls)]).fetchall():
            by_report[(q,s)].add(m)
    for f in features:
        if f["mapping_grade"]=="verified_dated":
            q,p,s=f["report_period"],f["previous_period"],f["security_id"]
            both=members[q]&members[p]
            assert f["n_current"]==len(both&by_report[(q,s)])
            assert f["n_previous"]==len(both&by_report[(p,s)])
    sid_cik={r["security_id"]:r["cik"] for r in pq.read_table(data/"reports/phase5d/development_features_3000.parquet",
                      columns=["security_id","cik"]).to_pylist()}
    q4=date(2018,12,31)
    positive_controls=json.loads((root/"identity_controls.json").read_text())["cases"]
    control_ciks={c["issuer_cik"] for c in positive_controls if all(o["passed"] for o in c["observations"])}
    candidates={sid_cik[f["security_id"]] for f in features if f["report_period"]==q4}-control_ciks
    search=discover(data/"raw/sec_bulk/filings.zip",candidates)
    prior_archives={}
    for phase in ("phase6a","phase7a","phase7b","phase7c"):
        previous=data/f"reports/{phase}/validation_predictions.parquet"
        prior_archives[phase]=digest_file(previous)
    assert prior_archives["phase6a"]=="dcab5b17dc805c49d3321d655e5246525cf38874865b55841f70d683826e2825"
    assert prior_archives["phase7a"]=="8fe9f2da7eadb4c8e49b4e59db06fce134e3454d0d96ba76c70130150b440e2c"
    assert prior_archives["phase7b"]=="68ce06aaf4c7f64b45016cff110b33e1ffbbc6d8c40135a910160093fa3bad04"
    p7=json.loads((data/"reports/phase7c/evaluation.json").read_text())
    assert prior_archives["phase7c"]==p7["prediction_file_sha256"]
    state=subprocess.check_output(["launchctl","print-disabled",f"gui/{os.getuid()}"],text=True)
    enabled='"com.alpha-engine.shadow-research" => enabled' in state
    if count!=unique or not enabled:
        raise ValueError("Repeated normalized candidate positions or inactive daily collector")
    report={"passed":True,"standalone_candidate_manager_security_period_rows":count,
            "breadth_rows_recomputed":len(features),"verified_names_recomputed":len(controls),
            "all_active_acceptances_strictly_before_cutoff":True,"source_and_prior_fingerprints_verified":True,
            "prior_prediction_sha256":prior_archives,"collector_enabled":enabled,"index_discovery":search,
            "runtime_seconds":round(perf_counter()-started,3),"peak_rss_bytes":peak_rss_bytes(),
            "available_disk_bytes":shutil.disk_usage(root).free,"price_outcomes_read":0}
    save_json(root/"verification.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
