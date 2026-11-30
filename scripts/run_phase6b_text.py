"""Prepare, capture and annotate the Phase 6B source-only study in bounded stages."""
from argparse import ArgumentParser
from collections import Counter
from datetime import date
from hashlib import sha256
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
import fcntl
import gzip
import json
import os

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.phase6b_text import VERSION, inventory, local_receipts, pair_key, process, sample_pairs
from alpha_engine.features.research_benchmark import disjoint_count
from alpha_engine.features.research_universe import DEVELOPMENT, LOCK, grid, load
from alpha_engine.features.return_labels import plan_window
from alpha_engine.insider.text_pilot import snapshot


def frozen(path, value):
    plain = json.loads(json.dumps(value, default=str))
    if path.is_file() and load(path) != plain:
        raise ValueError("Frozen text selection has changed")
    if not path.is_file():
        save_json(path, plain)


def inventory_file(root, data=None):
    path = root/"inventory.json.gz"
    if data is None:
        with gzip.open(path,"rt",encoding="utf8") as stream:
            return json.load(stream)
    with NamedTemporaryFile(dir=root,delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with gzip.open(tmp,"wt",compresslevel=4,encoding="utf8") as stream:
            json.dump(data,stream,default=str,separators=(",",":"))
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def capture(settings, path, pairs):
    reports = settings.data_dir / "reports"
    records = local_receipts(reports)
    counts = Counter()
    for n, batch in enumerate(batched(pairs,20), 1):
        directory = path / f"batch_{n:02}"
        directory.mkdir(exist_ok=True, parents=True)
        plan = directory / "plan.json"
        frozen(plan, {"version": VERSION, "pairs": [{"name": r["accession"],
            "accessions": list(pair_key(r))} for r in batch]})
        seed = directory / "local_sources.json"
        keys = {k for row in batch for k in pair_key(row)}
        save_json(seed, {"sources":{k:records[k] for k in keys if k in records}})
        result = snapshot(settings,directory,plan_path=plan,seed_receipts=seed)
        counts.update(result["network"])
        records.update({k:v for k,v in result["sources"].items() if v["status"]=="observed"})
        save_json(path/"text_sources.json",{"sources":records,"network":dict(counts),"status":result["status"]})
        if result["status"]=="provider_stopped":
            break
    return dict(counts)


def annotate(settings, path, pairs):
    sources = local_receipts(settings.data_dir / "reports")
    statuses, topics, sections, counts = Counter(), Counter(), Counter(), Counter()
    candidates, validated, coverage, matched, primary = [], [], [], [], []
    reviewed = load(path/"source_review.json") if (path/"source_review.json").is_file() else {}
    review_index = {r["passage_sha256"]:r for r in reviewed.get("observations",[])}
    with NamedTemporaryFile(dir=path, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with gzip.open(temporary, "wt", compresslevel=4, encoding="utf8") as stream:
            for row, result in zip(pairs,process(settings,pairs,sources),strict=True):
                statuses[result["status"]] += 1
                result["market"] = {k:row.get(k) for k in ("security_id","decision_session","decision_at_proxy","entry","exit","maturity","market_path_supported","matched_monthly_core","prior_monthly_feature_session")}
                if result["status"]=="compared" and row.get("market_path_supported"):
                    matched.append(row)
                directions = []
                for section, info in result.get("sections", {}).items():
                    if set(info.values()) == {"extracted"}:
                        sections[section] += 1
                for passage in result.get("passages", []):
                    topics.update(passage["topics"])
                    key = sha256(json.dumps([result["later_accession"],passage["block_characters"],passage["passage"]]).encode()).hexdigest()
                    if "primary_candidate" in passage or "secondary_candidate" in passage:
                        passage["passage_sha256"] = key
                        candidates.append({"accession":result["later_accession"],"cik":row["cik"],**passage})
                    if judgement := review_index.pop(key,None):
                        passage["source_review"] = judgement
                        if "observation" in judgement:
                            validated.append({"accession":result["later_accession"],"cik":row["cik"],**judgement,
                                "market_path_supported":bool(row.get("market_path_supported")),
                                "prior_monthly_core":bool(row.get("matched_monthly_core"))})
                        if judgement.get("primary_direction") in {-1,1}:
                            directions.append(judgement["primary_direction"])
                if directions and len(set(directions))==1 and row.get("market_path_supported"):
                    direction = directions[0]
                    counts[direction] += 1
                    primary.append(row)
                coverage.append({"cik":row["cik"],"accession":row["accession"],"status":result["status"],
                                 "form":row.get("form"),"decision_session":row.get("decision_session"),
                                 "market_path_supported":bool(row.get("market_path_supported"))})
                stream.write(json.dumps(result,default=str)+"\n")
        if review_index:
            raise ValueError("An annotation no longer points to a matching passage")
        os.replace(temporary,path/"passages.jsonl.gz")
    finally:
        temporary.unlink(missing_ok=True)
    calendar = grid(DEVELOPMENT, LOCK)
    gates = load(Path("config/phase5a_research_v1.json"))["text"]
    holds = disjoint_count(plan_window(calendar,date.fromisoformat(r["decision_session"]),60) for r in primary)
    unique = len({r["cik"] for r in primary})
    readiness = {"validated_events": len(primary), "issuers": unique,"disjoint_holds":holds,
                 "positive": counts[1], "negative": counts[-1],
                 "passes_counts": len(primary)>=gates["minimum_dated_events"] and unique>=gates["minimum_issuers"]
                    and holds>=gates["minimum_disjoint_holds"] and min(counts[1],counts[-1])>=gates["minimum_events_per_direction"]}
    save_json(path/"candidates.json",candidates)
    result = {"selected_pairs":len(pairs),"status_counts":dict(statuses),"paired_sections":dict(sections),
              "distinct_comparable_issuers":len({r["cik"] for r in coverage if r["status"]=="compared"}),
              "compared_by_year":dict(Counter(r["decision_session"][:4] for r in coverage if r["status"]=="compared" and r["decision_session"])),
              "comparable_mda_with_path":len(matched),"comparable_mda_with_path_and_prior_monthly_core":sum(bool(r.get("matched_monthly_core")) for r in matched),
              "quantified_primary_candidates":sum("primary_candidate" in r for r in candidates),
              "quantified_secondary_candidates":sum("secondary_candidate" in r for r in candidates),
              "reviewed_quantified_observations":validated,"study_readiness":readiness,
              "review_kind":reviewed.get("review_kind"),"human_independent_reviews":0,
              "keyword_locator_counts":dict(topics),"pair_status":coverage,"historical_outcomes_read":False,"llm_api_calls":0,"cost_usd":0}
    save_json(path/"coverage.json",result)
    return result


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("inventory","annotate-pilot","capture-sample","annotate-sample"))
    args=cli.parse_args()
    settings=load_settings(Path("config/settings.yaml"))
    reports=settings.data_dir/"reports"
    root=reports/"phase6b"
    root.mkdir(exist_ok=True)
    started=perf_counter()
    policy=load(Path("config/phase5a_research_v1.json"))
    with (root/"text.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old=load(reports/"phase5a/text_readiness.json")
        initial=old["next_blinded_annotation_pilot"]
        if args.stage=="inventory":
            with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
                rows, result=inventory(settings,store,policy)
            inventory_file(root,{"summary":result,"pairs":rows})
            save_json(root/"inventory_summary.json",result)
        else:
            rows=inventory_file(root)["pairs"]
            mapping={pair_key(r):r for r in rows}
            pilot=[mapping.get(pair_key(row),row) for row in initial]
            if args.stage=="annotate-pilot":
                result=annotate(settings,root/"pilot",pilot)
            else:
                path=root/"sample"
                path.mkdir(exist_ok=True)
                selection=path/"selection.json"
                if args.stage=="capture-sample":
                    pilot_report=load(root/"pilot/coverage.json")
                    if pilot_report["status_counts"].get("compared",0)<12 or not pilot_report["reviewed_quantified_observations"]:
                        raise ValueError("Fixed pilot did not justify broader document requests")
                    if not selection.is_file():
                        sources=local_receipts(reports)
                        included_keys={pair_key(r) for r in pilot}
                        earlier=[mapping[pair_key(x)] for x in old["pair_inventory"]
                                 if x["validated_mda"] and pair_key(x) in mapping and pair_key(x) not in included_keys]
                        frozen(selection,sample_pairs(rows,pilot+earlier,sources))
                    result=capture(settings,path,load(selection))
                else:
                    result=annotate(settings,path,load(selection))
        save_json(root/(args.stage+"_metrics.json"),{"runtime_seconds":round(perf_counter()-started,3),
                  "peak_rss_bytes":peak_rss_bytes(),"cost_usd":0})
        print(json.dumps({k:v for k,v in result.items() if k not in {"pair_status","reviewed_quantified_observations"}},indent=2,default=str))


if __name__=="__main__":
    main()
