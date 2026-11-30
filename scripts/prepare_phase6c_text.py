"""Prepare a blinded local SEC review packet and estimate outcome-free targeting yield."""
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import csv
import gzip
import json
import re

import pyarrow as pa

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.phase6b_text import local_receipts,read_body
from alpha_engine.features.research_benchmark import disjoint_count
from alpha_engine.features.research_universe import DEVELOPMENT, LOCK, grid
from alpha_engine.features.return_labels import plan_window
from alpha_engine.insider.operations import publish
from alpha_engine.insider.text_compare import extract

TERMS={
    "backlog":r"\bbacklog\b",
    "booked_orders":r"\b(?:booked orders|order bookings|bookings|orders received)\b",
    "order_intake":r"\b(?:order intake|orders taken|order book|new orders)\b",
    "book_to_bill":r"\bbook[\s\-–]+to[\s\-–]+bill\b",
}
TERMS={k:re.compile(r,re.I) for k,r in TERMS.items()}
QUANTITY=re.compile(r"(?:\d\s*(?:%|percent|million|billion|units?\b|times\b)|\$\s*\d|\b\d\.\d{1,3}\b)",re.I)
LOCATOR=r"(?:backlog|order(?:book|intake|receipt|sreceived|sbooked|bookings)|booktobill|bookedorders|netnewbookings)"
RUBRIC="""Review the two original filings using the evidence blocks and source citations. Case order and prior judgments are concealed. Do not consult market prices or returns. The metric is quantified year-over-year change in comparable operating unit demand, booked orders or backlog in inserted or replaced MD&A. Record the same issuer, form and fiscal slot. Identify comparable business or segment scope, exact periods, the metric definition, direction, value, currency or count unit, percentage if supported, and affected accession and location. Backlog levels may be differenced only when both fiscal periods and bases are comparable. Findings about projected revenue, forecasts, narrative-only demand, FX or acquisition scope changes, and sequential comparisons require separate dispositions. An absent disclosure or unresolved comparison stays unknown. Mark conflicting directions at issuer level and preserve component outcomes. Use the prior original to check the reported comparable amount where the source permits it. Book-to-bill is a discovery locator and gives no primary direction by itself.\n\nFor each case answer: (1) Does an eligible comparable disclosed metric exist? (2) Which reporting scope and period support it? (3) Is it a reported fact, forecast or interpretation? (4) Which exact amount and direction are supported? (5) Is scope comparability affected by FX, acquisitions or changed definitions? (6) Were any eligible disclosures omitted from the packet? (7) What is your confidence and why? Use `eligible_up`, `eligible_down`, `conflicting`, `no_eligible_disclosure`, or `unresolved`. Complete the review before comparing with the first coding. The packet contains no independent review scores."""


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def loader(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return [json.loads(line) for line in f]


def signal_blocks(document):
    _, sections=document
    md=sections["md_and_a"]
    for b in md.get("blocks",[]):
        families=[k for k,p in TERMS.items() if p.search(b.text)]
        if families and QUANTITY.search(b.text):
            yield b,families


def select_exclusions(pairs, verified):
    old=("0000886346-22-000018","0001057352-21-000082","0000046765-21-000030")
    chosen={x["later_accession"]:x for x in pairs if x["later_accession"] in old}
    ordinary=defaultdict(list)
    for row in pairs:
        a=row["later_accession"]
        if a in chosen or a in verified or row["status"]!="compared" or not row["market"]["market_path_supported"]:
            continue
        loc=any("demand_orders_backlog" in p["topics"] for p in row.get("passages",[]))
        yr=row["market"]["decision_session"][:4]
        ordinary[yr,loc].append(row)
    for group in ordinary.values():
        row=min(group,key=lambda x:sha256(("phase6c-exclusions:"+x["later_accession"]).encode()).digest())
        chosen[row["later_accession"]]=row
    return chosen


def reviewer(output,pairs, archive, main):
    verified={x["accession"] for x in main["reviewed_quantified_observations"] if x.get("primary_direction") in {-1,1}}
    chosen={x["later_accession"]:x for x in pairs if x["later_accession"] in verified}
    chosen.update(select_exclusions(pairs,verified))
    key,pack=[],[]
    for acc,row in chosen.items():
        case="R-"+sha256(("phase6c-blind-v1:"+acc).encode()).hexdigest()[:8]
        expected=next(("eligible_up" if r["primary_direction"]==1 else "eligible_down" for r in main["reviewed_quantified_observations"]
                       if r["accession"]==acc and "primary_direction" in r),"review_negative_or_uncertain")
        key.append({"case":case,"later_accession":acc,"prior_coding":expected})
        parts=[f"## {case}\n"]
        for label, receipt in zip(("Earlier original","Later original"),row["sources"],strict=True):
            ref=receipt["accession"]
            raw=read_body(archive,receipt)
            doc=extract(raw.decode("utf8",errors="replace"),receipt["form"])
            md=doc[1]["md_and_a"]
            passages={tuple(p["block_characters"]) for p in row.get("passages",[]) if p.get("source_review",{}).get("primary_direction") in {-1,1}}
            prior={tuple(p["source_review"]["observation"]["earlier_source_characters"]) for p in row.get("passages",[])
                   if p.get("source_review",{}).get("primary_direction") in {-1,1}}
            needed=prior if label.startswith("Earlier") else passages
            candidates={ (b.start,b.end):b for b,_ in signal_blocks(doc)}
            selected=[b for b in md.get("blocks",[]) if (b.start,b.end) in needed]
            selected.extend(b for pos,b in sorted(candidates.items()) if pos not in needed and len(selected)<5)
            parts.append(f"**{label}** · {receipt['form']} {receipt['fiscal_slot']} · period end {receipt['period_end']} · filed {receipt['filed_date']}\n\n"
                         f"Accession `{ref}` · SEC original SHA-256 `{receipt['payload_sha256']}` · [SEC original]({receipt['document_url']})\n")
            if not selected:
                parts.append("The bounded locator returned no quoted block. Check the original MD&A for omissions.\n")
            for b in sorted(selected,key=lambda x:x.start):
                parts.append(f"Decoded HTML characters {b.start}–{b.end}, visible text\n\n> {b.text}\n")
            if needed and not needed <= {(b.start,b.end) for b in selected}:
                raise ValueError("Accepted case evidence failed source reconstruction")
        pack.append((case,"\n".join(parts)))
    package=output/"review_packet"
    package.mkdir(exist_ok=True)
    doc="# Blinded SEC disclosure review\n\n"+RUBRIC+"\n\n"+"\n\n".join(section for _,section in sorted(pack))+"\n"
    publish(package/"REVIEW.md",doc)
    with (package/"responses.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow(("case","reviewer_code","disposition","metric_definition","earlier_period","later_period","earlier_value","later_value",
                      "currency_or_unit","percent_change","same_scope","actual_or_forecast","source_locator","confidence","notes"))
        out.writerows((case,*([""]*14)) for case,_ in sorted(pack))
    publish(output/"review_internal_key.json",json.dumps(sorted(key,key=lambda x:x["case"]),indent=2)+"\n")
    return {"cases":len(pack),"prior_directional_cases":len(verified),"independent_results":0}


def archive_locators(settings, allowed):
    """Stream one already-retained period for issuer extension tag locators."""
    archive=settings.data_dir/"raw/phase5d_sec_notes/2021q3_notes.zip"
    pattern=re.compile(LOCATOR.encode(),re.I)
    found=defaultdict(set)
    with ZipFile(archive) as z, z.open("num.tsv") as member:
        header=member.readline().split(b"\t")
        if header[:7]!=[b"adsh",b"tag",b"version",b"ddate",b"qtrs",b"uom",b"dimh"]:
            raise ValueError("Unexpected SEC Notes numeric header")
        by_acc={a.encode():row for a,row in allowed.items()}
        for line in member:
            accession=line.split(b"\t",1)[0]
            if accession not in by_acc:
                continue
            bits=line.split(b"\t",9)
            if len(bits)>9 and bits[8] and pattern.search(bits[1]):
                found[accession.decode()].add((bits[1].decode(),bits[5].decode(),bits[3].decode(),bits[4].decode()))
    return {name:[{"tag":k,"unit":u,"fact_period_end_raw":d,"quarter_span_raw":q} for k,u,d,q in sorted(tags)]
            for name,tags in sorted(found.items())}


def target(settings,store,inventory,receipts):
    cal=grid(DEVELOPMENT,LOCK)
    allowed={r["accession"]:r for r in inventory if r["market_path_supported"]}
    keys=[]
    row_keys={}
    for r in allowed.values():
        keys.extend(({"later":r["accession"],"cik":r["cik"],"accession":r["accession"],"side":1},
                     {"later":r["accession"],"cik":r["cik"],"accession":r["preceding_accession"],"side":0}))
    store.db.register("phase6c_pair_ids",pa.Table.from_pylist(keys))
    try:
        tags=store.query("""
          WITH candidates AS (
            SELECT DISTINCT k.later,k.cik,k.side,x.taxonomy,x.concept,x.unit
            FROM phase6c_pair_ids k JOIN filings f ON f.cik=k.cik AND f.accession=k.accession AND f.provider='sec'
            JOIN fundamental_facts x ON x.cik=k.cik AND x.accession=k.accession AND x.period_end=f.period_end
              AND x.form IN ('10-K','10-Q') AND x.value_raw IS NOT NULL AND x.provider='sec'
            WHERE f.filed_date<? AND regexp_matches(lower(regexp_replace(x.concept,'[^a-zA-Z0-9]','','g')),?)
          )
          SELECT later,cik,taxonomy,concept,unit,count(DISTINCT side) AS matched_sides
          FROM candidates GROUP BY ALL ORDER BY cik,later,concept
        """,[LOCK,LOCATOR])
    finally:
        store.db.unregister("phase6c_pair_ids")
    # The Company Facts mirror may exclude issuer-extension tags and prose. Count
    # all local full originals separately, without treating locator hits as labels.
    bounds=defaultdict(set)
    archive=settings.data_dir/"raw/phase4d_text"
    count=Counter()
    by_family=defaultdict(set)
    for acc,receipt in sorted(receipts.items()):
        if not ("2020-01-01"<=receipt["filed_date"]<"2023-01-01"):
            continue
        raw=read_body(archive,receipt)
        parsed=extract(raw.decode("utf8",errors="replace"),receipt["form"])
        for _, families in signal_blocks(parsed):
            for family in families:
                bounds[(receipt["cik"],family)].add(acc)
                by_family[family].add(receipt["cik"])
        count["originals_scanned"]+=1
    repeats={cik for (cik,_),accs in bounds.items() if len(accs)>=2}
    repeated_pairs=[r for r in allowed.values() if r["cik"] in repeats]
    tag_pairs=sorted({r["later"] for r in tags if r["matched_sides"]==2})
    custom=archive_locators(settings,allowed)
    custom_ciks={allowed[a]["cik"] for a in custom}
    selected={r["accession"]:r for r in repeated_pairs}
    selected.update({a:allowed[a] for a in tag_pairs})
    selected.update({a:r for a,r in allowed.items() if r["cik"] in custom_ciks})
    issuers={r["cik"] for r in selected.values()}
    def holds(rows):
        return disjoint_count(plan_window(cal,date.fromisoformat(r["decision_session"]),60) for r in rows)
    return {"local_originals_scanned":count["originals_scanned"],"locator_issuers_by_family":{k:len(v) for k,v in by_family.items()},
            "repeat_locator_issuers":len(repeats),"repeat_locator_path_candidates":len(repeated_pairs),
            "matching_xbrl_tag_pairs":len(tag_pairs),"one_or_two_sided_tag_pairs":len({r["later"] for r in tags}),
            "local_notes_quarter":"2021q3", "local_notes_accession_locators":len(custom),
            "local_notes_candidate_issuers":len(custom_ciks),"local_notes_tag_evidence":custom,
            "conditional_candidate_upper_bound":len(selected),"conditional_candidate_issuers":len(issuers),
            "conditional_disjoint_holds":holds(selected.values()),"minimum_absolute_yield_for_160":160/len(selected) if selected else None,
            "minimum_yield_in_each_direction":30/len(selected) if selected else None,
            "matched_tag_evidence":tags,"repeated_locators":[{"cik":k[0],"metric":k[1],"accessions":sorted(v)}
                  for k,v in sorted(bounds.items()) if len(v)>=2],"historical_outcomes_read":False}


def main():
    started=perf_counter()
    settings=load_settings(Path("config/settings.yaml"))
    reports=settings.data_dir/"reports"
    prior=reports/"phase6b"
    output=reports/"phase6c/text"
    output.mkdir(exist_ok=True,parents=True)
    source=prior/"sample/passages.jsonl.gz"
    rows=loader(source)
    main=json.loads((prior/"sample/coverage.json").read_text())
    review=reviewer(output,rows,settings.data_dir/"raw/phase4d_text",main)
    with gzip.open(prior/"inventory.json.gz","rt") as f:
        inventory=json.load(f)["pairs"]
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        data=target(settings,store,inventory,local_receipts(reports))
    data.update(review=review,source_passages_sha256=digest(source),runtime_seconds=round(perf_counter()-started,3),peak_rss_bytes=peak_rss_bytes(),cost_usd=0)
    publish(output/"targeting.json",json.dumps(data,default=str,indent=2)+"\n")
    print(json.dumps({k:v for k,v in data.items() if k not in {"matched_tag_evidence","repeated_locators","local_notes_tag_evidence"}},indent=2))


if __name__=="__main__":
    main()
