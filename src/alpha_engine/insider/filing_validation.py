"""Validate bounded text evidence and extract dated cover claims without continuity inference."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import re

from alpha_engine.insider.prospective_market import CoverPage
from alpha_engine.insider.text_pilot import read_body


def cover_claims(html,receipt):
    parser = CoverPage()
    parser.feed(html)
    fields = {k:" ".join("".join(v).split()) for k,v in parser.fields.items()}
    ciks = {v.lstrip("0") for (k,_),v in fields.items()
            if k=="dei:entitycentralindexkey" and v.isdigit()}
    if ciks!={str(receipt["cik"])}:
        return []
    claims=[]
    for (name,ctx),title in fields.items():
        if name!="dei:security12btitle" or not re.search(r"\bcommon (stock|shares?)\b",title,re.I):
            continue
        ticker=fields.get(("dei:tradingsymbol",ctx))
        market=fields.get(("dei:securityexchangename",ctx))
        if not ticker or not market or not re.fullmatch(r"[A-Z0-9.\-]{1,15}",ticker):
            continue
        claims.append({"issuer_cik":receipt["cik"],"ticker":ticker,"issue_title":title,
                       "exchange_as_filed":market,"document_date":receipt["filed_date"],
                       "form":receipt["form"],"accession":receipt["accession"],"source_url":receipt["document_url"],
                       "source_sha256":receipt["payload_sha256"],"context_ref":ctx,
                       "actual_local_retrieval":receipt["retrieved_at"],
                       "evidence_scope":"dated_issuer_cover_point","continuous_membership_verified":False})
    return claims


def audit(settings,output,comparison_path=None):
    folder=output
    raw=settings.data_dir/"raw/phase4d_text"
    sources=json.loads((folder/"text_sources.json").read_bytes())
    result=json.loads((comparison_path or folder/"text_comparisons.json").read_bytes())
    checked_pairs={"apple_annual","apple_second_quarter","ibm_first_quarter","kai_annual","matx_annual","msft_annual"}
    corpus={}
    cover=[]
    for acc,receipt in sources["sources"].items():
        if receipt["status"]!="observed":
            continue
        html=read_body(raw,receipt).decode("utf-8",errors="replace")
        cover+=cover_claims(html,receipt)
        corpus[acc]=len(html)
    # Scoped anchor checks from official form structure. Require observed spans
    # to land within the correct original, with the page peer following the body.
    checks=[]
    shape=Counter()
    for row in result["comparisons"]:
        shape[row["status"]]+=1
        if row["status"]!="compared":
            continue
        for i,e in enumerate(row["sources"]):
            begin,end=e["heading"],e["next_heading"]
            if not (0<=begin["start"]<end["start"]<=corpus[e["accession"]]):
                raise ValueError("Invalid original section boundary")
            spans=[x for edit in row["edited_source_character_spans"]
                   for x in edit["earlier" if i==0 else "later"]]
            if any(not begin["start"]<=a<b<=end["start"] for a,b in spans):
                raise ValueError("Edited text evidence exceeds the cited section")
            if row["name"] in checked_pairs:
                expected = "1a" if row["section"]=="risk_factors" else "7" if e["form"]=="10-K" else "2"
                item=re.match(r"item\s+(\d+[a-z]?)",begin["text"],re.I)
                next_item=re.match(r"item\s+(\d+[a-z]?)",end["text"],re.I)
                allowed={"1a":{"1b","1c","2"},"7":{"7a","8"},"2":{"3","4"}}[expected]
                checks.append({"accession":e["accession"],"pair":row["name"],"section":row["section"],
                               "heading":begin["text"],"peer":end["text"],
                               "matches_form_structure":bool(item and item[1].lower()==expected and
                                                              next_item and next_item[1].lower() in allowed)})
    return {"observed_originals":len(corpus),"comparison_dispositions":dict(shape),
            "fiscal_document_tags_matched":sum(r.get("verified_fiscal_tags_match",False) for r in result["filings"].values()),
            "form_boundary_checks":checks,"matching_form_boundaries":sum(r["matches_form_structure"] for r in checks),
            "dated_cover_claims":cover,"documented_issuers":len({c["issuer_cik"] for c in cover}),
            "matches_do_not_promote_historical_intervals":True,"estimated_population_accuracy":None,
            "source_plan_sha256":sources["plan_sha256"],"evidence_file_sha256":sha256(
                (comparison_path or folder/"text_comparisons.json").read_bytes()).hexdigest()}
