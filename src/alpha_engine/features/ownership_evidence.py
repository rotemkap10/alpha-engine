"""SEC filing readback and dated evidence for the 13F feasibility pilot."""
from collections import Counter, defaultdict
from datetime import date, datetime
from hashlib import sha256
from zoneinfo import ZoneInfo
from xml.etree import ElementTree
import re

import duckdb

from alpha_engine.features.ownership_archive import value_scale

NY = ZoneInfo("America/New_York")
ARMS = ("equal_weight", "momentum", "breadth_change", "combined_momentum_breadth")


def control_cases(partition, seed, per_type):
    db=duckdb.connect(config={"threads":1})
    with db:
        rows=db.execute("""SELECT accession, manager_cik, submission_type, amendment_type, report_type,
                                  summary_entries, report_period, filed_on, manager_name
                           FROM read_parquet(?)""",[str(partition/"filings.parquet")]).fetchall()
    cases=defaultdict(list)
    for a,cik,form,amend,report_type,entries,period,filed,name in rows:
        if entries is not None and not 1<=entries<=1000:
            continue
        if form.startswith("13F-NT"):
            kind="notice"
        elif form.endswith("/A"):
            kind="additions" if amend=="NEW HOLDINGS" else "restatement" if amend=="RESTATEMENT" else None
        elif report_type=="13F COMBINATION REPORT":
            kind="combination"
        else:
            kind="holdings" if form=="13F-HR" and report_type=="13F HOLDINGS REPORT" and entries else None
        if kind is None:
            continue
        url=f"https://www.sec.gov/Archives/edgar/data/{cik}/{a}.txt"
        cases[kind].append({"accession":a,"manager_cik":cik,"category":kind,"source_url":url,
                            "report_period":period,"filed_on":filed,"summary_entries":entries,"manager":name})
    return [v for kind,entries in sorted(cases.items()) for v in
            sorted(entries,key=lambda r:sha256(f"{seed}:{r['accession']}".encode()).digest())[:per_type]]


def parse_original(body):
    stamp=re.search(rb"<ACCEPTANCE-DATETIME>(\d{14})",body)
    clock=datetime.strptime(stamp[1].decode(),"%Y%m%d%H%M%S").replace(tzinfo=NY) if stamp else None
    roots=[]
    for xml in re.findall(rb"<XML>\s*(.*?)\s*</XML>",body,re.S|re.I):
        root=ElementTree.fromstring(xml)
        for node in root.iter():
            node.tag=node.tag.rsplit("}",1)[-1]
        roots.append(root)
    cover=next((e for e in roots if e.tag=="edgarSubmission"),None)
    tables=[e for e in roots if e.tag=="informationTable"]
    return clock,cover,tables


def canonical_holding(values):
    def clean(x):
        return " ".join((x or "").split()).upper()
    return tuple(clean(v) if isinstance(v,str) or v is None else v for v in values)


def _text(node, path):
    return node.findtext(path) if node is not None else None


def original_holding(node):
    nums=lambda tag: int(node.findtext(tag) or 0)
    return canonical_holding((_text(node,"nameOfIssuer"),_text(node,"titleOfClass"),_text(node,"cusip"),
                              nums("value"),nums("shrsOrPrnAmt/sshPrnamt"),_text(node,"shrsOrPrnAmt/sshPrnamtType"),
                              _text(node,"putCall"),_text(node,"investmentDiscretion"),_text(node,"otherManager"),
                              nums("votingAuthority/Sole"),nums("votingAuthority/Shared"),nums("votingAuthority/None")))


def reconcile_original(partition, case, body, reference_clock):
    clock,cover,tables=parse_original(body)
    if cover is None:
        return {"matched":False,"reason":"missing_original_xml_cover","clock":clock}
    source_rows=Counter(original_holding(node) for table in tables for node in table.findall("infoTable"))
    with duckdb.connect(config={"threads":1}) as db:
        bulk_rows=Counter(canonical_holding(row) for row in db.execute("""
            SELECT issuer_name,security_class,cusip,reported_value,reported_amount,amount_type,put_call,discretion,
                   other_manager_sequence,voting_sole,voting_shared,voting_none
            FROM read_parquet(?) WHERE accession=?
        """,[str(partition/"holdings.parquet"),case["accession"]]).fetchall())
        bulk_cover=db.execute("""SELECT submission_type,manager_number,amendment_type,report_type,summary_entries,
                    summary_value,report_period,usd_value_multiplier,confidential_omitted FROM read_parquet(?)
                    WHERE accession=?""",[str(partition/"filings.parquet"),case["accession"]]).fetchone()
    form,number,amend,report,entries,total,period,scale,confidential=bulk_cover
    form_type=_text(cover,"headerData/submissionType")
    report_period=_text(cover,"formData/coverPage/reportCalendarOrQuarter")
    source_date=None
    if report_period:
        source_date=datetime.strptime(report_period,"%m-%d-%Y").date()
    source_total=_text(cover,"formData/summaryPage/tableValueTotal")
    source_entry=_text(cover,"formData/summaryPage/tableEntryTotal")
    checks={"submission_type":form==form_type,"reported_period":period==source_date,
            "report_type":report==_text(cover,"formData/coverPage/reportType"),
            "amendment_type":amend==_text(cover,"formData/coverPage/amendmentInfo/amendmentType"),
            "manager_number":number==_text(cover,"formData/coverPage/form13FFileNumber"),
            "summary_entry_count":entries==(int(source_entry) if source_entry is not None else None),
            "summary_value":total==(int(source_total) if source_total is not None else None),
            "all_holdings":bulk_rows==source_rows,
            "unit_convention":scale==value_scale(case["filed_on"]),
            "sec_acceptance_available":clock is not None}
    return {"matched":all(checks.values()),"checks":checks,"clock":clock,
            "acceptance_matches_submissions":clock is not None and clock==reference_clock,
            "reference_clock":reference_clock,"bulk_rows":sum(bulk_rows.values()),"original_rows":sum(source_rows.values()),
            "matched_rows":sum((bulk_rows&source_rows).values()),"reported_value_multiplier":scale,
            "confidential_flag":confidential}


def cusip_valid(text):
    if not text or not re.fullmatch(r"[0-9A-Z*@#]{8}[0-9]",text):
        return False
    def numeral(character):
        if character.isdigit():
            return int(character)
        return {"*":36,"@":37,"#":38}.get(character,ord(character)-55)
    twice=[numeral(x)*(1+i%2) for i,x in enumerate(text[:8])]
    return (sum(v//10+v%10 for v in twice)+int(text[-1]))%10==0


def normalized_company(name):
    if not name:
        return ""
    terms=re.findall(r"[A-Z0-9]+",name.upper().replace("&"," AND "))
    while terms and terms[-1] in {"INC","INCORPORATED","CORP","CORPORATION","LTD","LIMITED","PLC",
                                  "CO","COMPANY","DE","NEW"}:
        terms.pop()
    return "".join(terms)


def sec_common_class(description):
    text=" ".join(re.findall(r"[A-Z0-9]+",(description or "").upper()))
    match=re.fullmatch(r"(?:COM(?:MON)?(?: STOCK)? )?CL(?:ASS)? ([A-Z])(?: COM(?:MON)?(?: STOCK)?)?",text)
    if match:
        return "class_"+match[1]
    if text in {"COM","COMMON","COM STK","COMMON STOCK","COMMON SHARES","COM NEW"}:
        return "unqualified_common"
    return None


def parse_official_list(layout):
    """Parse historical SEC PDF layout only when one code and separated columns are explicit."""
    result=defaultdict(set)
    for raw in layout.splitlines():
        match=re.match(r"^\s*([A-Z0-9*@#]{6})\s*([A-Z0-9*@#]{2})\s*([0-9])(?:\s*\*)?\s+(.+?)\s*$",raw)
        if not match:
            continue
        cusip="".join(match.groups()[:3])
        if not cusip_valid(cusip):
            continue
        cells=re.split(r"\s{2,}",match[4])
        if len(cells)<2 or any(c.strip().upper() in {"DELETED","D","*D*"} for c in cells[2:]):
            continue
        if (kind:=sec_common_class(cells[1])) and (issuer:=normalized_company(cells[0])):
            result[cusip].add((issuer,kind))
    return result


def dated_name(metadata, as_of):
    """Names are candidate generators only, including the current-name fallback."""
    former=[]
    for old in metadata.get("former",[]):
        start,end=old.get("from"),old.get("to")
        if start and end and date.fromisoformat(start[:10])<=as_of<=date.fromisoformat(end[:10]):
            former.append(old.get("name"))
    return [(n,"SEC_former_name_at_date") for n in former] or [(metadata.get("name"),"SEC_current_name_candidate")]


def reconcile_identity_original(body, claim, observation):
    header=body.split(b"</SEC-HEADER>",1)[0]
    subject=header.split(b"SUBJECT COMPANY:",1)
    cik_match=re.search(rb"CENTRAL INDEX KEY:\s*(\d+)",subject[1]) if len(subject)>1 else None
    acceptance=re.search(rb"<ACCEPTANCE-DATETIME>(\d{14})",header)
    accepted=datetime.strptime(acceptance[1].decode(),"%Y%m%d%H%M%S").replace(tzinfo=NY) if acceptance else None
    text=body.decode("latin-1")
    text=re.sub("<[^>]*>"," ",text)
    text=" ".join(text.replace("&nbsp;"," ").split()).upper()
    checks={"subject_cik":bool(cik_match and int(cik_match[1])==claim["issuer_cik"]),
            "share_class":bool(re.search(r"\bCOMMON STOCK\b",text)),
            "cusip":bool(re.search(rf"\b{re.escape(claim['cusip'])}\b",text)),
            "event_period":observation["event_token"].upper() in text,
            "issuer":claim["issuer"] in text,"acceptance":accepted is not None}
    return {"passed":all(checks.values()),"checks":checks,"acceptance_at":accepted}


def explicit_event_date(cover, dates):
    """Check the explicitly declared quarter-end or final trading day on a 13D/G cover."""
    location=re.search(r"DATE OF EVENT(?: WHICH REQUIRES FILING OF THIS STATEMENT)?",cover,re.I)
    if not location:
        return False
    sample=cover[max(0,location.start()-100):location.end()+60].upper()
    for event in dates:
        month=event.strftime("%B").upper()
        spellings=(rf"{month}\s+0?{event.day},?\s*{event.year}",
                   rf"0?{event.month}[/.-]0?{event.day}[/.-]{event.year}",event.isoformat())
        if any(re.search(rf"(?<!\w){form}(?!\d)",sample) for form in spellings):
            return True
    return False
