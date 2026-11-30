"""Deterministic source extraction for Form 8-K Item 1.01 commercial agreements."""
from datetime import datetime
from decimal import Decimal
from hashlib import sha256
from urllib.parse import quote
import gzip
import re

from alpha_engine.insider.ownership_xml import header_value
from alpha_engine.insider.rules import NY, parse_acceptance
from alpha_engine.insider.text_compare import FilingParser, normalize
from alpha_engine.features.earnings_pilot import FilingHTML

from .capture import FORMS, ITEM, cover_url

ITEM_HEAD=re.compile(r"^item\s*([1-9]\s*\.\s*[0-9]{1,2})(?!\d)\s*[:.\-–—]?\s*(.*)$",re.I)
ITEM_DESCRIPTION=re.compile(r"\bentry into (?:a )?material definitive agreement\b",re.I)
DOC=re.compile(r"<DOCUMENT>\s*(.*?)</DOCUMENT>",re.I|re.S)
FILENAME=re.compile(r"[A-Za-z0-9_.-]+\.(?:html?|txt)",re.I)
COMMERCIAL={
    "customer_contract":r"\b(?:customer (?:contract|agreement)|power purchase agreement|offtake agreement|definitive customer contract|(?:provide|deliver) [^.;]{0,85}(?:services|products|equipment) (?:to|for)|(?:contract|agreement) (?:to supply|to provide|to manufacture))\b",
    "supply_agreement":r"\b(?:supply agreement|supply contract|supply and purchase agreement|product purchase agreement|offtake|supply of [a-z])\b",
    "manufacturing_agreement":r"\b(?:manufacturing(?: services)? agreement|manufacturing contract|contract manufactur(?:e|ing|er)|manufacture and supply)\b",
    "distribution_agreement":r"\b(?:commercial distribution|distribution agreement|distribution partnership|distributor agreement)\b",
    "commercial_license":r"\b(?:(?:exclusive |commercial |commercialization |collaboration and )?licen[cs](?:e|ing) agreement|(?<!in )licen[cs]e and collaboration agreement|commercializ(?:e|ation) rights)\b",
}
SCREEN={
    "financing_or_equity_issuance":r"\b(?:securities purchase agreement|preferred equity purchase agreement|loan and security agreement|credit agreement|credit facility|senior (?:secured |unsecured )?notes|convertible note|indenture|at.the.market (?:offering|sales agreement)|underwriting agreement|registered direct offering|equity line|purchase of shares of|warrant purchase|private placement|sales agreement [^.;]{0,90}common stock)\b",
    "corporate_transaction_outside_scope":r"\b(?:merger agreement|agreement and plan of merger|business combination agreement|asset purchase agreement|(?:share|stock) purchase agreement|membership interest purchase agreement|tender offer|purchase and sale agreement.{0,45}(?:assets|property|interests))\b",
    "other_agreement_outside_scope":r"\b(?:employment agreement|separation agreement|retention agreement|indemnification agreement|tax receivable agreement|settlement agreement|standstill agreement|engagement letter|lease agreement|corporate guarantee agreement|patent assignment agreement)\b",
    "nonbinding":r"\b(?:non[- ]binding (?:letter of intent|memorandum of understanding|term sheet|agreement)|(?:letter of intent|memorandum of understanding|term sheet) (?:is|was) non[- ]binding|has not entered into a binding [^.;]{0,70}(?:agreement|contract))\b",
    "routine_renewal":r"\b(?:routine renewal|renewed (?:its|the|an) existing (?:agreement|contract)|extends (?:the|an) existing (?:agreement|contract))\b",
}
TERMS={
    "binding_status":r"\b(?:entered into|executed|binding|shall be effective)\b",
    "duration":r"\b(?:term of [^.]{0,45}(?:years?|months?)|[\d\w]+[- ]year (?:initial )?term|expires? on|expiration date)\b",
    "counterparty":r"\b(?:by and between|entered into.{0,100}\bwith|executed.{0,60}\bwith)\b",
    "revenue_recognition":r"\b(?:recogni[sz]\w* revenue|revenue (?:will be|is) recogni[sz]ed|performance obligation)\b",
    "new_or_replacement":r"\b(?:new (?:contract|agreement|customer)|replac(?:e|es|ement)|renew(?:s|al|ed)|amends? and restates?)\b",
    "conditional_payments":r"\b(?:milestone payments?|contingent|subject to|variable consideration|royalt(?:y|ies)|purchase orders?|optional volume)\b",
    "termination_rights":r"\b(?:right to terminate|terminat\w* for (?:cause|convenience)|may terminate|early termination)\b",
    "capital_requirements":r"\b(?:capital expenditures?|equipment investment|capital commitments?|facility build.out)\b",
    "financing_requirements":r"\b(?:requires? (?:additional )?financing|financing condition|subject to (?:the )?financing|working capital funding|dilutive financing)\b",
    "previous_disclosure":r"\b(?:previously announced|previously disclosed|as reported in|previously filed)\b",
    "minimum_volume":r"\bminimum (?:quantity|volume)\b",
}
COMMERCIAL={k:re.compile(v,re.I) for k,v in COMMERCIAL.items()}
SCREEN={k:re.compile(v,re.I) for k,v in SCREEN.items()}
TERMS={k:re.compile(v,re.I) for k,v in TERMS.items()}
MONEY=re.compile(r"(?<![\w$])(?P<currency>US\$|USD\s*\$?|\$)\s*(?P<number>\d+(?:,\d{3})*(?:\.\d+)?)(?:\s*(?P<scale>billion|million|thousand))?\b",re.I)
VALUE_CUE={
    "guaranteed_minimum":r"(?:guaranteed minimum|minimum (?:purchase|payment|volume|commitment)|at least)",
    "maximum_potential":r"(?:up to|not to exceed|maximum (?:aggregate |potential )?(?:payment|value|amount)|could reach)",
    "stated_total":r"(?:total (?:contract |agreement )?(?:value|price)|aggregate contract value|contract (?:is valued at|value))",
}
VALUE_CUE={k:re.compile(v,re.I) for k,v in VALUE_CUE.items()}
SCALE={"billion":10**9,"million":10**6,"thousand":10**3,"":1}


def checked(root,src):
    digest=src["sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}",digest):
        raise ValueError("Invalid source digest")
    with gzip.open(root/"payloads"/(digest+".gz"),"rb") as f:
        raw=f.read(4*1024**2+1)
    if len(raw)!=src["bytes"] or sha256(raw).hexdigest()!=digest:
        raise ValueError("Original source does not match its receipt")
    return raw.decode("utf-8",errors="replace")


def tag(doc,name):
    m=re.search(fr"(?im)^<{name}>\s*([^\r\n<]+)",doc)
    return m[1].strip() if m else None


def inline_symbols(html):
    found=[]
    for match in re.finditer(r"<ix:nonnumeric\b[^>]*\bname\s*=\s*['\"]dei:TradingSymbol['\"][^>]*>(.*?)</ix:nonnumeric>",html,re.I|re.S):
        name=normalize(re.sub(r"<[^>]+>","",match[1])).upper()
        if re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,14}",name):
            found.append(name)
    return sorted(set(found))


def bundle(row,root,*,prefer_earnings=False):
    """Resolve primary text and exhibits from a submitted bundle or bounded HTML fallback."""
    primary=None; exhibits=[]; header=""; native=None; acceptance=None; event_date=None
    for src in row["sources"]:
        text=checked(root,src); kind=src["kind"]
        if kind=="submission":
            header=text.split("<DOCUMENT>",1)[0]
            asserted=header_value(header,"ACCESSION NUMBER")
            form=header_value(header,"CONFORMED SUBMISSION TYPE")
            if asserted and asserted!=row["accession"] or form and form!=row["form"]:
                raise ValueError("EDGAR submission identity disagrees with the index")
            acceptance=parse_acceptance(header_value(header,"ACCEPTANCE-DATETIME"))
            event_date=header_value(header,"CONFORMED PERIOD OF REPORT")
            items=re.findall(r"(?im)^\s*ITEM INFORMATION:\s*(.+)$",header)
            if items:
                native=any(ITEM.search(i) or ITEM_DESCRIPTION.search(i) for i in items)
            folder=src["url"].rsplit("/",1)[0]+"/"
            for m in DOC.finditer(text):
                body=m[1]; doc_type=tag(body,"TYPE"); filename=tag(body,"FILENAME")
                content=re.search(r"<TEXT>(.*?)</TEXT>",body,re.I|re.S)
                if not (doc_type and filename and FILENAME.fullmatch(filename) and content):
                    continue
                doc={**src,"url":folder+quote(filename),"container_url":src["url"],"document":filename,
                     "document_type":doc_type.upper(),"text":content[1],"offset":m.start(1)+content.start(1)}
                if doc_type.upper()==row["form"] and primary is None:
                    primary=doc
                elif re.fullmatch(r"EX-(?:10|99)(?:\.\d+)?",doc_type,re.I):
                    exhibits.append(doc)
        elif kind=="filing_index":
            flat=" ".join(FilingHTML(text).text)
            match=re.search(r"\bAccepted\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})",flat,re.I)
            acceptance=datetime.fromisoformat(match[1]).replace(tzinfo=NY) if match else None
            item_position=flat.lower().find("items")
            if item_position>=0:
                native=bool(ITEM.search(flat[item_position:item_position+900]) or ITEM_DESCRIPTION.search(flat[item_position:item_position+900]))
        else:
            doc={**src,"document":src["name"],"document_type":kind,"text":text,"offset":0}
            if kind==row["form"]:
                primary=doc
            else:
                exhibits.append(doc)
    if native is None and row.get("local_metadata_items"):
        native=bool(ITEM.search(row["local_metadata_items"]))
    prefix="EX-99" if prefer_earnings else "EX-10"
    return primary,sorted(exhibits,key=lambda d:(not d["document_type"].startswith(prefix),d["document_type"],d["document"]))[:2],native,acceptance,event_date


def item_section(text):
    blocks=FilingParser(text).blocks
    heads=[]
    for j,b in enumerate(blocks):
        m=ITEM_HEAD.match(b.text)
        if m and not b.navigation_link and len(b.text)<360 and not re.search(r"\.{3,}\s*\d+$",b.text):
            key=m[1].replace(" ","")
            heads.append((j,key,m[2]))
    choices=[]
    for n,(start,key,title) in enumerate(heads):
        if key not in ("1.01","1.1"):
            continue
        finish=next((i for i,k,_ in heads[n+1:] if k!=key),len(blocks))
        body=[x for x in blocks[start+1:finish] if not x.navigation_link and len(x.text)>22]
        if len(title)>105:
            body.insert(0,blocks[start])
        if body:
            choices.append((start,body))
    if not choices:
        return []
    # Prefer the body occurrence over the linked or empty table of contents.
    return max(choices,key=lambda a:(sum(min(len(b.text),500) for b in a[1][:12]),a[0]))[1][:26]


def evidence(doc,block,identifier):
    return {"id":identifier,"url":doc["url"],"container_url":doc.get("container_url",doc["url"]),
            "sha256":doc["sha256"],"document":doc["document"],"document_type":doc["document_type"],
            "start":block.start+doc["offset"],"end":block.end+doc["offset"],"text":block.text[:2400]}


def amounts(refs):
    accepted=[]
    for ref in refs:
        text=ref["text"]
        for i,m in enumerate(MONEY.finditer(text)):
            if i>=12:
                break
            previous=re.split(r"[.;]|\$",text[max(0,m.start()-95):m.start()])[-1]
            candidates=[(hit.end(),kind) for kind,rx in VALUE_CUE.items() for hit in rx.finditer(previous)]
            kind=max(candidates)[1] if candidates else "unqualified_amount"
            scale=(m["scale"] or "").lower()
            value=Decimal(m["number"].replace(",",""))*SCALE[scale]
            suffix=text[m.end():m.end()+32]
            currency="USD" if m["currency"].upper().startswith("US") or re.match(r"\s*(?:USD|U\.S\. dollars)\b",suffix,re.I) else "dollar_currency_unspecified"
            accepted.append({"amount":str(value),"kind":kind,"currency":currency,"source":ref["id"],"verbatim":m[0]})
    unique={ (r["amount"],r["kind"],r["currency"],r["source"]):r for r in accepted}
    return list(unique.values())[:25]


def classify(text):
    block=" ".join(text)
    types=[k for k,rx in COMMERCIAL.items() if rx.search(block)]
    flags=[k for k,rx in SCREEN.items() if rx.search(block)]
    hard=[k for k in flags if k in {"nonbinding","routine_renewal"}]
    if hard:
        return "rejected",types,flags
    if flags and types:
        return "mixed_requires_review",types,flags
    if flags:
        return "rejected",types,flags
    if types:
        return "commercial_candidate",types,flags
    return "agreement_type_unknown",types,flags


def agreement_direction(refs):
    buyer, seller = [], []
    for r in refs:
        if r["document_type"] not in FORMS:
            continue
        if re.search(r"\b(?:the company (?:has )?agreed to purchase|will .*?supply the company.s (?:long-term )?(?:supply )?requirements)\b",r["text"],re.I):
            buyer.append(r['id'])
        if re.search(r'\bthe company (?:has )?agreed to (?:sell|supply|provide)\b', r['text'], re.I):
            seller.append(r['id'])
    if buyer and seller:
        return {'status':'mixed_direction_requires_review','evidence':buyer+seller}
    if buyer or seller:
        return {'status':'issuer_buys_or_procures' if buyer else 'issuer_sells_or_supplies','evidence':buyer or seller}
    return {"status":"unverified", "evidence":[]}


def analyze(row,root):
    default={"accession":row["accession"],"cik":row["cik"],"issuer":row["name"],"filing_date":row["filed"],
             "form":row["form"],"filing_url":cover_url(row["submission_url"]),"source_receipts":row["sources"],
             "sample_stratum":row["sample_stratum"],"acceptance_at":None,"first_local_observation":None,
             "item_1_01":None,"native_item_tag":None,"evidence":[],"terms":{},"amounts":[],"symbols":[]}
    if not row["sources"]:
        return {**default,"filing_status":"unevaluable","reasons":[row["status"]]}
    primary,exhibits,item_tag,acceptance,event_date=bundle(row,root)
    first=min(x["observed_at"] for x in row["sources"])
    base={**default,"acceptance_at":acceptance,"first_local_observation":first,"native_item_tag":item_tag,
          "event_date_raw":event_date,"exhibit_documents":[{k:v for k,v in e.items() if k not in {"text","offset"}} for e in exhibits]}
    if primary is None:
        return {**base,"filing_status":"unevaluable","reasons":["primary_filing_unavailable"],"item_1_01":item_tag}
    section=item_section(primary["text"])
    base["symbols"]=inline_symbols(primary["text"])
    if not section:
        if item_tag:
            return {**base,"filing_status":"unevaluable","reasons":["tagged_item_1_01_section_unparsed"],"item_1_01":True}
        return {**base,"filing_status":"rejected","reasons":["no_item_1_01"],"item_1_01":False}
    refs=[evidence(primary,b,f"S{i+1}") for i,b in enumerate(section)][:14]
    for j,doc in enumerate(exhibits,1):
        blocks=FilingParser(doc["text"]).blocks
        relevant=[b for b in blocks if not b.navigation_link and 20<len(b.text) and
                  (MONEY.search(b.text) or any(rx.search(b.text) for rx in TERMS.values()))]
        refs.extend(evidence(doc,b,f"X{j}-{i+1}") for i,b in enumerate(relevant[:6]))
    kind,types,flags=classify([b.text for b in section])
    matches={name:[r["id"] for r in refs if rx.search(r["text"])][:4] for name,rx in TERMS.items()}
    term_output={name:{"status":"explicit_text_to_confirm" if ids else "unknown","evidence":ids} for name,ids in matches.items()}
    extracted=amounts(refs)
    value_fields={name:{"status":"reported_term" if any(a["kind"]==name for a in extracted) else "unknown",
                        "evidence":[i["source"] for i in extracted if i["kind"]==name]} for name in VALUE_CUE}
    joined=" ".join(b.text for b in section)
    canonical=re.sub(r"\s+"," ",joined.casefold()).strip()
    return {**base,"filing_status":kind,"item_1_01":True,"reasons":flags or (["commercial_subtype_not_resolved"] if not types else []),
            "agreement_direction":agreement_direction(refs),
            "commercial_types":types,"terms":{**term_output,**value_fields},"amounts":extracted,"evidence":refs,
            "economic_fingerprint":sha256((str(row["cik"])+"|"+canonical).encode()).hexdigest(),
            "economic_normalized_text":canonical[:2600],"previous_disclosure_status":"explicit_reference_in_review" if matches["previous_disclosure"] else "unverified"}
