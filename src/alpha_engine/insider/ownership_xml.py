"""Parse original public ownership submissions without assigning a publication clock."""
from collections import Counter
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import re
from xml.etree import ElementTree as ET

from alpha_engine.insider.ledger import VERSION, transaction
from alpha_engine.insider.rules import classification_sql, historical_proxy, number, parse_acceptance, prior_ownership, transaction_value

ACCESSION = re.compile(r"\d{10}-\d{2}-\d{6}")
OPEN_XML = re.compile(r"<ownershipDocument(?:\s[^>]*)?>.*?</ownershipDocument>",re.S)
OWNERSHIP_FORMS = {"3","3/A","4","4/A","5","5/A"}


def date_value(raw):
    if not raw:
        return None
    if re.fullmatch(r"[0-9]{8}",raw):
        return date.fromisoformat(raw)
    iso = re.fullmatch(r"([0-9]{4}-[0-9]{2}-[0-9]{2})(?:Z|[+-](?:(?:0[0-9]|1[0-3]):[0-5][0-9]|14:00))?",raw)
    if iso:
        return date.fromisoformat(iso[1])
    raise ValueError("Invalid ownership filing date")


def child(node, path):
    return (node.findtext(path) or "").strip() or None


def truth(raw):
    return {"1":True,"true":True,"0":False,"false":False}.get((raw or "").lower())


def numeric_id(raw):
    return int(raw) if raw and raw.isdecimal() else None


def header_value(body,name):
    match = re.search(fr"(?im)(?:<{name}>|^{name}:[ \t]*)[ \t]*([^\r\n<]+)",body)
    return match.group(1).strip() if match else None


def parse_original(raw, accession):
    if not ACCESSION.fullmatch(accession):
        raise ValueError("Malformed SEC accession")
    content = raw.decode("utf-8",errors="replace")
    if (published_accession := header_value(content,"ACCESSION NUMBER")) and published_accession!=accession:
        raise ValueError("Original SEC header accession disagrees")
    match = OPEN_XML.search(content)
    if not match or re.search(r"<!DOCTYPE|<!ENTITY",content,re.I):
        raise ValueError("Expected a safe original EDGAR ownership XML document")
    root = ET.fromstring(match[0])
    form = child(root,"documentType")
    issuer_cik = numeric_id(child(root,"issuer/issuerCik"))
    filed = date_value(header_value(content,"FILED AS OF DATE") or header_value(content,"FILED-AS-OF-DATE"))
    if form not in OWNERSHIP_FORMS or not issuer_cik or not filed:
        raise ValueError("Ownership submission missing form, issuer or official filing date")
    filing = {"accession":accession,"form":form,"issuer_cik":issuer_cik,
              "issuer_name":child(root,"issuer/issuerName"),"ticker":child(root,"issuer/issuerTradingSymbol"),
              "filing_date":filed,"period_end":date_value(child(root,"periodOfReport")),
              "original_submission_date":date_value(child(root,"dateOfOriginalSubmission")),
              "acceptance_at":parse_acceptance(header_value(content,"ACCEPTANCE-DATETIME")),
              "plan_10b5_1":truth(child(root,"aff10b5One")),
              "remarks":child(root,"remarks")}
    owners = []
    for owner in root.findall("reportingOwner"):
        rel = "reportingOwnerRelationship/"
        director,officer,ten_percent = (truth(child(owner,rel+tag)) for tag in
                                       ("isDirector","isOfficer","isTenPercentOwner"))
        names = [label for label,value in (("Director",director),("Officer",officer),
                                           ("TenPercentOwner",ten_percent),("Other",truth(child(owner,rel+"isOther"))))
                 if value]
        owners.append((numeric_id(child(owner,"reportingOwnerId/rptOwnerCik")),
                      child(owner,"reportingOwnerId/rptOwnerName"),",".join(names),
                      child(owner,rel+"officerTitle"),child(owner,rel+"otherText"),director,officer,ten_percent))
    footnotes = {n.attrib["id"]:"".join(n.itertext()) for n in root.findall("footnotes/footnote")}
    txs = []
    for derivative, xpath in ((False,"nonDerivativeTable/nonDerivativeTransaction"),
                              (True,"derivativeTable/derivativeTransaction")):
        for ordinal,node in enumerate(root.findall(xpath),1):
            amounts = "transactionAmounts/"
            after = number(child(node,"postTransactionAmounts/sharesOwnedFollowingTransaction/value"))
            shares = number(child(node,amounts+"transactionShares/value"))
            price = number(child(node,amounts+"transactionPricePerShare/value"))
            direction = child(node,amounts+"transactionAcquiredDisposedCode/value")
            refs = sorted({f.attrib["id"] for f in node.findall(".//footnoteId")})
            txs.append({"derivative":derivative,"source_row":str(ordinal),"security_title":child(node,"securityTitle/value"),
                        "transaction_date":date_value(child(node,"transactionDate/value")),
                        "deemed_execution_date":date_value(child(node,"deemedExecutionDate/value")),
                        "code":child(node,"transactionCoding/transactionCode"),"direction":direction,
                        "shares":shares,"price":price,"value":transaction_value(shares,price),
                        "reported_total_value":number(child(node,amounts+"transactionTotalValue/value")),
                        "shares_after":after,"shares_before_inferred":prior_ownership(after,shares,direction),
                        "ownership":child(node,"ownershipNature/directOrIndirectOwnership/value"),
                        "nature":child(node,"ownershipNature/natureOfOwnership/value"),
                        "underlying_title":child(node,"underlyingSecurity/underlyingSecurityTitle/value"),
                        "underlying_shares":number(child(node,"underlyingSecurity/underlyingSecurityShares/value")),
                        "exercise_price":number(child(node,"conversionOrExercisePrice/value")),
                        "equity_swap":truth(child(node,"transactionCoding/equitySwapInvolved")),
                        "refs":refs,
                        "evidence":" ".join(footnotes.get(f,"") for f in refs).lower()})
    return filing, owners, footnotes, txs


def ingest_live(db, filing, owners, footnotes, txs, *, sha, path, url, seen, kind="live", recovered_at=None):
    accession = filing["accession"]
    if kind not in {"live","historical_original"} or not seen.tzinfo:
        raise ValueError("Original filing origin or retrieval clock is invalid")
    if recovered_at is not None and (kind!="live" or recovered_at.tzinfo is None or recovered_at<seen):
        raise ValueError("Document recovery must follow its first observed retrieval")
    source_id = f"{kind}:{sha}"
    existing = db.execute("""SELECT f.source_id FROM filings f JOIN sources s USING(source_id)
                              WHERE s.kind=? AND f.accession=? AND s.sha256=?""",[kind,accession,sha]).fetchone()
    if existing:
        return existing[0],False
    with transaction(db):
        db.execute("INSERT INTO sources VALUES (?,?,?,?,?,?,?,?)",
                   [source_id,kind,url,sha,seen,str(path),VERSION,'{"individual_original":true}'])
        live = kind=="live"
        db.execute("INSERT INTO filings VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   [source_id,accession,filing["form"],filing["issuer_cik"],filing["issuer_name"],filing["ticker"],
                    filing["filing_date"],filing["period_end"],filing["original_submission_date"],
                    filing["acceptance_at"],None,seen if live else None,
                    seen if live else historical_proxy(filing["filing_date"]),
                    "public_document_actually_retrieved" if live else "historical_document_retrieved_later_filing_date_proxy",
                    filing["plan_10b5_1"],filing["remarks"]])
        if recovered_at is not None:
            db.execute("INSERT INTO shadow_recovered_documents VALUES (?,?,?)",
                       [source_id,accession,recovered_at])
        if owners:
            db.executemany("INSERT INTO owners VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           [(source_id,accession,i,*owner) for i,owner in enumerate(owners,1)])
        if footnotes:
            db.executemany("INSERT INTO footnotes VALUES (?,?,?,?)",
                           [(source_id,accession,key,val) for key,val in footnotes.items()])
        for row in txs:
            flags = []
            if row["transaction_date"] is None:
                flags.append("missing_transaction_date")
            if row["value"] is None:
                flags.append("cash_value_unavailable")
            if row["ownership"]=="I":
                flags.append("indirect_ownership")
            if row["ownership"] not in {"D","I"}:
                flags.append("ownership_unresolved")
            if row["equity_swap"]:
                flags.append("equity_swap")
            cls = db.execute("SELECT "+classification_sql()+" FROM (VALUES (?,?,?,?)) AS e(code,direction,derivative,evidence)",
                             [row["code"],row["direction"],row["derivative"],row["evidence"]]).fetchone()[0]
            fingerprint = None
            if row["code"] in {"P","S"} and row["value"] is not None and row["transaction_date"]:
                fields = (filing["issuer_cik"],(row["security_title"] or "").strip().lower(),
                          row["transaction_date"],row["code"],row["direction"],row["shares"],row["price"])
                fingerprint = sha256("|".join(map(str,fields)).encode()).hexdigest()
            db.execute("""INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                       [source_id,accession,row["derivative"],row["source_row"],row["security_title"],
                        row["transaction_date"],row["deemed_execution_date"],row["code"],row["direction"],
                        row["shares"],row["price"],row["value"],row["reported_total_value"],row["shares_after"],
                        row["shares_before_inferred"],row["ownership"],row["nature"],row["underlying_title"],
                        row["underlying_shares"],row["exercise_price"],row["equity_swap"],row["refs"],cls,flags,fingerprint])
    return source_id,True


def source_comparison(db, accession, filing, owners, footnotes, txs):
    archive_filing = db.execute("""SELECT issuer_cik,form,filing_date,source_id
        FROM historical_filings WHERE accession=? ORDER BY source_id LIMIT 1""",[accession]).fetchone()
    if not archive_filing:
        raise ValueError("Original validation accession is absent from the ingested archives")
    cik,form,filed,source = archive_filing
    old = db.execute("""SELECT derivative,security_title,transaction_date,transaction_code,acquisition_disposition,
                         shares,price,shares_after,direct_indirect
                         FROM historical_transactions WHERE source_id=? AND accession=?""",[source,accession]).fetchall()
    cols = ("derivative","security_title","transaction_date","code","direction","shares","price","shares_after","ownership")
    actual = Counter(tuple(row[k] for k in cols) for row in txs)
    without_price = lambda row: (*row[:6],*row[7:])
    rounded = Counter((*row[:6],
                       row[6].quantize(Decimal("0.01"),rounding=ROUND_HALF_UP) if row[6] is not None else None,
                       *row[7:]) for row in actual.elements())
    old_ciks = {x[0] for x in db.execute("SELECT owner_cik FROM owners WHERE source_id=? AND accession=?",[source,accession]).fetchall()}
    archived_notes = dict(db.execute("SELECT footnote_id,content FROM footnotes WHERE source_id=? AND accession=?",
                                     [source,accession]).fetchall())
    return {"accession":accession,"filing_fields_match":(cik,form,filed)==(filing["issuer_cik"],filing["form"],filing["filing_date"]),
            "owners_match":old_ciks=={row[0] for row in owners},"transaction_fields_and_count_match":Counter(old)==actual,
            "transaction_rows_match_excluding_price":Counter(map(without_price,old))==Counter(map(without_price,actual.elements())),
            "original_prices_round_to_archive_cents":rounded==Counter(old),
            "archive_rows":len(old),"original_rows":len(txs),"archive_footnotes":len(archived_notes),
            "normalized_footnote_text_matches":{k:" ".join(v.split()) for k,v in archived_notes.items()}==
                                              {k:" ".join(v.split()) for k,v in footnotes.items()},
            "original_footnotes":len(footnotes),"when_accepted":filing["acceptance_at"],
            "dissemination_at":None}
