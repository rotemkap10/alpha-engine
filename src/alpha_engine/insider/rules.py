"""Conservative evidence and event-time rules shared by archives and live filings."""
from collections import defaultdict
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation, localcontext
import re
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
OPEN = r"\bopen[ -]market\b"
PRIVATE = r"\bprivat(?:e|ely)[ -](?:negotiated|purchase|transaction|agreement|sale)"
FINANCING = r"\b(?:private placement|registered direct offering|rights offering|public offering|financing transaction|subscription agreement|underwritten offering)\b"
COMPENSATION = r"\b(?:employee stock purchase plan|compensation plan|equity incentive plan|in lieu of (?:cash|salary))\b"
NEGATED_OPEN = r"\b(?:not|never|rather than|outside (?:of)?)\b.{0,28}\bopen[ -]market\b"
SENIOR = r"\b(?:chief (?:executive|financial|operating) officer|ceo|cfo|coo|president)\b"
NOT_SENIOR = r"\b(?:vice president|former|retired|assistant|division president)\b"
_TITLE_SEPARATOR = re.compile(r"\s*[,;/&]\s*|\s+and\s+", re.I)
_INACTIVE_TITLE = re.compile(r"\b(?:former|retired)\b", re.I)
_DIVISIONAL_PRESIDENT = re.compile(r"\bpresident\s+(?:of|for)\b", re.I)
_PLAN = re.compile(
    r"\b(?:automatically executed|automatic purchase|10b5[-–‐ ]1(?:\([a-z]\))?\s+(?:trading\s+)?plan"
    r"|pursuant to a pre[- ]?(?:arranged|established) trading plan"
    r"|(?:pursuant to|under) (?:an? |the )?(?:[\w -]+ )?trading plan[^.;]{0,180}\b10b5[-–‐ ]1"
    r"|trading plan[^.;]{0,150}\b(?:intended|adopted|established)\b[^.;]{0,120}\b10b5[-–‐ ]1)\b",
    re.I,
)
_PLAN_DENIAL = re.compile(r"\b(?:not|never|no)\s+(?:made\s+|executed\s+|effected\s+)?"
                          r"(?:(?:pursuant to|under)\s+)?(?:an?\s+|the\s+)?(?:Rule\s+)?$", re.I)


def trading_plan_disclosed(filing, transaction):
    """Use the filing's flag, remarks, and the footnotes linked to this transaction."""
    if filing.get("plan_10b5_1") is True:
        return True
    for source in (filing.get("remarks"), transaction.get("evidence")):
        text = " ".join((source or "").split())
        if any(not _PLAN_DENIAL.search(text[max(0, m.start()-75):m.start()]) for m in _PLAN.finditer(text)):
            return True
    return False


def senior_officer(title):
    """Qualify individual reported roles without upgrading a vice president."""
    if not title or _INACTIVE_TITLE.search(title):
        return False
    return any(re.search(SENIOR, part.lower()) and not re.search(NOT_SENIOR, part.lower())
               and not _DIVISIONAL_PRESIDENT.search(part) for part in _TITLE_SEPARATOR.split(title))


def classification_sql():
    return f"""
    CASE
      WHEN code IN ('A','F') THEN 'compensation_related'
      WHEN code IN ('M','X','C','O') THEN 'option_exercise_or_conversion'
      WHEN code='G' THEN 'gift'
      WHEN derivative OR code NOT IN ('P','S') OR code IS NULL THEN 'other_unsupported'
      WHEN code='P' AND direction IS DISTINCT FROM 'A' THEN 'ambiguous_purchase'
      WHEN code='S' AND direction IS DISTINCT FROM 'D' THEN 'other_unsupported'
      WHEN regexp_matches(evidence,'{FINANCING}') AND regexp_matches(evidence,'{OPEN}') THEN 'ambiguous_purchase'
      WHEN regexp_matches(evidence,'{FINANCING}') THEN 'financing_related'
      WHEN regexp_matches(evidence,'{COMPENSATION}') AND regexp_matches(evidence,'{OPEN}') THEN 'ambiguous_purchase'
      WHEN regexp_matches(evidence,'{COMPENSATION}') THEN 'compensation_related'
      WHEN regexp_matches(evidence,'{PRIVATE}') AND regexp_matches(evidence,'{OPEN}') THEN 'ambiguous_purchase'
      WHEN regexp_matches(evidence,'{PRIVATE}') THEN 'private_purchase'
      WHEN regexp_matches(evidence,'{OPEN}') AND NOT regexp_matches(evidence,'{NEGATED_OPEN}')
        THEN CASE WHEN code='P' THEN 'verified_open_market_purchase' ELSE 'verified_open_market_sale' END
      WHEN code='P' THEN 'ambiguous_purchase'
      ELSE 'other_unsupported'
    END
    """


def number(value):
    if value in (None, ""):
        return None
    try:
        parsed = Decimal(str(value))
    except InvalidOperation:
        return None
    return parsed if parsed.is_finite() else None


def transaction_value(shares, price):
    shares, price = number(shares), number(price)
    if shares is None or price is None or shares<=0 or price<=0:
        return None
    with localcontext() as context:
        context.prec = 60
        return (shares*price).quantize(Decimal("0.00000001"))


def prior_ownership(after, shares, direction):
    after, shares = number(after), number(shares)
    if after is None or shares is None or after<0 or shares<0 or direction not in {"A","D"}:
        return None
    result = after-shares if direction=="A" else after+shares
    return result if result>=0 else None


def historical_proxy(filed):
    return datetime.combine(filed+timedelta(days=1),time.min,NY).astimezone(UTC)


def parse_acceptance(value):
    if not value:
        return None
    return datetime.strptime(value,"%Y%m%d%H%M%S").replace(tzinfo=NY).astimezone(UTC)


def behavior(target_year, records, *, archive_years_complete):
    """Label an owner/issuer from information known before January 1 of the event year."""
    required = set(range(target_year-3,target_year))
    if not required<=set(archive_years_complete):
        return "insufficient_history"
    cutoff = datetime(target_year,1,1,tzinfo=NY)
    months = defaultdict(set)
    ambiguous = False
    for row in records:
        if row["date"].year not in required or row["available_at"]>=cutoff:
            continue
        if row.get("ambiguous"):
            ambiguous = True
        else:
            months[row["date"].year].add(row["date"].month)
    if ambiguous:
        return "ambiguous"
    if set(months)!=required:
        return "insufficient_history"
    return "routine" if set.intersection(*months.values()) else "opportunistic"


def affiliate_key(ciks):
    return tuple(sorted(set(cik for cik in ciks if cik is not None)))


def duplicate_fingerprint(issuer, title, day, code, direction, shares, price):
    return (issuer, (title or "").strip().lower(), day, code, direction, number(shares), number(price))


def amendment_status(original_rows, amendment_rows):
    pairs = amendment_pairs(original_rows,amendment_rows)
    if pairs is None:
        return "ambiguous_amendment"
    return "single_line_correction" if len(original_rows)==len(amendment_rows)==1 else "unique_line_correction"


def amendment_pairs(original_rows, amendment_rows):
    """Match correction lines only within a separately verified original filing."""
    if not original_rows or not amendment_rows:
        return None
    needed = 4 if len(original_rows)==len(amendment_rows)==1 else 5
    fields = ("date","shares","price","direction","code","ownership")
    pairs, used = [],set()
    for right, replacement in enumerate(amendment_rows):
        hits = []
        for left, original in enumerate(original_rows):
            if (not original["title"] or not replacement["title"]
                    or original["title"].strip().casefold()!=replacement["title"].strip().casefold()
                    or original["derivative"]!=replacement["derivative"]):
                continue
            score = sum(original.get(field) is not None and original[field]==replacement.get(field) for field in fields)
            if score>=needed:
                hits.append((score,left))
        if not hits:
            return None
        maximum = max(score for score,_ in hits)
        latest = [left for score,left in hits if score==maximum]
        if len(latest)!=1 or latest[0] in used:
            return None
        used.add(latest[0])
        pairs.append((latest[0],right))
    return pairs


def eligible_at(row, cutoff):
    return row["available_at"]<cutoff


def combine_purchases(rows, length, required_owners, lower_value, *, by_owner=False):
    """Aggregate at each decision, dropping evidence invalidated before that decision."""
    dated = defaultdict(list)
    for row in rows:
        issuer_key = (row["security_id"],row["owner"]) if by_owner else (row["security_id"],)
        dated[issuer_key,row["session_index"]].append(row)
    by_issue = defaultdict(list)
    signals = []
    for (issuer_key, session), group in sorted(dated.items()):
        cutoff = group[0].get("decision_cutoff")
        window = [r for r in by_issue[issuer_key] if r["session_index"]>=session-length+1
                  and (not r.get("expires_at") or cutoff is None or r["expires_at"]>cutoff)]+group
        by_issue[issuer_key] = window
        owners = {r["owner"] for r in window}
        amount = sum((r["value"] for r in window), Decimal(0))
        if len(owners)>=required_owners and amount>=lower_value:
            signals.append({"security_id":issuer_key[0],"session_index":session,"owners":len(owners),"value":amount,
                            "member_rows":window.copy()})
    return signals
