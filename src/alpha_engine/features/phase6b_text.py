"""Bounded SEC pair preparation and reproducible passage evidence, without return access."""
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from decimal import Decimal
import re

import pyarrow.parquet as pq

from alpha_engine.features.phase6a_inputs import cited_universe
from alpha_engine.features.research_benchmark import disjoint_count, request_for
from alpha_engine.features.research_universe import BENCHMARKS, DEVELOPMENT, LOCK, grid, hold_presence, load, market_presence
from alpha_engine.features.return_labels import path_reasons, plan_window
from alpha_engine.features.text_readiness import date_bridge, potential_pairs
from alpha_engine.insider.prospective_market import CoverPage
from alpha_engine.insider.text_compare import compare, extract, valid_pair
from alpha_engine.insider.text_pilot import read_body

VERSION = "phase6b.sec-business-change.v1"
NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
PRIMARY = r"(?:unit demand|(?:customer )?demand|booked orders|orders (?:received|booked)|(?:order )?backlog)"
BASIS = re.compile(r"\b(?:year.over.year|compared (?:with|to) (?:the )?(?:same |comparable |corresponding )?(?:period|quarter|year|\d{4})(?: in| of)? (?:the )?(?:prior|previous|last|\d{4})|(?:from|over|versus) (?:the )?(?:prior|previous|same|comparable|last)[ -](?:year|quarter|period))\b", re.I)
SCOPE = re.compile(r"\b(?:acquisitions?|divestitures?|reclassif(?:y|ied|ication)|methodology|changed (?:how|the definition)|restated|foreign exchange|currency translation|primarily (?:from|due to) (?:price|pricing))\b", re.I)
FORECAST = re.compile(r"\b(?:expect(?:s|ed)?|forecast(?:s|ed)?|anticipate[sd]?|project(?:s|ed)?|outlook|may|could|will|estimate[sd]?)\b", re.I)
CHANGE = re.compile(fr"\b(?P<metric>{PRIMARY})\s+(?:(?:has|had|was) )?(?P<verb>increased|rose|grew|decreased|declined|fell)\s+(?:by )?(?P<value>{NUM})\s*(?:%|percent\b)", re.I)
LOCATORS = {
    "demand_orders_backlog": re.compile(fr"\b(?:{PRIMARY}|bookings|order intake|new orders)\b", re.I),
    "pricing": re.compile(r"\b(?:average selling prices?|pricing|price increases?)\b", re.I),
    "production_capacity_utilization": re.compile(r"\b(?:capacity|utilization|plant output)\b", re.I),
    "customer_concentration": re.compile(r"\b(?:customer concentration|largest customers?|single customer|major customer)\b", re.I),
    "capital_expenditure": re.compile(r"\b(?:capital expenditures?|capital spending)\b", re.I),
    "liquidity": re.compile(r"\b(?:liquidity|working capital|cash requirements|borrowing capacity)\b", re.I),
    "refinancing": re.compile(r"\b(?:refinanc(?:e|ed|ing)|debt maturit(?:y|ies)|debt.*due)\b", re.I),
    "operational_restructuring": re.compile(r"\b(?:restructur(?:e|ed|ing)|workforce reductions?|facility closures?)\b", re.I),
    "material_business_risk": re.compile(r"\b(?:material adverse|material risks?|significant disruptions?|risk factors)\b", re.I),
}
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
MONEY = re.compile(fr"\b(?P<metric>capital expenditures|capital spending|available liquidity|working capital|borrowing capacity)\s+(?:totaled|were|was|amounted to|of)\s+(?P<currency>US\$|USD\s+|C\$|CAD\s+|EUR\s+|€|\$)\s*(?P<value>{NUM})\s*(?P<scale>thousand|million|billion)\b", re.I)
MULTIPLIER = {"thousand": 1000, "million": 1000000, "billion": 1000000000}


def pair_key(row):
    return row["preceding_accession"], row["accession"]


def local_receipts(reports):
    receipts = {}
    for directory in ("phase4d", "phase4e", "phase6b/pilot", "phase6b/sample"):
        file = reports / directory / "text_sources.json"
        if file.is_file():
            for key, row in load(file)["sources"].items():
                if row["status"] != "observed":
                    continue
                if key in receipts and receipts[key]["payload_sha256"] != row["payload_sha256"]:
                    raise ValueError("Archived accession has conflicting document bytes")
                receipts[key] = row
    return receipts


def inventory(settings, store, policy):
    calendar = grid(DEVELOPMENT, LOCK)
    universe = cited_universe(settings)
    source = settings.data_dir / "reports/phase5d/development_features_3000.parquet"
    columns = ["cik", "security_id", "decision_session", "path_60", "raw_252_21_price_momentum",
               "revenue_yoy_growth", "operating_margin"]
    last = {}
    by_cik = defaultdict(set)
    matrix = pq.ParquetFile(source).read(columns=columns, use_threads=False).to_pylist()
    for r in matrix:
        last[r["security_id"], r["decision_session"].replace(day=1)] = r
        by_cik[r["cik"]].add(r["security_id"])
    equity_ids = {sid for group in by_cik.values() for sid in group}
    marks = market_presence(store, equity_ids | {BENCHMARKS["IWM"]}, "open", DEVELOPMENT)
    rows = []
    for filing in potential_pairs(store, by_cik):
        day = date_bridge(filing["filed_date"], calendar)
        row = {**filing, "decision_session": day, "market_path_supported": False, "matched_monthly_core": False}
        window = plan_window(calendar, day, 60) if day else None
        reasons = ["maturity_censored_by_holdout"]
        if window and window.mature:
            possible = [(sid, span) for sid in sorted(by_cik[filing["cik"]]) if (span := universe.identity(sid, day, day))]
            reasons = ["issuer_not_uniquely_supported_at_decision"]
            if len(possible) == 1:
                sid, span = possible[0]
                req = request_for(universe, {"security_id": sid}, span, window, "IWM", policy)
                reasons = list(path_reasons(req) + hold_presence(calendar, window, marks, sid)
                               + hold_presence(calendar, window, marks, BENCHMARKS["IWM"]))
                at = calendar[1][calendar[2][day]-1]
                core = last.get((sid, day.replace(day=1)))
                if core and core["decision_session"] == day:
                    prev = day.replace(day=1) - timedelta(days=1)
                    core = last.get((sid, prev.replace(day=1)))
                paired = bool(core and core["decision_session"] < day and all(core[k] is not None for k in columns[-3:]))
                row.update(security_id=sid, decision_at_proxy=at, entry=window.entry, exit=window.exit,
                           maturity=window.maturity, matched_monthly_core=paired,
                           prior_monthly_feature_session=core["decision_session"] if paired else None)
        row.update(market_path_supported=not reasons, market_exclusions=list(dict.fromkeys(reasons)))
        rows.append(row)
    supported = [r for r in rows if r["market_path_supported"]]
    return rows, {"metadata_pairs": len(rows), "metadata_issuers": len({r["cik"] for r in rows}),
                  "price_path_candidates": len(supported), "issuer_price_paths": len({r["cik"] for r in supported}),
                  "price_path_count_by_year": dict(Counter(r["decision_session"].year for r in supported)),
                  "disjoint_possible_holds": disjoint_count(plan_window(calendar,r["decision_session"],60) for r in supported),
                  "price_path_and_prior_monthly_core": sum(r["matched_monthly_core"] for r in supported),
                  "market_exclusions": dict(Counter(x for r in rows for x in r["market_exclusions"])),
                  "historical_outcomes_read": False}


def tagged_day(value):
    if not value:
        return None
    for form in ("%B %d %Y", "%b %d %Y", "%Y-%m-%d", "%m/%d/%Y", "%d %B %Y"):
        try:
            return datetime.strptime(value.replace(",", "").replace("Sept.", "Sep").replace(".", ""), form).date()
        except ValueError:
            continue
    return None


def parse_original(raw, receipt):
    html = raw.decode("utf8", errors="replace")
    tagged, sections = extract(html, receipt["form"])
    cover = CoverPage()
    cover.feed(html)
    values = {int(x) for (name, _), parts in cover.fields.items()
              if name == "dei:entitycentralindexkey" and (x := "".join(parts).strip()).isdecimal()}
    day = tagged_day(tagged.get("dei:documentperiodenddate"))
    ok = (values == {receipt["cik"]} and day is not None and day.isoformat() == receipt["period_end"]
          and tagged.get("dei:documenttype") == receipt["form"])
    return {**receipt, "fiscal_slot": tagged.get("dei:documentfiscalperiodfocus")}, sections, ok


def extract_passages(before, after, section):
    earlier, later = before["blocks"], after["blocks"]
    result = []
    edits = compare(earlier, later)["edits"]
    for kind, i, j, a, b in edits:
        if kind not in {"insert", "replace"}:
            continue
        if kind == "replace" and " ".join(x.text for x in earlier[i:j]) == " ".join(x.text for x in later[a:b]):
            continue
        for block in later[a:b]:
            for sentence in SENTENCE.split(block.text):
                topics = [key for key, pattern in LOCATORS.items() if pattern.search(sentence)]
                if not topics:
                    continue
                outlook = bool(FORECAST.search(sentence))
                record = {"section": section, "edit": kind, "topics": topics, "block_characters": [block.start,block.end],
                          "anchor": block.anchor, "passage": sentence,
                          "assessment": "forecast_or_uncertain" if outlook else "reported_or_context_review"}
                primary = CHANGE.search(sentence)
                if section == "md_and_a" and primary and BASIS.search(sentence) and not outlook and not SCOPE.search(sentence):
                    magnitude = Decimal(primary["value"].replace(",", ""))
                    sign = 1 if primary["verb"].lower() in {"rose","grew","increased"} else -1
                    record["primary_candidate"] = {"metric": primary["metric"].lower(), "change_percent": str(sign*magnitude),
                                                   "comparison": "explicit_year_over_year", "comparability": "review_required"}
                money = MONEY.search(sentence)
                if money and not outlook:
                    code = {"US$":"USD", "USD":"USD", "C$":"CAD", "CAD":"CAD", "EUR":"EUR", "€":"EUR"}
                    record["secondary_candidate"] = {"metric": money["metric"].lower(),
                        "value": str(Decimal(money["value"].replace(",", ""))*MULTIPLIER[money["scale"].lower()]),
                        "currency":code.get(money["currency"].upper().strip()), "currency_display":money["currency"].strip(),
                        "period": "review_required"}
                result.append(record)
    return result


def process(settings, pairs, receipts):
    root = settings.data_dir / "raw/phase4d_text"
    now = datetime.now(UTC)
    for row in pairs:
        key = pair_key(row)
        result = {"earlier_accession": key[0], "later_accession":key[1], "cik":row.get("cik"), "status":"original_missing"}
        if all(k in receipts for k in key):
            docs = [parse_original(read_body(root,receipts[k]),receipts[k]) for k in key]
            (left, before, l_ok), (right, after, r_ok) = docs
            result.update(sources=[left,right], fiscal_tags_valid=l_ok and r_ok, status="fiscal_pair_unverified")
            if l_ok and r_ok and valid_pair(left,right,now):
                sections = {k:{"earlier":before[k]["status"], "later":after[k]["status"]} for k in before}
                extracts = [p for k in sections if sections[k]=={"earlier":"extracted","later":"extracted"}
                            for p in extract_passages(before[k], after[k], k)]
                result.update(status="compared" if sections["md_and_a"]=={"earlier":"extracted","later":"extracted"}
                              else "mda_unavailable", sections=sections, passages=extracts)
        yield result


def sample_pairs(rows, seed, receipts, size=100):
    result = list(seed)
    keys = {pair_key(r) for r in result}
    groups = defaultdict(list)
    for row in rows:
        if row["market_path_supported"] and pair_key(row) not in keys:
            groups[str(row["decision_session"])[:4],row["form"]].append(row)
    for values in groups.values():
        values.sort(key=lambda r: (not all(a in receipts for a in pair_key(r)),
                                   sha256(f'{VERSION}:{r["accession"]}'.encode()).digest()))
    cells = [iter(v) for _,v in sorted(groups.items())]
    issuers = {r["cik"] for r in result}
    while cells and len(result) < size:
        rest = []
        for cell in cells:
            pick = next((r for r in cell if r["cik"] not in issuers),None)
            if pick:
                result.append(pick)
                issuers.add(pick["cik"])
                rest.append(cell)
            if len(result) >= size:
                break
        cells = rest
    return result
