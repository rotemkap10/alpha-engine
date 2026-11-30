"""Materialize SEC metric vintages and reconcile them with original EDGAR evidence."""

from argparse import ArgumentParser
from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal
import json
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from time import perf_counter

from alpha_engine.config import StorageSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.normalization import as_of, materialize
from alpha_engine.data.providers.transport import DiskCache, RequestBudget
from alpha_engine.data.storage import Store

FACT_METRIC = {
    "Assets": "assets", "EarningsPerShareDiluted": "diluted_eps", "NetIncomeLoss": "net_income",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
    "OperatingIncomeLoss": "operating_income",
}


class AppleSourceValues(HTMLParser):
    """Read three exact, independently identified annual ix:XBRL facts in the original document."""

    CONCEPTS = {"EarningsPerShareBasic": "basic_eps",
                "NetCashProvidedByUsedInOperatingActivities": "operating_cash_flow",
                "PaymentsToAcquirePropertyPlantAndEquipment": "capital_expenditures"}

    def __init__(self):
        super().__init__()
        self.current = None
        self.values = {}

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag != "ix:nonfraction" or attributes.get("contextref") != "c-1":
            return
        concept = attributes.get("name", "").removeprefix("us-gaap:")
        if concept in self.CONCEPTS:
            self.current = self.CONCEPTS[concept], int(attributes.get("scale", 0)), attributes.get("sign") == "-"
            self.fragments = []

    def handle_data(self, data):
        if self.current:
            self.fragments.append(data)

    def handle_endtag(self, tag):
        if tag != "ix:nonfraction" or not self.current:
            return
        metric, scale, negative = self.current
        number = Decimal("".join(self.fragments).strip().replace(",", "")).scaleb(scale)
        self.values.setdefault(metric, set()).add(-number if negative else number)
        self.current = None


def validate_cash_flow_and_basic_eps(store, reports):
    filing = json.loads((reports/"phase1b_sec_original_validation.json").read_text())["filings"][0]
    source = filing["document"]
    cache = DiskCache(reports.parent/"raw"/"sec_original", 36500, RequestBudget(1,0))
    saved = cache.get(source["source_url"])
    if not saved or sha256(saved[1]).hexdigest() != source["payload_sha256"]:
        return {"passed":False, "reason":"Original Apple 10-K bytes missing or digest mismatch"}
    model = AppleSourceValues()
    model.feed(saved[1].decode())
    if len(model.values) != 3 or any(len(values) != 1 for values in model.values.values()):
        return {"passed":False, "reason":"Unexpected scope of inline XBRL concepts in the Apple annual context"}
    expected = {metric:next(iter(values)) for metric,values in model.values.items()}
    expected["free_cash_flow"] = expected["operating_cash_flow"] - expected["capital_expenditures"]
    rows = store.query("""
        SELECT metric,value,method,input_observation_ids FROM sec_normalized_v1
        WHERE cik=? AND accession=? AND period_start='2025-09-28' AND period_end='2026-09-26'
          AND period_kind='annual' AND metric IN (SELECT unnest(?::VARCHAR[]))
    """, [filing["cik"],filing["accession"],list(expected)])
    actual = {row["metric"]:row["value"] for row in rows}
    return {"passed":actual==expected,"source_url":source["source_url"],"source_digest":source["payload_sha256"],
            "expected":expected,"normalized_records":rows}


def validate_originals(store, reports):
    checks = []
    for file in ("phase1b_sec_original_validation.json", "phase1b_sec_comparative_validation.json"):
        for filing in json.loads((reports / file).read_text())["filings"]:
            for fact in filing["facts"]:
                metric = FACT_METRIC.get(fact["concept"])
                if not metric:
                    continue
                rows = store.query("""
                    SELECT n.metric,n.value,n.vintage,n.period_kind,n.acceptance_proxy_at,n.verified_available_at
                    FROM sec_normalized_v1 n
                    JOIN fundamental_facts f ON f.cik=n.cik AND f.accession=n.accession
                      AND list_contains(n.input_observation_ids, f.observation_id)
                    WHERE n.cik=? AND n.accession=? AND n.period_end=? AND n.period_start IS NOT DISTINCT FROM ?::DATE
                      AND n.metric=? AND n.unit=? AND f.concept=? AND n.method LIKE 'reported_%'
                """, [filing["cik"], filing["accession"], fact["period_end"], fact["period_start"],
                      metric, fact["unit"], fact["concept"]])
                expected = Decimal(fact["value_raw"])
                original_acceptance = datetime.fromisoformat(filing["api_acceptance_raw"])
                exact = [row for row in rows if row["value"] == expected and
                         row["acceptance_proxy_at"] == original_acceptance and row["verified_available_at"] is None]
                checks.append({"cik": filing["cik"],"accession":filing["accession"],"metric":metric,
                               "period_end":fact["period_end"],"value_raw":fact["value_raw"],
                               "original_url":filing["document"]["source_url"],
                               "matches":bool(exact) and fact["matches"] and filing["accepted_timestamp_matches"],
                               "seen_period_kinds": sorted({r["period_kind"] for r in rows})})
    comparative = store.query("""
        SELECT value,vintage,acceptance_proxy_at FROM sec_normalized_v1
        WHERE cik=1163165 AND metric='revenue' AND period_kind='annual' AND period_end='2021-12-31'
          AND accession IN ('0001562762-22-000031','0001163165-23-000006') ORDER BY acceptance_proxy_at
    """)
    comparative_pass = False
    if len(comparative) == 2:
        initial, changed = comparative
        def revenue_as_of(at, permission):
            return [row["value"] for row in as_of(store, at, allow_acceptance_proxy=permission,cik=1163165)
                    if row["metric"] == "revenue" and row["period_kind"] == "annual"
                    and row["period_end"] == date(2021,12,31)]
        comparative_pass = (initial["value"] == Decimal(45828000000)
                            and changed["value"] == Decimal(34590000000)
                            and revenue_as_of(changed["acceptance_proxy_at"], True) == [initial["value"]]
                            and revenue_as_of(changed["acceptance_proxy_at"]+timedelta(seconds=1), True) == [changed["value"]]
                            and not revenue_as_of(changed["acceptance_proxy_at"]+timedelta(seconds=1), False))
    by_kind = {kind: sum(row["matches"] and kind in row["seen_period_kinds"] for row in checks)
               for kind in ("quarter","annual")}
    extended = validate_cash_flow_and_basic_eps(store, reports)
    return {"checks":checks,"passed":all(row["matches"] for row in checks) and bool(checks) and comparative_pass
            and extended["passed"],"comparative_gate_passed":comparative_pass,
            "matched_by_period_kind":by_kind,"additional_original_validation":extended}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cik", type=int, action="append")
    parser.add_argument("--evidence-dir", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--memory-mib", type=int, help="DuckDB buffer budget")
    parser.add_argument("--threads", type=int, help="DuckDB thread budget")
    parser.add_argument("--temp-limit-mib", type=int, help="DuckDB spill budget")
    parser.add_argument("--batch-size", type=int, default=5000)
    args = parser.parse_args()
    started = perf_counter()
    reports = args.evidence_dir or args.data_dir / "reports"
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    budgets = {key: value for key in ("memory_mib","threads","temp_limit_mib")
               if (value := getattr(args,key)) is not None}
    with Store(args.data_dir, args.batch_size, resources=replace(StorageSettings(), **budgets)) as store:
        ciks = args.cik or [row["cik"] for row in store.query("SELECT DISTINCT cik FROM fundamental_facts WHERE provider='sec'")]
        materialize(store, ciks)
        result = validate_originals(store, reports)
        result["issuer_scope"] = len(ciks)
        result["versions"] = store.db.execute("SELECT count(*) FROM sec_normalized_v1").fetchone()[0]
    result["runtime_seconds"] = round(perf_counter()-started,4)
    result["peak_rss_bytes"] = peak_rss_bytes()
    output = json.dumps(result,indent=2,default=str)+"\n"
    if args.report:
        args.report.write_text(output)
    else:
        print(output,end="")
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
