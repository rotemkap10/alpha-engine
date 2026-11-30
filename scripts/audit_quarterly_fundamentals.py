"""Measure quarterly SEC data coverage without creating production features."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
import csv
import json

import duckdb

METRICS = {
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"),
    "net_income": ("NetIncomeLoss",),
    "diluted_eps": ("EarningsPerShareDiluted",),
    "operating_income": ("OperatingIncomeLoss",),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "capital_expenditures": ("PaymentsToAcquirePropertyPlantAndEquipment",),
    "cash": ("CashAndCashEquivalentsAtCarryingValue",),
    "debt": ("DebtAndCapitalLeaseObligations", "DebtCurrent", "LongTermDebtNoncurrent"),
    "assets": ("Assets",),
    "equity": ("StockholdersEquity",),
    "shares_outstanding": ("CommonStockSharesOutstanding", "EntityCommonStockSharesOutstanding"),
}
FLOWS = set(list(METRICS)[:6])
UNITS = {"diluted_eps": "USD/shares", "shares_outstanding": "shares"}
DURATIONS = {1: (70, 110), 2: (140, 220), 3: (210, 330), 4: (330, 390)}


def read_inputs(db, ciks):
    quarters = db.execute("""
        WITH originals AS (
            SELECT cik,accession,form,period_end,acceptance_at FROM filings
            WHERE provider='sec' AND cik IN (SELECT unnest(?::BIGINT[]))
              AND form IN ('10-K','10-Q') AND period_end IS NOT NULL
              AND acceptance_at IS NOT NULL
            QUALIFY row_number() OVER (
                PARTITION BY cik,form,period_end ORDER BY acceptance_at,accession) = 1
        )
        SELECT d.cik,d.accession,d.period_end,d.acceptance_at,
               CASE WHEN count(DISTINCT f.fiscal_year)=1 THEN min(f.fiscal_year) END AS fy,
               CASE WHEN count(DISTINCT f.fiscal_period)=1 THEN min(f.fiscal_period) END AS fp,
               d.form
        FROM originals d LEFT JOIN fundamental_facts f
          ON f.cik=d.cik AND f.accession=d.accession AND f.provider='sec'
          AND f.period_end=d.period_end
        GROUP BY ALL ORDER BY d.cik,d.period_end,d.accession
    """, [ciks]).fetchall()
    facts = db.execute("""
        SELECT f.cik,f.accession,f.concept,f.unit,f.period_start,f.period_end,f.value_raw,d.acceptance_at
        FROM fundamental_facts f JOIN filings d USING (cik,accession,provider)
        WHERE f.provider='sec' AND d.form IN ('10-K','10-Q','10-K/A','10-Q/A')
          AND d.acceptance_at IS NOT NULL AND f.cik IN (SELECT unnest(?::BIGINT[]))
          AND f.concept IN (SELECT unnest(?::VARCHAR[]))
          AND (f.taxonomy='us-gaap' OR (f.taxonomy='dei' AND f.concept='EntityCommonStockSharesOutstanding'))
          AND f.period_end <= d.filed_date AND (f.period_start IS NULL OR f.period_start<=f.period_end)
    """, [ciks, sorted({tag for tags in METRICS.values() for tag in tags})]).fetchall()
    return quarters, facts


def fact_indexes(facts):
    by_accession = defaultdict(lambda: defaultdict(set))
    versions = defaultdict(set)
    for cik, accession, tag, unit, start, end, raw, accepted in facts:
        try:
            value = Decimal(raw)
        except (InvalidOperation, TypeError):
            continue
        if value.is_finite():
            key = (tag, unit, start, end)
            by_accession[cik, accession][key].add(value)
            versions[cik, key].add((accepted, value))
    return by_accession, versions


def select_metric(metric, current, previous, data):
    _, accession, end, accepted = current
    quarter = current[0] % 4 + 1
    unit = UNITS.get(metric, "USD")
    tags = METRICS[metric]
    conflict = False
    cumulative = False
    # Each candidate observation retains its exact start, end, tag and unit.
    current_facts = data.get(accession, {})
    keys = [key for key in current_facts if key[0] in tags and key[1] == unit and key[3] == end]
    if metric in FLOWS:
        for tag in tags:
            matching = [key for key in keys if key[0] == tag and key[2] is not None]
            low, high = DURATIONS[quarter]
            ytd = [key for key in matching if quarter > 1 and low <= (end - key[2]).days + 1 <= high]
            cumulative |= bool(ytd)
            direct = [key for key in matching if 70 <= (end - key[2]).days + 1 <= 110
                      and (previous is None or key[2] == previous[2] + timedelta(days=1))]
            if len(direct) == 1 and len(current_facts[direct[0]]) == 1:
                return "direct", [(accession, direct[0], next(iter(current_facts[direct[0]])))], cumulative
            conflict |= bool(direct)
            if metric == "diluted_eps" or not previous or quarter == 1 or previous[3] >= accepted:
                continue
            matches = []
            for key in ytd:
                low, high = DURATIONS[quarter - 1]
                if not low <= (previous[2] - key[2]).days + 1 <= high:
                    continue
                prior = (*key[:3], previous[2])
                prior_values = data.get(previous[1], {}).get(prior, ())
                if len(current_facts[key]) == len(prior_values) == 1:
                    matches.append([(accession, key, next(iter(current_facts[key]))),
                                    (previous[1], prior, next(iter(prior_values)))])
            if len(matches) == 1 and not conflict:
                return "derived", matches[0], True
            conflict |= len(matches) > 1
    else:
        instant = [(tag, unit, None, end) for tag in tags]
        if metric == "debt":
            alternatives = [instant[:1], instant[1:]]
        else:
            alternatives = [[key] for key in instant]
        for group in alternatives:
            candidates = [current_facts.get(key, ()) for key in group]
            if all(len(values) == 1 for values in candidates):
                status = "derived" if len(group)>1 else "direct"
                return status, [(accession, key, next(iter(values))) for key, values in zip(group, candidates)], False
            conflict |= any(len(values) > 1 for values in candidates)
    return ("conflict" if conflict else "ytd_only" if cumulative else "missing"), [], cumulative


def measure(quarters, facts, sample):
    by_accession, versions = fact_indexes(facts)
    calendars = defaultdict(lambda: defaultdict(list))
    rejected = Counter()
    for cik, accession, end, accepted, fy, fp, form in quarters:
        quarter = 4 if (form, fp) == ("10-K", "FY") else (
            int(fp[1]) if form == "10-Q" and fp in ("Q1", "Q2", "Q3") else None)
        if fy is None or quarter is None:
            rejected[cik] += 1
            continue
        position = fy * 4 + quarter - 1
        calendars[cik][position].append((position, accession, end, accepted))
    cells, issuers = [], []
    for issuer in sample:
        cik = issuer["cik"]
        calendar = calendars[cik]
        selected = {position: values[0] for position, values in calendar.items() if len(values)==1}
        data = {acc: items for (owner, acc), items in by_accession.items() if owner == cik}
        runs = Counter()
        best = Counter()
        last_end = None
        prior_tags = {}
        counts = Counter()
        positions = range(min(calendar), max(calendar)+1) if calendar else ()
        for position in positions:
            current = selected.get(position)
            previous = selected.get(position - 1)
            if current and previous and not 70 <= (current[2]-previous[2]).days <= 110:
                previous = None
            present = {}
            for metric in METRICS:
                flag, inputs, ytd = (select_metric(metric,current,previous,data) if current else
                    ("ambiguous_period" if position in calendar else "missing_period", [], False))
                tags = "+".join(dict.fromkeys(key[0] for _,key,_ in inputs))
                switched = bool(tags and metric in prior_tags and prior_tags[metric] != tags)
                if tags:
                    prior_tags[metric] = tags
                changed = any(accepted > current[3] and other != value
                    for _,key,value in inputs for accepted,other in versions[cik,key])
                cells.append({**issuer,"fiscal_year":position//4,"fiscal_quarter":position%4+1,
                    "period_end":current[2] if current else None,"accession":current[1] if current else None,
                    "acceptance_proxy_utc":current[3] if current else None,
                    "metric":metric,"status":flag,"tags":tags,"unit":UNITS.get(metric,"USD"),
                    "input_accessions":"+".join(dict.fromkeys(acc for acc,_,_ in inputs)),
                    "cumulative_input":ytd,"tag_changed":switched,"changed_value_in_later_filing":changed})
                present[metric] = flag
                counts[metric] += int(bool(inputs))
            is_contiguous = bool(current and last_end and 70 <= (current[2]-last_end).days <= 110)
            for key, available in {
                "eps":present["diluted_eps"]=="direct",
                "earnings_and_revenue":all(present[k]=="direct" for k in ("diluted_eps","net_income","revenue")),
            }.items():
                runs[key] = (runs[key] + 1 if is_contiguous else 1) if available else 0
                best[key] = max(best[key],runs[key])
            last_end = current[2] if current else None
        issuers.append({**issuer,"quarter_slots":len(positions),"labeled_quarters":len(selected),
            "unclassified_filing_periods":rejected[cik],"longest_direct_eps_run":best["eps"],
            "longest_joint_direct_run":best["earnings_and_revenue"],**{m:counts[m] for m in METRICS}})
    return cells, issuers


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    reports = args.data_dir / "reports"
    sample = json.loads((reports / "phase1b_sec_100_targets.json").read_text())
    with duckdb.connect(str(args.data_dir / "processed" / "alpha.duckdb"),read_only=True) as db:
        db.execute("SET TimeZone = 'UTC'")
        kinds = dict(db.execute("SELECT security_id,security_type FROM securities_master").fetchall())
        for row in sample:
            row["security_type"] = kinds[row["security_id"]]
        cells, issuers = measure(*read_inputs(db,[row["cik"] for row in sample]),sample)
    write_csv(reports / "quarterly_coverage.csv",cells)
    write_csv(reports / "quarterly_issuer_coverage.csv",issuers)
    eligible = [row for row in issuers if row["security_type"] == "common_stock"]
    equity_cells = [row for row in cells if row["security_type"] == "common_stock"]
    counts = {m: Counter(row["status"] for row in equity_cells if row["metric"] == m) for m in METRICS}
    by_fiscal_period = defaultdict(Counter)
    for row in equity_cells:
        key = row["fiscal_year"], row["fiscal_quarter"], row["metric"]
        by_fiscal_period[key][row["status"]] += 1
    write_csv(reports / "quarterly_period_coverage.csv", [
        {"fiscal_year": year, "fiscal_quarter": quarter, "metric": metric,
         "observed_slots": sum(bucket.values()), "direct": bucket["direct"], "derived": bucket["derived"],
         "missing_or_rejected": sum(bucket.values()) - bucket["direct"] - bucket["derived"]}
        for (year, quarter, metric), bucket in sorted(by_fiscal_period.items())
    ])
    summary = {"selected_issuers":len(sample),"research_equity_candidates":len(eligible),
        "candidates_with_quarter_labels":sum(row["labeled_quarters"]>0 for row in eligible),
        "quarter_slots":sum(row["quarter_slots"] for row in eligible),"metric_status":counts,
        "issuers_with_metric":{m:sum(row[m]>0 for row in eligible) for m in METRICS},
        "diagnostics":{key:sum(row[key] for row in equity_cells)
            for key in ("cumulative_input","tag_changed","changed_value_in_later_filing")},
        "history_screen":{key:{str(n):sum(row[key]>=n for row in eligible) for n in (12,20)}
            for key in ("longest_direct_eps_run","longest_joint_direct_run")}}
    output = json.dumps(summary,indent=2)+"\n"
    (reports / "quarterly_coverage_summary.json").write_text(output)
    print(output,end="")


if __name__ == "__main__":
    main()
