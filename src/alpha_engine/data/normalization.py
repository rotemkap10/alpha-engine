"""Versioned SEC normalization. Raw facts and filing metadata remain authoritative."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta
from decimal import Decimal, localcontext
from itertools import batched, groupby

from alpha_engine.data.storage import stable_hash

METHOD_VERSION = 1
TAGS = {
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"),
    "net_income": ("NetIncomeLoss",),
    "basic_eps": ("EarningsPerShareBasic",),
    "diluted_eps": ("EarningsPerShareDiluted",),
    "operating_income": ("OperatingIncomeLoss",),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "capital_expenditures": ("PaymentsToAcquirePropertyPlantAndEquipment",),
    "cash": ("CashAndCashEquivalentsAtCarryingValue",),
    "debt": ("LongTermDebt", "LongTermDebtCurrent", "LongTermDebtNoncurrent"),
    "assets": ("Assets",),
    "equity": ("StockholdersEquity",),
    "shares_outstanding": ("CommonStockSharesOutstanding", "EntityCommonStockSharesOutstanding"),
}
INSTANT = {"cash", "debt", "assets", "equity", "shares_outstanding"}
EPS = {"basic_eps", "diluted_eps"}
UNITS = {"basic_eps": "USD/shares", "diluted_eps": "USD/shares", "shares_outstanding": "shares"}
METRICS = (*TAGS, "free_cash_flow")
DURATION = {1: (70, 110), 2: (145, 215), 3: (215, 320), 4: (330, 395)}
DAY = timedelta(days=1)

DDL = """
CREATE TABLE IF NOT EXISTS sec_normalized_v1 (
    version_id VARCHAR PRIMARY KEY, cik BIGINT NOT NULL, metric VARCHAR NOT NULL,
    fiscal_year INTEGER NOT NULL, fiscal_quarter INTEGER NOT NULL, period_kind VARCHAR NOT NULL,
    period_start DATE, period_end DATE NOT NULL, unit VARCHAR NOT NULL, value DECIMAL(38,9) NOT NULL,
    accession VARCHAR NOT NULL, calendar_accession VARCHAR NOT NULL, calendar_dependency_accessions VARCHAR[] NOT NULL,
    method VARCHAR NOT NULL, vintage VARCHAR NOT NULL, verified_available_at TIMESTAMPTZ,
    acceptance_proxy_at TIMESTAMPTZ, input_observation_ids VARCHAR[] NOT NULL,
    input_concepts VARCHAR[] NOT NULL, methodology_version INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS sec_fiscal_calendar_v1 (
    cik BIGINT NOT NULL, fiscal_year INTEGER NOT NULL, fiscal_quarter INTEGER NOT NULL,
    period_end DATE NOT NULL, calendar_accession VARCHAR NOT NULL,
    PRIMARY KEY (cik,fiscal_year,fiscal_quarter)
);
CREATE TABLE IF NOT EXISTS sec_normalization_diagnostics_v1 (
    cik BIGINT NOT NULL, reason VARCHAR NOT NULL, observations BIGINT NOT NULL,
    PRIMARY KEY (cik,reason)
);
"""

CALENDAR = """
    WITH candidates AS (
      SELECT d.cik,d.accession,d.form,d.period_end,d.acceptance_at,d.availability_at,
             CASE WHEN count(DISTINCT f.fiscal_year)=1 THEN min(f.fiscal_year) END AS fy,
             CASE WHEN count(DISTINCT f.fiscal_period)=1 THEN min(f.fiscal_period) END AS fp
      FROM filings d LEFT JOIN fundamental_facts f ON f.provider=d.provider AND f.cik=d.cik
          AND f.accession=d.accession AND f.period_end=d.period_end AND f.taxonomy='us-gaap'
      WHERE d.provider='sec' AND d.form IN ('10-K','10-Q') AND d.period_end IS NOT NULL
        AND d.period_end<=d.filed_date AND d.cik IN (SELECT unnest(?::BIGINT[]))
      GROUP BY ALL
    )
    SELECT * FROM candidates ORDER BY cik,coalesce(availability_at,acceptance_at),accession
"""

FACTS = """
    SELECT f.cik,f.observation_id,f.concept,f.unit,f.period_start,f.period_end,f.value_raw,
           d.accession,d.form,d.period_end AS filing_end,d.acceptance_at,
           coalesce(f.availability_at,d.availability_at) AS availability_at
    FROM fundamental_facts f JOIN filings d USING (cik,accession,provider)
    WHERE f.provider='sec' AND d.form IN ('10-K','10-Q','10-K/A','10-Q/A')
      AND f.cik IN (SELECT unnest(?::BIGINT[])) AND f.concept IN (SELECT unnest(?::VARCHAR[]))
      AND (f.taxonomy='us-gaap' OR (f.taxonomy='dei' AND f.concept='EntityCommonStockSharesOutstanding'))
      AND f.period_end<=d.period_end AND d.period_end<=d.filed_date
      AND (f.period_start IS NULL OR f.period_start<=f.period_end)
    ORDER BY f.cik,coalesce(f.availability_at,d.availability_at,d.acceptance_at),d.accession,f.observation_id
"""


def valid_duration(start, end, quarter):
    low, high = DURATION[quarter]
    return start is not None and low <= (end - start).days + 1 <= high


def normalize_issuer(cik, filings, raw):
    diagnostics = Counter()
    by_position = defaultdict(dict)
    for filing in filings:
        fiscal_period = filing["fp"]
        year = filing["fy"]
        if filing["form"] == "10-K" and fiscal_period == "FY":
            quarter = 4
        elif filing["form"] == "10-Q" and fiscal_period in {"Q1", "Q2", "Q3"}:
            quarter = int(fiscal_period[1])
        else:
            quarter = None
        if year and quarter and abs(year - filing["period_end"].year) <= 1:
            by_position[year * 4 + quarter - 1].setdefault(filing["period_end"], filing)
        else:
            diagnostics["unclassified_original_filing"] += 1
    unique = {position: next(iter(mapping.values())) for position, mapping in by_position.items() if len(mapping) == 1}
    diagnostics["ambiguous_fiscal_slots"] = len(by_position) - len(unique)
    date_counts = Counter(row["period_end"] for row in unique.values())
    calendar = {pos: row for pos, row in unique.items() if date_counts[row["period_end"]] == 1}
    diagnostics["duplicate_fiscal_dates"] = len(unique) - len(calendar)
    if by_position:
        diagnostics["missing_fiscal_slots"] = max(by_position) - min(by_position) + 1 - len(calendar)
    by_end = {row["period_end"]: pos for pos, row in calendar.items()}
    vintages = defaultdict(lambda: defaultdict(list))
    # The source rows include the exact observation ID, so concept, units, accession,
    # original decimal text, payload identity and retrieval provenance can all be joined back.
    for fact in raw:
        unit = fact["unit"]
        try:
            value = Decimal(fact["value_raw"])
            with localcontext() as context:
                context.prec = 39
                if not value.is_finite() or value.adjusted() > 27 or value != value.quantize(Decimal("0.000000001")):
                    raise ArithmeticError("numeric range")
        except (ArithmeticError, ValueError, TypeError):
            diagnostics["invalid_or_unrepresentable_numeric"] += 1
            continue
        fact["value"] = value
        key = fact["concept"], unit, fact["period_start"], fact["period_end"]
        vintages[fact["accession"]][key].append(fact)

    records = []

    def emit(metric, kind, pos, start, end, method, inputs, value, dependencies=()):
        filing = calendar[pos]
        calendars = [filing, *[item for item in dependencies if item]]
        input_proxy = [f["acceptance_at"] for f in (*inputs, *calendars)]
        input_verified = [f["availability_at"] for f in (*inputs, *calendars)]
        primary = inputs[0]
        if primary["filing_end"] > end:
            vintage = "later_comparative"
        elif primary["form"].endswith("/A"):
            vintage = "amendment"
        else:
            vintage = "current_period"
        fields = dict(cik=cik, metric=metric, fiscal_year=pos//4, fiscal_quarter=pos%4+1,
                      period_kind=kind, period_start=start, period_end=end, unit=UNITS.get(metric, "USD"),
                      value=str(value), accession=primary["accession"], calendar_accession=filing["accession"],
                      calendar_dependency_accessions=list(dict.fromkeys(item["accession"] for item in calendars)),
                      method=method, vintage=vintage, methodology_version=METHOD_VERSION,
                      verified_available_at=max(input_verified) if all(input_verified) else None,
                      acceptance_proxy_at=max(input_proxy) if all(input_proxy) else None,
                      input_observation_ids=[f["observation_id"] for f in inputs],
                      input_concepts=[f["concept"] for f in inputs])
        fields["version_id"] = stable_hash(fields)
        records.append(fields)
        return fields

    for index in vintages.values():
        def unique_fact(key):
            facts = index.get(key, [])
            if not facts:
                return None
            if len({f["value"] for f in facts}) > 1:
                diagnostics["conflicting_same_filing_values"] += 1
                return None
            return facts[0]

        ends = {key[3] for key in index if key[3] in by_end}
        for end in sorted(ends):
            pos = by_end[end]
            quarter = pos % 4 + 1
            previous = calendar.get(pos - 1)
            fiscal_prior = calendar.get(pos - quarter)
            start = previous["period_end"] + DAY if previous else None
            # A later fiscal period can contribute comparative facts, never retroactive availability.
            live = {}
            keys = defaultdict(list)
            for key in index:
                if key[3] == end:
                    keys[key[0]].append(key)
            for metric, concepts in TAGS.items():
                unit = UNITS.get(metric, "USD")
                if metric in INSTANT:
                    for tag in concepts:
                        direct = unique_fact((tag, unit, None, end))
                        if direct and (metric != "debt" or tag == concepts[0]):
                            emit(metric, "quarter", pos, None, end, "reported_instant", [direct], direct["value"])
                            break
                    else:
                        if metric == "debt":
                            parts = [unique_fact((tag, unit, None, end)) for tag in concepts[1:]]
                            if all(parts):
                                emit(metric, "quarter", pos, None, end, "same_filing_current_plus_noncurrent_debt",
                                     parts, sum(part["value"] for part in parts))
                    continue

                direct = []
                annual = []
                diffs = []
                saw_cumulative = False
                for tag in concepts:
                    for key in keys[tag]:
                        if key[1] != unit or key[2] is None:
                            continue
                        first = key[2]
                        fact = unique_fact(key)
                        if not fact:
                            continue
                        if valid_duration(first, end, 1) and (first == start or not previous):
                            direct.append((fact, [fact]))
                        if quarter == 1 or not valid_duration(first, end, quarter):
                            continue
                        if fiscal_prior and first != fiscal_prior["period_end"] + DAY:
                            continue
                        saw_cumulative = True
                        if quarter == 4:
                            annual.append((fact, [fact]))
                        if metric in EPS or not (previous and valid_duration(start, end, 1)):
                            continue
                        if not valid_duration(first, previous["period_end"], quarter - 1):
                            continue
                        prior = unique_fact((tag, unit, first, previous["period_end"]))
                        if prior:
                            diffs.append((fact, [fact, prior]))
                if annual and sum(fact["concept"] == annual[0][0]["concept"] for fact, _ in annual) == 1:
                    first, inputs = annual[0]
                    live[metric, "annual"] = emit(metric, "annual", pos, first["period_start"], end,
                                                   "reported_fiscal_year", inputs, first["value"], [fiscal_prior])
                elif annual:
                    diagnostics["ambiguous_annual_context"] += 1
                choices = direct or diffs
                if choices:
                    first, inputs = choices[0]
                    # Prevent choosing arbitrary alternative contexts with the same preferred concept.
                    if sum(candidate["concept"] == first["concept"] for candidate, _ in choices) != 1:
                        diagnostics["ambiguous_duration_context"] += 1
                        continue
                    value = first["value"] if direct else first["value"] - inputs[1]["value"]
                    method = "reported_standalone" if direct else "same_filing_ytd_difference"
                    live[metric, "quarter"] = emit(metric, "quarter", pos,
                                                   first["period_start"] if direct else start, end,
                                                   method, inputs, value,
                                                   [previous] if direct else [previous, fiscal_prior])
                elif saw_cumulative:
                    diagnostics[f"{metric}_cumulative_without_standalone"] += 1

            for kind in ("quarter", "annual"):
                operating = live.get(("operating_cash_flow", kind))
                capex = live.get(("capital_expenditures", kind))
                if not (operating and capex and operating["period_start"] == capex["period_start"]):
                    continue
                if Decimal(capex["value"]) < 0:
                    diagnostics["negative_capex_rejected_for_fcf"] += 1
                    continue
                identifiers = operating["input_observation_ids"] + capex["input_observation_ids"]
                needed = set(identifiers)
                originals = {f["observation_id"]: f for rows in index.values() for f in rows
                             if f["observation_id"] in needed}
                emit("free_cash_flow", kind, pos, operating["period_start"], end,
                     "same_filing_operating_cash_flow_less_ppe_cash_payments",
                     [originals[k] for k in identifiers], Decimal(operating["value"]) - Decimal(capex["value"]),
                     [fiscal_prior] if kind == "annual" else
                     ([previous, fiscal_prior] if len(identifiers) > 2 else [previous]))

    periods = [dict(cik=cik, fiscal_year=p//4, fiscal_quarter=p%4+1, period_end=row["period_end"],
                    calendar_accession=row["accession"]) for p,row in calendar.items()]
    counts = [dict(cik=cik, reason=reason, observations=n) for reason,n in diagnostics.items() if n]
    return periods, records, counts


def materialize(store, ciks):
    store.db.execute(DDL)
    for chunk in batched(sorted(set(ciks)), 20):
        args = [list(chunk)]
        calendars = {cik: list(rows) for cik, rows in groupby(store.query(CALENDAR, args), key=lambda row: row["cik"])}
        facts = {cik: list(rows) for cik, rows in groupby(store.query(FACTS, [*args, sorted({t for tags in TAGS.values() for t in tags})]),
                                                        key=lambda row: row["cik"])}
        tables = {"sec_fiscal_calendar_v1": [], "sec_normalized_v1": [], "sec_normalization_diagnostics_v1": []}
        for cik in chunk:
            for name, records in zip(tables, normalize_issuer(cik, calendars.get(cik, ()), facts.get(cik, ()))):
                tables[name].extend(records)
        with store.transaction():
            for name, records in tables.items():
                store.db.execute(f"DELETE FROM {name} WHERE cik IN (SELECT unnest(?::BIGINT[]))", args)
                for batch in batched(records, store.batch_size):
                    with store.relation("normalized_rows", batch):
                        store.db.execute(f"INSERT INTO {name} BY NAME SELECT * FROM normalized_rows")


def as_of(store, cutoff, *, allow_acceptance_proxy=False, cik=None, require_local_filing_receipt=False):
    """Latest single-filing vintage strictly before cutoff. Future and untimed rows are excluded."""
    if not isinstance(cutoff, datetime) or cutoff.tzinfo is None or cutoff.utcoffset() is None:
        raise ValueError("An aware cutoff timestamp is required")
    clock = ("coalesce(verified_available_at, acceptance_proxy_at)" if allow_acceptance_proxy
             else "verified_available_at")
    condition = "AND cik=?" if cik is not None else ""
    receipt = """AND EXISTS (SELECT 1 FROM filings f WHERE f.provider='sec' AND f.cik=sec_normalized_v1.cik
                   AND f.accession=sec_normalized_v1.accession AND f.retrieved_at<=?)""" if require_local_filing_receipt else ""
    params = [cutoff] if cik is None else [cutoff,cik]
    if require_local_filing_receipt:
        params.append(cutoff)
    return store.query(f"""
        SELECT *, {clock} AS used_available_at,
            CASE WHEN verified_available_at IS NOT NULL THEN 'verified_availability'
                 ELSE 'sec_acceptance_proxy' END AS clock_basis
        FROM sec_normalized_v1 WHERE {clock} < ? {condition} {receipt}
        QUALIFY row_number() OVER (
          PARTITION BY cik,metric,period_kind,fiscal_year,fiscal_quarter
          ORDER BY {clock} DESC, accession DESC, version_id DESC
        )=1
        ORDER BY cik,fiscal_year,fiscal_quarter,metric,period_kind
    """, params)
