"""Run the research pipeline on a fictional issuer and generated market series."""
from argparse import ArgumentParser
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp
import gzip
import json

import exchange_calendars
import numpy as np

from alpha_engine.disclosures import business_state, economic_intelligence, multi_workflow
from alpha_engine.disclosures import prospective_hybrid as prospective
from alpha_engine.disclosures.context import paper_windows
from alpha_engine.disclosures.journal import Journal
from alpha_engine.disclosures.valuation import cash_scenarios
from alpha_engine.features.market import MarketSeries, compute_market
from alpha_engine.insider.rules import NY


CIK = 9_999_999_999
ISSUER = "Synthetic Circuit Works"
TICKER = "DEMO"
REPO = Path(__file__).resolve().parents[1]


def synthetic_filing(directory, cutoff):
    accepted = (cutoff - timedelta(minutes=10)).astimezone(NY).replace(microsecond=0)
    accession = f"{CIK}-{accepted.year % 100:02d}-000001"
    url = f"https://www.sec.gov/Archives/edgar/data/{CIK}/{accession.replace('-', '')}/{accession}.txt"
    year = cutoff.year + 1
    raw = (
        f"<ACCEPTANCE-DATETIME>{accepted:%Y%m%d%H%M%S}\n"
        f"ACCESSION NUMBER: {accession}\nCONFORMED SUBMISSION TYPE: 8-K\n"
        f"FILED AS OF DATE: {accepted:%Y%m%d}\n"
        "<DOCUMENT>\n<TYPE>EX-99.1\n<FILENAME>synthetic-release.htm\n<TEXT>"
        f"<p>Synthetic demonstration. Fictional management raised full year fiscal {year} revenue guidance "
        "from US$80 million to US$100 million to US$100 million through US$120 million.</p>"
        "</TEXT></DOCUMENT>\n"
    ).encode()
    proof = {"url": url, "sha256": sha256(raw).hexdigest(), "bytes": len(raw), "kind": "submission",
             "observed_at": cutoff - timedelta(minutes=5)}
    archive = directory / "phase15"
    payloads = archive / "payloads"
    payloads.mkdir(parents=True)
    (payloads / f"{proof['sha256']}.gz").write_bytes(gzip.compress(raw, mtime=0))
    (directory / "synthetic-submission.txt").write_bytes(raw)
    parsed = multi_workflow.earnings({"sources": [proof], "accession": accession, "form": "8-K",
                                     "archive": "phase15"}, archive)
    family = multi_workflow.guidance(parsed, [])
    assert parsed["acceptance_at"] and family["status"] == "research_worthy"
    return {"event_id": f"synthetic:{accession}", "accession": accession, "cik": CIK,
            "issuer": ISSUER, "symbols": [TICKER], "acceptance_at": parsed["acceptance_at"],
            "first_local_observation": proof["observed_at"], "information_cutoff": cutoff,
            "mode": "synthetic_demo", "public_clock_basis": "simulated source and acceptance clocks",
            "evidence": family["evidence"], "source_receipts": [proof], "families": [family],
            "thesis": "Test whether higher sales convert into operating cash.",
            "counter_thesis": ["Growing sales can coincide with declining cash conversion."],
            "invalidation_conditions": ["Later comparable cash-flow evidence contradicts conversion."],
            "research_decision": "synthetic_diligence"}


def synthetic_statements(cutoff):
    latest = 4 * (cutoff.year - 1) + 3
    rows = []
    for i, slot in enumerate(range(latest - 11, latest + 1)):
        year, quarter = divmod(slot, 4)
        first = date(year, quarter * 3 + 1, 1)
        next_start = date(year + 1, 1, 1) if quarter == 3 else date(year, quarter * 3 + 4, 1)
        last = next_start - timedelta(days=1)
        known_at = datetime.combine(last + timedelta(days=10), datetime.min.time(), UTC)
        for name, amount in (("revenue", 16 + 0.7 * i + 0.03 * i**2),
                             ("operating_income", 2 + 0.2 * i), ("operating_cash_flow", 4 - 0.12 * i),
                             ("free_cash_flow", 3 - 0.14 * i)):
            rows.append({"slot": slot, "metric": name, "value": amount * 1_000_000, "unit": "USD",
                         "start": first, "end": last, "known_at": known_at,
                         "concepts": [name], "version_id": f"synthetic-{slot}-{name}",
                         "accession": f"synthetic-{slot}", "url": "https://example.invalid/synthetic-statement"})
    return {"rows": rows, "scope": [], "status": "synthetic"}


def run(directory):
    cutoff = datetime.now(UTC)
    event = synthetic_filing(directory, cutoff)
    economics = economic_intelligence.assess_business(event, {}, cutoff)
    guidance = economics["families"]["guidance"][0]
    trajectory = business_state.freeze_state(synthetic_statements(cutoff), event, economics, cutoff)
    features = trajectory["statement"]["features"]

    rng = np.random.default_rng(42)
    prices = 25 * np.exp(np.cumsum(rng.normal(0.0003, 0.013, 90)))
    risk = compute_market(MarketSeries(prices), groups=("returns", "risk")).values
    volatility = float(risk["realized_volatility_20"][-1])
    drawdown = float(risk["rolling_max_drawdown_20"][-1])

    assumption = {"revenue_b": 0.11, "operating_margin": 0.17, "operating_cash_to_ebit": 0.8,
                  "capex_b": 0.004, "starting_cash_b": 0.02, "minimum_cash_b": 0.01,
                  "new_debt_b": 0., "debt_repayments_b": 0., "new_equity_proceeds_b": 0.,
                  "starting_shares_b": 0.01, "incremental_shares_b": 0., "price_to_fcf": 20.}
    cases = [{**assumption, "name": label, "operating_margin": margin}
             for label, margin in (("downside", 0.13), ("reference", 0.17), ("upside", 0.21))]
    values = cash_scenarios(float(prices[-1]), {"cases": cases, "available_at": cutoff.isoformat(),
                                              "fiscal_period": guidance["fiscal_period"]})
    business = prospective.business_evidence(event, [])
    business.update(economic_assessment=economics, trajectory=trajectory)
    forecast = {"status": "unavailable"}
    market = {"status": "synthetic", "latest_close": float(prices[-1]),
              "daily_volatility_20_annualized": volatility, "archived_analogues": {"status": "unavailable"}}
    quant = prospective.quantitative_evidence(market, {}, forecast, {"cash_scenarios": values})
    hybrid = prospective.hybrid_view(business, quant)
    view = {"business": business, "quantitative": quant, "hybrid": hybrid, "provenance": {}}

    policy = json.loads((REPO / "config/phase20_prospective_v1.json").read_bytes())
    policy.update(version="synthetic-portfolio-demo-v1", activated_at=(cutoff-timedelta(days=1)).isoformat())
    calendar = exchange_calendars.get_calendar("XNYS")
    windows = paper_windows(calendar, cutoff)
    entry = calendar.session_open(windows["20"]["entry"]).to_pydatetime()
    identity = {"cik": CIK, "ticker": TICKER, "security_id": "synthetic-demo", "observed_at": cutoff}
    with Journal(directory / "synthetic-ledger") as ledger:
        record, count = prospective.register_event(ledger, event, identity, view, policy, cutoff,
                                                   datetime.now(UTC), windows, entry, forecast)
        assert count == 1 and not record["paper_approved"]
    for arm, packet in record["packets"].items():
        (directory / f"synthetic-{arm}.md").write_text("Synthetic fixture only.\n\n" + packet["markdown"])

    report = "\n".join([
        "# Synthetic research demonstration", "",
        "All filings, company identity, statements, valuations and prices are fictional.",
        "The SEC-shaped source URL is a parser fixture. See the retained local submission for the demo input.", "",
        "- [Synthetic source document](synthetic-submission.txt)",
        f"- Original SHA-256 {event['source_receipts'][0]['sha256']}.",
        f"- Guidance midpoint moved from USD {guidance['prior_midpoint']:,.0f} to USD {guidance['new_midpoint']:,.0f}"
        f" ({guidance['revision_fraction']:+.1%}).",
        f"- Latest comparable quarterly revenue growth {features['revenue_growth_yoy']['value']:+.1%}.",
        f"- Latest-quarter cash conversion {features['cash_conversion']['value']:.1%}.",
        f"- Generated-price annualized volatility {volatility:.1%}. Trailing 20-session drawdown {drawdown:.1%}.",
        f"- Conditional reference cash value USD {values['cases'][1]['implied_equity_value_per_share']:.2f} per share.",
        f"- Frozen synthetic entry {record['entry_at'].isoformat()} with 20- and 40-session outcomes pending.",
        "- Isolated packets and a digest-linked synthetic ledger were written to this run directory.", "",
    ])
    (directory / "research.md").write_text(report)
    print(f"Synthetic demonstration complete. Report at {directory / 'research.md'}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/portfolio-demo"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(Path(mkdtemp(prefix="run-", dir=args.output)))


if __name__ == "__main__":
    main()
