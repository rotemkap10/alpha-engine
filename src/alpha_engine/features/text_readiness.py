"""Filing-pair inventory and registered text input feasibility. No outcome access."""
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256

from alpha_engine.features.research_benchmark import disjoint_count, request_for
from alpha_engine.features.research_universe import BENCHMARKS, DEVELOPMENT, LOCK, load
from alpha_engine.features.return_labels import path_reasons, plan_window


def date_bridge(filed, calendar):
    """Indexed date proxy: first exchange open strictly after that filing date."""
    days = calendar[0]
    ix = bisect_right(days, filed)
    return days[ix] if ix < len(days) else None


def potential_pairs(store, ciks):
    return store.query("""
        SELECT p.cik,p.accession,p.form,p.filed_date,p.period_end,p.document_url,
               q.accession AS preceding_accession,q.filed_date AS preceding_filed_date,
               q.document_url AS preceding_document_url
        FROM filings p JOIN filings q ON q.cik=p.cik AND q.provider=p.provider AND q.form=p.form
          AND q.filed_date<p.filed_date AND date_diff('day',q.period_end,p.period_end) BETWEEN 345 AND 385
        WHERE p.provider='sec' AND p.cik IN (SELECT unnest(?::BIGINT[])) AND p.form IN ('10-K','10-Q')
          AND p.filed_date>=? AND p.filed_date<? AND p.period_end<p.filed_date AND q.period_end<q.filed_date
          AND p.document_url IS NOT NULL AND q.document_url IS NOT NULL
        QUALIFY row_number() OVER (PARTITION BY p.cik,p.form,p.period_end
            ORDER BY p.filed_date,p.accession,abs(date_diff('day',q.period_end,p.period_end)-365),
                     q.filed_date,q.accession)=1
        ORDER BY p.filed_date,p.cik,p.accession
    """, [sorted(ciks), DEVELOPMENT, LOCK])


def sections(reports, originals):
    output, seen = [], set()
    for relative in ("phase4d/text_comparisons.json", "phase4e/text_comparisons.json",
                     "phase4e/current_text/text_comparisons.json"):
        for row in load(reports / relative)["comparisons"]:
            if row["status"] != "compared":
                continue
            a, b = row["sources"]
            slot = a["accession"], b["accession"], row["section"]
            if slot in seen:
                continue
            seen.add(slot)
            for source in (a, b):
                receipt = originals.get(source["accession"])
                if receipt and receipt["payload_sha256"] != source["payload_sha256"]:
                    raise ValueError("Text comparison original hash mismatch")
            output.append(row)
    return output


def blind_pilot(rows, policy):
    groups = defaultdict(list)
    for row in rows:
        groups[row["decision_session"].year, row["form"]].append(row)
    for group in groups.values():
        group.sort(key=lambda r: sha256(f'{policy["version"]}:{r["accession"]}'.encode()).digest())
    selection, seen = [], set()
    cells = [iter(group) for _, group in sorted(groups.items())]
    while cells and len(selection) < policy["pilot_pairs"]:
        available = []
        for cell in cells:
            row = next((candidate for candidate in cell if candidate["cik"] not in seen), None)
            if row:
                selection.append({key: row[key] for key in (
                    "cik", "form", "accession", "preceding_accession", "document_url", "preceding_document_url",
                    "filed_date", "decision_session", "has_both_originals")})
                seen.add(row["cik"])
                available.append(cell)
                if len(selection) == policy["pilot_pairs"]:
                    break
        cells = available
    return selection


def audit_text(settings, store, data, policy):
    calendar, universe, presence, originals, _ = data
    reports = settings.data_dir / "reports"
    by_cik = defaultdict(set)
    for spans in universe.intervals.values():
        for span in spans:
            by_cik[span.cik].add(span.security_id)
    p = policy["text"]
    horizon = p["horizon_sessions"]
    comparisons = sections(reports, originals)
    historical = [r for r in comparisons if all(s["accession"] in originals for s in r["sources"])]
    core = {(r["sources"][0]["accession"], r["sources"][1]["accession"]): r
            for r in historical if r["section"] == "md_and_a"}
    audit_rows = []
    reasons = Counter()
    for filing in potential_pairs(store, by_cik):
        day = date_bridge(filing["filed_date"], calendar)
        key = (filing["preceding_accession"], filing["accession"])
        files_present = all(a in originals for a in key)
        r = {**filing, "decision_session": day, "has_both_originals": files_present,
             "validated_mda": key in core, "annotation_direction": None}
        if day is None:
            reason = "no_prelock_decision"
        else:
            window = plan_window(calendar, day, horizon)
            candidates = [(sid, universe.identity(sid, day, day)) for sid in sorted(by_cik[r["cik"]])]
            candidates = [(sid, span) for sid, span in candidates if span]
            reason = None
            if not window.mature:
                reason = "maturity_censored_by_holdout"
            elif len(candidates) != 1:
                reason = "issuer_not_uniquely_supported_at_decision"
            else:
                sid, interval = candidates[0]
                req = request_for(universe, {"security_id": sid}, interval, window, "IWM", policy)
                flags = path_reasons(req)
                if flags:
                    reason = flags[0]
                elif any(mark not in presence[k] for k in (sid, BENCHMARKS["IWM"])
                         for mark in (window.entry, window.exit)):
                    reason = "market_mark_or_volume_missing"
                r.update(security_id=sid, entry=window.entry, exit=window.exit, maturity=window.maturity)
        r.update(market_path_supported=reason is None, market_exclusion=reason)
        reasons[reason or "conditional_price_path_supported"] += 1
        audit_rows.append(r)

    candidates = [r for r in audit_rows if r["market_path_supported"]]
    locally_joinable = [r for r in candidates if r["validated_mda"]]
    directional_locators = {(r["sources"][0]["accession"], r["sources"][1]["accession"]) for r in core.values()
                            if any(t["side"] == "later" and t["edit"] in {"insert", "replace"} and
                                   t["topic"] in {"demand", "backlog"} for t in r["topics"])}
    new_originals = {a for r in candidates for a in (r["accession"], r["preceding_accession"]) if a not in originals}
    counts = {
        "historical_validated_section_comparisons": len(historical),
        "prospective_section_comparisons": len(comparisons)-len(historical),
        "historical_validated_mda_pairs": len(core),
        "historical_validated_risk_pairs": sum(r["section"] == "risk_factors" for r in historical),
        "historical_validated_issuers": len({x["sources"][0]["issuer_cik"] for x in historical}),
        "mda_pairs_with_demand_or_backlog_locators": len(directional_locators),
        "metadata_pair_candidates": len(audit_rows),
        "metadata_candidate_issuers": len({r["cik"] for r in audit_rows}),
        "path_supported_event_upper_bound": len(candidates),
        "path_supported_issuer_upper_bound": len({r["cik"] for r in candidates}),
        "path_supported_disjoint_60_session_holds_upper_bound": disjoint_count(
            [plan_window(calendar, r["decision_session"], horizon) for r in candidates]),
        "path_supported_validated_mda_pairs": len(locally_joinable),
        "path_supported_validated_mda_issuers": len({r["cik"] for r in locally_joinable}),
        "path_supported_pairs_with_both_originals": sum(r["has_both_originals"] for r in candidates),
        "distinct_missing_originals_in_path_supported_pool": len(new_originals),
        "verified_directional_annotations": 0, "ready": False,
        "paired_document_metadata_and_market_exclusions": dict(reasons),
        "historical_outcomes_accessed": False, "runtime_llm_calls": 0,
        "timing_basis": "first exchange open strictly after indexed SEC filing date, availability proxy",
    }
    features = [{
        "issuer": r["sources"][1]["issuer_cik"], "section": r["section"],
        "earlier_accession": r["sources"][0]["accession"], "later_accession": r["sources"][1]["accession"],
        "earlier_sha256": r["sources"][0]["payload_sha256"], "later_sha256": r["sources"][1]["payload_sha256"],
        "later_source_url": r["sources"][1]["document_url"],
        "added_blocks": r["metrics"]["added_blocks"], "removed_blocks": r["metrics"]["removed_blocks"],
        "replaced_block_spans": r["metrics"]["replaced_block_spans"],
        "term_overlap": r["metrics"]["jaccard_unique_terms"],
        "candidate_topic_source_spans": r["topics"], "coded_business_direction": None,
    } for r in historical]
    return {**counts, "pair_inventory": audit_rows, "prepared_section_features": features,
            "next_blinded_annotation_pilot": blind_pilot(candidates, p)}
