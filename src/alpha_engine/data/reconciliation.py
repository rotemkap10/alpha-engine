"""Compare observed market inputs without overwriting an independent provider."""
from math import isfinite
from statistics import median


def price_overlap(primary, complement, *, split_factors=None):
    """Compare common sessions. A supplied factor converts primary price to the complement basis."""
    primary_by_day = {r.session:r for r in primary}
    alternative = {r.session:r for r in complement}
    if len(primary_by_day)!=len(primary) or len(alternative)!=len(complement):
        raise ValueError("A provider response has duplicate sessions")
    common = primary_by_day.keys()&alternative.keys()
    comparable, discrepancy, absent = 0,[],0
    for day in sorted(common):
        a,b = primary_by_day[day],alternative[day]
        if (not all(p is not None and isfinite(p) and p>0 for p in (a.close,b.close))
                or not a.currency or a.currency!=b.currency):
            absent+=1
            continue
        factor = 1 if a.adjustment==b.adjustment else (split_factors or {}).get(day)
        if factor is None or not isfinite(factor) or factor<=0:
            continue
        comparable+=1
        discrepancy.append(abs(b.close/(a.close*factor)-1)*10_000)
    return {"primary_sessions":len(primary_by_day),"complement_sessions":len(alternative),
            "common_sessions":len(common),"complement_only_sessions":len(alternative.keys()-primary_by_day.keys()),
            "primary_only_sessions":len(primary_by_day.keys()-alternative.keys()),
            "compatible_price_pairs":comparable,"overlap_with_missing_or_different_currency":absent,
            "unresolved_adjustment_pairs":len(common)-comparable-absent,
            "median_abs_close_gap_bps":median(discrepancy) if discrepancy else None,
            "max_abs_close_gap_bps":max(discrepancy) if discrepancy else None}


def action_comparison(expected, provider_actions):
    """Exact independent terms, on their registered date and basis, or an explicit gap."""
    result = []
    for kind,day,value in expected:
        matches = [a for a in provider_actions if a.action_type==kind and a.session==day]
        result.append({"type":kind,"session":day,"expected":value,"observed":[a.value for a in matches],
                       "status":"missing" if not matches else "matched_terms" if len(matches)==1
                       and abs(matches[0].value-value)<1e-8 else "conflicting_or_unresolved"})
    return result
