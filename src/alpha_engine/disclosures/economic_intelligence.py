"""Source-timed economic arithmetic for the existing business-event families."""
from collections import defaultdict
from datetime import datetime, timedelta
from decimal import Decimal
from math import isfinite
import re
from urllib.parse import urlsplit

from .context import clock
from .valuation import ratio

VERSION = 'phase27-economics-v1'
HEX = re.compile(r'[a-f0-9]{64}')
EDGAR = re.compile(r'/Archives/edgar/data/\d+/(\d{18})(?:/|$)', re.I)
WORDS = dict(zip('one two three four five six seven eight nine ten'.split(), range(1, 11), strict=True))
TERM = r'(\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten)'
ECONOMIC_CONTEXT = re.compile(r'\b(?:organic (?:revenue|growth)|organically|revenues? from acquired businesses|(?:acquired|acquisition)[^.]{0,50}contribut\w*|'
                              r'without an enforceable obligation|(?:recognized|recognize)[^.]{0,125}next (?:12|twelve) months|'
                              r'customer concentration|working capital|foreign currency|net debt|financing|dilution)\b', re.I)
ANNUAL_SALES = re.compile(r'^(?:condensed )?consolidated statement[s]? of (?:operations|income) '
    r'\(dollars in (millions|thousands)[^)]*\) (?:\(unaudited\) )?three months ended year ended '
    r'(\w+ \d{1,2}), (\w+ \d{1,2}), (\d{4}) (\d{4}) (\d{4}) (\d{4}) (?:total )?(?:net )?revenues? '
    r'\$ ([\d,.]+) \$ ([\d,.]+) \$ ([\d,.]+) \$ ([\d,.]+)', re.I)


def number(value):
    if isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return x if isfinite(x) else None


def at(value, cutoff):
    try:
        when = clock(value)
    except (TypeError, ValueError, AttributeError):
        return None
    return when if when and when.tzinfo and when.utcoffset() is not None and when <= cutoff else None


def accession(url):
    path = urlsplit(url)
    match = EDGAR.match(path.path) if path.scheme == 'https' and path.netloc == 'www.sec.gov' else None
    if match:
        value = match[1]
        return f'{value[:10]}-{value[10:12]}-{value[12:]}'


def event_sources(event, cutoff):
    receipts = defaultdict(list)
    for src in event.get('source_receipts', []):
        stamp = at(src.get('observed_at'), cutoff)
        acc = accession(src.get('url', ''))
        if acc and stamp and HEX.fullmatch(src.get('sha256', '')):
            receipts[(src['sha256'], acc)].append(stamp)
    refs = defaultdict(list)
    accepted = at(event.get('acceptance_at'), cutoff)
    if accepted is None:
        return {}
    for ref in (*event.get('evidence', []), *event.get('economic_evidence', [])):
        url = ref.get('url', '')
        acc = accession(url)
        stamps = receipts.get((ref.get('sha256'), acc))
        if not (stamps and ref.get('id') and type(ref.get('start')) is int
                and type(ref.get('end')) is int and 0 <= ref['start'] < ref['end']):
            continue
        available = min(stamps)
        if acc == event['accession']:
            available = max(available, accepted)
        item = {k: ref[k] for k in ('id', 'url', 'sha256', 'start', 'end')}
        item.update(accession=acc, available_at=available.isoformat(), text=ref.get('text', ''))
        if item not in refs[ref['id']]:
            refs[ref['id']].append(item)
    return {key: rows[0] for key, rows in refs.items() if len(rows) == 1}


def evidence(refs, ids):
    return [refs[key] for key in dict.fromkeys(ids) if key in refs]


def refs_only(rows):
    return [{k: v for k, v in row.items() if k != 'text'} for row in rows]


def matched_sources(refs, ids, event_accession, prior=None):
    rows = evidence(refs, ids)
    found = {r['accession'] for r in rows}
    expected = {event_accession} | ({prior} if prior else set())
    return refs_only(rows) if expected <= found else []


def scale(finance, metric, cutoff, *, as_of=None):
    value = number(finance.get('usd', {}).get(f'ttm_{metric}'))
    rows = finance.get('lineage', {}).get(metric, [])
    if len(rows) != 4 or value is None or value <= 0:
        return None, []
    if len({str(r.get('period_end')) for r in rows if r.get('period_end')}) != 4 or not all(
        at(r.get('available_at'), cutoff) and accession(r.get('url', '')) == r.get('accession') and r.get('version')
        for r in rows
    ):
        return None, []
    if as_of and max(str(r['period_end']) for r in rows) != str(as_of):
        return None, []
    return value, rows


def accounting_context(finance, cutoff):
    evidence = finance.get('lineage', {})
    previous = finance.get('annual_prior_lineage', {})
    before = finance.get('annual_prior_usd', {})
    usd = finance.get('usd', {})
    rows = {}

    def basis(k, earlier=False):
        proof = (previous if earlier else evidence).get(k, [])
        value = number(before.get(k) if earlier else usd.get(f'ttm_{k}'))
        valid = len(proof) == 4 and all(at(r.get('available_at'), cutoff) and r.get('version')
            and accession(r.get('url', '')) == r.get('accession') for r in proof)
        return value, proof if valid and value is not None else []

    for k in ('revenue','operating_income','operating_cash_flow','free_cash_flow'):
        a, src_a = basis(k)
        b, src_b = basis(k, earlier=True)
        if src_a and src_b:
            rows[k] = {'current_usd': a, 'prior_usd': b, 'change_usd': a-b, 'growth_fraction': ratio(a-b,b),
                       'current_sources': src_a, 'prior_sources': src_b, 'basis': 'reported_trailing_four_fiscal_quarters'}

    def comparable_ratio(num, denom, earlier):
        a, src_a = basis(num, earlier); b, src_b = basis(denom, earlier)
        if src_a and src_b and [r['period_end'] for r in src_a] == [r['period_end'] for r in src_b]:
            return ratio(a,b)

    op_now, op_prior = (comparable_ratio('operating_income','revenue', prev) for prev in (False,True))
    cash_now, cash_prior = (comparable_ratio('operating_cash_flow','operating_income', prev) for prev in (False,True))
    threats = []
    if op_now is not None and op_prior is not None and op_now < op_prior and rows['revenue']['change_usd'] > 0:
        threats.append('Reported revenue rose while the aligned trailing operating margin fell.')
    if cash_now is not None and cash_prior is not None and cash_now < cash_prior:
        threats.append('Aligned trailing operating cash flow per dollar of operating income weakened.')
    balance = {}
    for key, row in finance.get('balance_comparison', {}).items():
        src = row.get('sources',[]); a,b = (number(row.get(k)) for k in ('current_usd','prior_usd'))
        if a is not None and b is not None and len(src)==2 and all(at(x.get('available_at'),cutoff)
                and x.get('version') and accession(x.get('url',''))==x.get('accession') for x in src):
            balance[key] = {**row,'change_usd':a-b}
    if balance.get('debt',{}).get('change_usd',0)>0:
        threats.append('Reported debt was higher at the comparable year-over-year fiscal date.')
    return {'unit':'USD', 'paired_trailing_figures':rows, 'operating_margin_current':op_now, 'operating_margin_prior':op_prior,
            'operating_cash_conversion_current':cash_now, 'operating_cash_conversion_prior':cash_prior,
            'balance_changes':balance,'contradictions':threats}


def mid(bounds):
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        return None
    lower, upper = map(number, bounds)
    return lower / 2 + upper / 2 if lower is not None and upper is not None and lower <= upper else None


def annual_sales(refs, current_accession):
    rows = []
    for r in refs.values():
        if r['accession'] != current_accession or not (m := ANNUAL_SALES.match(r['text'])):
            continue
        if m[2].lower()!=m[3].lower() or m[4]!=m[6] or m[5]!=m[7] or int(m[6])-int(m[7])!=1:
            continue
        curr, prev = (exact_day(f'{m[3]}, {m[k]}') for k in (6,7))
        if not curr or not prev:
            continue
        unit = 10**(6 if m[1].lower()=='millions' else 3)
        rows.append({'end':curr, 'prior_end':prev,'current':float(Decimal(m[10].replace(',', ''))*unit),
                     'prior':float(Decimal(m[11].replace(',', ''))*unit),'source':refs_only([r])[0]})
    return rows[0] if len({(r['end'],r['prior_end'],r['current'],r['prior']) for r in rows})==1 else None


def guidance_rows(family, refs, event_accession, annual):
    output = []
    for row in family['observations']:
        if row.get('comparison') not in ('raised', 'lowered', 'reiterated'):
            continue
        old, new = mid(row.get('prior_range')), mid(row.get('new_range'))
        fields = ('metric', 'accounting_basis', 'currency', 'scope', 'fiscal_period', 'prior_range', 'new_range')
        prior = row.get('prior_accession')
        proof = matched_sources(refs, row.get('evidence_ids', []), event_accession, prior)
        if not proof or old is None or new is None or not all(row.get(k) for k in fields):
            continue
        same_presentation = annual and any(s['url']==annual['source']['url'] for s in proof)
        comparable = (same_presentation and row['metric']=='revenue' and row['accounting_basis']=='reported'
                      and row['scope']=='issuer_consolidated' and row['currency']=='reported_dollars'
                      and row['fiscal_period']==f"FY{annual['end'].year+1}")
        output.append({**{k: row[k] for k in fields}, 'source_kind': 'issuer_management_guidance',
                       'change': row['comparison'], 'prior_midpoint': old, 'new_midpoint': new,
                       'absolute_revision': new-old, 'revision_fraction': ratio(new-old, old),
                       'implied_growth_from_prior_actual':ratio(new-annual['current'],annual['current']) if comparable else None,
                       'prior_actual_sources':[annual['source']] if comparable else [],
                       'prior_comparison_basis': row.get('prior_source_basis'), 'sources': proof})
    return output


def implied_guidance_margins(rows):
    outputs = []
    for profit in rows:
        if profit['metric'] not in ('operating_profit','ebitda') or profit['scope']!='issuer_consolidated':
            continue
        comparable = [r for r in rows if r['metric']=='revenue' and r['scope']==profit['scope'] and r['accounting_basis']=='reported'
                      and (r['fiscal_period'],r['currency'])==(profit['fiscal_period'],profit['currency'])]
        if len(comparable)==1:
            revenue=comparable[0]
            old,new=(ratio(profit[k],revenue[k]) for k in ('prior_midpoint','new_midpoint'))
            if old is not None and new is not None:
                outputs.append({'profit_metric':profit['metric'],'profit_basis':profit['accounting_basis'],'fiscal_period':profit['fiscal_period'],
                    'prior_implied_margin':old,'new_implied_margin':new,'margin_change_fraction':new-old,
                    'sources':[*profit['sources'],*revenue['sources']]})
    return outputs


def exact_day(value):
    for fmt in ('%B %d, %Y', '%b %d, %Y', '%Y-%m-%d'):
        try:
            return datetime.strptime(value, fmt).date()
        except (TypeError, ValueError):
            continue
    return None


def operating_rows(family, refs, event, finance, cutoff, annual):
    output = []
    for row in family['observations']:
        prior = row.get('previous_original') or {}
        original_value = number(prior.get('reported_value'))
        period = row.get('dates') or []
        current, previous = number(row.get('current')), number(row.get('previous'))
        if (len(period) != 2 or row.get('period_basis') != 'dated_fiscal_year_over_year'
                or row.get('comparison') in ('conflicting_values_in_sources', 'prior_release_disagrees_with_current_comparative')
                or not prior.get('matches_new_report_comparative') or not prior.get('accession')
                or not (before := at(prior.get('accepted_at'), cutoff)) or before >= at(event['acceptance_at'], cutoff)
                or current is None or current < 0 or previous is None or previous <= 0 or original_value is None
                or abs(original_value/previous-1)>=.005):
            continue
        end, start = map(exact_day, period)
        proof = matched_sources(refs, row.get('evidence_ids', []), event['accession'], prior['accession'])
        if not proof or not end or not start or not 350 <= (end-start).days <= 380 or end > cutoff.date():
            continue
        usd = row.get('currency') == 'USD'
        base, denominator = scale(finance, 'revenue', cutoff, as_of=end) if usd else (None, [])
        if (base is None and row['currency']=='reported_dollars' and annual and annual['end']==end
                and any(s['url']==annual['source']['url'] for s in proof)):
            base, denominator = annual['current'], [annual['source']]
        output.append({'metric': row['metric'], 'currency': row['currency'], 'basis': row['basis'],
                       'current_period_end': end.isoformat(), 'prior_period_end': start.isoformat(),
                       'reported_current': current, 'reported_previous': previous, 'reported_growth_fraction': current/previous-1,
                       'ttm_revenue_fraction': ratio(current, base), 'ttm_revenue_denominator_sources': denominator,
                       'scope': 'reported_comparison_organic_unverified', 'sources': proof})
    return output


def backlog_components(rows, refs, current_accession):
    rpo, backlog = ({r['metric']: r for r in rows}.get(k) for k in ('remaining_performance_obligations', 'backlog'))
    if not rpo or not backlog or any(rpo[k] != backlog[k] for k in ('current_period_end', 'prior_period_end', 'currency', 'basis')):
        return None
    linked = {r['id'] for r in rpo['sources']} & {r['id'] for r in backlog['sources']}
    citations = [r for r in evidence(refs, sorted(linked)) if r['accession'] == current_accession]
    heading = [r for r in citations if re.search(r'remaining performance obligations\s+agreements without an enforceable obligation[^\n]{0,12}backlog', r['text'], re.I)]
    for ref in citations:
        if not heading or not re.match(r'^total\s+\$', ref['text'], re.I):
            continue
        values = [float(Decimal(x.replace(',', ''))*10**6) for x in re.findall(r'\$\s*([\d,]+(?:\.\d+)?)', ref['text'])]
        if len(values) != 9 or not any('dollars in millions' in h['text'].lower() for h in heading):
            continue
        cr, cn, cb, _, _, _, pr, pn, pb = values
        if (cr, cb, pr, pb) != (rpo['reported_current'], backlog['reported_current'], rpo['reported_previous'], backlog['reported_previous']):
            continue
        if min(cn, pn, cb, pb) <= 0 or cn>cb or pn>pb:
            continue
        return {'reported_non_enforceable_current': cn, 'reported_non_enforceable_prior': pn,
                'non_enforceable_current_fraction': cn/cb, 'non_enforceable_prior_fraction': pn/pb,
                'non_enforceable_share_of_reported_backlog_increase': ratio(cn-pn, cb-pb),
                'current_total_minus_reported_components':cb-cr-cn,
                'prior_total_minus_reported_components':pb-pr-pn,
                'currency': rpo['currency'], 'sources': refs_only([heading[0], ref])}
    return None


def disclosed_recognition(refs, current_accession, balances):
    pattern = re.compile(r'\bexpect(?:s)? to recognize (?:approximately )?(\d+(?:\.\d+)?)\s*% '
        r'of (?:the |its )?remaining performance obligations (?:as revenue )?(?:over|within|in) the next (12|twelve|24|twenty-four) months\b', re.I)
    values = []
    for ref in refs.values():
        if ref['accession'] == current_accession and (match := pattern.search(ref['text'])) and 0 < float(match[1]) <= 100:
            values.append((float(match[1])/100, 12 if match[2].lower() in ('12','twelve') else 24, ref))
    if len({(fraction, months) for fraction,months,_ in values}) == 1:
        fraction, months, ref = values[0]
        return {'reported_expected_fraction':fraction,'months':months,'basis':'issuer_reported_percentage','sources':refs_only([ref])}
    if values:
        return None
    balance = next((r for r in balances if r['metric']=='remaining_performance_obligations'),None)
    if not balance:
        return None
    amount = re.compile(r'At (\w+ \d{1,2}, \d{4}), (?:we had |the company had )remaining performance obligations of '
        r'\$([\d,]+)\. The Company expects to recognize revenue on approximately \$([\d,]+) of the remaining performance obligations '
        r'over the next (12|twelve) months', re.I)
    issuer_path = urlsplit(balance['sources'][0]['url']).path.split('/')[:5]
    matched=[]
    for ref in refs.values():
        if urlsplit(ref['url']).path.split('/')[:5]!=issuer_path or not (m:=amount.search(ref['text'])):
            continue
        period=exact_day(m[1]); total=int(m[2].replace(',','')); expected=int(m[3].replace(',',''))
        if period and period.isoformat()==balance['current_period_end'] and 0 < expected <= total:
            matched.append((expected,total,ref))
    if len({(e,t) for e,t,_ in matched})==1:
        expected,total,ref=matched[0]
        return {'reported_expected_fraction':expected/total,'months':12,'reported_numerator':expected,
                'reported_denominator':total,'basis':'ratio of same-passage stated amounts; currency presentation scale cancels',
                'sources':refs_only([ref])}


def organic_bridge(refs, current_accession):
    match = re.compile(r'\b(?:contract |total |net )?revenues? (?:of \$[\d.,]+ (?:billion|million)(?:\(\*\))?\s+)?'
                      r'increased ([\d.]+)\s*%,? or ([\d.]+)\s*% organically\b', re.I)
    found = [(m,r) for r in refs.values() if r['accession']==current_accession and (m:=match.search(r['text']))]
    if len({(m[1],m[2]) for m,r in found})==1:
        m,r=found[0]
        return {'as_disclosed_reported_growth':float(m[1])/100,'as_disclosed_organic_growth':float(m[2])/100,
                    'reported_less_organic_percentage_points':float(m[1])-float(m[2]),
                    'period_basis':'same issuer sentence; verify fiscal period and all reconciling items', 'sources':refs_only([r])}


def years(text):
    for pattern in (rf'\binitial term of\s+{TERM}(?:\s*\(\d+\))?\s+years?\b', rf'\b{TERM}[- ]year initial term\b'):
        if match := re.search(pattern, text, re.I):
            token = match[1].lower()
            return (int(token) if token.isdecimal() else WORDS[token]) or None


def commercial_terms(family, refs, finance, cutoff, current_accession, assumptions=None):
    raw = family['observations']; direction = raw.get('direction') or {}; terms = raw.get('terms') or {}
    def excerpts(name):
        return [r for r in evidence(refs, terms.get(name, {}).get('evidence', [])) if r['accession'] == current_accession]

    direct = [r for r in evidence(refs, direction.get('evidence', [])) if r['accession'] == current_accession]
    side = direction.get('status') if direct else 'unverified'
    durations = [(d, r) for r in excerpts('duration') if (d := years(r['text']))]
    length = durations[0][0] if len({d for d,r in durations}) == 1 else None
    base, denominator = scale(finance, 'revenue', cutoff)
    amounts = []
    for item in raw.get('amounts', []):
        n = number(item.get('amount')); source = refs.get(item.get('source'))
        if n is None or n < 0 or not source or source['accession'] != current_accession:
            continue
        kind = item['kind']; line = source['text']
        if kind == 'unqualified_amount' and re.search(r'capacity reservation pre-?payment', line, re.I) and len(re.findall(r'\$\s*\d', line)) == 1:
            kind = 'capacity_prepayment'
        proof = bool(re.search(r'\b(?:guaranteed minimum|unconditional minimum|firm minimum)\b', line, re.I)
                     and re.search(r'\b(?:over|throughout|for) the (?:entire |full )?initial term\b', line, re.I)
                     and not re.search(r'\b(?:conditional|subject to|up to|milestone|approval|terminate)\b', line, re.I))
        usd = item.get('currency') == 'USD'
        annual = n/length if length and usd and proof and side in ('issuer_sells_or_supplies','issuer_is_seller') and kind=='guaranteed_minimum' else None
        amounts.append({'amount': n, 'currency': item['currency'], 'kind': kind, 'explicit_minimum_text_without_conditions': proof,
                        'quoted_amount_to_ttm_revenue': ratio(n, base) if usd and kind != 'unqualified_amount' else None,
                        'annualized_commitment_scenario_usd': annual, 'annualized_commitment_to_ttm_revenue': ratio(annual, base),
                        'denominator_sources': denominator if usd else [], 'sources': refs_only([source])})
    new_terms = [x for x in excerpts('binding_status') if re.search(r'\b(?:entered into|executed|definitive)\b', x['text'], re.I)]
    earlier = excerpts('previous_disclosure')
    label = ('repeated_economic_text' if 'same_issuer_same_normalized_economic_text' in family.get('reasons', []) else
             'prior_terms_cited_with_current_executed_agreement' if earlier and new_terms else
             'prior_terms_cited' if earlier else 'prior_contract_economics_unresolved')
    caveats = [*excerpts('revenue_recognition'), *excerpts('conditional_payments'), *excerpts('termination_rights')]
    candidates = {a['annualized_commitment_scenario_usd'] for a in amounts if a['annualized_commitment_scenario_usd'] is not None}
    scenario = None
    if assumptions and assumptions.get('accession')==current_accession and at(assumptions.get('available_at'),cutoff) and len(candidates)==1:
        margin, cash, capex = (number(assumptions.get(k)) for k in ('incremental_operating_margin','ocf_per_operating_income','annual_capex_usd'))
        if margin is not None and -1<=margin<=1 and cash is not None and cash>=0 and capex is not None and capex>=0:
            annual = next(iter(candidates)); profit = annual*margin; op, op_sources = scale(finance,'operating_income',cutoff)
            scenario = {'assumed_inputs_available_at':assumptions['available_at'],'assumed_operating_margin':margin,
                        'assumed_ocf_per_operating_income':cash,'assumed_annual_capex_usd':capex,
                        'levelized_annual_commitment_usd':annual,'scenario_annual_operating_profit_usd':profit,
                        'scenario_incremental_operating_profit_to_ttm':ratio(profit,op),'operating_income_denominator_sources':op_sources,
                        'scenario_annual_cash_after_capex_usd':profit*cash-capex,
                        'basis':'equal allocation scenario over initial term; incremental revenue requires separate evidence'}
    commencement = {int(m[1]) for r in excerpts('minimum_volume') if (m:=re.search(r'\bbeginning in (20\d\d)[^.;]{0,110}\bminimum quantity\b', r['text'], re.I))}
    return {'issuer_direction': side, 'initial_term_years': length, 'reported_amounts': amounts, 'novelty': label,
            'minimum_quantity_starts_calendar_year':next(iter(commencement)) if len(commencement)==1 else None,
            'incremental_assumption_scenario':scenario,
            'term_risks': [x['text'][:380] for x in caveats[:3]],
            'sources': refs_only({r['id']: r for r in direct+[r for _,r in durations]+new_terms+earlier+caveats}.values())}


def insider_rows(family, refs, current_accession):
    output = []
    for row in family['observations']:
        proof = matched_sources(refs, row.get('reference_ids', []), current_accession)
        if not proof:
            continue
        valid = row.get('status') == 'verified_direct_open_market'
        size = None
        if valid and row.get('share_increase_fraction') is not None:
            bought, before, after = (number(row.get(k)) for k in ('shares','inferred_before','disclosed_shares_after'))
            if bought is not None and before and after is not None and before+bought == after:
                size = ratio(bought, before)
        cash = number(row.get('cash_value'))
        output.append({'owner_cik': row.get('owner_cik'), 'role': row.get('owner_title') or row.get('relationship'),
                       'ownership': row.get('ownership') or ('D' if valid else None), 'status': row.get('status'),
                       'trade_date': row.get('trade_date'), 'purchase_value_usd': cash if valid and cash and cash > 0 else None,
                       'transaction_key':row.get('transaction_key'),
                       'purchase_to_prior_direct_holdings': size, 'sources': proof})
    return output


def insider_history(event, cutoff, candidates):
    accepted = at(event.get('acceptance_at'),cutoff)
    observed = at(event.get('first_local_observation'),cutoff)
    if not accepted or not observed:
        return None
    prior = {}
    for item in candidates:
        prev = at(item.get('acceptance_at'),cutoff)
        if (item.get('cik') != event.get('cik') or item.get('mode') != 'prospective' or not prev
                or not timedelta() < accepted-prev <= timedelta(days=90)):
            continue
        refs = event_sources(item, observed)
        for f in item.get('families', []):
            if f['family'] != 'insider_buying':
                continue
            for raw, parsed in ((r,r.get('transaction_key')) for r in f['observations']):
                sources = matched_sources(refs, raw.get('reference_ids', []), item['accession'])
                if parsed and sources and raw.get('status')=='verified_direct_open_market':
                    prior.setdefault(tuple(str(k) for k in parsed), {'owner_cik':raw['owner_cik'],
                        'acceptance_at':prev.isoformat(), 'inside_14_days':accepted-prev<=timedelta(days=14), 'sources':sources})
    rows = list(prior.values())
    recent = [r for r in rows if r['inside_14_days']]
    return {'observed_prior_purchases_90_days':len(rows), 'observed_prior_purchases_14_days':len(recent),
            'distinct_prior_owners_14_days':len({r['owner_cik'] for r in recent}),
            'owner_counts_90_days':{str(k):sum(r['owner_cik']==k for r in rows) for k in sorted({r['owner_cik'] for r in rows})},
            'observed_purchase_lineage':rows, 'basis':'prior original prospective issuer records observable by first local discovery'}


def assess_business(event, finance, cutoff, candidates=(), contract_assumptions=None):
    refs = event_sources(event, cutoff)
    acc = event['accession']
    families = {r['family']: r for r in event.get('families', [])}
    out = {'version': VERSION, 'cutoff': cutoff.isoformat(), 'accession': acc, 'families': {}}
    fields = out['families']; gaps = []
    annual = annual_sales(refs,acc)
    if f := families.get('guidance_revision'):
        fields['guidance'] = guidance_rows(f, refs, acc, annual)
        fields['implied_guidance_margins'] = implied_guidance_margins(fields['guidance'])
        gaps.extend(['Analyst consensus and organic/acquired bridge require separate compatible sources.'])
        if not fields['guidance']:
            gaps.append('No independently traceable comparable management guidance pair at the cutoff.')
    if f := families.get('business_acceleration'):
        operational = operating_rows(f, refs, event, finance, cutoff, annual) if refs else []
        fields['operations'] = {'balances': operational, 'backlog_components': backlog_components(operational, refs, acc),
                                'recognition_schedule':disclosed_recognition(refs,acc,operational)}
        gaps.append('Recognition schedule and organic backlog bridge require disclosed scope, timing and terms.')
    if f := families.get('commercial_agreement'):
        fields['contract'] = commercial_terms(f, refs, finance, cutoff, acc, contract_assumptions)
        gaps.append('Contract value alone cannot establish recognition, incremental contribution or enforceable volumes.')
    if f := families.get('insider_buying'):
        fields['insiders'] = insider_rows(f, refs, acc)
        fields['observed_insider_history'] = insider_history(event, cutoff, candidates)
        gaps.append('Prior observed ownership activity covers only retained and eligible Form 4 evidence.')
    qualifiers = [r for r in refs.values() if r['accession']==acc and ECONOMIC_CONTEXT.search(r['text'])]
    checkpoints = [{'metric':g['metric'],'target_fiscal_period':g['fiscal_period'],'quoted_issuer_range':g['new_range'],
                   'kind':'issuer_guidance_checkpoint','currency':g['currency'],'basis':g['accounting_basis'],'scope':g['scope'],
                   'resolution':'First comparable original reported value after registration. Match fiscal period, measure, currency and consolidation scope.',
                   'sources':g['sources']} for g in fields.get('guidance', []) if g['metric'] in ('revenue','operating_profit','diluted_eps','ebitda')]
    out.update(disclosure_qualifiers=[{**refs_only([r])[0], 'excerpt': r['text'][:280]} for r in qualifiers[:8]],
               reported_organic_comparison=organic_bridge(refs,acc),financial_context=accounting_context(finance,cutoff),
               checkpoints=checkpoints,missing=gaps)
    return out


def compare_expectations(economics, valuation):
    cash = valuation.get('cash_scenarios')
    output = {'basis':'valuation sensitivities under declared assumptions', 'comparisons':[],
              'missing':['A matched annual cash scenario and same-period consolidated USD management revenue guidance are required.']}
    if not cash:
        return output
    required = cash['reverse_reference'].get('required_revenue_b')
    if required is None:
        return output
    for g in economics['families'].get('guidance', []):
        if (g['metric'],g['fiscal_period'],g['scope'],g['currency'],g['accounting_basis']) != (
                'revenue',cash['fiscal_period'],cash['scope'],'USD','reported'):
            continue
        new_b = g['new_midpoint']/1e9
        output['comparisons'].append({'fiscal_period':cash['fiscal_period'],'guidance_revenue_b':new_b,
              'reference_case_required_revenue_b':required,'required_less_guidance_b':required-new_b,
              'sources':g['sources'], 'assumed_inputs_available_at':cash['availability_at']})
    if output['comparisons']:
        output['missing'] = []
    return output


def snapshot(view, cutoff):
    assessment = view['business'].get('economic_assessment')
    if not assessment:
        return None
    families = assessment['families']; contract = families.get('contract') or {}
    ops = families.get('operations') or {}; split = ops.get('backlog_components') or {}
    selected_revenue = [g for g in families.get('guidance', []) if g['metric']=='revenue']
    rpos = [r for r in ops.get('balances',[]) if r['metric']=='remaining_performance_obligations']
    purchases = [r for r in families.get('insiders', []) if r.get('purchase_value_usd') is not None]
    history = families.get('observed_insider_history') or {}
    family_values = {'management_revenue_midpoint_revision':selected_revenue[0]['revision_fraction'] if len(selected_revenue)==1 else None,
        'reported_rpo_yoy_fraction':rpos[0]['reported_growth_fraction'] if len(rpos)==1 else None,
        'rpo_to_ttm_revenue':rpos[0]['ttm_revenue_fraction'] if len(rpos)==1 else None,
        'reported_non_enforceable_backlog_fraction':split.get('non_enforceable_current_fraction'),
        'contract_initial_term_years':contract.get('initial_term_years'),
        'issuer_contract_direction':contract.get('issuer_direction'),
        'verified_direct_purchase_usd':purchases[0]['purchase_value_usd'] if len(purchases)==1 else None,
        'verified_purchase_to_prior_direct_holdings':purchases[0]['purchase_to_prior_direct_holdings'] if len(purchases)==1 else None,
        'observed_prior_purchases_14_days':history.get('observed_prior_purchases_14_days')}
    out = {'version':VERSION,'cutoff':cutoff.isoformat(),'values':family_values,
           'missing_fields':[k for k,v in family_values.items() if v is None],
           'business_assessment':assessment,'hybrid_expectations':view['hybrid'].get('economic_expectations'),
           'assumed_cash_scenarios':view['quantitative']['valuation'].get('cash_scenarios')}
    validate_snapshot(out, cutoff)
    return out


def validate_snapshot(value, cutoff):
    if (value['version'] != VERSION or at(value['cutoff'],cutoff) != cutoff
            or value['business_assessment']['version'] != VERSION or at(value['business_assessment']['cutoff'],cutoff) != cutoff):
        raise ValueError('Economic feature version or cutoff differs from its frozen registration')

    def validate(obj):
        if isinstance(obj, dict):
            if any(k in obj and not at(obj[k],cutoff) for k in ('available_at','availability_at','assumed_inputs_available_at')):
                raise ValueError('Economic feature evidence postdates its decision clock')
            for child in obj.values():
                validate(child)
        elif isinstance(obj, list):
            for child in obj:
                validate(child)
    validate(value)


def report_lines(economics):
    """A compact evidence-led summary shared by the daily report and its manual packets."""
    if not economics:
        return []
    kinds = economics['families']; out = []

    def link(rows):
        urls = list(dict.fromkeys(r['url'] for r in rows))[:2]
        return ' '.join(f'[Source {j}]({url})' for j,url in enumerate(urls,1))

    def readable(value):
        if abs(value)>=1e9:
            return f'{value/1e9:,.3f}B'
        if abs(value)>=1e6:
            return f'{value/1e6:,.3f}M'
        return f'{value:,.2f}'

    for g in kinds.get('guidance', [])[:4]:
        relative = f" ({g['revision_fraction']:+.2%})" if g['revision_fraction'] is not None else ''
        out.append(f"Management {g['metric'].replace('_',' ')} · {g['fiscal_period']} {g['accounting_basis']}. "
                   f"Midpoint {readable(g['prior_midpoint'])} to {readable(g['new_midpoint'])}, change "
                   f"{'+' if g['absolute_revision']>0 else ''}{readable(g['absolute_revision'])}{relative}. {link(g['sources'])}")
    ops = kinds.get('operations') or {}
    for row in (ops.get('balances') or [])[:3]:
        size = f" Stated balance was {row['ttm_revenue_fraction']:.1%} of eligible trailing revenue." if row['ttm_revenue_fraction'] is not None else ''
        out.append(f"Reported {row['metric'].replace('_',' ')} · {row['reported_growth_fraction']:+.2%} "
                   f"year over year through {row['current_period_end']}.{size} {link(row['sources'])}")
    if split := ops.get('backlog_components'):
        out.append(f"Issuer-defined non-enforceable agreements accounted for {split['non_enforceable_current_fraction']:.2%} of reported backlog, "
                   f"versus {split['non_enforceable_prior_fraction']:.2%} a year earlier. {link(split['sources'])}")
        gap = max(abs(split['current_total_minus_reported_components']),abs(split['prior_total_minus_reported_components']))
        if gap > 150_000:
            out.append(f"The reported backlog and component columns leave a reconciliation difference of up to {readable(gap)} reported dollars. {link(split['sources'])}")
    if rec := ops.get('recognition_schedule'):
        out.append(f"Management expects to recognize {rec['reported_expected_fraction']:.1%} of RPO in the next {rec['months']} months. {link(rec['sources'])}")
    if c := kinds.get('contract'):
        years_ = f" Initial term {c['initial_term_years']} years." if c['initial_term_years'] is not None else ''
        start_year = f" Minimum quantity begins in {c['minimum_quantity_starts_calendar_year']}." if c['minimum_quantity_starts_calendar_year'] else ''
        out.append(f"Agreement · {c['issuer_direction'].replace('_',' ')}. {c['novelty'].replace('_',' ')}.{years_}{start_year} {link(c['sources'])}")
        for term in c['reported_amounts'][:3]:
            out.append(f"Reported {term['kind'].replace('_',' ')} · {readable(term['amount'])} {term['currency'].replace('_',' ')}. {link(term['sources'])}")
            if term['annualized_commitment_scenario_usd'] is not None:
                out.append(f"Equal-allocation annual commitment scenario · {readable(term['annualized_commitment_scenario_usd'])} USD. Recognition timing is unresolved.")
        if s := c['incremental_assumption_scenario']:
            out.append(f"Conditional annual operating profit {readable(s['scenario_annual_operating_profit_usd'])} USD. "
                       f"Conditional annual cash after capital expenditures {readable(s['scenario_annual_cash_after_capex_usd'])} USD.")
    for row in kinds.get('insiders', [])[:3]:
        if row['purchase_value_usd'] is not None:
            size = f" {row['purchase_to_prior_direct_holdings']:.2%} of inferred prior direct holdings." if row['purchase_to_prior_direct_holdings'] is not None else ''
            out.append(f"Verified direct purchase · {row['role'] or 'role unavailable'}, ${row['purchase_value_usd']:,.2f}.{size} {link(row['sources'])}")
        else:
            out.append(f"Ownership transaction · {row['status'].replace('_',' ')}. {link(row['sources'])}")
    if history := kinds.get('observed_insider_history'):
        out.append(f"Earlier eligible local Form 4 evidence · {history['observed_prior_purchases_14_days']} purchase(s) "
                   f"from {history['distinct_prior_owners_14_days']} prior owner(s) in 14 days. Coverage is limited to the retained prospective originals.")
    for clause in economics.get('disclosure_qualifiers', [])[:3]:
        out.append(f"Issuer context · {clause['excerpt']} {link([clause])}")
    if o := economics.get('reported_organic_comparison'):
        out.append(f"Issuer reports {o['as_disclosed_reported_growth']:.1%} revenue growth and {o['as_disclosed_organic_growth']:.1%} organic growth. "
                   f"The difference is {o['reported_less_organic_percentage_points']:.1f} percentage points. {link(o['sources'])}")
    out.extend(economics['financial_context']['contradictions'])
    return [line.strip() for line in out]
