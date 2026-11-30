"""Numerical guidance and operating disclosures with explicit comparison contracts."""
from dataclasses import dataclass, replace
from decimal import Decimal
import re

from alpha_engine.insider.text_compare import FilingParser

from .agreements import evidence

METRICS = {
    'revenue': r'(?:(?:net|contract|total|consolidated|product|subscription) )?(?:revenues?|(?:net )?sales)',
    'diluted_eps': r'(?:(?:non[- ]GAAP |GAAP )?(?:adjusted )?)?(?:diluted )?(?:EPS|earnings per (?:diluted )?(?:common )?share)',
    'ebitda': r'(?:(?:non[- ]GAAP |GAAP )?(?:adjusted )?)?EBITDA',
    'operating_profit': r'(?:(?:non[- ]GAAP |GAAP )?(?:adjusted )?)?operating (?:income|profit|earnings)',
}
OPERATIONAL = {
    'backlog': r'(?:(?:total|consolidated|order|contracted) )?backlog',
    'remaining_performance_obligations': r'remaining performance obligations',
    'bookings': r'(?:total |net )?(?:bookings|orders received|order intake)',
    'customer_orders': r'(?:new |total )?(?:customer orders|purchase orders|orders booked)',
}
FISCAL = re.compile(r'\b(?:fiscal(?:\s+year)?\s+(20\d{2})|FY\s*(20\d{2}|\d{2})|(?:full[ -]year|annual)\s+(20\d{2}))\b', re.I)
QUARTER = re.compile(r'\b(?:Q([1-4])|([1-4])Q|(first|second|third|fourth)\s+quarter)\b', re.I)
FULL_YEAR = re.compile(r'\b(?:annual|full[ -]year)\b', re.I)
ANNUAL_WITHOUT_QUARTER = re.compile(r'\b(?:fiscal year|FY\s*(?:20)?\d{2})\b', re.I)
OUTLOOK = re.compile(r'\b(?:guidance|outlook|forecast|expects? (?:full[- ]year|fiscal))\b', re.I)
CAUTION = re.compile(r'\b(?:constant currency|currency-neutral|organic|pro forma|adjusted for acquisitions|including the impact of|excludes?|excluding)\b', re.I)
INCREASE = re.compile(r'\b(?:rais\w+|increas\w+|upward|higher|updat\w+|revis\w+|reiterat\w+|narrow\w+|maintain\w+)\b', re.I)
AMT = r'(?P<{p}cur>USD\s*\$?|US\$|C\$|CAD\s*\$?|AUD\s*\$?|A\$|EUR\s*€?|€|GBP\s*£?|£|\$)?\s*(?P<{p}num>-?\d+(?:,\d{{3}})*(?:\.\d+)?)(?:\s*(?P<{p}scale>billion|million|thousand|bn|mn))?'
RANGE = re.compile(AMT.format(p='a')+r'\s*(?:to|through|[–—-])\s*'+AMT.format(p='b')+r'(?=$|[^\d.])', re.I)
SINGLE = re.compile(AMT.format(p='a')+r'(?=$|[^\d.])', re.I)
SCALE = {'billion':10**9,'bn':10**9,'million':10**6,'mn':10**6,'thousand':10**3}
CCY = {'US$':'USD','USD$':'USD','C$':'CAD','CAD$':'CAD','A$':'AUD','AUD$':'AUD','EUR€':'EUR','€':'EUR','£':'GBP','GBP£':'GBP','$':'reported_dollars'}
DATED = re.compile(r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+20\d{2}\b', re.I)
FYRANGE = re.compile(r'\b(?:current|latest|new|updated|revised|previous|prior|former|old)\b', re.I)
YOY = re.compile(r'\b(?:year[ -]over[ -]year|from the (?:prior year|year-ago)|same (?:quarter|period) (?:last year|a year earlier)|Y/Y)\b', re.I)
SIGNIFICANT = .15


@dataclass(frozen=True)
class Figure:
    metric: str
    basis: str
    period: str | None
    currency: str
    low: float
    high: float
    scope: str
    evidence: tuple[dict, ...]
    disclosure_end: str | None = None


def fiscal_period(text):
    years = {next(n for n in y.groups() if n) for y in FISCAL.finditer(text)}
    years = {'20'+y if len(y)==2 else y for y in years}
    q = QUARTER.search(text)
    if len(years)!=1 or (q and FULL_YEAR.search(text)):
        return None
    year = years.pop()
    if q:
        ordinal = q[1] or q[2] or str(('first', 'second', 'third', 'fourth').index(q[3].lower())+1)
        return f'FY{year}Q{ordinal}'
    return f'FY{year}' if FULL_YEAR.search(text) or ANNUAL_WITHOUT_QUARTER.search(text) else None


def denomination(raw):
    s = (raw or '').upper().replace(' ', '')
    return CCY.get(s, s)


def value_range(match, *, per_share=False):
    g = match.groupdict()
    if not g.get('acur') and not g.get('bcur'):
        return None
    ca, cb = denomination(g.get('acur')), denomination(g.get('bcur'))
    if ca and cb and ca != cb:
        return None
    sa, sb = (g.get('ascale') or '').lower(), (g.get('bscale') or '').lower()
    if not per_share and not (sa or sb) or per_share and (sa or sb):
        return None
    lo = Decimal(g['anum'].replace(',', ''))*SCALE.get(sa or sb, 1)
    hi = Decimal(g['bnum'].replace(',', ''))*SCALE.get(sb or sa, 1) if g.get('bnum') else lo
    return (float(lo), float(hi), ca or cb) if lo<=hi else None


def metric_label(text):
    label = text.strip(' •:;').lower()
    for name, rule in METRICS.items():
        if re.fullmatch(rule+r'(?:\s*\([^)]{1,95}\))?', label, re.I):
            qualifier = re.search(r'\(([^)]*)\)', label)
            basis = 'adjusted' if 'adjusted' in label or 'non-gaap' in label else 'reported'
            if 'subscription' in label:
                basis += ':subscription_only'
            if qualifier:
                basis += ':'+qualifier[1].strip()
            return name, basis
    return None


def excerpt(doc, blocks, first, last=None):
    last = first if last is None else last
    block = replace(blocks[first], end=blocks[last].end, text=' '.join(x.text for x in blocks[first:last+1]))
    return evidence(doc, block, f"{doc['sha256'][:12]}:{block.start+doc['offset']}")


def outlook_figures(doc, blocks):
    observations, locator = [], []
    active, anchor = None, None
    for i, b in enumerate(blocks):
        text = b.text
        if not b.in_table_cell and (re.match(r'^(?:use of |forward.looking |conference call|earnings call|about |balance sheet|(?:third|fourth|second|first) quarter (?:results|highlights)|year.to.date results|operating results)',text,re.I) or len(text)>900):
            active, anchor = None, None
        section = (re.match(r'^(?:fiscal|full[ -]year|annual|first quarter|second quarter|third quarter|fourth quarter|q[1-4]|20\d{2})\b',text,re.I)
                   and re.search(r'\b(?:guidance|outlook|forecast)\s*$',text,re.I))
        declaration = re.search(r'\b(?:providing|updating|reaffirming)\s+(?:its |the )?guidance\b|\bnow expects the following\b',text,re.I)
        if not b.in_table_cell and len(text)<150 and (section or declaration):
            qualified = fiscal_period(text)
            if qualified:
                active, anchor = qualified, i
        if OUTLOOK.search(text) and INCREASE.search(text) and 5<len(text)<700:
            locator.append(excerpt(doc,blocks,i))
        label = metric_label(text)
        if label and active and b.in_table_cell and i+1<len(blocks) and i-anchor<32:
            m = RANGE.fullmatch(blocks[i+1].text) or SINGLE.fullmatch(blocks[i+1].text)
            limits = value_range(m, per_share=label[0]=='diluted_eps') if m else None
            if limits:
                low, high, ccy = limits
                nearby = ' '.join(x.text for x in blocks[anchor:i])
                end = DATED.search(nearby)
                observations.append(Figure(*label, active, ccy, low, high, 'issuer_consolidated',
                                           (excerpt(doc,blocks,anchor), excerpt(doc,blocks,i,i+1)), end[0] if end else None))
        if active and anchor is not None and i>anchor and i-anchor<14 and len(text)<330 and not b.in_table_cell:
            lead = re.match(r'^[•\s]*([^:,$%]{4,65})(?:\s+of\s+|:\s+(?:in the range of\s+)?)',text,re.I)
            if not lead:
                continue
            label = metric_label(lead[1].strip())
            m = RANGE.match(text,lead.end()) or SINGLE.match(text,lead.end())
            limits = value_range(m, per_share=label[0]=='diluted_eps') if m and label else None
            if limits:
                low, high, ccy = limits
                end = DATED.search(blocks[anchor].text)
                observations.append(Figure(*label, active, ccy, low, high, 'issuer_consolidated',
                                           (excerpt(doc,blocks,anchor),excerpt(doc,blocks,i)),end[0] if end else None))
    return observations, locator


def guidance_prose(doc, blocks):
    pairs = []
    for i, b in enumerate(blocks):
        text = b.text
        if not OUTLOOK.search(text) or not INCREASE.search(text) or len(text)>850:
            continue
        period = fiscal_period(text)
        if not period or CAUTION.search(text):
            continue
        matched = []
        for rule in METRICS.values():
            m = re.search(fr'\b({rule})\s+(?:guidance|outlook|forecast)\b', text, re.I)
            if m:
                matched.append((m, metric_label(m[1])))
        if len(matched)!=1 or not matched[0][1]:
            continue
        pos, (name,basis) = matched[0]
        suffix = text[pos.end():]
        ranges = list(RANGE.finditer(suffix))
        if len(ranges)!=2:
            continue
        a, z = ranges
        before, between = suffix[:a.start()], suffix[a.end():z.start()]
        if re.search(r'\bfrom\s*$',before,re.I) and re.search(r'^\s*to\s*$',between,re.I):
            previous,new = a,z
        elif re.search(r'\bto\s*$',before,re.I) and re.search(r'^\s*(?:from|versus|compared (?:with|to))\s*$',between,re.I):
            previous,new = z,a
        else:
            continue
        old, current = (value_range(x, per_share=name=='diluted_eps') for x in (previous,new))
        if not old or not current or old[2]!=current[2]:
            continue
        ref = (excerpt(doc,blocks,i),)
        pairs.append(tuple(Figure(name,basis,period,v[2],v[0],v[1],'issuer_consolidated',ref) for v in (old,current)))
    return pairs


def paired_guidance_table(doc, blocks):
    """Read explicitly labeled previous and updated full-year columns, never Y/Y figures as guidance."""
    pairs = []
    for i, block in enumerate(blocks[:-2]):
        previous = re.fullmatch(r'(FY\s*(?:20)?\d{2}) (?:previous|prior)',block.text,re.I)
        latest = re.fullmatch(r'(FY\s*(?:20)?\d{2}) (?:updated|new|revised)(?: \([^)]*\))?',blocks[i+1].text,re.I)
        if not block.in_table_cell or not previous or not latest or fiscal_period(previous[1])!=fiscal_period(latest[1]):
            continue
        nearby = range(max(0,i-25),i)
        units = [(j,re.search(r'\bin (billions|millions|thousands),? except.*?per.share',blocks[j].text,re.I)) for j in nearby]
        scopes = [j for j in nearby if re.fullmatch(r'(?:full[ -]year|annual) (?:guidance|outlook)',blocks[j].text,re.I)]
        approved = [(j,m) for j,m in units if m]
        if not scopes or not approved:
            continue
        j, unit = approved[-1]
        factor = SCALE[unit[1].lower()[:-1]]
        for k in range(i+2,min(len(blocks)-4,i+38)):
            if not blocks[k].in_table_cell:
                break
            label = metric_label(blocks[k].text)
            nums = [b.text for b in blocks[k+1:k+5]]
            if not label or nums[0]!=nums[2] or nums[0]!='$' or not all(re.fullmatch(r'\d+(?:,\d{3})*(?:\.\d+)?',n) for n in (nums[1],nums[3])):
                continue
            values = [float(Decimal(v.replace(',',''))*(1 if label[0]=='diluted_eps' else factor)) for v in (nums[1],nums[3])]
            refs = (excerpt(doc,blocks,j),excerpt(doc,blocks,scopes[-1]),excerpt(doc,blocks,i,i+1),excerpt(doc,blocks,k,k+4))
            pairs.append(tuple(Figure(*label,fiscal_period(previous[1]),'reported_dollars',v,v,'issuer_consolidated',refs) for v in values))
    return pairs


def compatible(previous,new):
    return (previous.metric, previous.basis, previous.period, previous.currency, previous.scope)==(new.metric,new.basis,new.period,new.currency,new.scope) and previous.period is not None and (not previous.disclosure_end or not new.disclosure_end or previous.disclosure_end==new.disclosure_end)


def revision(previous,new):
    if not compatible(previous,new):
        return 'incompatible', None
    old_mid, mid = (previous.low+previous.high)/2, (new.low+new.high)/2
    delta = mid/old_mid-1 if old_mid>0 else None
    if (new.low,new.high)==(previous.low,previous.high):
        return 'reiterated', delta
    if new.low>=previous.low and new.high<=previous.high:
        return 'narrowed', delta
    if new.low>=previous.low and new.high>previous.high and mid>old_mid:
        return 'raised', delta
    if new.low<=previous.low and new.high<=previous.high:
        return 'lowered', delta
    return 'mixed_range_change', delta


def operation_figures(doc, blocks):
    """Read explicitly comparable operating rows or cited year-over-year claims."""
    figures = []
    for i, b in enumerate(blocks):
        text = b.text.strip('• ')
        if not 5<len(text)<550:
            continue
        m = next(((k,re.match(rf'^(?:our |the (?:company.s )?)?({p})\b',text,re.I)) for k,p in OPERATIONAL.items() if re.match(rf'^(?:our |the (?:company.s )?)?({p})\b',text,re.I)), None)
        if not m or (CAUTION.search(text) and not b.in_table_cell):
            continue
        metric, mo = m
        if not b.in_table_cell and YOY.search(text):
            current = SINGLE.search(text,mo.end())
            num = value_range(current) if current else None
            change = re.search(r'\b(?:increas\w+|up|grew|growth of|decreas\w+|down|fell)(?: of| by)?\s+(\d+(?:\.\d+)?)\s*%',text,re.I)
            if num and change:
                signed = -1 if re.match(r'decreas|down|fell',change[0],re.I) else 1
                comparable = None
                marker = re.search(r'\b(?:from|versus|compared (?:to|with))\s+(?:approximately\s+)?',text[current.end():],re.I)
                if marker:
                    other = SINGLE.match(text,current.end()+marker.end())
                    comparable = value_range(other) if other else None
                figures.append({'metric':metric,'basis':'issuer_reported_as_presented','period_basis':'explicit_year_over_year',
                                'current':num[0],'previous':comparable[0] if comparable and comparable[2]==num[2] else None,
                                'currency':num[2],'reported_growth':signed*float(change[1])/100,'evidence':[excerpt(doc,blocks,i)],
                                'dates':[], 'scope_review':'Comparability and acquisition effects require source review.'})
        if b.in_table_cell and metric_label(text) is None and re.fullmatch(OPERATIONAL[metric],text,re.I):
            # A contiguous numeric row with exactly two value columns and a separately labeled change column.
            values=' '.join(x.text for x in blocks[i+1:i+7] if x.in_table_cell)
            match=re.fullmatch(r'(\$)\s*([\d,]+(?:\.\d+)?)\s*\$\s*([\d,]+(?:\.\d+)?)\s*(-?\d+(?:\.\d+)?)\s*%',values)
            if not match:
                continue
            header=range(max(0,i-95),i)
            units=[j for j in header if re.fullmatch(r'\(?Dollars in (?:millions|billions|thousands)(?:, except per share amounts)?\)?',blocks[j].text,re.I)]
            dates=[(j,blocks[j].text) for j in header if DATED.fullmatch(blocks[j].text)]
            if not units or len(dates)<2:
                continue
            (d1,a),(d2,z)=dates[-2:]
            multiplier=next(x for k,x in SCALE.items() if k in blocks[units[-1]].text.lower())
            c,p=(float(Decimal(x.replace(',',''))*multiplier) for x in (match[2],match[3]))
            change=float(match[4])/100
            if p<=0 or abs(c/p-1-change)>0.007:
                continue
            from datetime import datetime
            duration=(datetime.strptime(a,'%B %d, %Y')-datetime.strptime(z,'%B %d, %Y')).days
            if not 350<=duration<=380 or abs(d1-d2)>4:
                continue
            refs=[excerpt(doc,blocks,units[-1]),excerpt(doc,blocks,d1,d2),excerpt(doc,blocks,i,i+6)]
            if not any(x.text.lower()=='% change' for x in blocks[d2+1:d2+6]):
                continue
            figures.append({'metric':metric,'basis':'issuer_reported_as_presented','period_basis':'dated_fiscal_year_over_year',
                            'current':c,'previous':p,'currency':'reported_dollars','reported_growth':change,'evidence':refs,
                            'dates':[a,z], 'scope_review':'Reported group may include acquisitions. Verify composition before inferring organic activity.'})
    return figures


def operating_totals(doc, blocks):
    """Read two supported consolidated table layouts with an explicit label and dated columns."""
    from datetime import datetime

    results = []
    for i, b in enumerate(blocks):
        if not b.in_table_cell or b.text.lower()!='total':
            continue
        nearby = range(max(0,i-102),i)
        headings = [j for j in nearby if re.match(r'^backlog \(in millions\):?$|^supplemental remaining performance obligations and non.gaap reconciliation of backlog data$',blocks[j].text,re.I)]
        if not headings:
            continue
        heading = headings[-1]
        dates = [(j,blocks[j].text) for j in range(heading+1,i) if DATED.fullmatch(blocks[j].text)]
        if len(dates) not in (2,3):
            continue
        complex_table = len(dates)==3
        d1,a = dates[0]; d2,z = dates[-1]
        if not 350<=(datetime.strptime(a,'%B %d, %Y')-datetime.strptime(z,'%B %d, %Y')).days<=380:
            continue
        layout = [x.text.lower() for x in blocks[d2+1:d2+10]]
        expected = ['remaining performance obligations','agreements without an enforceable obligation (1)','backlog']*3
        if complex_table and (layout!=expected or 'in millions' not in ' '.join(x.text.lower() for x in blocks[heading+1:d1])):
            continue
        if not complex_table and 'in millions' not in blocks[heading].text.lower():
            continue
        width = 18 if complex_table else 4
        cells = [x.text for x in blocks[i+1:i+1+width]]
        if len(cells)!=width or any(cells[k]!='$' or not re.fullmatch(r'\d+(?:,\d{3})*(?:\.\d+)?',cells[k+1]) for k in range(0,width,2)):
            continue
        values = [float(Decimal(cells[k].replace(',',''))*1_000_000) for k in range(1,width,2)]
        choices = {'backlog':(values[0],values[1])} if not complex_table else {
            'remaining_performance_obligations':(values[0],values[6]),'backlog':(values[2],values[8])}
        refs = [excerpt(doc,blocks,heading),excerpt(doc,blocks,max(heading+1,d1-2),d2+9 if complex_table else d2),excerpt(doc,blocks,i,i+width)]
        for metric,(new,old) in choices.items():
            if old<=0:
                continue
            results.append({'metric':metric,'basis':'issuer_reported_as_presented','period_basis':'dated_fiscal_year_over_year',
                            'current':new,'previous':old,'currency':'reported_dollars','reported_growth':new/old-1,
                            'dates':[a,z],'evidence':refs,'scope_review':'Consolidated reported comparison. Acquisitions and inclusion rules may change comparability.'})
    return results


def dated_operating_levels(doc, blocks):
    """Corroborate an already dated prior comparison with its earlier original release."""
    found = []
    for i,b in enumerate(blocks):
        text = b.text.strip('• ')
        if b.in_table_cell or len(text)>430 or CAUTION.search(text):
            continue
        stamp = re.search(r'\bas of ('+DATED.pattern+r')',text,re.I)
        if not stamp:
            continue
        for metric,pattern in OPERATIONAL.items():
            m = re.match(r'^(?:record |total )?'+pattern+r'\b',text,re.I)
            if not m:
                continue
            matched = [p for p in SINGLE.finditer(text[m.end():stamp.start()]) if p['acur']]
            value = value_range(matched[0]) if len(matched)==1 else None
            if value:
                found.append({'metric':metric,'basis':'issuer_reported_as_presented','current':value[0],'currency':value[2],
                              'dates':[stamp[1]],'evidence':[excerpt(doc,blocks,i)]})
    return found
