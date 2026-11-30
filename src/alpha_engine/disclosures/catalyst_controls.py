"""Freeze formation-only market comparators without querying any forward return."""
from math import log

from alpha_engine.data.providers.alpaca import ADJUSTMENT

from .context import MIN_DOLLAR


def matches(context, events):
    event_issuers = {r['cik'] for r in events if r['research_decision']=='shortlisted'}
    result = []
    for event in events:
        if event['research_decision']!='shortlisted':
            continue
        market = event['market_context']
        out = {'event_id':event['event_id'],'observation_cutoff':context.cutoff,'match_session':market['latest_session'],
               'selection':'Three nearest log-liquidity matches among available same-SIC2 US common shares with no shortlist event in the batch.', 'controls':[]}
        result.append(out)
        if market['price_vendor']!='alpaca' or not context._sic:
            out['status']='no_compatible_alpaca_or_sec_industry_context'; continue
        entry = next(((k,v) for k,v in context._sic.items() if any(i['cik']==event['cik'] for i in v)),None)
        if not entry:
            out['status']='sic_peer_group_unavailable'; continue
        sic, universe = entry
        eligible = {r['security_id']:r for r in universe if r['cik'] not in event_issuers}
        if not eligible:
            out['status']='dated_peer_roster_empty'; continue
        end = market['latest_session']
        n = context.days.index(end)
        start = context.days[max(0,n-19)]
        ids = list(eligible)
        base_sql = '''SELECT security_id,session,close,volume,payload_sha256 AS digest,retrieved_at,0 AS priority
              FROM daily_prices WHERE provider='alpaca' AND adjustment=? AND session BETWEEN ? AND ?
              AND retrieved_at<=? AND security_id IN (SELECT unnest(?::VARCHAR[])) AND payload_sha256 IS NOT NULL'''
        args = [ADJUSTMENT,start,end,context.cutoff,ids]
        if context.alpaca:
            base_sql += ''' UNION ALL SELECT security_id,session,close,volume,payload_sha256,retrieved_at,1
               FROM read_parquet(?) WHERE session BETWEEN ? AND ? AND retrieved_at<=?
               AND security_id IN (SELECT unnest(?::VARCHAR[])) AND payload_sha256 IS NOT NULL'''
            args += [context.alpaca,start,end,context.cutoff,ids]
        sql = f'''WITH source AS ({base_sql}), ordered AS (
          SELECT *, row_number() OVER(PARTITION BY security_id,session ORDER BY priority,retrieved_at,digest) AS slot FROM source
          WHERE close>0 AND volume>0)
          SELECT o.security_id,median(o.close*o.volume) AS liquidity,max(o.close) FILTER(WHERE session=?) AS last_close,
                 list(o.digest ORDER BY session) AS source_digests, max(sm.observed_at) AS known_identity_at
          FROM ordered o JOIN securities_master sm USING(security_id)
          WHERE o.slot=1 AND sm.observed_at<=? AND sm.listing_status='listed_observed' AND sm.security_type='common_stock'
          AND (sm.listing_date IS NULL OR sm.listing_date<=?) AND (sm.delisting_date IS NULL OR sm.delisting_date>?)
          GROUP BY o.security_id HAVING count(*)=20'''
        rows=context.db.query(sql,[*args,end,context.cutoff,end,end])
        target=log(market['median_20_session_dollar_volume'])
        sorted_controls=sorted((r for r in rows if r['last_close'] is not None and r['last_close']>=5 and r['liquidity']>=MIN_DOLLAR),
                               key=lambda r:(abs(log(r['liquidity'])-target),r['security_id']))
        seen=set()
        for row in sorted_controls:
            identity=eligible[row['security_id']]
            if identity['cik'] in seen:
                continue
            seen.add(identity['cik'])
            out['controls'].append({**identity,**row,'log_liquidity_distance':abs(log(row['liquidity'])-target)})
            if len(seen)==3:
                break
        out.update(sic2=sic,status='formation_marks_matched' if out['controls'] else 'insufficient_compatible_peer_marks')
    return result
