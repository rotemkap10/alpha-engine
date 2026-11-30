"""Read only sealed development episodes and summarize price-only paths."""
from collections import Counter, defaultdict
from datetime import date
from time import perf_counter

import numpy as np
import pyarrow as pa

from .analogue_library import action_maps, archive, attach, conflicts, connect, valid_halt_archive
from .analogue_state import BASIS_START, window_indexes
from .research_universe import LOCK
from .source import grid

ARMS=('same_security','cross_security','same_security_unconditional','same_date_liquidity','same_date_market_and_volatility','simple_momentum')


def rows_for(single):
    return {'same_security':single['same_security'],'cross_security':single['cross_security'],**single['references']}


def source_panel(settings, packages, p):
    episodes={e['key']:e for pack in packages.values() for arm in rows_for(pack).values() for e in arm}
    return read_episodes(settings,episodes,p)


def read_episodes(settings, episodes, p, *, include_formation=True):
    start=perf_counter()
    _,ident,reference,files=archive(settings)
    days,_,ix=grid(BASIS_START,LOCK)
    needed=set()
    for row in episodes.values():
        t=row['t']; timestamps=window_indexes(t,max(p['horizons']),days)
        if not timestamps or date.fromisoformat(str(row['state']))!=days[t] or t<20:
            raise ValueError('An unsealed state would cross the historical outcome boundary')
        left=t-20 if include_formation else t; right=timestamps[1]
        needed.update((row['ticker'],days[j]) for j in range(left,right+1))
        needed.update(('IWM',days[j]) for j in range(t+1,right+1))
    if not needed:
        return {},{},(),{'outcome_price_rows_returned':0,'last_price_date_read':None,'historical_boundary':LOCK}
    earliest=min(d for _,d in needed); latest=max(d for _,d in needed)
    if latest>=LOCK:
        raise ValueError('Unexpected holdout price key')
    assert all(x.stem<LOCK.isoformat()[:7] for x in files)
    wanted=pa.Table.from_pylist([{'ticker':t,'session':d} for t,d in sorted(needed)],schema=pa.schema([('ticker',pa.string()),('session',pa.date32())]))
    allowed_files=[str(x) for x in files if earliest.isoformat()[:7]<=x.stem<=latest.isoformat()[:7]]
    with connect(settings) as con:
        attach(con,ident)
        con.register('needed',wanted); con.register('conflicts',conflicts(settings))
        amounts=con.execute('''SELECT p.ticker,p.session,p.open,p.high,p.low,p.close,p.source_sha256
              FROM read_parquet(?) AS p JOIN needed n USING(ticker,session)
              ANTI JOIN conflicts c ON p.ticker=c.ticker AND p.session=c.session
              WHERE p.session BETWEEN ? AND ? AND p.session<? AND p.valid_ohlcv AND p.valid_window_start
              AND p.open>0 AND p.high>0 AND p.low>0 AND p.close>0 AND p.volume>0 AND p.source_sha256 IS NOT NULL
              QUALIFY count(*) OVER(PARTITION BY p.ticker,p.session)=1''',[allowed_files,earliest,latest,LOCK]).fetchall()
        span=con.execute('''SELECT segment,min(ref_session),max(end_day),any_value(cik),any_value(share_class_figi),any_value(ticker)
          FROM identity WHERE segment IN (SELECT unnest(?::VARCHAR[])) GROUP BY segment''',
          [sorted({r['segment'] for r in episodes.values()})]).fetchall()
        receipt=con.execute('''SELECT segment,ref_session,end_day,source_blob_sha256 FROM identity
          WHERE segment IN (SELECT unnest(?::VARCHAR[])) ORDER BY segment,ref_session''',
          [sorted({r['segment'] for r in episodes.values()})]).fetchall()
        actions=action_maps(settings,con,reference,LOCK)
    verified={a[0]:a[1:] for a in span}
    receipts=defaultdict(list)
    for key,low,high,digest in receipt:
        receipts[key].append((low,high,digest))
    for e in episodes.values():
        lo,hi,cik,figi,ticker=verified[e['segment']]
        if (cik,figi,ticker)!=(e['cik'],e['figi'],e['ticker']) or not lo<=days[e['t']]<hi:
            raise ValueError('Sealed state lost its historical issue identity')
    marks={(ticker,d):(o,h,l,c,s) for ticker,d,o,h,l,c,s in amounts}
    return marks,verified,(days,ix,actions,valid_halt_archive(settings),receipts),{
        'requested_dated_symbol_keys':len(needed),'outcome_price_rows_returned':len(marks),
        'outcome_episodes':len(episodes),'first_price_date_read':min((d for _,d in marks),default=None),
        'last_price_date_read':max((d for _,d in marks),default=None),'historical_boundary':LOCK,
        'pre_holdout_partitions_opened':len(allowed_files),'runtime_s':round(perf_counter()-start,3)}


def evaluate_episode(episode, marks, span, context, p):
    days,_,(split,dividends,other,official),halts,receipts=context
    t=episode['t']; ticker=episode['ticker']; sid=episode['segment']; cik=episode['cik']
    low_date,high_date,_,_,_=span[sid]
    source=next((h for lo,hi,h in receipts[sid] if lo<=days[t]<hi),None)
    trajectory=[marks.get((ticker,days[i])) for i in range(t-20,t+1)]
    history=(np.log([d[3] for d in trajectory])-np.log(trajectory[0][3])).tolist() if all(trajectory) and low_date<=days[t-20] else None
    changes=split.get(ticker,set())|other.get(ticker,set())|official.get(cik,set())|split.get('IWM',set())|other.get('IWM',set())
    results={}; opened=None
    for h in p['horizons']:
        i,j,k=window_indexes(t,h,days)
        dates=days[i:j+1]
        window={'entry':days[i],'exit':days[j],'maturity':days[k]}
        reason=None
        a=[marks.get((ticker,d)) for d in dates]; m=[marks.get(('IWM',d)) for d in dates]
        if not days[j]<high_date:
            reason='identity_segment_ended_or_terminal_economics_unavailable'
        elif any(d in changes for d in dates):
            reason='known_split_or_nonroutine_distribution_or_official_action'
        elif any(d in halts for d in dates):
            reason='documented_broad_exchange_halt'
        elif not all(a):
            reason='missing_asset_mark_or_unresolved_halt_or_delisting'
        elif not all(m):
            reason='missing_compatible_benchmark_mark'
        else:
            path=np.array([x[0] for x in a]); index=np.array([x[0] for x in m]); basis=np.r_[marks[(ticker,days[t])][3],path] if (ticker,days[t]) in marks else path
            move=np.diff(np.log(basis))
            if np.any(np.abs(move)>np.log(1.5)):
                reason='large_raw_basis_break_or_genuine_move_unresolved'
        if reason:
            results[str(h)]={**window,'status':'censored','reason':reason}
            continue
        entry=path[0]; stock=path[-1]/entry-1; bm=index[-1]/index[0]-1
        lows=[x[2] for x in a[:-1]]; highs=[x[1] for x in a[:-1]]
        excursions=all(0<lo<=x[0]<=hi and lo<=x[3]<=hi for lo,hi,x in zip(lows,highs,a[:-1],strict=True))
        for_cash=[d for d in dates if d in dividends.get(ticker,set()) or d in dividends.get('IWM',set())]
        results[str(h)]={**window,'status':'observed_price_only','gross':float(stock),'iwm':float(bm),'relative':float(stock-bm),
                         'net':{str(b):float(stock-b/10000) for b in p['cost_bps']},'net_relative':{str(b):float(stock-bm-b/10000) for b in p['cost_bps']},
                         'mae':float(min(entry,path[-1],*lows)/entry-1) if excursions else None,
                         'mfe':float(max(entry,path[-1],*highs)/entry-1) if excursions else None,
                         'cash_dividend_dates_excluded':for_cash,
                         'entry_exit_source_hashes':[a[0][4],a[-1][4],m[0][4],m[-1][4]]}
        opened={'sessions':list(dates),'asset_price_return':(path/entry-1).tolist(),'iwm_price_return':(index/index[0]-1).tolist()}
    return {'source_identity_snapshot_sha256':source,'formation_path_20_log':history,'outcomes':results,'longest_complete_forward_open_path':opened}


def observed(rows,h):
    return [r for r in rows if r['outcomes'][str(h)]['status']=='observed_price_only']


def distribution(values):
    a=np.asarray(values,dtype=float)
    if not len(a):
        return None
    q=np.quantile(a,[.1,.25,.5,.75,.9])
    return {'mean':float(a.mean()),'median':float(q[2]),'positive_frequency':float(np.mean(a>0)),
            'q10':float(q[0]),'q25':float(q[1]),'q75':float(q[3]),'q90':float(q[4]),
            'frequency_le_minus_5pct':float(np.mean(a<=-.05)),'frequency_le_minus_10pct':float(np.mean(a<=-.1))}


def dependencies(rows):
    blocks=[r['t']//42 for r in rows]; issuers=[r['cik'] for r in rows]; dates=[date.fromisoformat(str(r['state'])) for r in rows]
    return {'issuer_count':len(set(issuers)),'date_count':len(set(dates)),'week_count':len({d.isocalendar()[:2] for d in dates}),
            'calendar_blocks_42_sessions':len(set(blocks)),'regime_counts':dict(Counter(r['market_regime'] for r in rows)),
            'max_block_share':max(Counter(blocks).values(),default=0)/len(rows) if rows else None,
            'max_issuer_share':max(Counter(issuers).values(),default=0)/len(rows) if rows else None}


def mean_sensitivity(rows,values,p):
    info=dependencies(rows)
    if len(rows)<p['min_uncertainty_observations'] or info['calendar_blocks_42_sessions']<p['min_uncertainty_blocks']:
        return None
    rng=np.random.default_rng(p['seed'])
    _,issuer=np.unique([r['cik'] for r in rows],return_inverse=True)
    _,block=np.unique([r['t']//42 for r in rows],return_inverse=True)
    n=p['bootstrap_replicates']
    weights=rng.exponential(size=(n,max(block)+1))[:,block]
    # For a single-issuer library the issuer multiplier cancels. Time clustering still applies.
    if max(issuer)>0:
        weights*=rng.exponential(size=(n,max(issuer)+1))[:,issuer]
    reps=(weights@np.asarray(values))/weights.sum(axis=1)
    return {'q025_q975_of_mean':np.quantile(reps,[.025,.975]).tolist(),'replicates':n,
            'method':'calendar-block and issuer exponential reweighting sensitivity' if max(issuer)>0 else 'single issue calendar-block reweighting sensitivity'}


def summarize(rows,h,p):
    key=str(h); active=observed(rows,h); info=dependencies(active)
    out={'selected':len(rows),'observed':len(active),'censors':dict(Counter(r['outcomes'][key]['reason'] for r in rows if r not in active)),
         'dependence':info,'observed_with_known_cash_dividend':sum(bool(r['outcomes'][key]['cash_dividend_dates_excluded']) for r in active)}
    if len(active)<p['min_summary_observations'] or info['calendar_blocks_42_sessions']<p['min_summary_blocks']:
        out['status']='insufficient_comparability_or_independent_windows'; return out
    vals=[r['outcomes'][key] for r in active]
    gross=[v['gross'] for v in vals]; relative=[v['relative'] for v in vals]
    weights=np.array([r.get('kernel_weight',1.) for r in active]); weights/=weights.sum()
    out.update(status='descriptive_distribution',gross=distribution(gross),iwm=distribution([v['iwm'] for v in vals]),
               relative=distribution(relative),mae=distribution([v['mae'] for v in vals if v['mae'] is not None]),
               mfe=distribution([v['mfe'] for v in vals if v['mfe'] is not None]),
               net={str(b):distribution([v['net'][str(b)] for v in vals]) for b in p['cost_bps']},
               net_relative={str(b):distribution([v['net_relative'][str(b)] for v in vals]) for b in p['cost_bps']},
               kernel={'weighted_gross_mean':float(weights@gross),'weighted_relative_mean':float(weights@relative),
                       'weighted_positive_frequency':float(weights@(np.array(gross)>0)),'kish_weight_concentration_n':float(1/(weights@weights))},
               gross_mean_uncertainty=mean_sensitivity(active,gross,p),relative_mean_uncertainty=mean_sensitivity(active,relative,p))
    return out


def paired_difference(rows,donors,h,p):
    key=str(h); grouped=defaultdict(list)
    for donor in observed(donors,h):
        grouped[donor['matched_analogue_key']].append(donor['outcomes'][key]['relative'])
    eligible=[r for r in observed(rows,h) if grouped.get(r['key'])]
    differences=[r['outcomes'][key]['relative']-float(np.mean(grouped[r['key']])) for r in eligible]
    return {'paired_analogue_count':len(eligible),'relative_difference':distribution(differences) if len(eligible)>=p['min_summary_observations'] else None,
            'calendar_and_analogue_issuer_mean_sensitivity':mean_sensitivity(eligible,differences,p)}


def shrinkage_sensitivity(rows,reference,h,p):
    a,b=observed(rows,h),observed(reference,h)
    nblocks=dependencies(a)['calendar_blocks_42_sessions']; ref=dependencies(b)
    if len(a)<12 or len(b)<20 or nblocks<6 or ref['calendar_blocks_42_sessions']<6:
        return None
    key=str(h)
    rates=[sum(r['outcomes'][key]['gross']>0 for r in arm)/len(arm) for arm in (a,b)]
    n=min(nblocks,dependencies(a)['issuer_count'])
    k=p['shrinkage_prior_strength_sensitivity']
    return {'observed_frequency':rates[0],'matched_reference_frequency':rates[1],'sensitivity_frequency':(n*rates[0]+k*rates[1])/(n+k),
            'conservative_pseudo_n':n,'reference_strength':k,'basis':'beta-binomial pseudo-count sensitivity; reference shares dates, with no calibrated probability or posterior interval'}


def dtw(a,b,radius):
    n=len(a); dp=np.full((n+1,n+1),np.inf); dp[0,0]=0
    for i in range(1,n+1):
        for j in range(max(1,i-radius),min(n,i+radius)+1):
            dp[i,j]=(a[i-1]-b[j-1])**2+min(dp[i-1,j],dp[i,j-1],dp[i-1,j-1])
    return float(np.sqrt(dp[n,n]/n))


def score(settings, packages, p):
    marks,ident,context,audit=source_panel(settings,packages,p)
    results={}
    for ticker,pkg in packages.items():
        start=perf_counter(); arms=rows_for(pkg); current=pkg['current']
        cache={}
        for name,rows in arms.items():
            for pos,r in enumerate(rows):
                if r['key'] not in cache:
                    cache[r['key']]=evaluate_episode(r,marks,ident,context,p)
                rows[pos]={**r,**cache[r['key']]}
        for name in ARMS[:2]:
            if name not in arms:
                continue
            for r in arms[name][:p['dtw_shortlist_per_mode']]:
                a=current.get('trajectory_20_log'); b=r['formation_path_20_log']
                if a is not None and b is not None:
                    r['bounded_secondary_dtw_rms_log']=dtw(a,b,p['dtw_radius_sessions'])
        summary={name:{str(h):summarize(rows,h,p) for h in p['horizons']} for name,rows in arms.items()}
        comparison={name:{str(h):paired_difference(arms['cross_security'],arms.get(name,[]),h,p) for h in p['horizons']}
                    for name in ('same_date_liquidity','same_date_market_and_volatility','simple_momentum')}
        shrink={str(h):shrinkage_sensitivity(arms['cross_security'],arms.get('same_date_market_and_volatility',[]),h,p) for h in p['horizons']}
        results[ticker]={**pkg,'arms':arms,'distributions':summary,'matched_paired_comparisons':comparison,'shrinkage_sensitivity':shrink,
                         'scoring_and_bounded_dtw_runtime_s':round(perf_counter()-start,3)}
    return results,audit
