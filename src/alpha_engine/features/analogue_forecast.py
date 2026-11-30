"""Frozen Phase 16B formation, empirical distributions, and paired scores."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date

import numpy as np

from .analogue_outcomes import dependencies
from .analogue_search import distances
from .analogue_state import regime

METHODS=('unconditional','regime_volatility','analogue_shrunk')
TARGETS=('gross','relative')


def eligible_donors(library, query, excluded, p):
    ix=library.eligible
    # A maturity on the query date is excluded even though the state is at its close.
    return ix[(library.t[ix]+p['secondary_horizon']+2<query['t']) & (library.cik[ix]!=query['cik']) & ~excluded[ix]]


def reference_roster(library, pool, rng, p):
    selected=[]
    blocks=Counter()
    issuers=defaultdict(list)
    for i in rng.permutation(pool):
        t=int(library.t[i]); issuer=int(library.cik[i]); block=t//42
        if blocks[block]>=p['reference_block_cap'] or any(abs(t-prev)<42 for prev in issuers[issuer]):
            continue
        selected.append(library.identifier(i))
        issuers[issuer].append(t)
        blocks[block]+=1
        if len(selected)==p['references_per_query']:
            break
    return selected


def references(library, pool, query, p):
    cutoffs=library.p['market_vol_regimes_annualized']
    bins=np.digitize(library.market_vol[pool],cutoffs)
    mask=(bins==np.digitize(query['market_volatility'],cutoffs))
    mask &= np.abs(library.stock_vol[pool]-query['log_stock_volatility'])<=np.log(p['reference_volatility_max_ratio'])
    rng=np.random.default_rng([p['reference_seed'],query['t'],query['cik']])
    return {'unconditional':reference_roster(library,pool,rng,p),
            'regime_volatility':reference_roster(library,pool[mask],rng,p),
            'regime_volatility_eligible':int(mask.sum())}


def form_queries(library,p):
    dates=[t for t in sorted(library.by_t) if library.state[library.by_t[t][0]]>=np.datetime64(p['query_start'])]
    rng=np.random.default_rng(p['query_seed'])
    selected=[]
    for t in dates[::p['query_stride_weeks']]:
        seen=set()
        for i in rng.permutation(library.by_t[t]):
            cik=int(library.cik[i])
            if cik not in seen:
                selected.append(i)
                seen.add(cik)
            if len(seen)==p['queries_per_date']:
                break
    excluded=np.zeros(len(library.t),dtype=bool)
    excluded[selected]=True
    packages=[]
    for i in selected:
        query=library.identifier(i)
        query['log_stock_volatility']=float(library.stock_vol[i])
        pool=eligible_donors(library,query,excluded,p)
        d,m,coord=distances(library.calibrated,library.calibrated[i],library.inverse)
        picks,screen=library.nearest(pool,d,coord,same=False)
        neighbors=[{**library.identifier(j),'euclidean_rms':float(d[j])} for j in picks]
        packages.append({'query':query,'eligible_prior_states':len(pool),'neighbor_screen':screen,
                         'neighbors':neighbors,**references(library,pool,query,p)})
    return packages


def distance_summary(values):
    if not len(values):
        return None
    return dict(zip(('min','q10','q25','median','q75','q90','max'),
                    np.quantile(values,[0,.1,.25,.5,.75,.9,1]).tolist(),strict=True))


def current_rosters(library,phase16a,p):
    rosters={}
    audit={}
    for ticker,r in phase16a['packages'].items():
        current=r['current']; cik=current['identity']['cik']; figi=current['figi']
        z=(np.array([current['features'][k] for k in library.p['predictors']])-library.med)/library.scale
        d,_,coord=distances(library.calibrated,z,library.inverse)
        ix=library.eligible
        own=ix[(library.cik[ix]==cik)&(library.figi[ix]==figi)]
        other=ix[library.cik[ix]!=cik]
        own_picks,own_screen=library.nearest(own,d,coord,same=True)
        picks,screen=library.nearest(other,d,coord,same=False)
        neighbors=r['cross_security']
        if [library.identifier(i)['key'] for i in picks]!=[x['key'] for x in neighbors] or own_picks:
            raise ValueError('The Phase 16A distance audit did not reproduce the sealed candidates')
        if not np.array_equal(d[picks],[x['euclidean_rms'] for x in neighbors]):
            raise ValueError('The Phase 16A distances changed')
        within=(d[other]<=library.p['radius'])&(coord[other]<=library.p['coordinate_radius'])
        nearest=int(own[np.argmin(d[own])]) if len(own) else None
        audit[ticker]={
            'cross_selected':len(picks),'cross_eligible':len(other),'cross_screen':screen,
            'cross_eligible_distances':distance_summary(d[other]),'cross_radius_distances':distance_summary(d[other][within]),
            'cross_selected_distances':distance_summary(d[picks]),'largest_selected_coordinate':float(coord[picks].max()),
            'cross_selected_dependence':dependencies(neighbors),'cross_selection_cap':library.p['max_neighbors_cross'],
            'own_eligible':len(own),'own_screen':own_screen,'own_distances':distance_summary(d[own]),
            'own_composite_pass':int(np.sum(d[own]<=library.p['radius'])),
            'own_coordinate_pass':int(np.sum(coord[own]<=library.p['coordinate_radius'])),
            'own_nearest':{**library.identifier(nearest),'distance':float(d[nearest]),'max_coordinate':float(coord[nearest])} if nearest is not None else None}
        # Current context uses the entire matured development library. Its t is used for the stable RNG key.
        query={'t':int(library.t[ix].max())+p['secondary_horizon']+3,'cik':cik,
               'market_volatility':current['context']['market_volatility'],
               'log_stock_volatility':current['features']['log_volatility_20']}
        rosters[ticker]={'neighbors':neighbors,**references(library,other,query,p)}
    return rosters,audit


@dataclass(frozen=True)
class Distribution:
    values: np.ndarray
    weights: np.ndarray

    @classmethod
    def empirical(cls,values,weights):
        values=np.asarray(values,dtype=float); weights=np.asarray(weights,dtype=float)
        if not len(values) or len(values)!=len(weights) or not np.isfinite(values).all() or not np.isfinite(weights).all() or np.any(weights<=0):
            raise ValueError('Empirical support requires finite returns and positive weights')
        order=np.argsort(values,kind='stable')
        return cls(values[order],weights[order]/weights.sum())

    @property
    def mean(self):
        return float(self.weights@self.values)

    def quantiles(self,levels):
        indexes=np.searchsorted(np.cumsum(self.weights),levels,side='left')
        return self.values[np.minimum(indexes,len(self.values)-1)]

    def positive(self):
        return float(self.weights[self.values>0].sum())

    def crps(self,y):
        cumulative=np.cumsum(self.weights)-self.weights
        cumulative_value=np.cumsum(self.values*self.weights)-self.values*self.weights
        half_pairwise=self.weights@(self.values*cumulative-cumulative_value)
        return float(max(0,(self.weights@np.abs(self.values-y))-half_pairwise))

    def summary(self,p):
        return {'mean':self.mean,'quantiles':dict(zip(map(str,p['quantiles']),self.quantiles(p['quantiles']).tolist(),strict=True)),
                'positive_frequency':self.positive(),
                'downside_frequency':float(self.weights[self.values<=p['downside_gross_and_relative_threshold']].sum())}

    def sealed(self):
        return {'values':self.values.tolist(),'weights':self.weights.tolist()}


def paired_mean_bands(groups,values,p,length):
    if not len(groups) or len({r['t']//length for r in groups})<4:
        return None
    rng=np.random.default_rng(p['uncertainty_seed'])
    _,issued=np.unique([r['cik'] for r in groups],return_inverse=True)
    _,blocks=np.unique([r['t']//length for r in groups],return_inverse=True)
    n=p['uncertainty_replicates']
    weights=rng.exponential(size=(n,len(set(blocks))))[:,blocks]
    if len(set(issued))>1:
        weights*=rng.exponential(size=(n,len(set(issued))))[:,issued]
    weights/=weights.sum(axis=1,keepdims=True)
    return np.quantile(weights@np.asarray(values),[.025,.975],axis=0).T.tolist()


def mixture_weights(active,prior,p,bandwidth):
    kernel=np.exp(-.5*(np.array([r['euclidean_rms'] for r in active])/bandwidth)**2)
    kernel/=kernel.sum()
    info=dependencies(active)
    kish=float(1./(kernel@kernel))
    pseudo_n=min(kish,info['issuer_count'],info['calendar_blocks_42_sessions'])
    share=pseudo_n/(pseudo_n+p['prior_strength'])
    return kernel,np.r_[share*kernel,np.full(len(prior),(1-share)/len(prior))],kish,pseudo_n,share


def estimate(roster,labels,h,p,bandwidth,*,detail=False):
    arms=('neighbors','unconditional','regime_volatility')
    active={name:[r for r in roster[name] if labels[r['key']][str(h)]['status']=='observed_price_only'] for name in arms}
    support={name:{'observed':len(rows),'selected':len(roster[name]),**dependencies(rows),
                   'censors':dict(Counter(labels[r['key']][str(h)]['reason'] for r in roster[name] if labels[r['key']][str(h)]['status']=='censored'))}
             for name,rows in active.items()}
    reasons=[]
    n=support['neighbors']
    if n['observed']<p['minimum_observed_neighbors'] or n['issuer_count']<p['minimum_neighbor_issuers'] or n['calendar_blocks_42_sessions']<p['minimum_neighbor_blocks']:
        reasons.append('insufficient_analogue_support')
    for name in arms[1:]:
        r=support[name]
        if r['observed']<p['minimum_observed_reference'] or r['calendar_blocks_42_sessions']<p['minimum_reference_blocks']:
            reasons.append('insufficient_'+name+'_support')
    if reasons:
        return {'status':'abstain','reasons':reasons,'support':support}
    neighbors=active['neighbors']; base=active['regime_volatility']
    kernel,mix,kish,n_eff,share=mixture_weights(neighbors,base,p,bandwidth)
    sample={name:(active[name],np.ones(len(active[name]))) for name in arms[1:]}
    sample.update(analogue_raw=(neighbors,kernel),analogue_shrunk=(neighbors+base,mix))
    values=lambda rows,target:[labels[r['key']][str(h)][target] for r in rows]
    models={}
    for name,(rows,weights) in sample.items():
        if not detail and name=='analogue_raw':
            continue
        models[name]={}
        for target in TARGETS:
            data=values(rows,target)
            model=Distribution.empirical(data,weights)
            if detail:
                models[name][target]=model.summary(p)
                models[name][target]['mean_sensitivity_95']=weighted_mean_band(rows,data,weights,p)
            else:
                models[name][target]=model.sealed()
    return {'status':'estimate','support':support,'kernel_kish_n':kish,'effective_pseudo_n':n_eff,'analogue_mixture_weight':share,'models':models}


def weighted_mean_band(rows,values,weights,p):
    rng=np.random.default_rng(p['uncertainty_seed'])
    _,firms=np.unique([r['cik'] for r in rows],return_inverse=True)
    _,blocks=np.unique([r['t']//42 for r in rows],return_inverse=True)
    n=p['uncertainty_replicates']
    mult=rng.exponential(size=(n,len(set(blocks))))[:,blocks]*rng.exponential(size=(n,len(set(firms))))[:,firms]
    mult*=np.asarray(weights)
    return np.quantile(mult@np.asarray(values)/mult.sum(axis=1),[.025,.975]).tolist()


def score_one(forecast,actual,p):
    output={}
    for name in METHODS:
        output[name]={}
        for target in TARGETS:
            spec=forecast[name][target]
            dist=Distribution(np.array(spec['values']),np.array(spec['weights']))
            y=actual[target]
            q=dist.quantiles(p['quantiles'])
            output[name][target]={'crps':dist.crps(y),'brier_positive':(dist.positive()-(y>0))**2,'mean_mae':abs(dist.mean-y),
                'at_or_below':(y<=q).tolist(),
                'covered':[bool(q[1]<=y<=q[3]),bool(q[0]<=y<=q[4])],
                'width':[float(q[3]-q[1]),float(q[4]-q[0])]}
    return output


def evaluate_scores(forecasts,realized,p):
    horizons={}
    for h in (p['primary_horizon'],p['secondary_horizon']):
        key=str(h); eligible=[]; scores=[]; abstentions=Counter(); censors=Counter(); formed=0
        for f in forecasts:
            q=f['query']; pred=f['estimates'][key]; y=realized[q['key']][key]
            if pred['status']=='estimate':
                formed+=1
            else:
                abstentions.update(pred['reasons'])
            if y['status']!='observed_price_only':
                censors[y['reason']]+=1
            if pred['status']=='estimate' and y['status']=='observed_price_only':
                eligible.append(q)
                scores.append(score_one(pred['models'],y,p))
        support=dependencies(eligible)
        section={'queries':len(forecasts),'formed':formed,'paired':len(eligible),'abstention_reasons':dict(abstentions),
                 'query_censors':dict(censors),'paired_support':support,'models':{},'improvement':{}}
        horizons[key]=section
        if len(eligible)<p['min_scoring_queries'] or support['calendar_blocks_42_sessions']<p['min_scoring_blocks_42']:
            continue
        for name in METHODS:
            section['models'][name]={target:{metric:np.mean([s[name][target][metric] for s in scores],axis=0).tolist()
                                            for metric in scores[0][name][target]} for target in TARGETS}
        for reference in METHODS[:2]:
            section['improvement'][reference]={}
            for target in TARGETS:
                metrics=('crps','brier_positive','mean_mae')
                deltas=np.array([[s[reference][target][m]-s['analogue_shrunk'][target][m] for m in metrics] for s in scores])
                bands={str(length):paired_mean_bands(eligible,deltas,p,length) for length in p['uncertainty_block_sessions']}
                section['improvement'][reference][target]={m:{'mean':float(deltas[:,i].mean()),
                    'sensitivity_by_block':{k:v[i] if v else None for k,v in bands.items()}} for i,m in enumerate(metrics)}
    primary=horizons[str(p['primary_horizon'])]['improvement']
    passed=bool(primary) and all(e['relative']['crps']['mean']>0 and e['relative']['crps']['sensitivity_by_block']['42'][0]>0 for e in primary.values())
    return {'horizons':horizons,'primary_skill_gate_passed':passed}
