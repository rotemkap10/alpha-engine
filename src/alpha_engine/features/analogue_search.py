"""Exact, bounded nearest-neighbor search and outcome-blind matched references."""
from collections import Counter, defaultdict
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from .analogue_state import robust_scale, regime


def distances(matrix,point,inverse):
    delta=matrix-point
    d=np.sqrt(np.mean(delta*delta,axis=1))
    m=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',delta,inverse,delta,optimize=True),0)/matrix.shape[1])
    return d,m,np.max(np.abs(delta),axis=1)


def smallest(indices, distance):
    return indices[np.lexsort((indices,distance[indices]))]


class Library:
    def __init__(self,path,p):
        self.p=p
        self.table=pq.read_table(path,use_threads=False,pre_buffer=False)
        self.raw=np.column_stack([self.col(k) for k in p['predictors']])
        self.state=self.col('state')
        self.t=self.col('t')
        self.cik=self.col('cik')
        self.figi=self.col('figi')
        self.liq=np.log(self.col('median_dollar_volume'))
        self.market_vol=self.col('market_volatility')
        self.stock_vol=self.col('log_volatility_20')
        self.split=np.datetime64(p['retrieval_start'])
        self.calibration=self.state<self.split
        self.eligible=np.flatnonzero(~self.calibration)
        self.med,self.scale,self.inverse=robust_scale(self.raw[self.calibration],p)
        self.calibrated=(self.raw-self.med)/self.scale
        self.by_t=defaultdict(list)
        for x in self.eligible:
            self.by_t[int(self.t[x])].append(x)

    def col(self,key):
        return self.table.column(key).combine_chunks().to_numpy(zero_copy_only=False)

    def identifier(self,i):
        fields=('t','state','segment','ticker','cik','figi','market_volatility','median_dollar_volume','simple_momentum_log_20')
        row={k:self.table[k][int(i)].as_py() for k in fields}
        row['market_regime']=regime(row['market_volatility'],self.p)
        row['key']=f"{row['segment']}:{row['t']}"
        return row

    def nearest(self, eligible, d, coord, *, same):
        p=self.p
        picked=[]; order=smallest(eligible[(d[eligible]<=p['radius'])&(coord[eligible]<=p['coordinate_radius'])],d)
        limits=Counter(); visited=defaultdict(list)
        for i in order:
            if len(picked)>=(p['max_neighbors_same'] if same else p['max_neighbors_cross']):
                break
            issuer=int(self.cik[i]); t=int(self.t[i]); day=self.table['state'][int(i)].as_py()
            if any(abs(t-prev)<p['same_issuer_min_spacing_sessions'] for prev in visited[issuer]):
                limits['spacing']+=1; continue
            if not same:
                week=day.isocalendar()[:2]; month=(day.year,day.month); block=t//42
                if (len(visited[issuer])>=p['cross_issuer_cap'] or limits['week',week]>=p['cross_week_cap'] or
                        limits['month',month]>=p['cross_month_cap'] or limits['block',block]>=p['cross_42session_block_cap']):
                    limits['concentration']+=1; continue
                limits.update([('week',week),('month',month),('block',block)])
            visited[issuer].append(t); picked.append(int(i))
        return picked, {'within_radius':len(order),'spacing_rejections_visited':limits['spacing'],
                        'concentration_rejections_visited':limits['concentration'],
                        'closest_available_rms':float(d[eligible].min()) if len(eligible) else None}

    def controls(self, picks, family, current_cik):
        p=self.p; out=[]; picked=set(picks); used=set()
        for i in picks:
            pool=np.asarray(self.by_t[int(self.t[i])],dtype=np.int32)
            liq=np.abs(self.liq[pool]-self.liq[i]); vol=np.abs(self.stock_vol[pool]-self.stock_vol[i]);
            mom=np.abs(self.calibrated[pool,1]-self.calibrated[i,1])
            keep=(liq<=p['control_log_dollar_band'])&(self.cik[pool]!=self.cik[i])&(self.cik[pool]!=current_cik)
            if family=='same_date_market_and_volatility':
                keep&=vol<=p['vol_control_log_band']; metric=vol+liq/2
            elif family=='simple_momentum':
                keep&=mom<=p['momentum_control_calibrated_band']; metric=mom+liq/2
            else:
                metric=liq
            ordered=sorted(zip(pool[keep],metric[keep],strict=True),key=lambda row:(row[1],row[0]))
            admitted=0
            for j,delta in ordered:
                issuer=int(self.cik[j]); key=(issuer,int(self.t[j])//42)
                if j in picked or key in used:
                    continue
                used.add(key)
                out.append({**self.identifier(j),'matched_analogue_key':self.identifier(i)['key'],'matching_distance':float(delta)})
                admitted+=1
                if admitted>=p['controls_per_cross_analogue']:
                    break
        return out

    def unconditional(self,same):
        out=[]; last=-1000
        for i in sorted(same,key=lambda x:(self.t[x],x)):
            if self.t[i]-last>=self.p['same_issuer_min_spacing_sessions']:
                out.append(self.identifier(i)); last=self.t[i]
        return out

    def search(self,current):
        p=self.p; begin=perf_counter()
        cik=current['identity']['cik']; figi=current['figi']
        own=self.eligible[(self.cik[self.eligible]==cik)&(self.figi[self.eligible]==figi)] if figi else np.array([],dtype=int)
        others=self.eligible[self.cik[self.eligible]!=cik]
        if current['status']!='historical_reference_candidate':
            return {'current':current,'same_security':[],'cross_security':[],'references':{},'eligibility':{'same':len(own),'cross':len(others)},
                    'engineering':{'status':'current_predictors_incomplete'}}
        point=np.array([current['features'][k] for k in p['predictors']]); scaled=(point-self.med)/self.scale
        d,m,coord=distances(self.calibrated,scaled,self.inverse)
        same, own_diag=self.nearest(own,d,coord,same=True)
        cross, cross_diag=self.nearest(others,d,coord,same=False)
        def hits(values):
            return [{**self.identifier(i),'euclidean_rms':float(d[i]),'mahalanobis_rms':float(m[i]),
                     'max_coordinate_distance':float(coord[i]),'kernel_weight':float(np.exp(-.5*(d[i]/p['kernel_bandwidth'])**2)),
                     'features':dict(zip(p['predictors'],map(float,self.raw[i]),strict=True))} for i in values]
        k=min(len(others),12)
        a=smallest(others,d)[:k]; b=smallest(others,m)[:k]
        variants={}
        for v,state in current.get('vendor_variants',{}).items():
            if v==current['vendor']:
                continue
            x=(np.array([state['features'][f] for f in p['predictors']])-self.med)/self.scale
            dd=np.sqrt(np.mean((self.calibrated-x)**2,axis=1))
            zz=np.max(np.abs(self.calibrated-x),axis=1)
            matched,_=self.nearest(others,dd,zz,same=False)
            variants[v]={'state_session':state['session'],'primary_state_date_differs':state['session']!=current['session'],
                         'rms_shift_in_features':float(np.sqrt(np.mean((x-scaled)**2))),'cross_selected':len(matched),
                         'cross_key_overlap':len(set(cross)&set(matched))}
        return {'current':current,'same_security':hits(same),'cross_security':hits(cross),
                'references':{'same_security_unconditional':self.unconditional(own),
                    **{name:self.controls(cross,name,cik) for name in ('same_date_liquidity','same_date_market_and_volatility','simple_momentum')}},
                'eligibility':{'same':len(own),'cross':len(others),'same_search':own_diag,'cross_search':cross_diag},
                'engineering':{'unconstrained_top12_euclidean_mahalanobis_overlap':len(set(a)&set(b)), 'vendor_and_date_sensitivity':variants,
                               'search_controls_runtime_s':round(perf_counter()-begin,3)}}

    def pin(self):
        return {'calibration_rows':int(self.calibration.sum()),'retrieval_rows':len(self.eligible),
                'retrieval_issuers':len(set(self.cik[self.eligible])),'retrieval_figi':len(set(self.figi[self.eligible])),
                'calibration_last_date':str(self.state[self.calibration].max()),
                'retrieval_latest_date':str(self.state[self.eligible].max()),'medians':self.med.tolist(),
                'scale_iqr_over_1_349':self.scale.tolist(),'regularized_inverse_covariance':self.inverse.tolist()}
