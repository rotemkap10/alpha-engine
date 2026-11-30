"""Incrementally project the immutable journal into a small prospective DuckDB and Parquet export."""
from datetime import date
from decimal import Decimal
from hashlib import file_digest
import json

import duckdb

from alpha_engine.features.conditional_paths import save_json
from .context import clock
from .continuous_learning import HISTORICAL_END, number
from .journal import canonical, digest

SCHEMA = """
CREATE TABLE IF NOT EXISTS learning_checkpoint (id INTEGER PRIMARY KEY CHECK(id=1), seq BIGINT, journal_digest TEXT, policy_digest TEXT);
CREATE TABLE IF NOT EXISTS event_features (
    event_id TEXT PRIMARY KEY, cik BIGINT, ticker TEXT, feature_schema TEXT, decision_at TIMESTAMPTZ,
    forecast_at TIMESTAMPTZ, entry_at TIMESTAMPTZ, entry_session DATE, exit_session DATE, maturity_at TIMESTAMPTZ,
    families TEXT[], feature_complete BOOLEAN, feature_values JSON, missing_fields TEXT[], availability JSON,
    business_metadata JSON, source_digest TEXT, journal_digest TEXT, forecast_key TEXT, disposition TEXT, arm_context JSON, windows JSON);
CREATE TABLE IF NOT EXISTS excluded_intake (event_id TEXT PRIMARY KEY, disposition TEXT, reason TEXT, journal_digest TEXT);
CREATE TABLE IF NOT EXISTS arm_reviews (
    event_id TEXT, arm TEXT, available_at TIMESTAMPTZ, phase JSON, journal_digest TEXT, PRIMARY KEY(event_id,arm));
CREATE TABLE IF NOT EXISTS arm_quality (
    event_id TEXT, arm TEXT, available_at TIMESTAMPTZ, phase JSON, journal_digest TEXT, PRIMARY KEY(event_id,arm));
CREATE TABLE IF NOT EXISTS price_labels (
    event_id TEXT, horizon INTEGER, available_at TIMESTAMPTZ, status TEXT, target DOUBLE,
    payload JSON, journal_digest TEXT, PRIMARY KEY(event_id,horizon));
CREATE TABLE IF NOT EXISTS business_forecasts (
    forecast_key TEXT PRIMARY KEY, event_id TEXT, recorded_at TIMESTAMPTZ, payload JSON, journal_digest TEXT);
CREATE TABLE IF NOT EXISTS business_outcomes (
    forecast_key TEXT PRIMARY KEY, available_at TIMESTAMPTZ, published_at TIMESTAMPTZ, status TEXT, values_and_errors JSON, journal_digest TEXT);
CREATE TABLE IF NOT EXISTS business_revisions (
    revision_id TEXT PRIMARY KEY, forecast_key TEXT, available_at TIMESTAMPTZ, values_and_lineage JSON, journal_digest TEXT);
CREATE TABLE IF NOT EXISTS economic_evidence_updates (
    update_key TEXT PRIMARY KEY, event_id TEXT, available_at TIMESTAMPTZ, payload JSON, journal_digest TEXT);
CREATE VIEW IF NOT EXISTS prospective_learning_v1 AS
    SELECT x.*,p.available_at AS label_available_at,p.status AS outcome_status,p.target,
           p.payload AS primary_price, a.available_at AS business_available_at,a.status AS business_status,
           CASE WHEN a.published_at>x.forecast_at THEN a.values_and_errors END AS business_outcome
    FROM event_features x LEFT JOIN price_labels p ON x.event_id=p.event_id AND p.horizon=20
    LEFT JOIN business_outcomes a ON a.forecast_key=x.forecast_key;
"""


def js(value):
    return canonical(value).decode()


def link_business(forecast, actual):
    """Compare only the frozen forecast and original as-reported observations."""
    observed=actual['status']=='observed_original'
    revenue=number(actual.get('actual_revenue_usd')) if observed else None
    margin=number(actual.get('actual_margin')) if observed else None
    denom=number(forecast['denominator_usd'])
    growth=revenue/denom-1 if observed and revenue is not None and denom and denom>0 else None
    actuals={'revenue_usd':revenue,'revenue_yoy':growth,'operating_margin':margin}
    predicted={'revenue_usd':number(forecast['baseline_revenue_usd']),
               'revenue_yoy':number(forecast['baseline_growth']),'operating_margin':number(forecast.get('baseline_margin'))}
    errors={name:(actuals[name]-predicted[name] if actuals[name] is not None and predicted[name] is not None else None)
            for name in actuals}
    baselines={}
    if growth is not None:
        baselines={k:{'prediction':v,'signed_error':growth-v,'absolute_error':abs(growth-v)} for k,z in
                   forecast.get('all_revenue_baselines',{}).items() if (v:=number(z)) is not None}
    if margin is not None and predicted['operating_margin'] is not None:
        baselines['operating_margin_persistence']={'prediction':predicted['operating_margin'],
            'signed_error':errors['operating_margin'],'absolute_error':abs(errors['operating_margin'])}
    guide=(forecast.get('guidance') or {}).get('usd_range')
    from .business_state import resolve_checkpoint

    checkpoint=resolve_checkpoint(forecast,actual,revenue)
    return {'original_actual':actual,'frozen_forecast':predicted,'actuals':actuals,'signed_errors_actual_minus_prediction':errors,
            'absolute_errors':{k:abs(v) if v is not None else None for k,v in errors.items()},'revenue_and_margin_baselines':baselines,
            'guidance_range_met':min(guide)<=revenue<=max(guide) if observed and guide and revenue is not None else None,
            'qualitative_thesis_result':None,**({'economic_checkpoint_result':checkpoint} if checkpoint else {})}


def revision_receipts(journal,db,now):
    """Append available comparable later SEC versions, retaining the first settled vintage."""
    from alpha_engine.features.business_forecast import same_quarter

    indexes={r['forecast_key']:r for r in journal.values('business_forecast')}
    out=[]
    for original in journal.values('business_actual'):
        if original['status']!='observed_original' or original['forecast_key'] not in indexes:
            continue
        f=indexes[original['forecast_key']]; published=clock(original['published_proxy'])
        earlier={'period_start':date.fromisoformat(f['denominator_start']),'period_end':date.fromisoformat(f['denominator_end']),
                 'unit':'USD','concept':f['denominator_concept']}
        rows=db.query('''SELECT n.accession,n.version_id,n.vintage,n.metric,n.value,n.unit,n.period_start,n.period_end,
             n.input_concepts[1] AS concept,n.input_observation_ids,a.document_url,a.payload_sha256,
             r.payload_sha256 AS raw_observation_sha256,a.retrieved_at AS filing_retrieved_at,r.retrieved_at AS fact_retrieved_at,
             greatest(a.acceptance_at,n.acceptance_proxy_at,coalesce(n.verified_available_at,a.acceptance_at)) AS available_at
             FROM sec_normalized_v1 n JOIN filings a ON a.cik=n.cik AND a.accession=n.accession AND a.provider='sec'
             JOIN fundamental_facts r ON r.observation_id=n.input_observation_ids[1] AND r.cik=n.cik
               AND r.accession=n.accession AND r.provider='sec' AND r.taxonomy='us-gaap'
               AND r.concept=n.input_concepts[1] AND r.unit=n.unit AND r.period_start=n.period_start AND r.period_end=n.period_end
               AND try_cast(r.value_raw AS DECIMAL(38,9))=n.value
             WHERE n.cik=? AND n.fiscal_year=? AND n.fiscal_quarter=? AND n.period_kind='quarter' AND n.unit='USD'
               AND n.vintage IN ('amendment','later_comparative') AND n.metric IN ('revenue','operating_income')
               AND n.method='reported_standalone' AND len(n.input_observation_ids)=1 AND n.acceptance_proxy_at IS NOT NULL
               AND a.acceptance_at IS NOT NULL AND a.retrieved_at<=? AND a.payload_sha256 IS NOT NULL
               AND r.retrieved_at<=? AND r.payload_sha256 IS NOT NULL
               AND greatest(a.acceptance_at,n.acceptance_proxy_at,coalesce(n.verified_available_at,a.acceptance_at))>? AND
                   greatest(a.acceptance_at,n.acceptance_proxy_at,coalesce(n.verified_available_at,a.acceptance_at))<?''',
            [f['cik'],f['fiscal_year'],f['fiscal_quarter'],now,now,published,now])
        for r in rows:
            if (str(r['period_start']),str(r['period_end']))!=(original.get('original_period_start'),original.get('original_period_end')):
                continue
            if r['metric']=='revenue' and not same_quarter(r,earlier):
                continue
            if r['metric']=='operating_income' and r['concept']!='OperatingIncomeLoss':
                continue
            raw=original.get('original_revenue_value' if r['metric']=='revenue' else 'original_operating_income_value')
            rid=f"{f['forecast_key']}:{r['version_id']}"
            out.append(('business_actual_revision',rid,{'revision_id':rid,'forecast_key':f['forecast_key'],
                       'original_available_at':published,'observed_at':now,
                       'changes_original_value':r['value']!=Decimal(raw) if raw is not None else None,**r}))
    return journal.append(out)


def project_row(db,row,p):
    entry=row['value']; action=row['action']; proof=row['digest']
    event=entry.get('event_id'); indexed=clock(row['indexed_at']); cohort=p['prospective_cohort']
    if action=='economic_evidence_update':
        from .business_state import validate_state
        from .evidence_completion import validate_completion
        base=db.execute('SELECT forecast_at,feature_values FROM event_features WHERE event_id=?',[event]).fetchone()
        if not base:
            return
        known=clock(entry['known_at']); state=entry['trajectory']; completion=entry['completion']
        latest=db.execute('SELECT payload FROM economic_evidence_updates WHERE event_id=? ORDER BY available_at DESC LIMIT 1',[event]).fetchone()
        predecessor=(json.loads(latest[0])['trajectory'] if latest else json.loads(base[1])['business_trajectory'])
        if (not base[0]<known<=indexed or not validate_state(state,known) or state['event_id']!=event
                or state['cik']!=entry['cik'] or state['state_id']!=completion['state_id']
                or entry['previous_state_id']!=predecessor['state_id']):
            raise ValueError('A later economic review violates its immutable predecessor or clock')
        validate_completion(completion,known)
        db.execute('INSERT INTO economic_evidence_updates VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING',
                   [row['key'],event,indexed,js(entry),proof])
        return
    if action=='business_forecast':
        if clock(entry['recorded_at']).date()<=HISTORICAL_END or clock(entry['recorded_at'])>indexed:
            raise ValueError('The business forecast is outside its prospective receipt clock')
        db.execute('INSERT INTO business_forecasts VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING',
                   [entry['forecast_key'],event,entry['recorded_at'],js(entry),proof])
        return
    if action=='business_actual':
        raw=db.execute('SELECT payload FROM business_forecasts WHERE forecast_key=?',[entry['forecast_key']]).fetchone()
        if raw:
            f=json.loads(raw[0])
            available=max(clock(entry['published_proxy']),clock(entry['settled_at']),indexed)
            db.execute('INSERT INTO business_outcomes VALUES (?,?,?,?,?,?) ON CONFLICT DO NOTHING',
                       [entry['forecast_key'],available,entry['published_proxy'],entry['status'],js(link_business(f,entry)),proof])
        return
    if action in ('business_actual_revision','business_forecast_context_update'):
        if action=='business_forecast_context_update':
            original=db.execute('SELECT payload FROM business_forecasts WHERE forecast_key=?',[entry['forecast_key']]).fetchone()
            if (not original or digest(json.loads(original[0]))!=entry['original_forecast_digest']
                    or clock(entry['available_at'])>indexed):
                raise ValueError('Economic forecast update must bind the receipt of the earlier frozen forecast')
        db.execute('INSERT INTO business_revisions VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING',
                   [entry['revision_id'],entry['forecast_key'],max(indexed,clock(entry['available_at'])),js(entry),proof])
        return
    if entry.get('cohort')!=cohort:
        return
    if action=='hybrid_intake':
        db.execute('INSERT INTO excluded_intake VALUES (?,?,?,?) ON CONFLICT DO NOTHING',
                   [event,entry.get('detector_disposition'),entry['reason'],proof])
    if action=='observation_registration' and entry.get('learning_snapshot'):
        f=entry['learning_snapshot']; w=entry['observation_windows']['20']
        cutoff=clock(entry['information_cutoff']); forecast=clock(entry['registered_at']); opened=clock(entry['entry_at'])
        if (f['policy_digest']!=digest(p) or f['schema']!=p['feature_schema'] or clock(f['cutoff'])!=cutoff
                or entry['retrospective_forecast'] or cutoff.date()<=HISTORICAL_END or not cutoff<=forecast<=indexed<opened
                or any(clock(r['available_by'])>cutoff for r in f['available'].values())):
            raise ValueError('The projected feature snapshot violates its frozen policy or decision clock')
        b,q,h=(entry['arm_views'][k] for k in ('business','quantitative','hybrid'))
        context={arm:{'decision':view['decision'],'assessment':view.get('stance',view.get('relation')),
                     'uncertainty_and_missing_evidence':view['missing'],'abstention_reason':view['missing'] if view['decision']=='abstain' else [],
                     'analysis_version':entry['triage_version'],'prompt_version':entry['packets'][arm]['prompt_version'],
                     'packet_sha256':entry['packets'][arm]['packet_sha256'],
                     'forecast':q['statistical_business_forecast'] if arm in ('quantitative','hybrid') and
                         q['statistical_business_forecast']['status']=='forecast' else None} for arm,view in (
                     ('business',b),('quantitative',q),('hybrid',h))}
        values=f['values']
        if e := f.get('event_economics'):
            from .economic_intelligence import validate_snapshot
            validate_snapshot(e,cutoff)
            if (e['business_assessment'] != b.get('economic_assessment') or e['hybrid_expectations'] != h.get('economic_expectations')
                    or e['assumed_cash_scenarios'] != q['valuation'].get('cash_scenarios')):
                raise ValueError('Economic feature evidence differs from the original frozen arm views')
            values={**values,'event_economics':e}
        if s := f.get('business_trajectory'):
            from .business_state import validate_state
            if (not validate_state(s,cutoff) or clock(s['known_at'])!=cutoff or s!=b.get('trajectory')
                    or s['cik']!=entry['cik'] or s['event_id']!=event or s['source_accession']!=entry['source_accession']):
                raise ValueError('Business trajectory differs from its signed issuer, event or cutoff')
            values={**values,'business_trajectory':s}
        if x := f.get('evidence_completion'):
            from .evidence_completion import validate_completion
            validate_completion(x,cutoff)
            if x!=b.get('evidence_completion') or not s or x['state_id']!=s['state_id']:
                raise ValueError('Evidence completion differs from its original frozen trajectory')
            values={**values,'evidence_completion':x}
        db.execute('INSERT INTO event_features VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING',
            [event,entry['cik'],entry['ticker'],f['schema'],cutoff,forecast,opened,w['entry'],w['exit'],w['maturity_at'],f['families'],
             f['complete'],js(values),f['missing_fields'],js(f['available']),js({'novelty':f['novelty'],'materiality':f['materiality']}),
             f['source_receipt_digest'],proof,entry.get('business_forecast_key'),entry['detector_disposition'],js(context),
             js({**entry['observation_windows'],**entry['learning_windows']})])
    if action not in ('hybrid_arm_review','hybrid_quality_review','observation_outcome'):
        return
    anchor=db.execute('SELECT forecast_at,entry_at,windows FROM event_features WHERE event_id=?',[event]).fetchone()
    if not anchor:
        return  # Legacy Phase 20 rows are never reconstructed into a prospective snapshot.
    if action in ('hybrid_arm_review','hybrid_quality_review'):
        table='arm_reviews' if action=='hybrid_arm_review' else 'arm_quality'
        if not anchor[0]<=clock(entry['received_at'])<=indexed<anchor[1]:
            raise ValueError('A review entered the dataset after its registered entry')
        db.execute(f'INSERT INTO {table} VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING',
                   [event,entry['arm'],indexed,js(entry),proof])
        return
    window=entry['window']; h=entry['horizon_sessions']
    observed=clock(entry['observed_at']); maturity=clock(window['maturity_at'])
    if (h not in {20,*p['descriptive_horizons']} or window!=json.loads(anchor[2]).get(str(h)) or
        not anchor[1]<maturity<=observed<=indexed or entry.get('label_schema')!=p['version']):
        raise ValueError('Financial label violates the registered entry or maturity clock')
    target=entry.get('cost_sensitivity',{}).get(str(p['primary_cost_bps']),{}).get('benchmark_relative_net',{}).get(p['primary_benchmark'])
    db.execute('INSERT INTO price_labels VALUES (?,?,?,?,?,?,?) ON CONFLICT DO NOTHING',
               [event,h,indexed,entry['status'],target if entry['status']=='observed' else None,js(entry),proof])


def connect(path,*,read_only=False):
    db=duckdb.connect(str(path),read_only=read_only,config={'threads':1,'memory_limit':'256MiB',
                      'max_temp_directory_size':'256MiB'})
    try:
        db.execute("SET TimeZone = 'UTC'")
    except BaseException:
        db.close()
        raise
    return db


def sync(db,rows,p):
    db.execute(SCHEMA)
    checkpoint=db.execute('SELECT seq,journal_digest,policy_digest FROM learning_checkpoint WHERE id=1').fetchone()
    start=checkpoint[0] if checkpoint else 0
    if checkpoint and (checkpoint[2]!=digest(p) or start>len(rows) or (start and rows[start-1]['digest']!=checkpoint[1])):
        raise ValueError('The projection checkpoint disagrees with the verified source journal or policy')
    if checkpoint and start==len(rows):
        return 0
    db.begin()
    try:
        for row in rows[start:]:
            project_row(db,row,p)
        db.execute('INSERT OR REPLACE INTO learning_checkpoint VALUES (1,?,?,?)',
                   [len(rows),rows[-1]['digest'] if rows else None,digest(p)])
        db.commit()
    except BaseException:
        db.rollback()
        raise
    return len(rows)-start


def export(db,root):
    # The archival X and Y remain journal-backed. This compact snapshot is rebuilt only when its projected rows change.
    query='''SELECT v.*, coalesce((SELECT json_group_object(arm,phase) FROM arm_reviews a WHERE a.event_id=v.event_id),'{}')::JSON AS manual_arms,
            coalesce((SELECT json_group_object(arm,phase) FROM arm_quality a WHERE a.event_id=v.event_id),'{}')::JSON AS independent_quality,
            coalesce((SELECT json_group_object(horizon,payload) FROM price_labels p WHERE p.event_id=v.event_id),'{}')::JSON AS price_outcomes
            FROM prospective_learning_v1 v ORDER BY forecast_at,event_id'''
    token=db.execute(f"SELECT sha256(coalesce(string_agg(CAST(to_json(e) AS VARCHAR),'\n' ORDER BY forecast_at,event_id),'')) FROM ({query}) e").fetchone()[0]
    path=root/'prospective-learning.parquet'; seal=root/'export.json'
    count=db.execute('SELECT count(*) FROM event_features').fetchone()[0]
    if path.exists() and seal.exists():
        try:
            manifest=json.loads(seal.read_text())
        except (OSError,json.JSONDecodeError):
            manifest={}
        if manifest.get('dataset_sha256')==token and manifest.get('parquet_sha256')==sha256(path):
            return {**manifest,'export_changed':False}
    staged=path.with_suffix('.staging')
    try:
        db.execute(f"COPY ({query}) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",[str(staged)])
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    manifest={'dataset_sha256':token,'parquet_sha256':sha256(path),'rows':count}
    save_json(seal,manifest)
    return {**manifest,'export_changed':True}


def sha256(path):
    with path.open('rb') as handle:
        return file_digest(handle,'sha256').hexdigest()
