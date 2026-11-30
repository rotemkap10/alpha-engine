"""Audit and score the registered pre-2023 business forecasting experiment."""
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from time import perf_counter
import json
import os

for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','POLARS_MAX_THREADS'):
    os.environ[variable]='1'

from alpha_engine.config import load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.analogue_library import guard, sha
from alpha_engine.features.business_forecast import database_audit
from alpha_engine.features.conditional_paths import save_json

POLICY=Path('config/phase18_fundamental_v1.json')


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('audit','score'))
    cli.add_argument('--settings',type=Path,default=Path('config/settings.yaml'))
    args=cli.parse_args(); start=perf_counter()
    settings=load_settings(args.settings); root=settings.data_dir/'reports/phase18'; guard(root)
    p=json.loads(POLICY.read_text()); registration=json.loads((root/'registration.json').read_text())
    if registration['configuration_sha256']!=sha(POLICY) or registration['phase16b_scores_sha256']!=sha(root.parent/'phase16b/scores.json'):
        raise ValueError('Registered inputs changed')
    cutoff=datetime.fromisoformat(p['holdout_exclusive'])
    if cutoff.isoformat()!='2023-01-01T00:00:00+00:00':
        raise ValueError('The exclusive historical boundary is fixed')
    path=root/'admitted.json'
    if args.stage=='audit':
        if (root/'audit.json').exists():
            raise ValueError('This training cohort has already been sealed')
        samples,out=database_audit(settings,cutoff,p)
        save_json(path,samples)
        out.update(dataset_sha256=sha(path),registration_sha256=sha(root/'registration.json'),
                   historical_boundary=cutoff,peak_rss_bytes=peak_rss_bytes(),runtime_s=round(perf_counter()-start,3))
        save_json(root/'audit.json',out)
    else:
        from alpha_engine.features.business_evaluation import evaluate
        audit=json.loads((root/'audit.json').read_text())
        if (root/'results.json').exists() or audit['dataset_sha256']!=sha(path) or audit['registration_sha256']!=sha(root/'registration.json'):
            raise ValueError('The eligible cohort changed or the trial has already run')
        output=evaluate(json.loads(path.read_text()),p,root)
        output.update(audit_sha256=sha(root/'audit.json'),peak_rss_bytes=peak_rss_bytes(),runtime_s=round(perf_counter()-start,3),
                      post_boundary_targets_read=0,stock_return_outcomes_read=0)
        save_json(root/'results.json',output)
        out={k:{'evaluation_status':v['status'],'paired':v.get('paired'),'qualifies':v.get('qualifies')} for k,v in output['targets'].items()}
    print(json.dumps(out,default=str,indent=2))


if __name__=='__main__':
    main()
