"""Apply only models admitted by the frozen fundamental study."""
from datetime import datetime
import json

import numpy as np

from alpha_engine.features.business_evaluation import infer, transform


def available_forecasts(models,formed,root,cutoff,p):
    output={}
    for target,entry in models.items():
        if datetime.fromisoformat(entry['latest_maturity'])>=cutoff:
            continue
        path=root/entry['file']; method=entry['model']
        if method=='ridge':
            model=json.loads(path.read_text())
        else:
            import xgboost as xgb
            model=xgb.Booster(); model.load_model(path)
        data=np.asarray([formed['features']],dtype=float)
        value=float(infer(method,model,transform(data,entry['parameters']))[0])
        output[target]={'model':method,'prediction':max(p['revenue_prediction_floor'],value) if target=='revenue' else value,
                        'training_targets_mature_before':entry['train_boundary']}
    return output
