from __future__ import annotations
import json
import sys
import numpy as np
from scipy.stats import pearsonr
import src.model.reduce_dss as R
from src.analysis.profile_dss import load_model
from src.model.ode import STATE_TO_IDX
from src.model.ode_dss import OBS_GROUPS

def main() -> None:
    sys.stdout.reconfigure(encoding='utf-8')
    y = R.OBS['cytokine']
    preds = {}
    for model in ('full', 'reduced'):
        vals, _ = load_model(model)
        Y = R.predict(vals)
        preds[f'{model}: I (pre-stated)'] = (Y[STATE_TO_IDX['I']], True)
        preds[f'{model}: D (post hoc)'] = (Y[STATE_TO_IDX['D']], True)
    preds['baseline: observed NF-κB signature'] = (R.OBS['nfkb'], True)
    preds['baseline: acute-vs-not step'] = (np.array([1.0 if g['group'] == 'acute' else 0.0 for g in OBS_GROUPS]), False)
    out = {'groups': [g['group'] for g in OBS_GROUPS], 'cytokine_obs': y.tolist(), 'results': {}}
    for k, (x, same_scale) in preds.items():
        r, p = pearsonr(x, y)
        row = {'pearson_r': float(r), 'p': float(p), 'pred': np.asarray(x).tolist()}
        if same_scale:
            row['r2_absolute'] = float(1 - np.sum((y - x) ** 2) / np.sum((y - y.mean()) ** 2))
        out['results'][k] = row
        print(f'{k:40s} r = {r:5.2f} (p = {p:.3f})' + (f"   R² = {row['r2_absolute']:6.2f}" if same_scale else ''))
    d = R.OUT_ROOT / 'holdout'
    d.mkdir(parents=True, exist_ok=True)
    (d / 'holdout_summary.json').write_text(json.dumps(out, indent=2))
if __name__ == '__main__':
    main()
