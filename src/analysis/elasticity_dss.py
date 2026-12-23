import json
import sys
import warnings
import numpy as np
import src.model.reduce_dss as R
from src.analysis.profile_dss import load_model
from src.analysis.sensitivity_dss import outputs
from src.model.ode_dss import PARAM_NAMES, array_to_params, simulate
OUT = R.OUT_ROOT / 'theory'
STEP = 0.01

def rci(vals):
    return outputs(vals)[2]

def peak_M(vals):
    p = array_to_params(np.array([vals[n] for n in PARAM_NAMES]))
    ic = np.array([vals[n] for n in R.IC_NAMES])
    t, y = simulate(p, ic, t_eval=np.linspace(0, 63, 253), method='LSODA', rtol=1e-08, atol=1e-10)['main']
    return float(y[3].max())

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for model in ('reduced', 'full'):
        vals, fixed = load_model(model)
        free = [n for n in R.free_names(fixed) if n in R.BOUNDS]
        el = {}
        for n in free:
            up, dn = (dict(vals), dict(vals))
            up[n] = vals[n] * (1 + STEP)
            dn[n] = vals[n] * (1 - STEP)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                el[n] = float((np.log(rci(up)) - np.log(rci(dn))) / (np.log(1 + STEP) - np.log(1 - STEP)))
        K, h, m = (vals['K_D'], vals['h'], peak_M(vals))
        H = m ** h / (K ** h + m ** h)
        res[model] = {'elasticity_rci': el, 'K_D': K, 'h': h, 'peak_M': m, 'peak_M_over_KD': m / K, 'H_at_peak': H, 'analytic_dlnH_dlnK_at_peak': -h * (1 - H)}
        print(model, {k: round(v, 2) for k, v in el.items()}, '| peak M/K %.3f, H %.4f, analytic dlnH/dlnK %.2f' % (m / K, H, -h * (1 - H)))
    (OUT / 'elasticity.json').write_text(json.dumps(res, indent=2))
if __name__ == '__main__':
    main()
