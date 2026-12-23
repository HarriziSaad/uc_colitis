from __future__ import annotations
import argparse
import json
import os
import sys
import warnings
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from SALib.analyze import morris as morris_analyze
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import morris as morris_sample
from SALib.sample import sobol as sobol_sample
import src.model.reduce_dss as R
from src.analysis.profile_dss import load_model, trapz, W_D, EPS
from src.model.ode_dss import PARAM_NAMES, array_to_params, simulate
SOBOL_N, MORRIS_N, MORRIS_LEVELS, SEED = (1024, 400, 10, 42)
T_GRID = np.linspace(0.0, 63.0, 253)
OUTPUTS = ['E_final', 'D_max', 'RCI']
OUT = R.OUT_ROOT / 'sensitivity'

def _log(msg: str) -> None:
    print(f'[{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}] {msg}', flush=True)

def outputs(vals: dict[str, float]) -> tuple[float, float, float]:
    p = array_to_params(np.array([vals[n] for n in PARAM_NAMES]))
    ic = np.array([vals[n] for n in R.IC_NAMES])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        t, y = simulate(p, ic, t_eval=T_GRID, method='LSODA', rtol=1e-06, atol=1e-08)['main']
    E, I, D, M, Rr, P = y
    rci = trapz(Rr, t) / (trapz(I, t) + W_D * trapz(D, t) + EPS)
    return (float(E[-1]), float(D.max()), float(rci))

def _eval_chunk(rows: np.ndarray, names: list[str], base: dict[str, float]) -> np.ndarray:
    out = np.full((len(rows), 3), np.nan)
    for i, logv in enumerate(rows):
        vals = dict(base)
        vals.update(dict(zip(names, np.exp(logv))))
        try:
            out[i] = outputs(vals)
        except Exception:
            pass
    return out

def evaluate(X: np.ndarray, names, base, n_jobs) -> np.ndarray:
    chunks = np.array_split(X, max(1, n_jobs * 8))
    res = Parallel(n_jobs=n_jobs, backend='loky')((delayed(_eval_chunk)(c, names, base) for c in chunks))
    return np.vstack(res)

def run(model: str, n_jobs: int) -> dict:
    out = OUT / model
    out.mkdir(parents=True, exist_ok=True)
    base, fixed = load_model(model)
    names = [n for n in R.free_names(fixed) if n in R.BOUNDS]
    bounds = []
    for n in names:
        lo, hi = R.BOUNDS[n]
        bounds.append([np.log(max(base[n] / 2, lo)), np.log(min(base[n] * 2, hi))])
        if bounds[-1][1] - bounds[-1][0] < 1e-06:
            bounds[-1] = [np.log(lo), np.log(lo * 2)] if base[n] <= lo * 1.01 else [np.log(hi / 2), np.log(hi)]
    problem = {'num_vars': len(names), 'names': names, 'bounds': bounds}
    _log(f'[{model}] {len(names)} kinetic parameters: {names}')
    Xs = sobol_sample.sample(problem, SOBOL_N, calc_second_order=False, seed=SEED)
    Ys = evaluate(Xs, names, base, n_jobs)
    Xm = morris_sample.sample(problem, MORRIS_N, num_levels=MORRIS_LEVELS, seed=SEED)
    Ym = evaluate(Xm, names, base, n_jobs)
    n_fail = int(np.isnan(Ys).any(axis=1).sum() + np.isnan(Ym).any(axis=1).sum())
    _log(f'[{model}] {len(Xs)} Sobol + {len(Xm)} Morris evaluations; {n_fail} failed')
    for Y in (Ys, Ym):
        for j in range(3):
            col = Y[:, j]
            col[np.isnan(col)] = np.nanmean(col)
    summary = {'model': model, 'n_failed': n_fail, 'parameters': names, 'outputs': {}}
    for j, o in enumerate(OUTPUTS):
        si = sobol_analyze.analyze(problem, Ys[:, j], calc_second_order=False, seed=SEED)
        mi = morris_analyze.analyze(problem, Xm, Ym[:, j], num_levels=MORRIS_LEVELS, seed=SEED)
        df = pd.DataFrame({'parameter': names, 'S1': si['S1'], 'S1_conf': si['S1_conf'], 'ST': si['ST'], 'ST_conf': si['ST_conf'], 'mu_star': mi['mu_star'], 'sigma': mi['sigma']}).sort_values('ST', ascending=False)
        df.to_csv(out / f'sensitivity_{o}.csv', index=False)
        summary['outputs'][o] = {'sobol_rank': list(df.parameter), 'morris_rank': list(df.sort_values('mu_star', ascending=False).parameter), 'top3': df.head(3)[['parameter', 'S1', 'ST', 'mu_star']].round(3).to_dict('records')}
    summary['generated_at'] = f'{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}'
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    _log(f"[{model}] RCI Sobol rank: {summary['outputs']['RCI']['sobol_rank'][:5]}; E_final: {summary['outputs']['E_final']['sobol_rank'][:3]}")
    return summary

def main() -> None:
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['full', 'reduced', 'both'], default='both')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    for m in ['full', 'reduced'] if a.model == 'both' else [a.model]:
        run(m, a.jobs)
if __name__ == '__main__':
    main()
