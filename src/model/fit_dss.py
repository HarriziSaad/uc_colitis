from __future__ import annotations
import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import differential_evolution, minimize
from src.model.ode_dss import ARMS, N_PARAMS, OBS_GROUPS, PARAM_BOUNDS, PARAM_DEFAULTS, PARAM_NAMES, array_to_params, predict_obs, simulate, stimulus
from src.model.ode import SIG_TO_STATE, STATE_NAMES, STATE_TO_IDX
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = PROJECT_ROOT / 'data' / 'processed'
OUT_ROOT = PROJECT_ROOT / 'results_v2'
FIT_SIGS = list(SIG_TO_STATE.keys())
IC_NAMES = ['y0_E', 'y0_I', 'y0_D', 'y0_P']
N_IC = len(IC_NAMES)
N_FIT = N_PARAMS + N_IC
IC_MARGIN = 0.15
IC_CEILS = [1.0, 0.3, 0.25, 0.6]
BOUND_TOL_FRAC = 0.02
SEED = 42
FAST_TOL = dict(rtol=0.0001, atol=1e-06)
LOCAL_TOL = dict(rtol=1e-06, atol=1e-08)
LOG_BOUNDS = [(float(np.log(lo)), float(np.log(hi))) for lo, hi in PARAM_BOUNDS]

def _log(msg: str) -> None:
    print(f'[{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}] {msg}', flush=True)

def load_observed() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    tp = pd.read_csv(PROC_DIR / 'gse42768_signature_scores_by_timepoint.csv', index_col='day')
    meta = pd.read_csv(PROC_DIR / 'gse42768_sample_metadata.csv')
    rows = [g['pseudo_day'] for g in OBS_GROUPS]
    mean = {s: tp.loc[rows, f'{s}_mean'].to_numpy(float) for s in FIT_SIGS + ['cytokine']}
    sd = {s: tp.loc[rows, f'{s}_std'].to_numpy(float) for s in FIT_SIGS + ['cytokine']}
    n = meta.groupby('day').size().loc[rows].to_numpy(int)
    return (mean, sd, n)

def split(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    return (np.exp(x[:N_PARAMS]), x[N_PARAMS:])

def build_bounds(observed: dict[str, np.ndarray]) -> list[tuple[float, float]]:
    ic = []
    for sig, ceil in zip(FIT_SIGS, IC_CEILS):
        v = float(observed[sig][0])
        lo, hi = (max(0.0, v - IC_MARGIN), min(ceil, v + IC_MARGIN))
        ic.append((lo, max(lo + 0.0001, hi)))
    return LOG_BOUNDS + ic

def regularization(x: np.ndarray) -> float:
    ode, _ = split(x)
    lo = np.array([b[0] for b in PARAM_BOUNDS])
    hi = np.array([b[1] for b in PARAM_BOUNDS])
    span = hi - lo
    ridge = 0.001 * float(np.mean(((ode - 0.5 * (lo + hi)) / span) ** 2))
    m = BOUND_TOL_FRAC * span
    pen = np.clip((lo + m - ode) / m, 0, None) ** 2 + np.clip((ode - (hi - m)) / m, 0, None) ** 2
    return ridge + 0.005 * float(np.mean(pen))

def bound_hits(x: np.ndarray) -> dict[str, bool]:
    ode, _ = split(x)
    hits = {}
    for name, v, (lo, hi) in zip(PARAM_NAMES, ode, PARAM_BOUNDS):
        tol = BOUND_TOL_FRAC * (hi - lo)
        hits[name] = bool(v <= lo + tol or v >= hi - tol)
    return hits

def unexplained(x: np.ndarray, observed: dict[str, np.ndarray], tol: dict, keep: np.ndarray | None=None) -> float:
    ode, ic = split(x)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            y = predict_obs(array_to_params(ode), ic, **tol)
    except Exception:
        return np.inf
    keep = np.ones(len(OBS_GROUPS), bool) if keep is None else keep
    frac = 0.0
    for sig, state in SIG_TO_STATE.items():
        yo = observed[sig][keep]
        yp = y[STATE_TO_IDX[state]][keep]
        frac += np.sum((yo - yp) ** 2) / max(np.sum((yo - yo.mean()) ** 2), 0.001)
    return frac / len(SIG_TO_STATE)

def objective(x, observed, tol, keep=None) -> float:
    return unexplained(x, observed, tol, keep) + regularization(x)

def r2_per_signature(x: np.ndarray, observed: dict[str, np.ndarray], method='LSODA') -> dict[str, float]:
    ode, ic = split(x)
    y = predict_obs(array_to_params(ode), ic, method=method, **LOCAL_TOL)
    out = {}
    for sig, state in SIG_TO_STATE.items():
        yo, yp = (observed[sig], y[STATE_TO_IDX[state]])
        out[sig] = float(1 - np.sum((yo - yp) ** 2) / np.sum((yo - yo.mean()) ** 2))
    return out

def _local(run_id: int, stage: str, x0: np.ndarray, observed, bounds, ftol, maxiter) -> dict:
    t0 = time.perf_counter()
    res = minimize(objective, x0, args=(observed, LOCAL_TOL), method='L-BFGS-B', bounds=bounds, options={'ftol': ftol, 'gtol': 1e-06, 'maxiter': maxiter})
    return {'run_id': run_id, 'stage': stage, 'loss': float(res.fun), 'x': res.x.tolist(), 'n_iter': int(res.nit), 'success': bool(res.success), 'seconds': time.perf_counter() - t0}

def fit(observed, *, popsize: int, de_gens: int, n_starts: int, ftol: float, maxiter: int, n_jobs: int, seed: int=SEED) -> tuple[dict, list[dict], dict]:
    bounds = build_bounds(observed)
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    rng = np.random.default_rng(seed)
    timing = {}
    t0 = time.perf_counter()
    de = differential_evolution(objective, bounds, args=(observed, FAST_TOL), seed=seed, popsize=popsize, maxiter=de_gens, init='sobol', polish=False, updating='deferred', workers=n_jobs)
    timing['de_seconds'] = time.perf_counter() - t0
    _log(f"DE done: loss={de.fun:.4f}  ({timing['de_seconds']:.0f} s, {de.nfev} evals)")
    order = np.argsort(de.population_energies)
    starts = [('de_best', de.x)]
    starts += [('de_top', de.population[i]) for i in order[1:max(2, n_starts // 3)]]
    defaults = np.concatenate([np.log(PARAM_DEFAULTS), [observed[s][0] for s in FIT_SIGS]])
    starts.append(('defaults', np.clip(defaults, lo, hi)))
    while len(starts) < n_starts:
        starts.append(('random', lo + rng.random(N_FIT) * (hi - lo)))
    t0 = time.perf_counter()
    runs = Parallel(n_jobs=n_jobs, backend='loky')((delayed(_local)(i, st, x, observed, bounds, ftol, maxiter) for i, (st, x) in enumerate(starts[:n_starts])))
    timing['local_seconds'] = time.perf_counter() - t0
    best = min((r for r in runs if np.isfinite(r['loss'])), key=lambda r: r['loss'])
    _log(f"Local fits done: best loss={best['loss']:.4f}  ({timing['local_seconds']:.0f} s)")
    return (best, runs, timing)

def save(tag: str, best: dict, runs: list[dict], timing: dict, observed, sd, n, settings) -> Path:
    out = OUT_ROOT / tag
    out.mkdir(parents=True, exist_ok=True)
    x = np.array(best['x'])
    ode, ic = split(x)
    p = array_to_params(ode)
    bounds = build_bounds(observed)
    hits = bound_hits(x)
    rows = [{'parameter': nm, 'value': v, 'lower_bound': lo, 'upper_bound': hi, 'near_bound': hits[nm], 'type': 'ode'} for nm, v, (lo, hi) in zip(PARAM_NAMES, ode, PARAM_BOUNDS)]
    rows += [{'parameter': nm, 'value': v, 'lower_bound': lo, 'upper_bound': hi, 'near_bound': bool(v <= lo + 0.0001 or v >= hi - 0.0001), 'type': 'ic'} for nm, v, (lo, hi) in zip(IC_NAMES, ic, bounds[N_PARAMS:])]
    pd.DataFrame(rows).to_csv(out / 'best_fit_parameters.csv', index=False)
    sims = simulate(p, ic, method='Radau', **LOCAL_TOL)
    traj = []
    for arm, (t, y) in sims.items():
        d = pd.DataFrame(y.T, columns=STATE_NAMES)
        d.insert(0, 't', t)
        d.insert(0, 'arm', arm)
        d['S'] = stimulus(t, p, arm)
        traj.append(d)
    pd.concat(traj).to_csv(out / 'best_fit_trajectory.csv', index=False)
    y_obs = predict_obs(p, ic, method='Radau', **LOCAL_TOL)
    obs_rows = []
    for j, g in enumerate(OBS_GROUPS):
        r = {**g, 'n': int(n[j])}
        for sig, state in SIG_TO_STATE.items():
            r[f'{sig}_obs'] = observed[sig][j]
            r[f'{sig}_sem'] = sd[sig][j] / np.sqrt(n[j])
            r[f'{sig}_pred'] = y_obs[STATE_TO_IDX[state], j]
        obs_rows.append(r)
    pd.DataFrame(obs_rows).to_csv(out / 'fit_vs_observed.csv', index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k != 'x'} for r in runs]).sort_values('loss').to_csv(out / 'local_runs.csv', index=False)
    r2_lsoda = r2_per_signature(x, observed, 'LSODA')
    r2_radau = r2_per_signature(x, observed, 'Radau')
    losses = np.array([r['loss'] for r in runs if np.isfinite(r['loss'])])
    summary = {'generated_at': f'{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}', 'model': 'ode_dss (real DSS schedule, 2 arms)', 'n_ode_params': N_PARAMS, 'n_ic_params': N_IC, 'n_fit_params': N_FIT, 'n_data_points': len(FIT_SIGS) * len(OBS_GROUPS), 'settings': settings, 'timing_seconds': timing, 'best_loss': best['loss'], 'best_stage': best['stage'], 'r2_per_signature': r2_radau, 'mean_r2': float(np.mean(list(r2_radau.values()))), 'mean_r2_lsoda': float(np.mean(list(r2_lsoda.values()))), 'fitted_ic': dict(zip(IC_NAMES, ic.tolist())), 'params_at_bounds': [k for k, v in hits.items() if v], 'local_loss_quantiles': {q: float(np.quantile(losses, float(q))) for q in ('0', '0.25', '0.5', '0.75')}, 'n_local_within_1pct_of_best': int(np.sum(losses <= best['loss'] * 1.01))}
    (out / 'fit_summary.json').write_text(json.dumps(summary, indent=2))
    return out

def plot(out: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    traj = pd.read_csv(out / 'best_fit_trajectory.csv')
    obs = pd.read_csv(out / 'fit_vs_observed.csv')
    summ = json.loads((out / 'fit_summary.json').read_text())
    titles = {'epithelial': 'Epithelial integrity (E)', 'nfkb': 'NF-κB inflammation (I)', 'damage': 'Tissue damage (D)', 'repair': 'Repair transcripts (P)'}
    colors = {'main': '#1f5f9e', 'no3rd': '#c46a12'}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, (sig, state) in zip(axes.flat, SIG_TO_STATE.items()):
        for arm in ARMS:
            t = traj[traj.arm == arm]
            sel = t.t >= (42 if arm == 'no3rd' else 0)
            ax.plot(t.t[sel], t[state][sel], color=colors[arm], lw=1.6, label='3 DSS cycles' if arm == 'main' else '2 cycles + recovery')
            o = obs[obs.arm == arm]
            ax.errorbar(o.day, o[f'{sig}_obs'], yerr=o[f'{sig}_sem'], fmt='o', color=colors[arm], ms=5, capsize=3)
        for a, b in ARMS['main']:
            ax.axvspan(a, b, color='0.85', lw=0, zorder=0)
        ax.set_title(f"{titles[sig]}   R² = {summ['r2_per_signature'][sig]:.2f}", fontsize=10)
        ax.set_ylim(-0.05, 1.05)
    for ax in axes[1]:
        ax.set_xlabel('day (grey = DSS in drinking water)')
    axes[0, 0].legend(fontsize=8, loc='lower left')
    fig.suptitle(f"Real-schedule fit — mean R² = {summ['mean_r2']:.3f} ({summ['n_fit_params']} parameters, {summ['n_data_points']} data points; error bars = SEM)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / 'fit_real_schedule.png', dpi=150)

def main() -> None:
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='pilot')
    ap.add_argument('--popsize', type=int, default=10)
    ap.add_argument('--de-gens', type=int, default=60)
    ap.add_argument('--starts', type=int, default=24)
    ap.add_argument('--ftol', type=float, default=1e-09)
    ap.add_argument('--maxiter', type=int, default=500)
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    observed, sd, n = load_observed()
    settings = {'popsize': a.popsize, 'de_gens': a.de_gens, 'starts': a.starts, 'ftol': a.ftol, 'maxiter': a.maxiter, 'jobs': a.jobs, 'seed': SEED}
    _log(f'Fitting real-schedule model: {N_FIT} parameters, {len(FIT_SIGS) * len(OBS_GROUPS)} data points, settings={settings}')
    t0 = time.perf_counter()
    best, runs, timing = fit(observed, popsize=a.popsize, de_gens=a.de_gens, n_starts=a.starts, ftol=a.ftol, maxiter=a.maxiter, n_jobs=a.jobs)
    timing['total_seconds'] = time.perf_counter() - t0
    out = save(a.tag, best, runs, timing, observed, sd, n, settings)
    plot(out)
    s = json.loads((out / 'fit_summary.json').read_text())
    _log(f"mean R² = {s['mean_r2']:.3f}  per signature = " + ', '.join((f'{k} {v:.3f}' for k, v in s['r2_per_signature'].items())))
    _log(f"at bounds: {s['params_at_bounds']}")
    _log(f"total {timing['total_seconds'] / 60:.1f} min → {out}")
if __name__ == '__main__':
    main()
