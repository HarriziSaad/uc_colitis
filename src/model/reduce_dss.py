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
from scipy.stats import chi2 as chi2_dist
from src.model.fit_dss import FIT_SIGS, IC_CEILS, IC_MARGIN, IC_NAMES, OUT_ROOT, LOCAL_TOL, load_observed, plot
from src.model.ode import SIG_TO_STATE, STATE_NAMES, STATE_TO_IDX
import src.model.ode_dss as ode_dss
from src.model.ode_dss import ARMS, OBS_GROUPS, PARAM_BOUNDS, PARAM_NAMES, array_to_params, predict_obs, simulate, stimulus
ode_dss.SOLVE_TIMEOUT_S = 0.5
SD_FLOOR = 0.05
SEED = 42
ALL_NAMES = PARAM_NAMES + IC_NAMES
BOUNDS = dict(zip(PARAM_NAMES, PARAM_BOUNDS))
CANDIDATES: dict[str, dict[str, float]] = {'no I→E injury (k_inflam=0)': {'k_inflam': 0.0}, 'no R→I suppression (beta_R=0)': {'beta_R': 0.0}, 'no I brake on repair (alpha_R=0)': {'alpha_R': 0.0}, 'no D→I feedback (alpha=0)': {'alpha': 0.0}, 'R does not decay (k_d=0)': {'k_d': 0.0}, 'no Hill cooperativity (h=1)': {'h': 1.0}, 'Hill h=2': {'h': 2.0}, 'Hill h=4 (upper limit)': {'h': 4.0}, 'fast M filter (tau=0.5)': {'tau': 0.5}, 'fast restitution (k_epi=10)': {'k_epi': 10.0}, 'fast repair activation (k_r=10)': {'k_r': 10.0}, 'ICs fixed at control means': {'y0_E': None, 'y0_I': None, 'y0_D': None, 'y0_P': None}}
GROUPS = [{'no Hill cooperativity (h=1)', 'Hill h=2', 'Hill h=4 (upper limit)'}]

def _log(msg: str) -> None:
    print(f'[{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}] {msg}', flush=True)
OBS, SD, N = load_observed()
SEM = {s: np.maximum(SD[s], SD_FLOOR) / np.sqrt(N) for s in FIT_SIGS}
CONTROL = {'y0_E': OBS['epithelial'][0], 'y0_I': OBS['nfkb'][0], 'y0_D': OBS['damage'][0], 'y0_P': OBS['repair'][0]}

def ic_bounds() -> dict[str, tuple[float, float]]:
    out = {}
    for name, sig, ceil in zip(IC_NAMES, FIT_SIGS, IC_CEILS):
        v = float(OBS[sig][0])
        lo, hi = (max(0.0, v - IC_MARGIN), min(ceil, v + IC_MARGIN))
        out[name] = (lo, max(lo + 0.0001, hi))
    return out
IC_BOUNDS = ic_bounds()

def resolve_fixed(fixed: dict[str, float | None]) -> dict[str, float]:
    return {k: CONTROL[k] if v is None else v for k, v in fixed.items()}

def free_names(fixed: dict[str, float]) -> list[str]:
    return [n for n in ALL_NAMES if n not in fixed]

def free_bounds(names: list[str]) -> list[tuple[float, float]]:
    return [(np.log(BOUNDS[n][0]), np.log(BOUNDS[n][1])) if n in BOUNDS else IC_BOUNDS[n] for n in names]

def to_full(z: np.ndarray, names: list[str], fixed: dict[str, float]) -> dict[str, float]:
    vals = dict(fixed)
    for n, v in zip(names, z):
        vals[n] = float(np.exp(v)) if n in BOUNDS else float(v)
    return vals

def to_free(vals: dict[str, float], names: list[str]) -> np.ndarray:
    z = []
    for n in names:
        if n in BOUNDS:
            lo, hi = BOUNDS[n]
            z.append(np.log(np.clip(vals[n], lo, hi)))
        else:
            lo, hi = IC_BOUNDS[n]
            z.append(np.clip(vals[n], lo, hi))
    return np.array(z)

def predict(vals: dict[str, float], **tol) -> np.ndarray:
    p = array_to_params(np.array([vals[n] for n in PARAM_NAMES]))
    return predict_obs(p, np.array([vals[n] for n in IC_NAMES]), **tol or LOCAL_TOL)

def chi2_of(vals: dict[str, float], tol: dict | None=None) -> float:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            y = predict(vals, **tol or LOCAL_TOL)
    except Exception:
        return np.inf
    return float(sum((np.sum(((OBS[s] - y[STATE_TO_IDX[st]]) / SEM[s]) ** 2) for s, st in SIG_TO_STATE.items())))

def _objective(z, names, fixed, tol=None) -> float:
    return chi2_of(to_full(z, names, fixed), tol)

def r2_of(vals: dict[str, float]) -> dict[str, float]:
    y = predict(vals)
    return {s: float(1 - np.sum((OBS[s] - y[STATE_TO_IDX[st]]) ** 2) / np.sum((OBS[s] - OBS[s].mean()) ** 2)) for s, st in SIG_TO_STATE.items()}
FIT_BUDGET_S = 240.0

def _local(key, z0, names, fixed, bounds) -> tuple[str, float, np.ndarray]:
    t0 = time.perf_counter()
    best = [np.inf, np.asarray(z0, dtype=float)]

    def f(z):
        if time.perf_counter() - t0 > FIT_BUDGET_S:
            return best[0] if np.isfinite(best[0]) else 1000000000000.0
        v = _objective(z, names, fixed)
        if v < best[0]:
            best[0], best[1] = (v, np.array(z, dtype=float))
        return v if np.isfinite(v) else 1000000000000.0
    minimize(f, z0, method='L-BFGS-B', bounds=bounds, options={'ftol': 1e-09, 'gtol': 1e-06, 'maxiter': 800})
    return (key, float(best[0]), best[1])

def _starts(fixed, warm, n_perturb, rng):
    names = free_names(fixed)
    bounds = free_bounds(names)
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    zs = [to_free(w, names) for w in warm]
    for i in range(n_perturb):
        base = zs[i % len(zs)]
        zs.append(np.clip(base + rng.normal(0, 0.35, size=base.shape), lo, hi))
    return (names, bounds, zs)

def fit_models(models: dict[str, tuple[dict[str, float], list[dict[str, float]]]], n_perturb: int, seed: int, n_jobs: int) -> dict[str, tuple[float, dict[str, float]]]:
    rng = np.random.default_rng(seed)
    tasks, meta = ([], {})
    for key, (fixed, warm) in models.items():
        names, bounds, zs = _starts(fixed, warm, n_perturb, rng)
        meta[key] = (names, fixed)
        tasks += [(key, z, names, fixed, bounds) for z in zs]
    _log(f'  {len(tasks)} local fits on {n_jobs} workers (progress in reduction.err)')
    out = Parallel(n_jobs=n_jobs, backend='loky', verbose=10)((delayed(_local)(*t) for t in tasks))
    best: dict[str, tuple[float, np.ndarray]] = {}
    for key, chi, z in out:
        if key not in best or chi < best[key][0]:
            best[key] = (chi, z)
    return {k: (chi, to_full(z, *meta[k])) for k, (chi, z) in best.items()}

def global_fit(n_jobs: int) -> dict[str, float]:
    names = free_names({})
    bounds = free_bounds(names)
    de = differential_evolution(_objective, bounds, args=(names, {}, dict(rtol=0.0001, atol=1e-06)), seed=SEED, popsize=10, maxiter=80, init='sobol', polish=False, updating='deferred', workers=n_jobs)
    order = np.argsort(de.population_energies)
    return [to_full(de.population[i], names, {}) for i in order[:6]]

def save_model(tag: str, vals: dict[str, float], fixed: dict[str, float], chi: float, extra: dict) -> Path:
    out = OUT_ROOT / tag
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in ALL_NAMES:
        lo, hi = BOUNDS.get(n, IC_BOUNDS.get(n))
        rows.append({'parameter': n, 'value': vals[n], 'lower_bound': lo, 'upper_bound': hi, 'fixed': n in fixed, 'at_bound': n not in fixed and bool(np.log(vals[n] / lo) < 0.02 * np.log(hi / lo) or np.log(hi / vals[n]) < 0.02 * np.log(hi / lo) if n in BOUNDS else vals[n] - lo < 0.001 or hi - vals[n] < 0.001), 'type': 'ode' if n in BOUNDS else 'ic'})
    pd.DataFrame(rows).to_csv(out / 'best_fit_parameters.csv', index=False)
    p = array_to_params(np.array([vals[n] for n in PARAM_NAMES]))
    ic = np.array([vals[n] for n in IC_NAMES])
    sims = simulate(p, ic, method='Radau', **LOCAL_TOL)
    traj = []
    for arm, (t, y) in sims.items():
        d = pd.DataFrame(y.T, columns=STATE_NAMES)
        d.insert(0, 't', t)
        d.insert(0, 'arm', arm)
        d['S'] = stimulus(t, p, arm)
        traj.append(d)
    pd.concat(traj).to_csv(out / 'best_fit_trajectory.csv', index=False)
    y = predict(vals)
    obs_rows = []
    for j, g in enumerate(OBS_GROUPS):
        r = {**g, 'n': int(N[j])}
        for s, st in SIG_TO_STATE.items():
            r[f'{s}_obs'], r[f'{s}_sem'], r[f'{s}_pred'] = (OBS[s][j], SEM[s][j], y[STATE_TO_IDX[st], j])
        obs_rows.append(r)
    pd.DataFrame(obs_rows).to_csv(out / 'fit_vs_observed.csv', index=False)
    r2 = r2_of(vals)
    main = sims['main'][1]
    summary = {'generated_at': f'{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}', 'chi2': chi, 'n_data_points': len(FIT_SIGS) * len(OBS_GROUPS), 'n_fit_params': len(free_names(fixed)), 'fixed': fixed, 'r2_per_signature': r2, 'mean_r2': float(np.mean(list(r2.values()))), 'params_at_bounds': [r['parameter'] for r in rows if r['at_bound']], 'trajectory_range_main_arm': {s: [float(main[i].min()), float(main[i].max())] for i, s in enumerate(STATE_NAMES)}, **extra}
    (out / 'fit_summary.json').write_text(json.dumps(summary, indent=2, default=float))
    plot(out)
    return out
CHECKPOINT = OUT_ROOT / 'reduction' / 'checkpoint.json'

def _remaining(accepted_names: list[str]) -> dict[str, dict]:
    excluded = set(accepted_names)
    for g in GROUPS:
        if excluded & g:
            excluded |= g
    return {k: v for k, v in CANDIDATES.items() if k not in excluded}

def _save_checkpoint(state: dict) -> None:
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    tmp = CHECKPOINT.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2, default=float))
    tmp.replace(CHECKPOINT)

def _fit_with_retry(models, n_perturb, seed, n_jobs):
    try:
        return fit_models(models, n_perturb, seed, n_jobs)
    except Exception as exc:
        _log(f'Parallel batch failed ({type(exc).__name__}); retrying once ...')
        return fit_models(models, n_perturb, seed, n_jobs)

def main() -> None:
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) // 2), help='parallel worker processes (default: half the logical cores)')
    ap.add_argument('--fresh', action='store_true', help='ignore any checkpoint')
    args = ap.parse_args()
    n_jobs, fresh = (args.jobs, args.fresh)
    t_start = time.perf_counter()
    _log(f'Using {n_jobs} worker processes')
    full_dir = OUT_ROOT / 'reduction' / 'full'
    if CHECKPOINT.exists() and (not fresh):
        state = json.loads(CHECKPOINT.read_text())
        _log(f"Resuming from checkpoint after round {state['round']} (accepted so far: {state['accepted_names']})")
    else:
        if (full_dir / 'fit_summary.json').exists() and (not fresh):
            full_df = pd.read_csv(full_dir / 'best_fit_parameters.csv')
            full = dict(zip(full_df.parameter, full_df.value))
            chi_full = float(json.loads((full_dir / 'fit_summary.json').read_text())['chi2'])
            _log(f'Reusing saved full-model fit: χ² = {chi_full:.3f}')
        else:
            pilot = pd.read_csv(OUT_ROOT / 'pilot' / 'best_fit_parameters.csv')
            pilot_vals = dict(zip(pilot.parameter, pilot.value))
            _log(f'Pilot fit χ² = {chi2_of(pilot_vals):.3f}')
            _log('Global search for the full model under χ² ...')
            seeds = [pilot_vals] + global_fit(n_jobs)
            chi_full, full = _fit_with_retry({'full': ({}, seeds)}, 25, SEED, n_jobs)['full']
            _log(f'Full model: χ² = {chi_full:.3f}  ({len(ALL_NAMES)} parameters)')
            save_model('reduction/full', full, {}, chi_full, {'model': 'full (chi2 fit)'})
        state = {'round': 0, 'chi_full': chi_full, 'full': full, 'current': full, 'accepted': {}, 'accepted_names': [], 'steps': [], 'stopped': False}
        _save_checkpoint(state)
    chi_full = state['chi_full']
    current = state['current']
    accepted: dict[str, float | None] = state['accepted']
    accepted_names: list[str] = state['accepted_names']
    steps = state['steps']
    rnd = state['round']
    remaining = {} if state['stopped'] else _remaining(accepted_names)
    while remaining:
        rnd += 1
        models = {}
        for name, fix in remaining.items():
            fixed = resolve_fixed({**accepted, **fix})
            warm = dict(current)
            warm.update(fixed)
            models[name] = (fixed, [warm])
        _log(f'Round {rnd}: testing {len(models)} simplifications ...')
        fits = _fit_with_retry(models, n_perturb=7, seed=SEED + rnd, n_jobs=n_jobs)
        trials = {k: (fits[k][0], fits[k][1], models[k][0]) for k in models}
        chi_full = min([chi_full] + [c for c, _, _ in trials.values()])
        for name, (chi, vals, fixed) in trials.items():
            df = len(fixed)
            d = chi - chi_full
            p = float(chi2_dist.sf(max(d, 0.0), df))
            steps.append({'round': rnd, 'candidate': name, 'chi2': chi, 'delta_chi2_vs_full': d, 'df_total': df, 'p_vs_full': p, 'mean_r2': float(np.mean(list(r2_of(vals).values())))})
            _log(f'  round {rnd}: {name:38s} χ²={chi:8.3f}  Δχ²={d:7.3f}  df={df}  p={p:.3f}')
        best_name = min(trials, key=lambda k: trials[k][0])
        chi_b, vals_b, fixed_b = trials[best_name]
        p_b = chi2_dist.sf(max(chi_b - chi_full, 0.0), len(fixed_b))
        if p_b < 0.05:
            _log(f"Round {rnd}: best candidate '{best_name}' rejected (p = {p_b:.3f}); stop.")
            _save_checkpoint({**state, 'round': rnd, 'chi_full': chi_full, 'steps': steps, 'stopped': True})
            break
        _log(f"Round {rnd}: ACCEPT '{best_name}'  (χ² = {chi_b:.3f}, p = {p_b:.3f})")
        accepted.update(CANDIDATES[best_name])
        accepted_names.append(best_name)
        for k in steps:
            if k['round'] == rnd and k['candidate'] == best_name:
                k['accepted'] = True
        current = vals_b
        remaining = _remaining(accepted_names)
        state = {**state, 'round': rnd, 'chi_full': chi_full, 'current': current, 'accepted': accepted, 'accepted_names': accepted_names, 'steps': steps}
        _save_checkpoint(state)
    out = OUT_ROOT / 'reduction'
    pd.DataFrame(steps).to_csv(out / 'reduction_steps.csv', index=False)
    fixed_final = resolve_fixed(accepted)
    chi_red = chi2_of(current)
    save_model('reduction/reduced', current, fixed_final, chi_red, {'model': 'reduced', 'accepted_simplifications': accepted_names, 'chi2_full': chi_full, 'delta_chi2': chi_red - chi_full, 'p_vs_full': float(chi2_dist.sf(max(chi_red - chi_full, 0), len(fixed_final)))})
    (out / 'reduction_summary.json').write_text(json.dumps({'chi2_full': chi_full, 'n_params_full': len(ALL_NAMES), 'chi2_reduced': chi_red, 'n_params_reduced': len(free_names(fixed_final)), 'accepted_simplifications': accepted_names, 'fixed_values': fixed_final, 'sem_floor_sd': SD_FLOOR, 'minutes': (time.perf_counter() - t_start) / 60}, indent=2, default=float))
    _log(f'Reduced model: {len(free_names(fixed_final))} parameters, χ² = {chi_red:.3f} (full {chi_full:.3f}); accepted: {accepted_names}')
    _log(f'done in {(time.perf_counter() - t_start) / 60:.1f} min → {out}')
if __name__ == '__main__':
    main()
