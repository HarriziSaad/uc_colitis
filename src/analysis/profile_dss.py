from __future__ import annotations
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import src.model.reduce_dss as R
from src.model.ode import STATE_NAMES
from src.model.ode_dss import ARMS, PARAM_NAMES, array_to_params, simulate
THRESH = 3.84
STOP_AT = 2.5 * THRESH
OUT = R.OUT_ROOT / 'profiles'
T_GRID = np.linspace(0.0, 63.0, 253)
W_D, EPS = (0.5, 0.1)
trapz = getattr(np, 'trapezoid', None) or np.trapz

def _log(msg: str) -> None:
    print(f'[{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}] {msg}', flush=True)

def load_model(model: str) -> tuple[dict[str, float], dict[str, float]]:
    base = R.OUT_ROOT / 'reduction' / ('full' if model == 'full' else 'reduced')
    df = pd.read_csv(base / 'best_fit_parameters.csv')
    vals = dict(zip(df.parameter, df.value.astype(float)))
    fixed = {} if model == 'full' else {k: float(v) for k, v in json.loads((R.OUT_ROOT / 'reduction' / 'reduction_summary.json').read_text())['fixed_values'].items()}
    return (vals, fixed)

def grid(name: str, start: float, direction: int, n: int) -> np.ndarray:
    lo, hi = R.BOUNDS.get(name, R.IC_BOUNDS.get(name))
    end = hi if direction > 0 else lo
    if abs(end - start) <= 1e-09 * max(abs(end), 1e-09):
        return np.empty(0)
    if name in R.BOUNDS:
        g = np.exp(np.linspace(np.log(start), np.log(end), n + 1)[1:])
    else:
        g = np.linspace(start, end, n + 1)[1:]
    return g

def fit_point(name: str, g: float, prev: dict[str, float], opt: dict[str, float], fixed: dict[str, float]) -> tuple[float, dict[str, float] | None]:
    fx = {**fixed, name: float(g)}
    names = R.free_names(fx)
    bounds = R.free_bounds(names)
    best = (np.inf, None)
    for warm in (prev, opt):
        w = dict(warm)
        w.update(fx)
        _, chi, z = R._local('p', R.to_free(w, names), names, fx, bounds)
        if chi < best[0]:
            best = (chi, R.to_full(z, names, fx))
    return best

def walk(name: str, direction: int, opt: dict[str, float], fixed: dict[str, float], chi_opt: float, n: int) -> list[dict]:
    rows, prev = ([], dict(opt))
    for g in grid(name, opt[name], direction, n):
        chi, vals = fit_point(name, g, prev, opt, fixed)
        rows.append({'parameter': name, 'direction': direction, 'value': float(g), 'chi2': chi, 'values': json.dumps(vals)})
        if np.isfinite(chi):
            prev = vals
        if chi - chi_opt > STOP_AT:
            break
    return rows

def classify(prof: pd.DataFrame, name: str, opt_val: float, chi_min: float) -> dict:
    out = {'parameter': name, 'best': opt_val}
    for side, d in (('lower', -1), ('upper', 1)):
        s = prof[(prof.parameter == name) & (prof.direction == d)].sort_values('value', ascending=d > 0)
        dchi = (s.chi2 - chi_min).to_numpy()
        v = s.value.to_numpy()
        hit = np.where(dchi > THRESH)[0]
        if hit.size:
            k = hit[0]
            v0, d0 = (opt_val, 0.0) if k == 0 else (v[k - 1], dchi[k - 1])
            frac = (THRESH - d0) / max(dchi[k] - d0, 1e-12)
            if name in R.BOUNDS:
                ci = float(np.exp(np.log(v0) + frac * (np.log(v[k]) - np.log(v0))))
            else:
                ci = float(v0 + frac * (v[k] - v0))
            out[f'ci_{side}'], out[f'{side}_bounded'] = (ci, True)
        else:
            out[f'ci_{side}'] = float(v[-1]) if v.size else opt_val
            out[f'{side}_bounded'] = False
        out[f'max_dchi2_{side}'] = float(dchi.max()) if dchi.size else 0.0
    nb = out['lower_bounded'] + out['upper_bounded']
    out['verdict'] = {2: 'identifiable', 1: 'bounded on one side only', 0: 'not identifiable within bounds'}[nb]
    return out

def rci_and_traj(vals: dict[str, float]) -> tuple[float, float, dict]:
    p = array_to_params(np.array([vals[n] for n in PARAM_NAMES]))
    ic = np.array([vals[n] for n in R.IC_NAMES])
    sims = simulate(p, ic, t_eval=T_GRID, method='LSODA', rtol=1e-06, atol=1e-08)
    t, y = sims['main']
    E, I, D, M, Rr, P = y
    rci = float(trapz(Rr, t) / (trapz(I, t) + W_D * trapz(D, t) + EPS))
    switch = float(M.max() / vals['K_D'])
    return (rci, switch, sims)

def envelope(model: str, prof: pd.DataFrame, opt: dict, chi_min: float, out: Path) -> dict:
    ok = prof[prof.chi2 - chi_min <= THRESH]
    sets = [opt] + [json.loads(v) for v in ok['values']]
    rcis, switches, trajs = ([], [], {arm: [] for arm in ARMS})
    for vals in sets:
        try:
            rci, sw, sims = rci_and_traj(vals)
        except Exception:
            continue
        rcis.append(rci)
        switches.append(sw)
        for arm in ARMS:
            trajs[arm].append(sims[arm][1])
    rows = []
    for arm in ARMS:
        Y = np.stack(trajs[arm])
        for i, s in enumerate(STATE_NAMES):
            for j, tt in enumerate(T_GRID):
                rows.append({'arm': arm, 'state': s, 't': tt, 'lo': Y[:, i, j].min(), 'hi': Y[:, i, j].max(), 'best': Y[0, i, j]})
    pd.DataFrame(rows).to_csv(out / 'prediction_envelope.csv', index=False)
    rcis, switches = (np.array(rcis), np.array(switches))
    return {'n_acceptable_sets': int(len(rcis)), 'rci_best': float(rcis[0]), 'rci_min': float(rcis.min()), 'rci_max': float(rcis.max()), 'repair_switch_max_M_over_KD': {'best': float(switches[0]), 'min': float(switches.min()), 'max': float(switches.max())}, 'fraction_sets_where_M_reaches_KD': float(np.mean(switches >= 1.0))}

def plots(model: str, prof: pd.DataFrame, summ: pd.DataFrame, chi_min: float, out: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(summ.parameter)
    ncol = 4
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.5 * nrow), squeeze=False)
    for ax, (_, r) in zip(axes.flat, summ.iterrows()):
        s = prof[prof.parameter == r.parameter]
        pts = pd.concat([s[['value', 'chi2']], pd.DataFrame({'value': [r.best], 'chi2': [chi_min]})]).sort_values('value')
        ax.plot(pts.value, pts.chi2 - chi_min, 'o-', ms=3, color='#1f5f9e')
        ax.axhline(THRESH, ls='--', color='#c46a12', lw=1)
        if r.parameter in R.BOUNDS:
            ax.set_xscale('log')
        ax.set_ylim(-0.3, max(STOP_AT, THRESH * 1.5))
        ax.set_title(f"{r.parameter}  ({r.verdict.split(' within')[0]})", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(names):]:
        ax.axis('off')
    fig.suptitle(f'Profile likelihood — {model} model (Δχ² vs parameter; dashed = 95 %)', fontsize=10)
    fig.tight_layout()
    fig.savefig(out / 'profiles.png', dpi=150)
    plt.close(fig)
    env = pd.read_csv(out / 'prediction_envelope.csv')
    obs = pd.read_csv(R.OUT_ROOT / 'reduction' / ('full' if model == 'full' else 'reduced') / 'fit_vs_observed.csv')
    sig = {'E': 'epithelial', 'I': 'nfkb', 'D': 'damage', 'P': 'repair'}
    colors = {'main': '#1f5f9e', 'no3rd': '#c46a12'}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    for ax, st in zip(axes.flat, ['E', 'I', 'D', 'P', 'M', 'R']):
        for arm in ARMS:
            e = env[(env.arm == arm) & (env.state == st)]
            if arm == 'no3rd':
                e = e[e.t >= 42]
            ax.fill_between(e.t, e.lo, e.hi, color=colors[arm], alpha=0.25, lw=0)
            ax.plot(e.t, e.best, color=colors[arm], lw=1.4)
            if st in sig:
                o = obs[obs.arm == arm]
                ax.errorbar(o.day, o[f'{sig[st]}_obs'], yerr=o[f'{sig[st]}_sem'], fmt='o', color=colors[arm], ms=4, capsize=2)
        for a, b in ARMS['main']:
            ax.axvspan(a, b, color='0.88', lw=0, zorder=0)
        ax.set_title(st + ('' if st in sig else ' (latent)'), fontsize=10)
        ax.set_ylim(-0.05, 1.05)
    fig.suptitle(f'Prediction envelope — {model} model: every parameter set with Δχ² ≤ 3.84 (blue = 3 cycles, orange = 2 cycles + recovery; grey = DSS)', fontsize=10)
    fig.tight_layout()
    fig.savefig(out / 'prediction_envelope.png', dpi=150)
    plt.close(fig)

def run(model: str, n_jobs: int, n_points: int) -> None:
    out = OUT / model
    out.mkdir(parents=True, exist_ok=True)
    opt, fixed = load_model(model)
    names = R.free_names(fixed)
    chi_opt = R.chi2_of(opt)
    _log(f'[{model}] {len(names)} free parameters, χ² at optimum = {chi_opt:.3f}; {2 * len(names)} profile walks × ≤{n_points} points on {n_jobs} workers')
    t0 = time.perf_counter()
    wdir = out / 'walks'
    wdir.mkdir(exist_ok=True)
    wfile = lambda n, d: wdir / f"{R.ALL_NAMES.index(n):02d}_{n}_{('up' if d > 0 else 'down')}.csv"
    cols = ['parameter', 'direction', 'value', 'chi2', 'values']
    tasks = [(n, d) for n in names for d in (-1, 1)]
    queue = [(n, d) for n, d in tasks if not wfile(n, d).exists()]
    n_todo = len(queue)
    _log(f'[{model}] {len(tasks) - n_todo} walks already done, {n_todo} to run')
    state, pending, n_done = ({}, {}, 0)

    def finish(key):
        nonlocal n_done
        n_done += 1
        pd.DataFrame(state.pop(key)['rows'], columns=cols).to_csv(wfile(*key), index=False)
        _log(f"[{model}] walk {n_done}/{n_todo} done: {key[0]} {('up' if key[1] > 0 else 'down')} ({(time.perf_counter() - t0) / 60:.1f} min)")
    with ProcessPoolExecutor(max_workers=n_jobs, max_tasks_per_child=1) as ex:

        def submit(key):
            s = state[key]
            pending[ex.submit(fit_point, key[0], s['grid'][s['i']], s['prev'], opt, fixed)] = key

        def activate():
            while queue and len(state) < n_jobs:
                key = queue.pop(0)
                state[key] = {'grid': list(grid(key[0], opt[key[0]], key[1], n_points)), 'i': 0, 'prev': dict(opt), 'rows': []}
                if state[key]['grid']:
                    submit(key)
                else:
                    finish(key)
        activate()
        while pending:
            done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for fut in done:
                key = pending.pop(fut)
                s = state[key]
                chi, vals = fut.result()
                s['rows'].append({'parameter': key[0], 'direction': key[1], 'value': float(s['grid'][s['i']]), 'chi2': chi, 'values': json.dumps(vals)})
                if np.isfinite(chi):
                    s['prev'] = vals
                s['i'] += 1
                if chi - chi_opt > STOP_AT or s['i'] >= len(s['grid']):
                    finish(key)
                else:
                    submit(key)
            activate()
    prof = pd.concat([pd.read_csv(wfile(n, d)) for n, d in tasks], ignore_index=True)
    prof.to_csv(out / 'profiles.csv', index=False)
    chi_min = min(chi_opt, float(prof.chi2.min()))
    if chi_min < chi_opt - 0.001:
        _log(f'[{model}] profiles found a better optimum: χ² {chi_opt:.3f} → {chi_min:.3f}')
    summ = pd.DataFrame([classify(prof, n, opt[n], chi_min) for n in names])
    summ.to_csv(out / 'identifiability_summary.csv', index=False)
    env = envelope(model, prof, opt, chi_min, out)
    summary = {'generated_at': f'{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}', 'model': model, 'n_free': len(names), 'chi2_opt': chi_opt, 'chi2_min': chi_min, 'threshold': THRESH, 'noise': 'SEM = max(SD, 0.05)/sqrt(5)', 'counts': summ.verdict.value_counts().to_dict(), 'verdicts': dict(zip(summ.parameter, summ.verdict)), **env, 'minutes': (time.perf_counter() - t0) / 60}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    plots(model, prof, summ, chi_min, out)
    _log(f"[{model}] done in {summary['minutes']:.1f} min: {summary['counts']}; RCI range {env['rci_min']:.3f}–{env['rci_max']:.3f}; M reaches K_D in {100 * env['fraction_sets_where_M_reaches_KD']:.0f}% of sets")

def main() -> None:
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['full', 'reduced', 'both'], default='both')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument('--points', type=int, default=10)
    a = ap.parse_args()
    for m in ['reduced', 'full'] if a.model == 'both' else [a.model]:
        run(m, a.jobs, a.points)
if __name__ == '__main__':
    main()
