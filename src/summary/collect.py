import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / 'results_v2'

def _j(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def collect() -> dict:
    N = {}
    full = _j(V2 / 'reduction/full/fit_summary.json')
    red = _j(V2 / 'reduction/reduced/fit_summary.json')
    rsum = _j(V2 / 'reduction/reduction_summary.json')
    steps = pd.read_csv(V2 / 'reduction/reduction_steps.csv')
    N['chi2_full'] = rsum['chi2_full']
    N['chi2_red'] = rsum['chi2_reduced']
    N['p_red'] = red['p_vs_full']
    N['n_full'], N['n_red'] = (rsum['n_params_full'], rsum['n_params_reduced'])
    N['n_removed'] = N['n_full'] - N['n_red']
    N['r2_full'], N['r2_red'] = (full['r2_per_signature'], red['r2_per_signature'])
    N['mean_r2_full'], N['mean_r2_red'] = (full['mean_r2'], red['mean_r2'])
    acc = steps[steps['accepted'] == True].sort_values('round')
    prev, deltas = (N['chi2_full'], [])
    for c in acc.chi2:
        deltas.append(c - prev)
        prev = c
    acc = acc.assign(step_delta=deltas)
    N['steps'] = acc
    N['max_step_delta'] = max(deltas)
    a = steps[steps.candidate.str.contains('alpha=0')].sort_values('round')
    N['alpha_hist'] = a
    N['alpha_sig_rounds'] = [int(r) for r in a[a.p_vs_full < 0.05]['round']]
    N['alpha_nonsig_rounds'] = [int(r) for r in a[a.p_vs_full >= 0.05]['round']]
    N['alpha_sig_max'] = float(a[a.p_vs_full < 0.05].delta_chi2_vs_full.max())
    for m in ('full', 'reduced'):
        d = V2 / 'profiles' / m
        s = _j(d / 'summary.json')
        ident = pd.read_csv(d / 'identifiability_summary.csv')
        N[f'prof_{m}'] = s
        N[f'ident_{m}'] = ident
        N[f'n_ident_{m}'] = int((ident.verdict == 'identifiable').sum())
        N[f'n_one_{m}'] = int((ident.verdict == 'bounded on one side only').sum())
        N[f'n_none_{m}'] = int((ident.verdict == 'not identifiable within bounds').sum())
        N[f'rci_{m}'] = (s['rci_min'], s['rci_best'], s['rci_max'])
        N[f'switch_{m}'] = s['repair_switch_max_M_over_KD']
        N[f'frac_switch_{m}'] = s['fraction_sets_where_M_reaches_KD']
        N[f'n_sets_{m}'] = s['n_acceptable_sets']
        N[f'chi2min_{m}'] = s['chi2_min']
        env = pd.read_csv(d / 'prediction_envelope.csv')
        e = env[(env.arm == 'main') & (env.state == 'E')]
        between = e[(e.t > 0.5) & (e.t < 6.5)]
        at = e[e.t.round(2).isin([0.0, 7.0, 21.0, 42.0, 63.0])]
        N[f'envE_{m}'] = {'between_lo': between.lo.min(), 'between_hi': between.hi.max(), 'max_width_between': (between.hi - between.lo).max(), 'max_width_at_samples': (at.hi - at.lo).max()}
        main = env[env.arm == 'main']
        samp = main[main.t.round(2).isin([0.0, 7.0, 21.0, 42.0, 63.0])]
        N[f'env_{m}'] = {'width_at_samples_EID': float(max(((g.hi - g.lo).max() for st, g in samp.groupby('state') if st in ('E', 'I', 'D')))), 'max_width_D': float((main[main.state == 'D'].hi - main[main.state == 'D'].lo).max()), 'R63': (float(main[main.state == 'R'].lo.iloc[-1]), float(main[main.state == 'R'].hi.iloc[-1]))}
    sem_e = None
    for m in ('full', 'reduced'):
        d = V2 / 'sensitivity' / m
        N[f'sens_{m}'] = {o: pd.read_csv(d / f'sensitivity_{o}.csv') for o in ('RCI', 'E_final', 'D_max')}
    h = _j(V2 / 'holdout/holdout_summary.json')['results']
    N['hold'] = h
    clin = _j(ROOT / 'results/json/clinical_rri_summary.json')['results']
    N['clin'] = clin
    obs = pd.read_csv(V2 / 'reduction/reduced/fit_vs_observed.csv')
    N['obs'] = obs
    N['elas'] = _j(V2 / 'theory/elasticity.json')
    return N

def fmt(x, d=2):
    if round(float(x), d) == 0:
        x = 0.0
    return f'{x:.{d}f}'.replace('-', '−')

def pfmt(p):
    return 'p < 0.001' if p < 0.001 else f'p = {p:.3f}' if p < 0.01 else f'p = {p:.2f}'
