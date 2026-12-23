import json
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist
from src.figures_nm.style import FIG_W, OUT, math, panel, save
ROOT = OUT.parent
ARM_C = {'main': '#1f5f9e', 'no3rd': '#a04e00'}
ARM_M = {'main': 'o', 'no3rd': 's'}
ARM_L = {'main': '3 DSS cycles', 'no3rd': '2 cycles + 3 weeks recovery'}
DSS = [(0, 7), (21, 28), (42, 49)]
SIG = {'E': ('epithelial', 'Epithelial integrity'), 'I': ('nfkb', 'NF-κB inflammation'), 'D': ('damage', 'Tissue damage'), 'P': ('repair', 'Repair transcripts')}

def shade(ax):
    for a, b in DSS:
        ax.axvspan(a, b, color='0.9', lw=0, zorder=0)

def data_points(ax, obs, sig, arm, ms=4):
    o = obs[obs.arm == arm]
    ax.errorbar(o.day, o[f'{sig}_obs'], yerr=o[f'{sig}_sem'], fmt=ARM_M[arm], ms=ms, capsize=2, elinewidth=0.8, color=ARM_C[arm], mec='white', mew=0.5, zorder=5)

def fig2():
    red = ROOT / 'reduction' / 'reduced'
    full = ROOT / 'reduction' / 'full'
    tr = pd.read_csv(red / 'best_fit_trajectory.csv')
    tf = pd.read_csv(full / 'best_fit_trajectory.csv')
    obs = pd.read_csv(red / 'fit_vs_observed.csv')
    sr = json.loads((red / 'fit_summary.json').read_text())
    sf = json.loads((full / 'fit_summary.json').read_text())
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 4.9), sharex=True)
    for k, (ax, (st, (sig, title))) in enumerate(zip(axes.flat, SIG.items())):
        shade(ax)
        for arm in ('main', 'no3rd'):
            for df, ls, lw in ((tf, (0, (3, 2)), 0.9), (tr, '-', 1.5)):
                d = df[(df.arm == arm) & (df.t >= (42 if arm == 'no3rd' else 0))]
                ax.plot(d.t, d[st], color=ARM_C[arm], ls=ls, lw=lw, ms=4, marker='x' if arm == 'no3rd' and lw > 1 else None, markevery=max(len(d) // 7, 1))
            data_points(ax, obs, sig, arm)
        ax.set_ylabel(f'{title}, ${st}$')
        top = st == 'P'
        ax.text(0.98, 0.96 if top else 0.04, f"$R^2$ reduced {sr['r2_per_signature'][sig]:.2f}\n$R^2$ full {sf['r2_per_signature'][sig]:.2f}", transform=ax.transAxes, ha='right', va='top' if top else 'bottom')
        ax.set_ylim(-0.05, 1.05)
        panel(ax, 'abcd'[k])
    for ax in axes[1]:
        ax.set_xlabel('Day')
    h = [plt.Line2D([], [], color=ARM_C['main'], marker='o', lw=1.5, label=ARM_L['main']), plt.Line2D([], [], color=ARM_C['no3rd'], marker='s', lw=1.5, label=ARM_L['no3rd']), plt.Rectangle((0, 0), 1, 1, color='0.9', label='DSS in drinking water'), plt.Line2D([], [], color='0.3', lw=1.5, label=f"Reduced model ({sr['n_fit_params']} parameters)"), plt.Line2D([], [], color='0.3', lw=0.9, ls=(0, (3, 2)), label=f"Full model ({sf['n_fit_params']} parameters)")]
    fig.legend(handles=h, loc='lower center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=1.2)
    save(fig, 2)

def fig3():
    steps = pd.read_csv(ROOT / 'reduction' / 'reduction_steps.csv')
    summ = json.loads((ROOT / 'reduction' / 'reduction_summary.json').read_text())
    acc = steps[steps['accepted'] == True].sort_values('round')
    chi_full = summ['chi2_full']
    n_full = summ['n_params_full']
    short = {'no I→E injury (k_inflam=0)': '$k_\\mathrm{inflam}=0$', 'Hill h=4 (upper limit)': '$h=4$', 'ICs fixed at control means': '4 initial values fixed', 'fast repair activation (k_r=10)': '$k_\\mathrm{r}$ fast', 'no I brake on repair (alpha_R=0)': '$\\alpha_\\mathrm{R}=0$', 'fast restitution (k_epi=10)': '$k_\\mathrm{epi}$ fast', 'no R→I suppression (beta_R=0)': '$\\beta_\\mathrm{R}=0$', 'R does not decay (k_d=0)': '$k_\\mathrm{d}=0$', 'fast M filter (tau=0.5)': '$\\tau$ fast', 'no D→I feedback (alpha=0)': '$\\alpha=0$'}
    npar = [n_full] + list(n_full - acc.df_total)
    chis = [chi_full] + list(acc.chi2)
    labels = ['Full model'] + [short.get(c, c) for c in acc.candidate]
    fig, ax = plt.subplots(figsize=(FIG_W, 3.3))
    df = np.arange(1, n_full - min(npar) + 1)
    ax.plot(n_full - df, chi_full + chi2_dist.ppf(0.95, df), ls='--', color='#a04e00', lw=1.1, label='95% limit of the likelihood-ratio test against the full model')
    ax.axhline(chi_full, color='0.6', lw=0.7, ls=':')
    ax.plot(npar, chis, 'o-', color='#1f5f9e', lw=1.4, ms=4, label='Accepted reduction step')
    for k, (x, y, l) in enumerate(zip(npar, chis, labels)):
        if k == 0:
            ax.annotate(l, (x, y), textcoords='offset points', xytext=(0, -12), ha='center')
        else:
            ax.annotate(l, (x, y), textcoords='offset points', xytext=(0, 8), ha='left', rotation=40)
    ax.set_xlabel('Free parameters')
    ax.set_ylabel('$\\chi^2$ (24 data points)')
    ax.set_xlim(n_full + 0.8, min(npar) - 1.2)
    ax.set_ylim(0, max(chis) + 13)
    ax.set_xticks(range(min(npar), n_full + 1, 2))
    ax.legend(loc='upper left', frameon=False)
    fig.tight_layout()
    save(fig, 3)

def fig4():
    prof = ROOT / 'profiles'
    sums = {m: pd.read_csv(prof / m / 'identifiability_summary.csv') for m in ('full', 'reduced')}
    fig = plt.figure(figsize=(FIG_W, 4.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.6, 1.0], wspace=0.12)
    vcol = {'identifiable': '#1f5f9e', 'bounded on one side only': '#8fb3d9', 'not identifiable within bounds': '#d9d9d9'}
    vlab = {'identifiable': 'Identifiable', 'bounded on one side only': 'Bounded on one side only', 'not identifiable within bounds': 'Not identifiable within bounds'}
    for k, m in enumerate(('full', 'reduced')):
        ax = fig.add_subplot(gs[0, k])
        s_ = sums[m].copy()
        s_['maxd'] = s_[['max_dchi2_lower', 'max_dchi2_upper']].min(axis=1)
        s_ = s_.sort_values('maxd', ascending=False)
        x = np.arange(len(s_))
        ax.bar(x + 0.0, np.minimum(s_.max_dchi2_lower, 12), width=0.4, align='edge', color=[vcol[v] for v in s_.verdict], ec='0.35', lw=0.4)
        ax.bar(x - 0.4, np.minimum(s_.max_dchi2_upper, 12), width=0.4, align='edge', color=[vcol[v] for v in s_.verdict], ec='0.35', lw=0.4, hatch='////')
        ax.axhline(3.84, ls='--', color='#a04e00', lw=0.9)
        ax.set_xticks(x, [math(q) for q in s_.parameter], rotation=90)
        ax.set_xlim(-0.7, len(s_) - 0.3)
        ax.set_ylim(0, 12.5)
        if k == 0:
            ax.set_ylabel('Maximum $\\Delta\\chi^2$ (capped at 12)')
        else:
            ax.set_yticklabels([])
        panel(ax, 'ab'[k], x=-0.09 if k == 0 else -0.1)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec='0.35', lw=0.4, label=vlab[v]) for v, c in vcol.items()]
    handles += [plt.Rectangle((0, 0), 1, 1, fc='white', ec='0.35', lw=0.4, hatch='////', label='Upper side (hatched)')]
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.0)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.84, bottom=0.2)
    save(fig, 4)

def fig5():
    prof = ROOT / 'profiles'
    env = pd.read_csv(prof / 'reduced' / 'prediction_envelope.csv')
    obs = pd.read_csv(ROOT / 'reduction' / 'reduced' / 'fit_vs_observed.csv')
    names = {'E': 'Epithelial integrity', 'I': 'NF-κB inflammation', 'D': 'Tissue damage', 'R': 'Repair capacity (latent)'}
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 4.8), sharex=True)
    for k, (ax, st) in enumerate(zip(axes.flat, ['E', 'I', 'D', 'R'])):
        shade(ax)
        for arm in ('main', 'no3rd'):
            e = env[(env.arm == arm) & (env.state == st) & (env.t >= (42 if arm == 'no3rd' else 0))]
            if arm == 'main':
                ax.fill_between(e.t, e.lo, e.hi, facecolor='#c3d5ea', lw=0, zorder=1)
            else:
                ax.fill_between(e.t, e.lo, e.hi, facecolor='none', edgecolor=ARM_C[arm], hatch='////', lw=0.3, zorder=2)
            ax.plot(e.t, e.best, color=ARM_C[arm], lw=1.2, zorder=3, ms=4, marker='x' if arm == 'no3rd' else None, markevery=max(len(e) // 6, 1))
            if st in SIG:
                data_points(ax, obs, SIG[st][0], arm, ms=4)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel(f'{names[st]}, ${st}$')
        ax.set_xticks([0, 21, 42, 63])
        panel(ax, 'abcd'[k])
    for ax in axes[1]:
        ax.set_xlabel('Day')
    h = [plt.Line2D([], [], color=ARM_C['main'], marker='o', lw=1.5, label=ARM_L['main']), plt.Line2D([], [], color=ARM_C['no3rd'], marker='s', lw=1.5, label=ARM_L['no3rd']), plt.Rectangle((0, 0), 1, 1, color='0.9', label='DSS in drinking water')]
    fig.legend(handles=h, loc='lower center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=1.2)
    save(fig, 5)

def fig6():
    sens = ROOT / 'sensitivity'
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.9))
    for k, (ax, m) in enumerate(zip(axes, ('full', 'reduced'))):
        d = pd.read_csv(sens / m / 'sensitivity_RCI.csv').head(8).iloc[::-1]
        y = np.arange(len(d))
        bars = ax.barh(y, d.ST, color=['#e8b27a' if p == 'K_D' else '#8fb3d9' for p in d.parameter], ec='0.2', lw=0.5, label='Total order $S_\\mathrm{T}$')
        for b_, p_ in zip(bars, d.parameter):
            if p_ == 'K_D':
                b_.set_hatch('////')
        ax.plot(d.S1.clip(lower=0), y, 'o', color='black', ms=3, label='First order $S_1$')
        ax.set_yticks(y, [math(p) for p in d.parameter])
        ax.set_xlabel('Sobol index (resolution index)')
        ax.set_xlim(0, 1.0)
        panel(ax, 'ab'[k], x=-0.3)
    axes[0].legend(frameon=False, loc='lower right', handlelength=1.0)
    fig.tight_layout(w_pad=1.5)
    save(fig, 6)

def fig7():
    el = json.loads((ROOT / 'theory' / 'elasticity.json').read_text())
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(FIG_W * 0.62, 4.0), sharex=True, gridspec_kw={'height_ratios': [4, 1.15], 'hspace': 0.08})
    x = np.logspace(-1.3, 1.9, 400)
    hh = 4.0
    ax.plot(x, x ** hh / (1 + x ** hh), color='black', lw=1.4, label='Hill switch, $h=4$')
    cols = {'reduced': '#1f5f9e', 'full': '#a04e00'}
    labels = {'reduced': 'Reduced model', 'full': 'Full model'}
    for m, dy in (('reduced', 0.14), ('full', -0.1)):
        xp = el[m]['peak_M_over_KD']
        Hp = xp ** hh / (1 + xp ** hh)
        ax.plot(xp, Hp, 'o' if m == 'reduced' else 's', color=cols[m], ms=4.5, zorder=6)
        ax.annotate(f'$\\partial\\ln H/\\partial\\ln K_\\mathrm{{D}}={-hh * (1 - Hp):.2f}$', (xp, Hp), xytext=(10, 0) if m == 'full' else (0.058, 0.62), textcoords='offset points' if m == 'full' else 'data', color=cols[m], va='center', ha='left', arrowprops=None if m == 'full' else dict(arrowstyle='-', color=cols[m], lw=0.6, relpos=(0.2, 0.0)))
    ax.axvline(1, ls='--', color='0.45', lw=0.9)
    bx.axvline(1, ls='--', color='0.45', lw=0.9)
    ax.text(1.12, 0.97, '$M = K_\\mathrm{D}$', color='0.3', va='top')
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel('Repair activation $H(M)$')
    ax.legend(frameon=False, loc='center right', fontsize=8)
    for k, m in enumerate(('full', 'reduced')):
        s_ = json.loads((ROOT / 'profiles' / m / 'summary.json').read_text())['repair_switch_max_M_over_KD']
        bx.plot([s_['min'], s_['max']], [k, k], color=cols[m], lw=5, solid_capstyle='butt')
        bx.plot(s_['best'], k, 's' if m == 'full' else 'o', color='white', mec=cols[m], ms=4, zorder=5)
    bx.set_yticks([0, 1], ['Full', 'Reduced'])
    bx.set_ylim(-0.7, 1.7)
    bx.set_xscale('log')
    bx.set_xlim(10 ** (-1.3), 10 ** 1.9)
    bx.set_xlabel('Peak repair signal / $K_\\mathrm{D}$ ($M/K_\\mathrm{D}$)')
    bx.spines['left'].set_visible(True)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.98, bottom=0.17)
    save(fig, 7)
if __name__ == '__main__':
    which = sys.argv[1:] or ['fig2', 'fig3', 'fig4', 'fig5', 'fig6', 'fig7']
    for w in which:
        globals()[w]()
