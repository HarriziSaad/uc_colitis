from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
FIG_W = 174 / 25.4
OUT = Path(__file__).resolve().parents[2] / 'results_v2' / 'figures_nm'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'lines.linewidth': 1.2, 'pdf.fonttype': 42, 'ps.fonttype': 42})

def math(name: str) -> str:
    greek = {'alpha': '\\alpha', 'beta_R': '\\beta_\\mathrm{R}', 'alpha_R': '\\alpha_\\mathrm{R}', 'tau': '\\tau'}
    if name in greek:
        return f'${greek[name]}$'
    if name.startswith('y0_'):
        return f'${name[3:]}(0)$'
    if name == 'K_D':
        return '$K_\\mathrm{D}$'
    if name.startswith('k_'):
        return f'$k_\\mathrm{{{name[2:]}}}$'
    if len(name) == 1:
        return f'${name}$'
    return name

def panel(ax, letter, x=-0.14, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')

def save(fig, n: int):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'Fig{n}.eps', format='eps')
    fig.savefig(OUT / f'Fig{n}.png', dpi=600, facecolor='white')
    plt.close(fig)
    print('saved', OUT / f'Fig{n}.eps')
