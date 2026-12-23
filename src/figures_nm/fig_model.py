import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from src.figures_nm.style import FIG_W, math, save
OBS, LAT, STIM = ('#2f6db5', 'white', '#1b2a41')
KEEP, DROP, DROP_TXT = ('#111111', '#8c8c8c', '#5f5f5f')
NODES = {'S': (5.0, 6.35, 'DSS exposure $S(t)$\n(days 0–7, 21–28, 42–49)', 'stim'), 'I': (7.6, 4.55, 'NF-κB inflammation  $I$', 'obs'), 'D': (7.6, 2.55, 'Tissue damage  $D$', 'obs'), 'E': (7.6, 0.55, 'Epithelial integrity  $E$', 'obs'), 'M': (3.0, 2.55, 'Repair signal  $M$\n(latent)', 'lat'), 'R': (3.0, 0.55, 'Repair capacity  $R$\n(latent)', 'lat'), 'P': (1.4, 4.55, 'Repair transcripts  $P$\n(readout only)', 'obs')}
W, H = (2.5, 0.78)

def box(ax, name):
    x, y, label, kind = NODES[name]
    face = {'obs': OBS, 'lat': LAT, 'stim': STIM}[kind]
    p = FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle='round,pad=0.02,rounding_size=0.08', fc=face, ec=OBS if kind == 'lat' else face, lw=1.4, ls='--' if kind == 'lat' else '-', zorder=3)
    ax.add_patch(p)
    ax.text(x, y, label, ha='center', va='center', fontsize=8, zorder=4, color=OBS if kind == 'lat' else 'white', fontweight='bold' if kind != 'lat' else None)

def edge(ax, a, b, label, kept=True, inhibit=False, rad=0.0, side=(0, 0), dst=(0, 0), lpos=0.5, loff=(0, 0)):
    xa, ya = NODES[a][:2]
    xb, yb = NODES[b][:2]
    xa += side[0]
    ya += side[1]
    xb += dst[0]
    yb += dst[1]
    style = '-[,widthB=4,lengthB=0.0' if inhibit else '-|>,head_length=6,head_width=3.5'
    arr = FancyArrowPatch((xa, ya), (xb, yb), arrowstyle=style, mutation_scale=1.6 if inhibit else 1.4, connectionstyle=f'arc3,rad={rad}', color=KEEP if kept else DROP, lw=1.6 if kept else 1.2, ls='-' if kept else (0, (4, 3)), zorder=2, shrinkA=2, shrinkB=2)
    ax.add_patch(arr)
    mx = xa + lpos * (xb - xa) + loff[0]
    my = ya + lpos * (yb - ya) + loff[1]
    ax.text(mx, my, label, fontsize=8, ha='center', va='center', zorder=5, color=KEEP if kept else DROP, style='normal' if kept else 'italic', bbox=dict(fc='white', ec='none', pad=0.6))

def main():
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_W * 0.72))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0.0, 7.0)
    ax.axis('off')

    def pt(n, fx, fy):
        x, y = NODES[n][:2]
        return (x + fx * W / 2, y + fy * H / 2)

    def E_(a, b, label, kept=True, inhibit=False, rad=0.0, lpos=0.5, loff=(0, 0)):
        style = '-[,widthB=5,lengthB=0.0' if inhibit else '-|>,head_length=6,head_width=3.5'
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=1.6 if inhibit else 1.4, connectionstyle=f'arc3,rad={rad}', color=KEEP if kept else DROP, lw=1.6 if kept else 1.3, ls='-' if kept else (0, (4, 3)), zorder=2, shrinkA=2, shrinkB=2))
        mx = a[0] + lpos * (b[0] - a[0]) + loff[0]
        my = a[1] + lpos * (b[1] - a[1]) + loff[1]
        ax.text(mx, my, label, fontsize=8, ha='center', va='center', zorder=5, color=KEEP if kept else DROP_TXT, bbox=dict(fc='white', ec='none', pad=0.6))
    E_(pt('S', 0.6, -1), pt('I', 0, 1), math('k_nfkb'), loff=(0.4, 0.05))
    E_(pt('S', -0.6, -1), pt('P', 0, 1), math('k_P'), loff=(-0.35, 0.05))
    E_(pt('I', -0.35, -1), pt('D', -0.35, 1), math('k_damage'), loff=(-0.5, 0))
    E_(pt('D', 0.35, 1), pt('I', 0.35, -1), '$\\alpha$ ($D$→$I$ feedback)', kept=False, loff=(0.95, 0))
    E_(pt('D', -1, 0.3), pt('M', 1, 0.3), '$1/\\tau$ (fast)', loff=(0, 0.2))
    E_(pt('M', 0, -1), pt('R', 0, 1), 'Hill($M$; $K_\\mathrm{D}$, $h$)', loff=(-0.8, 0))
    E_(pt('D', 0, -1), pt('E', 0, 1), math('k_damage'), inhibit=True, loff=(0.45, 0))
    E_(pt('R', 1, -0.4), pt('E', -1, -0.4), math('k_epi') + ' (fast)', loff=(0, -0.22))
    E_(pt('R', 1, 0.2), pt('D', -0.75, -1), math('k_repair'), inhibit=True, rad=0.12, lpos=0.42, loff=(0.3, -0.12))
    E_(pt('R', 0.82, 1), pt('I', -0.95, -1), math('beta_R'), kept=False, inhibit=True, lpos=0.7, loff=(-0.3, 0.0))
    E_(pt('I', -0.7, -1), pt('R', 1, 0.75), math('alpha_R'), kept=False, inhibit=True, lpos=0.29, loff=(0.3, 0.0))
    E_(pt('I', 1, 0), pt('E', 1, 0.2), math('k_inflam') + ' ($I \\dashv E$)', kept=False, inhibit=True, rad=-0.45, lpos=0.5, loff=(1.0, 0))
    for n in NODES:
        box(ax, n)
    lx, ly = (0.15, 6.55)
    ax.plot([lx, lx + 0.5], [ly, ly], color=KEEP, lw=1.6)
    ax.text(lx + 0.6, ly, 'Kept in the reduced model', va='center', fontsize=8)
    ax.plot([lx, lx + 0.5], [ly - 0.32, ly - 0.32], color=DROP, lw=1.2, ls=(0, (4, 3)))
    ax.text(lx + 0.6, ly - 0.32, 'Not required by the data (removed)', va='center', fontsize=8, color=DROP_TXT)
    ax.text(lx, ly - 0.64, '$\\rightarrow$ activation   $\\dashv$ inhibition / clearance', va='center', fontsize=8)
    fig.tight_layout(pad=0.2)
    save(fig, 1)
if __name__ == '__main__':
    main()
