"""32_fracture_figures.py - Figure 8 (rose diagrams and stream-alignment check) and Figure 9 (synthesis, without the fold-normal direction).
Inputs: Fracture_data_complete_West_East.csv, fracture_vs_channel.csv (same folder or first argument).
Uses the statistics of script 19 (length-weighted axial mean, bootstrap 5,000, permutations 10,000, seed 42).
Azimuths are written N0-180E throughout.
Outputs: Fig8_fracture_rose_stream.png/.pdf, Fig9_synthesis.png/.pdf, fig8_fig9_values.csv
"""
import sys, os
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
mpl.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
B = sys.argv[1] if len(sys.argv) > 1 else '.'
NB, NP, SEED = 5000, 10000, 42
Y = {'West': 25.654, 'East': 31.178}
COL = {'West': '#3a7fb5', 'East': '#d9822b'}

def wrap(d): return ((np.asarray(d) + 90) % 180) - 90
def axial_mean(a, L):
    t = np.radians(2 * np.asarray(a)); C = (L * np.cos(t)).sum(); S = (L * np.sin(t)).sum()
    return (np.degrees(np.arctan2(S, C)) / 2) % 180, np.hypot(C, S) / L.sum()
def boot_ci(a, L):
    rng = np.random.default_rng(SEED); mu, _ = axial_mean(a, L); n = len(a)
    dev = np.array([wrap(axial_mean(a[i], L[i])[0] - mu) for i in (rng.integers(0, n, n) for _ in range(NB))])
    return mu + np.percentile(dev, 2.5), mu + np.percentile(dev, 97.5)
def rayleigh_p(a):
    t = np.radians(2 * np.asarray(a)); n = len(t); Rn = np.hypot(np.cos(t).sum(), np.sin(t).sum())
    return min(1.0, np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - Rn ** 2)) - (1 + 2 * n)))
def weighted_R_p(L, R):
    rng = np.random.default_rng(SEED); sims = []
    for _ in range(NP):
        t = np.radians(2 * rng.uniform(0, 180, len(L))); sims.append(np.hypot((L * np.cos(t)).sum(), (L * np.sin(t)).sum()) / L.sum())
    return (np.sum(np.array(sims) >= R) + 1) / (NP + 1)
def nE(az): return f"N{az % 180:.1f}°E"

fd = pd.read_csv(os.path.join(B, 'Fracture_data_complete_West_East.csv'))
fc = pd.read_csv(os.path.join(B, 'fracture_vs_channel.csv')); fc['zone'] = fc.side.str.split().str[0]
fd = fd.merge(fc[['zone', 'line_id', 'chan_az', 'dang']], left_on=['zone', 'id'], right_on=['zone', 'line_id'], how='left')
assert len(fd) == 123 and fd.dang.notna().all()
vals = []; S = {}
for z in ('West', 'East'):
    s = fd[fd.zone == z]; a = s.strike_deg.values; L = s.path_length_m.values
    mu, R = axial_mean(a, L); lo, hi = boot_ci(a, L)
    d = np.abs(wrap(a - s.chan_az.values)); rng = np.random.default_rng(SEED)
    sims = np.array([np.abs(wrap(a - rng.permutation(s.chan_az.values))) for _ in range(NP)])
    S[z] = dict(a=a, L=L, mu=mu, R=R, lo=lo, hi=hi, d=d, sims=sims, p_ray=rayleigh_p(a), p_w=weighted_R_p(L, R),
                p_stream=(np.sum(sims.mean(1) <= d.mean()) + 1) / (NP + 1))
    vals += [(z, 'n', len(a)), (z, 'axial mean', nE(mu)), (z, '95% interval', f'{nE(lo)} to {nE(hi)}'), (z, 'R', round(R, 2)),
             (z, 'Rayleigh p', round(S[z]['p_ray'], 4)), (z, 'length-weighted p', round(S[z]['p_w'], 4)),
             (z, 'mean angle to stream (expected)', f'{d.mean():.1f} ({sims.mean():.1f})'), (z, 'stream permutation p', round(S[z]['p_stream'], 4))]
cuts = []
e = fd[fd.zone == 'East']
for thr in (0, 10, 15, 20):
    s = e[e.dang > thr] if thr else e; a = s.strike_deg.values; L = s.path_length_m.values; mu, R = axial_mean(a, L)
    cuts.append(dict(cut=thr, n=len(s), mu=mu, R=R, p_ray=rayleigh_p(a), p_w=weighted_R_p(L, R)))
    vals += [('East', f'cut {thr} deg: n, mean, R, Rayleigh p, length-weighted p', f'{len(s)}, {nE(mu)}, {R:.2f}, {rayleigh_p(a):.4f}, {cuts[-1]["p_w"]:.4f}')]
pd.DataFrame(vals, columns=['zone', 'quantity', 'value']).to_csv('fig8_fig9_values.csv', index=False)

def rose(ax, z, title):
    s = S[z]; a2 = np.concatenate([s['a'] % 180, s['a'] % 180 + 180]); L2 = np.concatenate([s['L'], s['L']])
    edges = np.arange(0, 361, 10); h, _ = np.histogram(a2, edges, weights=L2); h = 100 * h / s['L'].sum()
    ax.set_theta_zero_location('N'); ax.set_theta_direction(-1)
    ax.bar(np.radians(edges[:-1] + 5), h, width=np.radians(10), color=COL[z], alpha=0.85, edgecolor='white', linewidth=0.4, zorder=2)
    rmax = 2.5 * np.ceil(h.max() / 2.5 + 0.2)
    for k in (0, 180):
        ax.fill_between(np.radians(np.linspace(s['lo'], s['hi'], 60) + k), 0, rmax, color='0.6', alpha=0.25, lw=0, zorder=1)
        ax.plot([np.radians(s['mu'] + k)] * 2, [0, rmax], color='k', lw=1.4, zorder=3)
        ax.plot([np.radians(Y[z] + k)] * 2, [0, rmax], color='k', lw=0.9, ls='--', zorder=3)
    ax.set_ylim(0, rmax); ax.set_yticks(np.arange(2.5, rmax + 0.01, 2.5)); ax.set_yticklabels([])
    ax.set_xticks(np.radians(np.arange(0, 360, 10)))
    ax.set_xticklabels([(f'{t}°' if t % 30 == 0 else '') for t in range(0, 360, 10)], fontsize=6.5)
    ax.tick_params(axis='x', pad=1)
    ax.grid(True, color='0.82', lw=0.4)
    ax.set_title(title, loc='center', fontsize=8, pad=16)
    lab = 'p < 0.001' if s['p_ray'] < 0.001 else f"p = {s['p_ray']:.3f}"
    ax.text(0.5, -0.09, f"n = {len(s['a'])}, R = {s['R']:.2f}, Rayleigh {lab}\nmean {nE(s['mu'])} (95%: {nE(s['lo'])}–{nE(s['hi'])})",
            transform=ax.transAxes, ha='center', va='top', fontsize=7)

fig = plt.figure(figsize=(6.3, 7.0))
ax_a = fig.add_axes([0.05, 0.52, 0.38, 0.38], projection='polar'); rose(ax_a, 'West', 'West zone: dispersed')
ax_b = fig.add_axes([0.57, 0.52, 0.38, 0.38], projection='polar'); rose(ax_b, 'East', 'East zone: directed')
for ax_, l in ((ax_a, 'a'), (ax_b, 'b')): ax_.text(-0.12, 1.12, l, transform=ax_.transAxes, fontsize=9, fontweight='bold')
# c: acute angle trace - nearest stream, observed vs permuted
ax_c = fig.add_axes([0.09, 0.07, 0.37, 0.28])
bins = np.arange(0, 91, 15); xc = bins[:-1] + 7.5
for k, z in enumerate(('West', 'East')):
    s = S[z]; obs = np.histogram(s['d'], bins)[0] / len(s['d']) * 100
    sim = np.array([np.histogram(r, bins)[0] for r in s['sims'][:2000]]) / len(s['d']) * 100
    off = -3.2 if z == 'West' else 3.2
    ax_c.bar(xc + off, obs, width=6.2, color=COL[z], alpha=0.85, label=f'{z}: observed')
    ax_c.errorbar(xc + off, sim.mean(0), yerr=[sim.mean(0) - np.percentile(sim, 2.5, 0), np.percentile(sim, 97.5, 0) - sim.mean(0)],
                  fmt='o', ms=2.5, mfc='white', mec='k', ecolor='k', elinewidth=0.6, capsize=1.5, label='permuted (mean, 95%)' if z == 'East' else None)
ax_c.set_xticks(bins); ax_c.set_xlim(0, 90); ax_c.set_xlabel('Acute angle between trace and nearest stream (°)'); ax_c.set_ylabel('Traces (%)')
ax_c.spines[['top', 'right']].set_visible(False)
ax_c.legend(frameon=False, fontsize=6.5, loc='upper right')
w, e_ = S['West'], S['East']
ax_c.text(0.0, 1.03, f"mean angle: West {w['d'].mean():.1f}° (chance {w['sims'].mean():.1f}°, p = {w['p_stream']:.2f}); "
          f"East {e_['d'].mean():.1f}° (chance {e_['sims'].mean():.1f}°, p < 0.001)", transform=ax_c.transAxes, fontsize=6.5, va='bottom')
ax_c.text(-0.17, 1.12, 'c', transform=ax_c.transAxes, fontsize=9, fontweight='bold')
# d: east R after removing stream-parallel traces
ax_d = fig.add_axes([0.61, 0.07, 0.35, 0.28])
xs = np.arange(len(cuts)); Rs = [c['R'] for c in cuts]
ax_d.plot(xs, Rs, '-o', color=COL['East'], ms=4, lw=1.2)
ax_d.axhline(S['West']['R'], color=COL['West'], ls='--', lw=1)
ax_d.text(3.45, S['West']['R'] - 0.012, 'West zone, all traces', color=COL['West'], fontsize=6.5, ha='right', va='top')
for x, c in zip(xs, cuts):
    pw = '< 0.001' if c['p_w'] < 0.001 else f"= {c['p_w']:.2f}"
    ax_d.text(x, c['R'] + 0.02, f"{nE(c['mu'])}\nn = {c['n']}\np {pw}", ha='center', va='bottom', fontsize=6)
ax_d.set_xticks(xs); ax_d.set_xticklabels(['all', '>10°', '>15°', '>20°'])
ax_d.set_xlabel('East traces kept (angle to stream)'); ax_d.set_ylabel('Length-weighted R'); ax_d.set_ylim(0, 0.62); ax_d.set_xlim(-0.5, 3.5)
ax_d.spines[['top', 'right']].set_visible(False)
ax_d.text(-0.2, 1.12, 'd', transform=ax_d.transAxes, fontsize=9, fontweight='bold')
fig.text(0.5, 0.43, 'Bars: % of trace length per 10° bin (axial, rings every 2.5%). Solid line: length-weighted axial mean; grey wedge: 95% bootstrap interval; dashed line: Y.',
         ha='center', fontsize=6.5)
fig.savefig('Fig8_fracture_rose_stream.png', dpi=400); fig.savefig('Fig8_fracture_rose_stream.pdf')

# Figure 9 synthesis (all azimuths N0-180E)
UB, RB = 71.9, 42.5
fig9 = plt.figure(figsize=(6.3, 3.6)); ax = fig9.add_axes([0.06, 0.09, 0.40, 0.80], projection='polar')
ax.set_theta_zero_location('N'); ax.set_theta_direction(-1); ax.set_ylim(0, 1)
def axl(az, **k):
    for o in (0, 180): ax.plot([np.radians(az + o)] * 2, [0, 0.95], **k)
def wedge(lo, hi, c, al):
    for o in (0, 180): ax.fill_between(np.radians(np.linspace(lo, hi, 60) + o), 0, 0.95, color=c, alpha=al, lw=0)
wedge(S['East']['lo'], S['East']['hi'], COL['East'], 0.22); wedge(S['West']['lo'], S['West']['hi'], COL['West'], 0.10)
items = [(Y['West'], dict(color='k', ls='--', lw=1.1), f"Y, west zone ({nE(Y['West'])})"),
         (Y['East'], dict(color='k', ls=':', lw=1.3), f"Y, east zone ({nE(Y['East'])})"),
         (UB, dict(color='0.5', lw=2), f'Crest of reference block UB (N{UB:.1f}°E)'),
         (RB, dict(color='#139a74', lw=2), f'Crest of rotated block RB (N{RB:.1f}°E)'),
         (S['East']['mu'], dict(color=COL['East'], lw=2), f"Fracture mean, east zone ({nE(S['East']['mu'])}; R = {S['East']['R']:.2f})"),
         (S['West']['mu'], dict(color=COL['West'], lw=1.2, ls=(0, (4, 2))), f"Fracture mean, west zone ({nE(S['West']['mu'])}; R = {S['West']['R']:.2f}; n.s.)")]
hs = []
for az, k, lab in items:
    axl(az, **k); hs.append(mpl.lines.Line2D([], [], label=lab, **k))
th = np.radians(np.linspace(UB, RB, 40)); ax.plot(th, [0.62] * 40, color='#139a74', lw=1)
ax.annotate('', xy=(np.radians(RB), 0.62), xytext=(np.radians(RB + 3), 0.62), arrowprops=dict(arrowstyle='-|>', color='#139a74', lw=1))
ax.text(np.radians((UB + RB) / 2), 0.70, '29°', color='#139a74', fontsize=7, ha='center')
ax.set_xticks(np.radians(np.arange(0, 360, 10))); ax.set_xticklabels([(f'{t}°' if t % 30 == 0 else '') for t in range(0, 360, 10)], fontsize=6.5)
ax.set_yticks([]); ax.grid(True, color='0.85', lw=0.4)
fig9.legend(handles=hs, loc='center left', bbox_to_anchor=(0.52, 0.60), frameon=False, fontsize=6.8)
fig9.text(0.535, 0.07, 'Shaded wedges: 95% bootstrap intervals of the\nfracture means (east and west). The west-zone mean\nis dashed: not significant (Rayleigh p = ' + f"{S['West']['p_ray']:.3f}" + ').\nArrow: counter-clockwise difference of RB relative to UB.', fontsize=6.5, va='bottom')
fig9.savefig('Fig9_synthesis.png', dpi=400); fig9.savefig('Fig9_synthesis.pdf')
print(pd.DataFrame(vals).to_string())
