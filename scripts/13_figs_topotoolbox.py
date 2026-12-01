
"""13_figs_topotoolbox.py - Figures for the manuscript from the TopoToolbox runs (10, 11).
Swath: transverse_swath profiles; ksn: all A>=1 km2 nodes, StreamObject.ksn averaged over 500 m (script 14b)."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import figstyle as FS
FS.style(); plt = FS.plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, 'outputs')
KDIR = '14b_ksn_pointwise500_mean'   # primary ksn: StreamObject.ksn on quantcarved profile, mean over 500 m reach
O = os.path.join(R, '13_figs_tt'); os.makedirs(O, exist_ok=True)
# ---- Fig swath profiles
P = pd.read_csv(os.path.join(R, '10_topotoolbox', 'tt_swath_profiles.csv')); M = pd.read_csv(os.path.join(R, '10_topotoolbox', 'tt_swath_metrics.csv')).set_index('Unnamed: 0')
segs = [('Seg1_SW', 'South-west'), ('Seg2_Centre', 'Centre'), ('Seg3_NE', 'North-east'), ('All', 'All segments')]
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex=True)
for ax, (k, t) in zip(axs.ravel(), segs):
    d = P[P.segment == k]
    ax.fill_between(d.x_m, d['min'], d['max'], color='0.88', lw=0); ax.fill_between(d.x_m, d.p10, d.p90, color='#9ecae1', lw=0)
    ax.plot(d.x_m, d['mean'], 'k', lw=0.9); m = M.loc[k]
    ax.plot(m.trough_x, m.trough_z, 'v', color='C3', ms=5); ax.axvline(0, color='0.3', ls=':', lw=0.7)
    ax.set_title(f'{t}: trough x = {m.trough_x:.0f} m, depth = {m.trough_depth:.0f} m'); ax.set_ylabel('Elevation (m)')
for ax in axs[1]: ax.set_xlabel('Distance from swath axis, positive ESE (m)')
fig.savefig(os.path.join(O, 'Fig_swath_profiles_TT.png')); plt.close(fig)
# ---- Fig along-strike (TT)
T = pd.read_csv(os.path.join(R, '10_topotoolbox', 'tt_alongstrike_500m.csv'))
fig, axs = plt.subplots(3, 1, figsize=(5.2, 5.6), sharex=True)
for ax, c, yl in zip(axs, ['trough_x', 'trough_depth', 'E_minus_W'], ['Trough x (m, + = ESE)', 'Trough depth (m)', 'Flank E-W (m)']):
    ax.plot(T.s_centre/1000, T[c], 'o-', ms=3, lw=0.8, color='k'); ax.set_ylabel(yl)
    if c != 'trough_depth': ax.axhline(0, color='0.5', lw=0.6, ls=':')
axs[-1].set_xlabel('Distance along axis from SW end (km)')
for ax, l in zip(axs, 'abc'): FS.letter(ax, l)
fig.savefig(os.path.join(O, 'Fig_swath_alongstrike_TT.png')); plt.close(fig)
# ---- ksn: normalised values
n = pd.read_csv(os.path.join(R, KDIR, 'tt_ksn_nodes.csv')); res = pd.read_csv(os.path.join(R, KDIR, 'tt_ksn_P0_E4_results.csv')).set_index('code')
d = n[(n.in_dom) & n.formasi.isin(['TMP', 'TPP'])].copy(); d['ln'] = np.log(d.ksn)
d['lnn'] = d.ln - d.groupby('formasi').ln.transform('median')
d['ksn_norm'] = np.exp(d.lnn)
# map
fig, ax = plt.subplots(figsize=(4.6, 6.2))
o = n[n.in_dom & ~n.formasi.isin(['TMP', 'TPP'])]
ax.scatter(o.E/1000, o.N/1000, s=1.2, c='0.75', lw=0, label='other formations')
sc = ax.scatter(d.E/1000, d.N/1000, s=2.2, c=d.lnn, cmap='RdBu_r', vmin=-1.2, vmax=1.2, lw=0)
cb = plt.colorbar(sc, ax=ax, shrink=0.6); cb.set_label('ln ksn - formation median')
x0, y0, th = 368043.89, 9162997.45, np.deg2rad(25.9)
ax.plot([x0/1000, (x0+11500*np.sin(th))/1000], [y0/1000, (y0+11500*np.cos(th))/1000], color='C3', lw=1, label='swath axis N25.9E')
ax.set_aspect('equal'); ax.set_xlabel('Easting (km, UTM 49S)'); ax.set_ylabel('Northing (km)'); ax.legend(loc='lower right', markerscale=4)
fig.savefig(os.path.join(O, 'Fig_ksn_map_TT.png')); plt.close(fig)
# across-axis profile, 500 m bins, cell bootstrap
rng = np.random.default_rng(42); edges = np.arange(-4000, 4001, 500); rows = []
cells = d.cell.unique()
for lo, hi in zip(edges[:-1], edges[1:]):
    b = d[(d.n_ax >= lo) & (d.n_ax < hi)]
    if len(b) < 10: rows.append((lo, hi, len(b), np.nan, np.nan, np.nan)); continue
    g = {c: v.lnn.values for c, v in b.groupby('cell')}; ks = list(g); bs = []
    for _ in range(500):
        s = rng.choice(len(ks), len(ks)); bs.append(np.median(np.concatenate([g[ks[i]] for i in s])))
    rows.append((lo, hi, len(b), np.median(b.lnn), *np.percentile(bs, [2.5, 97.5])))
pr = pd.DataFrame(rows, columns=['n_lo', 'n_hi', 'n', 'med_lnk_n', 'lo', 'hi']); pr.to_csv(os.path.join(O, 'ksn_profile_across_axis_500m_TT.csv'), index=False)
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw={'width_ratios': [1.25, 1]})
c = (pr.n_lo + pr.n_hi)/2000; ok = pr.n >= 10
a.bar(c[ok], pr.med_lnk_n[ok], width=0.45, color='0.6'); a.errorbar(c[ok], pr.med_lnk_n[ok], yerr=[pr.med_lnk_n[ok]-pr.lo[ok], pr.hi[ok]-pr.med_lnk_n[ok]], fmt='none', ecolor='k', lw=0.7)
a.axvline(0, color='C3', lw=0.8); a.axhline(0, color='0.3', lw=0.5)
for v in (-3, -2, -1, 1, 2, 3): a.axvline(v, color='0.8', lw=0.4, ls='--')
a.set_xlabel('Signed distance from swath axis (km, + = ESE)'); a.set_ylabel('Median ln ksn* (formation-normalised)'); FS.letter(a, 'a')
codes = ['P0', 'P0_strat', 'P0_TMP', 'P0_TPP', 'E4_0-1km', 'E4_1-2km', 'E4_2-3km']
lab = ['P0 pooled', 'P0 stratified', 'TMP', 'TPP', '0-1 km', '1-2 km', '2-3 km']
for i, cde in enumerate(codes):
    r = res.loc[cde]; filled = r.ci_lo > 1
    b.errorbar(r.ratio, -i, xerr=[[r.ratio-r.ci_lo], [min(r.ci_hi, 12)-r.ratio]], fmt='o', color='k', mfc='k' if filled else 'w', ms=4, lw=0.8)
b.axvline(1, color='C3', lw=0.8, ls='--'); b.set_yticks(-np.arange(len(codes))); b.set_yticklabels(lab); b.set_xscale('log'); b.set_xlabel('East/West ratio of ksn (95% CI)'); FS.letter(b, 'b')
fig.savefig(os.path.join(O, 'Fig_ksn_profile_forest_TT.png')); plt.close(fig)
# formation box
fig, ax = plt.subplots(figsize=(3.6, 3.2)); pos = 0; tl = []
for f in ['TMP', 'TPP']:
    for sd, col in [('W', '#6baed6'), ('E', '#fb6a4a')]:
        v = d[(d.formasi == f) & (d.side_ax == sd)].ksn.values
        bp = ax.boxplot(v, positions=[pos], widths=0.6, patch_artist=True, showfliers=False); bp['boxes'][0].set_facecolor(col); [m.set_color('k') for m in bp['medians']]
        tl.append(f'{f}-{sd}\nn={len(v)}'); pos += 1
    pos += 0.5
ax.set_xticks([0, 1, 2.5, 3.5]); ax.set_xticklabels(tl); ax.set_yscale('log'); ax.set_ylabel('ksn (m$^{0.9}$)')
fig.savefig(os.path.join(O, 'Fig_ksn_box_formation_TT.png')); plt.close(fig)
print('ok', len(d), d.groupby(['formasi','side_ax']).ksn.median().round(1).to_dict())

# ---- formation mix within 1 km of the axis (explains the pooled step at the axis in Fig. 7a)
d['b'] = d.absn_km < 1
d[d.b].groupby(['side_ax', 'formasi']).ksn.agg(n='size', median='median').round(1).reset_index().to_csv(os.path.join(O, 'ksn_near_axis_formation_mix.csv'), index=False)

# ---- swath width sensitivity (TopoToolbox swath, 2-6 km)
W = pd.read_csv(os.path.join(R, '10_topotoolbox', 'tt_width_sensitivity.csv'))
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6))
for ax, c, yl, l in zip(axs, ['trough_x', 'trough_depth', 'E_minus_W'], ['Trough x (m, + = ESE)', 'Trough depth (m)', 'Flank E-W (m)'], 'abc'):
    for sg, col in zip(['Seg1_SW', 'Seg2_Centre', 'Seg3_NE'], ['C0', 'C1', 'C2']):
        d_ = W[W.segment == sg]
        if c == 'trough_x' and sg == 'Seg1_SW': d_ = d_.copy(); d_.loc[d_.width_km == 2.0, c] = np.nan
        ax.plot(d_.width_km, d_[c], 'o-', ms=3, lw=0.8, color=col, label=sg)
    ax.set_xlabel('Swath width (km)'); ax.set_ylabel(yl); FS.letter(ax, l)
    if c != 'trough_depth': ax.axhline(0, color='0.5', lw=0.5, ls=':')
axs[0].legend(frameon=False)
fig.savefig(os.path.join(O, 'Fig_swath_width_sensitivity_TT.png')); plt.close(fig)

# ---- Fig S6: three ksn implementations compared (primary 14b, chi-window 11, NumPy 02)
sets = [('14b: StreamObject.ksn, 500 m mean (primary)', os.path.join(R, KDIR, 'tt_ksn_P0_E4_results.csv'), 'C0'),
        ('11: chitransform, 25-node window', os.path.join(R, '11_ksn_topotoolbox', 'tt_ksn_P0_E4_results.csv'), 'C1'),
        ('02: NumPy pipeline', os.path.join(R, '02_ksn', 'ksn_P0_E4_results.csv'), 'C2')]
codes = ['P0', 'P0_strat', 'P0_TMP', 'P0_TPP', 'E4_0-1km', 'E4_1-2km', 'E4_2-3km']
lab = ['P0 pooled', 'P0 stratified', 'TMP', 'TPP', '0-1 km', '1-2 km', '2-3 km']
fig, ax = plt.subplots(figsize=(5.4, 3.8))
for k_, (nm, f, col) in enumerate(sets):
    rr = pd.read_csv(f).set_index('code')
    for i, c in enumerate(codes):
        r = rr.loc[c]; y = -i + (1 - k_)*0.22
        ax.errorbar(r.ratio, y, xerr=[[r.ratio-r.ci_lo], [min(r.ci_hi, 12)-r.ratio]], fmt='o', color=col, ms=3.5, lw=0.8, label=nm if i == 0 else None)
ax.axvline(1, color='C3', ls='--', lw=0.8); ax.set_xscale('log'); ax.set_yticks(-np.arange(len(codes))); ax.set_yticklabels(lab)
ax.set_xlabel('East/West ratio of ksn (95% CI; upper limits clipped at 12)'); ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.18), ncol=1)
fig.savefig(os.path.join(O, 'Fig_ksn_three_implementations.png')); plt.close(fig)
