"""02_ksn.py - Normalised channel steepness (ksn) East vs West of the swath axis.
Role in paper: REGIONAL SUPPORT only (not proof of a fault at the axis).
Tests kept: P0 (main) and E4 (distance bands from the axis).
ksn source: segment points computed earlier from DEMNAS 8 m with D8 flow routing
(TopoToolbox for Python, Schwanghart & Scherler 2014): A >= 1 km2, S over a 25-node window,
ksn = S*A^0.45 (A in m2, A0 = 1 m2; Wobus et al. 2006; Kirby & Whipple 2012), ksn < 1000.
Axis = swath axis N25.9E (common.py) -> identical frame to 01_swath.py.
"""
import os, sys, json, numpy as np, pandas as pd, geopandas as gpd
sys.path.insert(0, os.path.dirname(__file__))
import common as C, figstyle as FS
import statsmodels.formula.api as smf
FS.style(); plt = FS.plt
O = C.outdir('02_ksn'); K = os.path.join(C.INP, 'SHP_ksn_sekitar_sesar')
pts = gpd.read_file(os.path.join(K, 'ksn_segmen_titik.shp')).to_crs(C.CRS)
lin = gpd.read_file(os.path.join(K, 'ksn_segmen_garis.shp')).to_crs(C.CRS)
dom = gpd.read_file(os.path.join(K, 'batas_sekitar_sesar.shp')).to_crs(C.CRS)
s, x = C.to_frame(pts.geometry.x.values, pts.geometry.y.values)
pts['s_ax'] = s; pts['n_ax'] = x; pts['side_ax'] = np.where(x > 0, 'E', 'W'); pts['absn_km'] = np.abs(x)/1000
pts['cell'] = (pts.geometry.x//2000).astype(int).astype(str) + '_' + (pts.geometry.y//2000).astype(int).astype(str)
chk = float(np.mean(pts.side_ax.values == pts.side.values))
# ---------- P0 formation set: >= 3 cells of 2x2 km on each side
cc = pts.groupby(['formasi','side_ax']).cell.nunique().unstack(fill_value=0)
P0F = [f for f in cc.index if cc.loc[f].get('E',0) >= 3 and cc.loc[f].get('W',0) >= 3]
d = pts[pts.formasi.isin(P0F)].copy()
d['lnk'] = np.log(d.ksn)
medf = d.groupby('formasi').lnk.median(); d['lnk_n'] = d.lnk - d.formasi.map(medf)
def ratio(df):
    e = df.lnk_n[df.side_ax=='E']; w = df.lnk_n[df.side_ax=='W']
    if len(e) < 5 or len(w) < 5: return np.nan
    return float(np.exp(np.median(e) - np.median(w)))
def ratio_strat(df, nmin=5):
    """lithology-stratified ratio: weighted mean over formations of (median ln ksn E - median ln ksn W);
    weight w = nE*nW/(nE+nW); formations need >= nmin segments on each side"""
    num = den = 0.0
    for f, q in df.groupby('formasi'):
        e = q.lnk[q.side_ax=='E']; w = q.lnk[q.side_ax=='W']
        if len(e) < nmin or len(w) < nmin: continue
        wt = len(e)*len(w)/(len(e)+len(w)); num += wt*(np.median(e)-np.median(w)); den += wt
    return float(np.exp(num/den)) if den > 0 else np.nan
def boot(df, fun, B=500, seed=42):
    rng = np.random.default_rng(seed); cells = df.cell.unique(); g = {c: df[df.cell==c] for c in cells}; out = []
    for _ in range(B):
        pick = rng.choice(cells, len(cells), replace=True)
        out.append(fun(pd.concat([g[c] for c in pick])))
    out = np.array(out, float); out = out[np.isfinite(out)]
    return (np.percentile(out, 2.5), np.percentile(out, 97.5), len(out)) if len(out) > 50 else (np.nan, np.nan, len(out))
res = []
r0 = ratio(d); lo, hi, nb = boot(d, ratio)
res.append(dict(code='P0', test='P0 main: East/West, formation-normalised, pooled', ratio=r0, ci_lo=lo, ci_hi=hi, n_seg=len(d),
                n_E=int((d.side_ax=='E').sum()), n_W=int((d.side_ax=='W').sum()), cells=d.cell.nunique(), formations=','.join(P0F)))
lo, hi, _ = boot(d, ratio_strat)
res.append(dict(code='P0_strat', test='P0 check: formation-stratified estimator', ratio=ratio_strat(d), ci_lo=lo, ci_hi=hi, n_seg=len(d),
                n_E=int((d.side_ax=='E').sum()), n_W=int((d.side_ax=='W').sum()), cells=d.cell.nunique(), formations=','.join(P0F)))
for f in P0F:
    q = d[d.formasi==f]; r = ratio(q); lo, hi, _ = boot(q, ratio)
    res.append(dict(code=f'P0_{f}', test=f'P0 per formation {f}', ratio=r, ci_lo=lo, ci_hi=hi, n_seg=len(q),
                    n_E=int((q.side_ax=='E').sum()), n_W=int((q.side_ax=='W').sum()), cells=q.cell.nunique(), formations=f))
bands = [(0,1),(1,2),(2,3),(3,5)]
for a, b in bands:
    q = d[(d.absn_km >= a) & (d.absn_km < b)]
    r = ratio_strat(q); lo, hi, _ = boot(q, ratio_strat)
    fm = ';'.join(f"{f}:E{int(((q.formasi==f)&(q.side_ax=='E')).sum())}/W{int(((q.formasi==f)&(q.side_ax=='W')).sum())}" for f in sorted(q.formasi.unique()))
    res.append(dict(code=f'E4_{a}-{b}km', test=f'E4 band |n| {a}-{b} km (stratified)', strata=fm, ratio=r, ci_lo=lo, ci_hi=hi, n_seg=len(q),
                    n_E=int((q.side_ax=='E').sum()), n_W=int((q.side_ax=='W').sum()), cells=q.cell.nunique(), formations=','.join(sorted(q.formasi.unique()))))
def inter(df):
    df = df.assign(E=(df.side_ax=='E').astype(int))
    try: return float(np.exp(smf.ols('lnk_n ~ E*absn_km', df).fit().params['E:absn_km']))
    except Exception: return np.nan
fit = smf.ols('lnk_n ~ E*absn_km', d.assign(E=(d.side_ax=='E').astype(int))).fit()
lo, hi, _ = boot(d, inter)
res.append(dict(code='E4_int', test='E4 side x |n| interaction (ratio change per km)', ratio=inter(d), ci_lo=lo, ci_hi=hi, n_seg=len(d),
                n_E=np.nan, n_W=np.nan, cells=d.cell.nunique(), formations=','.join(P0F)))
res = pd.DataFrame(res); res['CI_excludes_1'] = (res.ci_lo > 1) | (res.ci_hi < 1)
res.to_csv(os.path.join(O, 'ksn_P0_E4_results.csv'), index=False)
# signed-distance profile (500 m bins)
edges = np.arange(-4000, 4001, 500); prof = []
for a, b in zip(edges[:-1], edges[1:]):
    q = d[(d.n_ax >= a) & (d.n_ax < b)]
    if len(q) < 10: prof.append(dict(n_lo=a, n_hi=b, n=len(q))); continue
    rng = np.random.default_rng(1); cells = q.cell.unique()
    bt = [np.median(pd.concat([q[q.cell==c] for c in rng.choice(cells, len(cells))]).lnk_n) for _ in range(300)]
    prof.append(dict(n_lo=a, n_hi=b, n=len(q), cells=len(cells), med_lnk_n=np.median(q.lnk_n), ksn_norm=np.exp(np.median(q.lnk_n)),
                     lo=np.exp(np.percentile(bt, 2.5)), hi=np.exp(np.percentile(bt, 97.5)),
                     TMP=int((q.formasi=='TMP').sum()), TPP=int((q.formasi=='TPP').sum())))
prof = pd.DataFrame(prof); prof.to_csv(os.path.join(O, 'ksn_profile_across_axis_500m.csv'), index=False)
pf = pts.groupby('formasi').agg(n=('ksn','size'), med_ksn=('ksn','median')).join(cc)
pf.to_csv(os.path.join(O, 'ksn_formation_cells.csv'))
d.drop(columns='geometry').to_csv(os.path.join(O, 'ksn_P0_segments.csv'), index=False)
# ---------- GIS layers
gp = os.path.join(O, 'ksn_v3.gpkg')
if os.path.exists(gp): os.remove(gp)
pts.assign(in_P0=pts.formasi.isin(P0F)).to_file(gp, layer='ksn_points_all', driver='GPKG')
lin2 = lin.copy(); ls_, lx_ = C.to_frame(lin2.geometry.centroid.x.values, lin2.geometry.centroid.y.values)
lin2['n_ax'] = lx_; lin2['side_ax'] = np.where(lx_ > 0, 'E', 'W'); lin2['log10ksn'] = np.log10(lin2.ksn)
lin2.to_file(gp, layer='ksn_segments_lines', driver='GPKG')
dom.to_file(gp, layer='ksn_domain_near_fault', driver='GPKG')
from shapely.geometry import Polygon, LineString
bandpolys = []
for a, b in bands:
    for sg, sign in [('E', 1), ('W', -1)]:
        xs = sorted([sign*a*1000, sign*b*1000])
        poly = Polygon([C.from_frame(ss, xx) for ss, xx in [(-6000, xs[0]), (15000, xs[0]), (15000, xs[1]), (-6000, xs[1])]]).intersection(dom.geometry.iloc[0])
        rr = res[res.code==f'E4_{a}-{b}km'].iloc[0]
        bandpolys.append(dict(band=f'{a}-{b} km', side=sg, ratio=rr.ratio, ci_lo=rr.ci_lo, ci_hi=rr.ci_hi, geometry=poly))
gpd.GeoDataFrame(bandpolys, crs=C.CRS).to_file(gp, layer='E4_distance_bands', driver='GPKG')
gpd.GeoDataFrame(dict(name=['swath axis N25.9E (extended)']), geometry=[LineString([C.from_frame(-6000,0), C.from_frame(15000,0)])], crs=C.CRS).to_file(gp, layer='axis_extended', driver='GPKG')
cg = d.groupby('cell').agg(n=('ksn','size'), med_lnk_n=('lnk_n','median'), side=('side_ax', lambda v: v.mode()[0])).reset_index()
cg['geometry'] = [Polygon([(int(c.split('_')[0])*2000+dx, int(c.split('_')[1])*2000+dy) for dx, dy in [(0,0),(2000,0),(2000,2000),(0,2000)]]) for c in cg.cell]
gpd.GeoDataFrame(cg, crs=C.CRS).to_file(gp, layer='bootstrap_cells_2km', driver='GPKG')
# ---------- figures
z, tr, _ = C.read_dem(); hs = C.hillshade(z)
ext = [tr.c, tr.c + tr.a*z.shape[1], tr.f + tr.e*z.shape[0], tr.f]
fig, ax = plt.subplots(figsize=(4.6, 5.2))
ax.imshow(hs, cmap='gray', extent=ext, alpha=0.8)
b = dom.total_bounds
import matplotlib.colors as mc
lc = lin2[lin2.formasi.isin(P0F)]
lc.plot(ax=ax, column='log10ksn', cmap='viridis', lw=1.6, vmin=1, vmax=2.3, legend=True, legend_kwds=dict(label='log$_{10}$ k$_{sn}$ (m$^{0.9}$)', shrink=0.6))
lin2[~lin2.formasi.isin(P0F)].plot(ax=ax, color='0.55', lw=1.0)
dom.boundary.plot(ax=ax, color='k', lw=0.8)
for a in [-3,-2,-1,1,2,3]:
    l = LineString([C.from_frame(-6000, a*1000), C.from_frame(15000, a*1000)]).intersection(dom.geometry.iloc[0])
    gpd.GeoSeries([l], crs=C.CRS).plot(ax=ax, color='w', lw=0.5, ls='--')
gpd.GeoSeries([LineString([C.from_frame(-6000,0), C.from_frame(15000,0)]).intersection(dom.geometry.iloc[0])]).plot(ax=ax, color='#b2182b', lw=1.2)
C.shp('waduk').plot(ax=ax, color='#6baed6')
ax.set_xlim(b[0]-300, b[2]+300); ax.set_ylim(b[1]-300, b[3]+300); ax.set_aspect('equal')
ax.set_title('k$_{sn}$ of P0 segments (TMP, TPP); grey = other formations'); ax.tick_params(labelsize=5.5)
ax.set_xlabel('Easting (m)'); ax.set_ylabel('Northing (m)')
fig.savefig(os.path.join(O, 'Fig_ksn_map.png')); plt.close(fig)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1.5,1], wspace=0.3))
pp = prof.dropna(subset=['ksn_norm']); xc = (pp.n_lo+pp.n_hi)/2000
a1.axhline(1, color='0.5', lw=0.6); a1.axvline(0, color='#b2182b', ls=':', lw=0.8)
for a in [1,2,3]:
    a1.axvspan(-a, a, color='0.5', alpha=0.05, lw=0)
a1.errorbar(xc, pp.ksn_norm, yerr=[pp.ksn_norm-pp.lo, pp.hi-pp.ksn_norm], fmt='o', color='k', ms=3, lw=0.8, capsize=1.5)
a1.set_yscale('log'); a1.set_ylim(0.15, 4); a1.set_yticks([0.25,0.5,1,2,4]); a1.set_yticklabels(['0.25','0.5','1','2','4']); a1.yaxis.set_minor_formatter(plt.NullFormatter())
a1.set_xlabel('Signed distance from swath axis n (km), + = ESE'); a1.set_ylabel('Median k$_{sn}$ / formation median')
a1.set_title('East-side channels are steeper; no peak at the axis')
ok = res[res.code.str.startswith('P0') | res.code.str.startswith('E4_') ].reset_index(drop=True)
ok = ok[ok.code != 'E4_int']
yy = np.arange(len(ok))[::-1]
for y, (_, r) in zip(yy, ok.iterrows()):
    if np.isfinite(r.ratio):
        a2.plot([r.ci_lo, min(r.ci_hi, 8)], [y, y], color='k', lw=1)
        a2.plot(r.ratio, y, 'o', color='#d6604d' if r.CI_excludes_1 else 'w', mec='k', ms=4)
    else:
        a2.text(1.05, y+0.25, 'n.d. (no West segments)', fontsize=5.5, va='center')
a2.axvline(1, color='0.5', lw=0.6); a2.set_xscale('log'); a2.set_xlim(0.4, 9); a2.set_xticks([0.5,1,2,4,8]); a2.set_xticklabels(['0.5','1','2','4','8']); a2.xaxis.set_minor_formatter(plt.NullFormatter())
a2.set_yticks(yy); a2.set_yticklabels([t.replace('P0 main: East/West, formation-normalised, pooled','P0 pooled').replace('P0 per formation ','P0 ').replace('E4 band ','E4 ').replace(' (stratified)','').replace('P0 check: formation-stratified estimator','P0 stratified') for t in ok.test], fontsize=6.5)
a2.set_xlabel('East/West k$_{sn}$ ratio (95% CI)')
FS.letter(a1,'a'); FS.letter(a2,'b')
fig.savefig(os.path.join(O, 'Fig_ksn_profile_forest.png')); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.4, 2.4))
pos = 0; tl = []
for f in P0F:
    for sd, c in [('W','#4393c3'),('E','#d6604d')]:
        v = np.exp(d[(d.formasi==f)&(d.side_ax==sd)].lnk_n)
        bp = ax.boxplot(v, positions=[pos], widths=0.6, showfliers=False, patch_artist=True)
        bp['boxes'][0].set_facecolor(c); bp['medians'][0].set_color('k')
        tl.append(f'{f} {sd}\n(n={len(v)})'); pos += 1
    pos += 0.5
ax.set_yscale('log'); ax.set_ylim(0.03, 5); ax.axhline(1, color='0.5', lw=0.6)
ax.set_xticks([0,1,2.5,3.5][:len(tl)]); ax.set_xticklabels(tl, fontsize=6)
ax.set_ylabel('k$_{sn}$ / formation median'); ax.set_title('Same-formation comparison, West vs East')
fig.savefig(os.path.join(O, 'Fig_ksn_box_formation.png')); plt.close(fig)
json.dump(dict(side_agreement_with_previous=chk, P0_formations=P0F, theta_ref=0.45, A_min_km2=1, bootstrap='2x2 km cells, B=500, seed 42',
               interaction_ols_p=float(fit.pvalues['E:absn_km'])), open(os.path.join(O,'ksn_params.json'),'w'), indent=1)
print('side agreement', chk); print(cc.to_string())
print(res[['code','ratio','ci_lo','ci_hi','n_seg','n_E','n_W','cells','CI_excludes_1']].round(3).to_string())
print(prof[['n_lo','n','ksn_norm','lo','hi','TMP','TPP']].round(2).to_string())
