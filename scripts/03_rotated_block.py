"""03_rotated_block.py - Rotated block (RB) vs unrotated/reference block (UB).
Role in paper: definition and evidence of fault movement (vertical-axis rotation).
(1) Crest-trend: 100 m chords of the digitised crest lines; axial (doubled-angle) mean
    (Mardia & Jupp 2000); moving-block bootstrap of 5 chords (Kunsch 1989).
(2) Sense of rotation relative to the master fault Y (long axis of the WEST FAULT ZONE polygon);
    passive-line simple-shear model cot(phi) = cot(phi0) + gamma (Ramsay & Huber 1983; Fossen 2016).
(3) Morphometry: slope and local relief (31x31 px = 248 m window), thinned 128 m grid;
    Mann-Whitney U, Kolmogorov-Smirnov, Cliff's delta (Cliff 1993).
(4) Null model: DEM grain azimuth in 3.5 km2 windows (pairs 2-3.5 km apart).
"""
import os, sys, json, numpy as np, pandas as pd, geopandas as gpd, rasterio
from shapely.geometry import LineString, Point, Polygon
from scipy import stats
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter
sys.path.insert(0, os.path.dirname(__file__))
import common as C, figstyle as FS
FS.style(); plt = FS.plt
O = C.outdir('03_rotated_block')
RB = C.shp('Rotation Block').geometry.iloc[0]; UB = C.shp('Unrotated Block').geometry.iloc[0]
RBc = C.shp('Rotation Block Peak').geometry.iloc[0]; UBc = C.shp('Unrotated Block Peak').geometry.iloc[0]
WFZ = C.shp('WEST FAULT ZONE').geometry.iloc[0]; EFZ = C.shp('EAST FAULT ZONE').geometry.iloc[0]
Y, YL, YW = C.polygon_long_axis(WFZ); YE = C.polygon_long_axis(EFZ)[0]
SSF = C.shp('STRIKE-SLIP FAULT')
z, tr, prof = C.read_dem(); dx = 8.0

# ---------------- (1) crest chords
def chords(line, step=100.0):
    n = max(int(round(line.length/step)), 1); d = np.linspace(0, line.length, n+1); rows = []
    for i in range(n):
        p0 = line.interpolate(d[i]); p1 = line.interpolate(d[i+1])
        az = np.degrees(np.arctan2(p1.x-p0.x, p1.y-p0.y)) % 180
        rows.append(dict(i=i+1, E0=p0.x, N0=p0.y, E1=p1.x, N1=p1.y, length=p0.distance(p1), az=az))
    return pd.DataFrame(rows)
cr = {'RB': chords(RBc), 'UB': chords(UBc)}
summ = {}
rng = np.random.default_rng(7)
def mbb(df, B=5000, blk=5):
    n = len(df); out = []
    for _ in range(B):
        idx = np.concatenate([np.arange(st, st+blk) % n for st in rng.integers(0, n, int(np.ceil(n/blk)))])[:n]
        out.append(C.axial_mean(df.az.values[idx], df.length.values[idx])[0])
    return np.array(out)
bt = {}
for k, df in cr.items():
    m, R, sd, Cc, Ss = C.axial_mean(df.az, df.length); bt[k] = mbb(df)
    off = C.dang(bt[k], m)
    summ[k] = dict(n_chords=len(df), crest_length_m=df.length.sum(), mean_az=m, R=R, circ_sd=sd, C=Cc, S=Ss,
                   ci_lo=m+np.percentile(off, 2.5), ci_hi=m+np.percentile(off, 97.5), phi_to_Y=C.dang(m, Y))
dlt = C.dang(summ['RB']['mean_az'], summ['UB']['mean_az'])
dbt = C.dang(bt['RB'], bt['UB'])
# ---------------- (2) simple-shear passive-line test
def cot(a): return 1/np.tan(np.radians(a))
shear = []
for nm, yv in [('West fault zone long axis', Y), ('East fault zone long axis', YE), ('Strike-slip lines, length-weighted', C.axial_mean([C.seg_azimuth(g) for g in SSF.geometry], SSF.length.values)[0]), ('Swath axis', C.AX_AZ)]:
    phi0 = (summ['UB']['mean_az'] - yv) % 180; phi = (summ['RB']['mean_az'] - yv) % 180
    sense = 'CCW (sinistral vorticity)' if phi < phi0 else 'CW (dextral vorticity)'
    g_sin = cot(phi) - cot(phi0) if phi < phi0 else np.nan     # sinistral: phi decreases
    shear.append(dict(Y_source=nm, Y_az=yv, phi0_UB=phi0, phi_RB=phi, rotation=phi-phi0, sense=sense, gamma_sinistral=g_sin))
shear = pd.DataFrame(shear)
# ---------------- (3) morphometry
gy, gx = np.gradient(z, dx)      # gy = d/drow (southward), gx = d/dE
gN = -gy; gE = gx
slope = np.degrees(np.arctan(np.hypot(gE, gN)))
zz = np.where(np.isnan(z), -1e9, z); relief = maximum_filter(zz, 31) - minimum_filter(np.where(np.isnan(z), 1e9, z), 31)
relief[np.isnan(z)] = np.nan; relief[(relief > 2000) | (relief < 0)] = np.nan
res = C.shp('waduk').geometry.union_all().buffer(32)
for arr, nm in [(slope, 'slope_deg'), (relief, 'local_relief_248m')]:
    p = prof.copy(); p.update(dtype='float32', nodata=-9999, compress='deflate', count=1)
    with rasterio.open(os.path.join(O, f'{nm}.tif'), 'w', **p) as dst: dst.write(np.where(np.isnan(arr), -9999, arr).astype('float32'), 1)
rows, cols = np.mgrid[0:z.shape[0]:16, 0:z.shape[1]:16]
Ec = tr.c + (cols+0.5)*tr.a; Nc = tr.f + (rows+0.5)*tr.e
from shapely import contains_xy
samp = []
for k, poly in [('RB', RB), ('UB', UB)]:
    m = contains_xy(poly, Ec, Nc) & ~contains_xy(res, Ec, Nc)
    for r_, c_ in zip(rows[m], cols[m]):
        samp.append(dict(block=k, E=tr.c+(c_+0.5)*tr.a, N=tr.f+(r_+0.5)*tr.e, z=z[r_, c_], slope=slope[r_, c_], relief=relief[r_, c_]))
samp = pd.DataFrame(samp).dropna()
mt = []
for v in ['slope', 'relief', 'z']:
    a = samp[samp.block=='RB'][v]; b = samp[samp.block=='UB'][v]
    U, p = stats.mannwhitneyu(a, b, alternative='two-sided'); ks = stats.ks_2samp(a, b)
    mt.append(dict(variable=v, RB_median=a.median(), UB_median=b.median(), RB_IQR=a.quantile(.75)-a.quantile(.25), UB_IQR=b.quantile(.75)-b.quantile(.25),
                   n_RB=len(a), n_UB=len(b), U=U, p_MW=p, KS_D=ks.statistic, p_KS=ks.pvalue, cliffs_delta=2*U/(len(a)*len(b))-1))
mt = pd.DataFrame(mt)
# relief/slope per block (relief normalised by slope = hillslope length proxy)
samp['relief_per_slope'] = samp.relief / np.tan(np.radians(samp.slope.clip(lower=1)))
# lithology inside blocks
fm = gpd.read_file(os.path.join(C.INP, 'Formasi_rapi_v3_UTM49S_0', 'Formasi_rapi_gabungan.gpkg')).to_crs(C.CRS)
lith = []
for k, poly in [('RB', RB), ('UB', UB)]:
    for f, g in fm.groupby(fm.columns[[c.lower().startswith('formasi') for c in fm.columns]][0]):
        a = g.geometry.union_all().intersection(poly).area
        if a > 0: lith.append(dict(block=k, formation=f, area_km2=a/1e6, pct=100*a/poly.area))
lith = pd.DataFrame(lith)
# ---------------- (4) null model: DEM grain in 3.5 km2 windows
W = int(round(np.sqrt(3.5e6)/dx)); st = 50
wq = np.hypot(gE, gN)**2; c2 = np.cos(2*np.arctan2(gE, gN)); s2 = np.sin(2*np.arctan2(gE, gN))
c2w = np.where(np.isnan(wq), 0, wq*c2); s2w = np.where(np.isnan(wq), 0, wq*s2); ww = np.where(np.isnan(wq), 0, wq)
landmask = ~np.isnan(z) & ~contains_xy(C.shp('waduk').geometry.union_all(), *np.meshgrid(tr.c+(np.arange(z.shape[1])+.5)*tr.a, tr.f+(np.arange(z.shape[0])+.5)*tr.e))
win = []
for r0 in range(0, z.shape[0]-W, st):
    for c0 in range(0, z.shape[1]-W, st):
        if landmask[r0:r0+W, c0:c0+W].mean() < 0.95: continue
        Cs = c2w[r0:r0+W, c0:c0+W].sum(); Sn = s2w[r0:r0+W, c0:c0+W].sum(); Ws = ww[r0:r0+W, c0:c0+W].sum()
        R = np.hypot(Cs, Sn)/Ws; asc = (np.degrees(np.arctan2(Sn, Cs))/2) % 180
        win.append(dict(E=tr.c+(c0+W/2)*tr.a, N=tr.f+(r0+W/2)*tr.e, grain=(asc+90) % 180, R=R))
win = pd.DataFrame(win)
def grain_poly(poly):
    m = contains_xy(poly, *np.meshgrid(tr.c+(np.arange(z.shape[1])+.5)*tr.a, tr.f+(np.arange(z.shape[0])+.5)*tr.e)) & landmask
    Cs = c2w[m].sum(); Sn = s2w[m].sum(); R = np.hypot(Cs, Sn)/ww[m].sum()
    return ((np.degrees(np.arctan2(Sn, Cs))/2 + 90) % 180, R)
gRB = grain_poly(RB); gUB = grain_poly(UB)
E_ = win.E.values; N_ = win.N.values; G_ = win.grain.values
D = np.hypot(E_[:,None]-E_[None,:], N_[:,None]-N_[None,:]); iu = np.triu_indices(len(win), 1)
sel = (D[iu] >= 2000) & (D[iu] <= 3500)
dd = C.dang(G_[iu[0]], G_[iu[1]])[sel]
p_abs = float(np.mean(np.abs(dd) >= abs(dlt)))
# signed (directional) null: block nearer the West-fault-zone axis rotated CCW by >= |dlt| relative to the farther one
yline = LineString([C.from_frame(-20000, 0, az=Y, E0=WFZ.centroid.x, N0=WFZ.centroid.y), C.from_frame(20000, 0, az=Y, E0=WFZ.centroid.x, N0=WFZ.centroid.y)])
dist = np.array([yline.distance(Point(e, n)) for e, n in zip(E_, N_)])
i0, i1 = iu[0][sel], iu[1][sel]
near_first = dist[i0] < dist[i1]
sd_ = np.where(near_first, C.dang(G_[i0], G_[i1]), C.dang(G_[i1], G_[i0]))
p_dir = float(np.mean(sd_ <= dlt))
# ---------------- drag profile: grain vs distance from the West-fault-zone axis (west side, along-strike range of RB/UB)
sR, xR = C.to_frame(np.array([RB.bounds[0], RB.bounds[2]]), np.array([RB.bounds[1], RB.bounds[3]]), az=Y, E0=WFZ.centroid.x, N0=WFZ.centroid.y)
W1 = int(1000/dx); st1 = int(250/dx); drag = []
for r0 in range(0, z.shape[0]-W1, st1):
    for c0 in range(0, z.shape[1]-W1, st1):
        e = tr.c+(c0+W1/2)*tr.a; n = tr.f+(r0+W1/2)*tr.e
        s_, x_ = C.to_frame(e, n, az=Y, E0=WFZ.centroid.x, N0=WFZ.centroid.y)
        if not (-4500 < s_ < 1500 and -6000 < x_ < 500): continue
        if landmask[r0:r0+W1, c0:c0+W1].mean() < 0.9: continue
        Cs = c2w[r0:r0+W1, c0:c0+W1].sum(); Sn = s2w[r0:r0+W1, c0:c0+W1].sum(); R = np.hypot(Cs, Sn)/ww[r0:r0+W1, c0:c0+W1].sum()
        g = ((np.degrees(np.arctan2(Sn, Cs))/2) + 90) % 180
        drag.append(dict(E=e, N=n, s=s_, x=x_, grain=g, R=R, phi=(g - Y) % 180))
drag = pd.DataFrame(drag)
dragb = drag[drag.R >= 0.2].assign(xb=lambda q: (q.x//1000)*1000).groupby('xb').apply(lambda q: pd.Series(dict(n=len(q), grain=C.axial_mean(q.grain)[0], phi=(C.axial_mean(q.grain)[0]-Y) % 180, R=C.axial_mean(q.grain)[1]))).reset_index()
rho = stats.spearmanr(drag[drag.R>=0.2].x, drag[drag.R>=0.2].phi)
# ---------------- save tables
pd.concat([df.assign(block=k) for k, df in cr.items()]).to_csv(os.path.join(O, 'crest_chords_100m.csv'), index=False)
S = pd.DataFrame(summ).T; S.loc['RB-UB', 'mean_az'] = dlt; S.loc['RB-UB', 'ci_lo'] = np.percentile(dbt, 2.5); S.loc['RB-UB', 'ci_hi'] = np.percentile(dbt, 97.5)
S.to_csv(os.path.join(O, 'crest_summary.csv'))
shear.to_csv(os.path.join(O, 'simple_shear_rotation_test.csv'), index=False)
mt.to_csv(os.path.join(O, 'morphometry_tests.csv'), index=False); samp.to_csv(os.path.join(O, 'morphometry_samples_128m.csv'), index=False)
lith.to_csv(os.path.join(O, 'block_lithology.csv'), index=False)
win.to_csv(os.path.join(O, 'null_windows_3p5km2.csv'), index=False)
pd.DataFrame(dict(abs_dgrain=np.abs(dd), signed_near_minus_far=sd_)).to_csv(os.path.join(O, 'null_pairs_2to3p5km.csv'), index=False)
drag.to_csv(os.path.join(O, 'drag_profile_windows_1km.csv'), index=False); dragb.to_csv(os.path.join(O, 'drag_profile_binned.csv'), index=False)
info = dict(Y_westFZ=Y, Y_westFZ_len=YL, Y_westFZ_width=YW, Y_eastFZ=YE, delta_RB_UB=dlt, delta_ci=[float(np.percentile(dbt, 2.5)), float(np.percentile(dbt, 97.5))],
            grain_RB=gRB, grain_UB=gUB, delta_grain=float(C.dang(gRB[0], gUB[0])), n_windows=len(win), n_pairs=int(sel.sum()), p_abs_ge=p_abs, p_dir_CCW_ge=p_dir,
            drag_spearman_rho=float(rho.statistic), drag_p=float(rho.pvalue), rb_area_km2=RB.area/1e6, ub_area_km2=UB.area/1e6,
            rb_ub_centroid_dist=RB.centroid.distance(UB.centroid), rb_to_WFZ_m=RB.distance(WFZ), ub_to_WFZ_m=UB.distance(WFZ))
json.dump(info, open(os.path.join(O, 'rb_params.json'), 'w'), indent=1, default=float)
# ---------------- GIS
gp = os.path.join(O, 'rotated_block_v3.gpkg')
if os.path.exists(gp): os.remove(gp)
gpd.GeoDataFrame(dict(block=['RB','UB'], area_km2=[RB.area/1e6, UB.area/1e6], crest_az=[summ['RB']['mean_az'], summ['UB']['mean_az']]), geometry=[RB, UB], crs=C.CRS).to_file(gp, layer='blocks', driver='GPKG')
gpd.GeoDataFrame(dict(block=['RB','UB'], mean_az=[summ['RB']['mean_az'], summ['UB']['mean_az']], R=[summ['RB']['R'], summ['UB']['R']]), geometry=[RBc, UBc], crs=C.CRS).to_file(gp, layer='crest_lines', driver='GPKG')
ch = pd.concat([df.assign(block=k) for k, df in cr.items()])
gpd.GeoDataFrame(ch, geometry=[LineString([(a, b), (c, d)]) for a, b, c, d in zip(ch.E0, ch.N0, ch.E1, ch.N1)], crs=C.CRS).to_file(gp, layer='crest_chords_100m', driver='GPKG')
arr = []
for k, poly in [('RB', RB), ('UB', UB)]:
    a = np.radians(summ[k]['mean_az']); c = (RBc if k=='RB' else UBc).centroid; h = 900
    arr.append(dict(block=k, az=summ[k]['mean_az'], geometry=LineString([(c.x-h*np.sin(a), c.y-h*np.cos(a)), (c.x+h*np.sin(a), c.y+h*np.cos(a))])))
gpd.GeoDataFrame(arr, crs=C.CRS).to_file(gp, layer='mean_crest_direction', driver='GPKG')
gpd.GeoDataFrame(dict(name=['master fault Y = West fault zone long axis'], az=[Y]), geometry=[yline.intersection(Polygon(WFZ.buffer(3000).exterior))], crs=C.CRS).to_file(gp, layer='master_fault_Y', driver='GPKG')
gpd.GeoDataFrame(samp, geometry=gpd.points_from_xy(samp.E, samp.N), crs=C.CRS).to_file(gp, layer='morph_samples_128m', driver='GPKG')
gpd.GeoDataFrame(win, geometry=gpd.points_from_xy(win.E, win.N), crs=C.CRS).to_file(gp, layer='null_grain_windows', driver='GPKG')
gpd.GeoDataFrame(drag, geometry=gpd.points_from_xy(drag.E, drag.N), crs=C.CRS).to_file(gp, layer='drag_grain_windows_1km', driver='GPKG')
# ---------------- figures
hs = C.hillshade(z); ext = [tr.c, tr.c+tr.a*z.shape[1], tr.f+tr.e*z.shape[0], tr.f]
fig, ax = plt.subplots(figsize=(4.8, 4.2))
ax.imshow(hs, cmap='gray', extent=ext)
C.shp('waduk').plot(ax=ax, color='#6baed6')
for poly, c in [(RB, '#e66101'), (UB, '#5e3c99')]: gpd.GeoSeries([poly]).boundary.plot(ax=ax, color=c, lw=1.2)
for ln, c in [(RBc, '#e66101'), (UBc, '#5e3c99')]: gpd.GeoSeries([ln]).plot(ax=ax, color=c, lw=2.2)
gpd.GeoSeries([WFZ]).plot(ax=ax, facecolor='none', edgecolor='#d7301f', hatch='////', lw=0.6)
gpd.GeoDataFrame(arr, crs=C.CRS).plot(ax=ax, color='k', lw=0.8, ls='--')
SSF.plot(ax=ax, color='w', lw=0.8)
bb = RB.union(UB).union(WFZ).bounds
ax.set_xlim(bb[0]-600, bb[2]+600); ax.set_ylim(bb[1]-600, min(bb[3], RB.bounds[3]+2500)); ax.set_aspect('equal')
ax.text(RB.centroid.x, RB.centroid.y-500, f"RB crest N{summ['RB']['mean_az']:.0f}°E", color='#e66101', fontsize=7, ha='center', fontweight='bold')
ax.text(UB.centroid.x, UB.centroid.y-650, f"UB crest N{summ['UB']['mean_az']:.0f}°E", color='#5e3c99', fontsize=7, ha='center', fontweight='bold')
ax.set_title('Rotated block (RB) and reference block (UB) beside the west fault zone'); ax.tick_params(labelsize=5.5)
fig.savefig(os.path.join(O, 'Fig_RB_map.png')); plt.close(fig)

fig = plt.figure(figsize=(7.0, 2.6))
a1 = fig.add_subplot(131, projection='polar'); a1.set_theta_zero_location('N'); a1.set_theta_direction(-1)
for k, c in [('RB', '#e66101'), ('UB', '#5e3c99')]:
    df = cr[k]; h, e = np.histogram(np.r_[df.az, df.az+180], bins=36, range=(0, 360), weights=np.r_[df.length, df.length])
    a1.bar(np.radians(e[:-1]+5), h/h.max(), width=np.radians(10), color=c, alpha=0.55, label=f'{k} (n={len(df)})')
    a1.plot([np.radians(summ[k]['mean_az'])]*2, [0, 1.1], color=c, lw=1.5)
a1.plot([np.radians(Y), np.radians(Y)], [0, 1.1], 'k--', lw=1); a1.plot([np.radians(Y+180)]*2, [0, 1.1], 'k--', lw=1)
a1.set_yticklabels([]); a1.set_title('a  Crest-chord azimuths', loc='left', fontsize=8); a1.legend(frameon=False, fontsize=6, loc='lower left', bbox_to_anchor=(-0.25, -0.3))
a2 = fig.add_subplot(132)
a2.hist(dbt, bins=50, color='0.6'); a2.axvline(dlt, color='#e66101', lw=1.5); a2.axvline(0, color='k', lw=0.6)
a2.set_xlabel('RB − UB crest azimuth (°), − = CCW'); a2.set_ylabel('Bootstrap count'); a2.set_title('b  RB is rotated counter-clockwise', loc='left')
a3 = fig.add_subplot(133)
ph0 = summ['UB']['phi_to_Y'] % 180; ph = summ['RB']['phi_to_Y'] % 180
gg = np.linspace(0, 4, 200); a3.plot(gg, np.degrees(np.arctan(1/(cot(ph0)+gg))), 'k', lw=1, label='sinistral simple shear')
a3.axhline(ph0, color='#5e3c99', ls=':', lw=1); a3.axhline(ph, color='#e66101', ls=':', lw=1)
g_ = cot(ph)-cot(ph0); a3.plot(g_, ph, 'o', color='#e66101', ms=5)
a3.text(g_+0.15, ph+3, f'γ ≈ {g_:.1f}', fontsize=7, color='#e66101'); a3.text(3.2, ph0-4, f'UB φ0 = {ph0:.0f}°', color='#5e3c99', fontsize=6.5); a3.text(3.2, ph-4, f'RB φ = {ph:.0f}°', color='#e66101', fontsize=6.5); a3.set_ylim(5, ph0+8)
a3.set_xlabel('Shear strain γ'); a3.set_ylabel('Crest angle to fault Y, φ (°)'); a3.set_title('c  Passive-line rotation toward Y', loc='left')
fig.subplots_adjust(wspace=0.45)
fig.savefig(os.path.join(O, 'Fig_RB_crest_rotation.png')); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw=dict(wspace=0.4))
for a, v, lab in [(ax[0], 'slope', 'Slope (°)'), (ax[1], 'relief', 'Local relief, 248 m window (m)')]:
    bp = a.boxplot([samp[samp.block=='RB'][v], samp[samp.block=='UB'][v]], widths=0.55, patch_artist=True, showfliers=False)
    for b_, c in zip(bp['boxes'], ['#e66101', '#5e3c99']): b_.set_facecolor(c); b_.set_alpha(0.6)
    for m_ in bp['medians']: m_.set_color('k')
    r = mt[mt.variable==v].iloc[0]
    a.set_xticks([1,2]); a.set_xticklabels([f"RB\n(n={r.n_RB})", f"UB\n(n={r.n_UB})"]); a.set_ylabel(lab)
    a.set_title(f"δ = {r.cliffs_delta:.2f}, p = {r.p_MW:.1g}")
for k, c in [('UB', '#5e3c99'), ('RB', '#e66101')]:
    q = samp[samp.block==k]; ax[2].scatter(q.slope, q.relief, s=4, color=c, alpha=0.5, lw=0, label=k)
ax[2].set_xlabel('Slope (°)'); ax[2].set_ylabel('Local relief (m)'); ax[2].legend(frameon=False, markerscale=2); ax[2].set_title('Slope–relief space')
for a, t in zip(ax, 'abc'): FS.letter(a, t)
fig.savefig(os.path.join(O, 'Fig_RB_morphometry.png')); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw=dict(wspace=0.35))
ax[0].hist(sd_, bins=36, range=(-90, 90), color='0.65'); ax[0].axvline(dlt, color='#e66101', lw=1.5)
ax[0].set_xlabel('Grain(near-fault window) − grain(far window) (°)'); ax[0].set_ylabel('Window pairs')
ax[0].set_title(f'Null: {100*p_dir:.0f}% of pairs CCW ≥ {abs(dlt):.0f}°; {100*p_abs:.0f}% |Δ| ≥ {abs(dlt):.0f}°')
q = drag[drag.R >= 0.2]
ax[1].scatter(q.x/1000, q.phi, s=4, color='0.6', lw=0)
ax[1].plot(dragb.xb/1000+0.5, dragb.phi, 'ko-', ms=3, lw=0.8)
ax[1].set_xlabel('Distance from west-fault-zone axis (km), − = WNW'); ax[1].set_ylabel('Grain angle to Y, φ (°)')
ax[1].set_title(f'Grain vs distance (ρ = {rho.statistic:.2f}, p = {rho.pvalue:.2g})')
for a, t in zip(ax, 'ab'): FS.letter(a, t)
fig.savefig(os.path.join(O, 'Fig_RB_null_drag.png')); plt.close(fig)
print(S.round(2).to_string()); print(shear.round(2).to_string()); print(mt.round(3).to_string()); print(lith.round(2).to_string())
print(json.dumps(info, default=float, indent=0)); print(dragb.round(1).to_string())
