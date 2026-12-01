"""01_swath.py - Swath profiles across the Wadaslintang fault (role: fault geometry).
Method: Telbisz et al. (2013); Hergarten et al. (2014) - elevation statistics in strips
parallel to a structure. Tool: Python (numpy/scipy/rasterio/geopandas); no TopoToolbox needed.
Frame: axis = centre line of SWATH_AREA_rect (N25.9E, 8960 m), x positive ESE (Eq. 1).
Outputs -> outputs/01_swath : CSV, GPKG, PNG.  Excel built by 07_excel_workbooks.py.
"""
import os, sys, json, numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import LineString, Polygon, Point
sys.path.insert(0, os.path.dirname(__file__))
import common as C, figstyle as FS
FS.style(); plt = FS.plt
O = C.outdir('01_swath')
z, tr, prof = C.read_dem()
L, Wd, AZ = C.AX_LEN, C.SW_WID, C.AX_AZ
DS = DX = 8.0
s = np.arange(DS/2, L, DS); x = np.arange(-Wd/2 + DX/2, Wd/2, DX)
SS, XX = np.meshgrid(s, x, indexing='ij')
E, N = C.from_frame(SS, XX)
Z = C.sample_bilinear(z, tr, E, N)
res = C.shp('waduk').geometry.union_all()
from shapely import contains_xy
inres = contains_xy(res, E, N)
seg = np.minimum((SS // (L/3)).astype(int), 2) + 1   # 1 SW, 2 centre, 3 NE
np.savez_compressed(os.path.join(O, 'swath_grid_8m.npz'), s=s, x=x, Z=Z, inres=inres)

def profile(mask, Zg=Z):
    rows = []
    for j, xv in enumerate(x):
        v = Zg[:, j][mask[:, j]]; v = v[np.isfinite(v)]
        if len(v) == 0: rows.append([xv]+[np.nan]*7); continue
        rows.append([xv, v.mean(), v.min(), v.max(), np.percentile(v, 10), np.percentile(v, 90), v.max()-v.min(), len(v)])
    return pd.DataFrame(rows, columns=['x_m','mean','min','max','p10','p90','relief','n'])

def metrics(p, thr=1000, win=1500):
    m = p['mean'].values; xv = p['x_m'].values
    fW = m[xv <= -thr].mean(); fE = m[xv >= thr].mean()
    w = np.abs(xv) < win; i0 = np.where(w)[0][np.nanargmin(m[w])]
    zmin, xmin = m[i0], xv[i0]
    mL = np.nanmax(m[:i0]) if i0 > 0 else np.nan; mR = np.nanmax(m[i0:])
    xL = xv[np.nanargmax(m[:i0])] if i0 > 0 else np.nan
    # steepest 500 m change of the mean profile on each side of the trough
    k = int(500/DX)
    d = m[k:] - m[:-k]                      # z(x+500) - z(x)
    xc = xv[:-k] + 250
    stepW = np.nanmax(-d[xc < xmin]) if np.any(xc < xmin) else np.nan   # descending toward trough from west
    stepE = np.nanmax(d[xc > xmin]) if np.any(xc > xmin) else np.nan    # rising east of trough
    # local ridge between -win and the trough (centre segment)
    wr = (xv > -win) & (xv < xmin)
    xr = xv[wr][np.nanargmax(m[wr])] if wr.any() else np.nan; zr = np.nanmax(m[wr]) if wr.any() else np.nan
    return dict(flank_W_mean=fW, flank_E_mean=fE, E_minus_W=fE-fW, trough_z=zmin, trough_x=xmin,
                max_left=mL, max_right=mR, trough_depth=min(mL, mR)-zmin,
                asym_index=(mR-zmin)/(mL-zmin), step500_W=stepW, step500_E=stepE,
                ridge_x=xr, ridge_z=zr, mean_relief=p['relief'].mean())

segnames = {1:'Seg1_SW', 2:'Seg2_Centre', 3:'Seg3_NE', 0:'All'}
P, M = {}, {}
for k in [1,2,3,0]:
    mask = np.ones_like(Z, bool) if k == 0 else (seg == k)
    P[k] = profile(mask); M[k] = metrics(P[k])
prof_all = pd.concat([P[k].assign(segment=segnames[k]) for k in P])
prof_all.to_csv(os.path.join(O, 'swath_profiles_8m.csv'), index=False)
met = pd.DataFrame(M).T; met.index = [segnames[k] for k in M]; met.to_csv(os.path.join(O, 'swath_metrics.csv'))

# ---- sensitivity: reservoir masked, azimuth +/-4 deg, flank threshold
sens = []
Zm = np.where(inres, np.nan, Z)
for k in [1,2,3]:
    sens.append(dict(test='reservoir masked', segment=segnames[k], **metrics(profile(seg==k, Zm))))
    for thr in [750, 1250]:
        sens.append(dict(test=f'flank thr {thr} m', segment=segnames[k], **metrics(P[k], thr=thr)))
for daz in [-4, 4]:
    az2 = AZ + daz; cE, cN = C.from_frame(L/2, 0)
    t = np.radians(az2)
    E2 = cE + (SS-L/2)*np.sin(t) + XX*np.cos(t); N2 = cN + (SS-L/2)*np.cos(t) - XX*np.sin(t)
    Z2 = C.sample_bilinear(z, tr, E2, N2)
    for k in [1,2,3]:
        sens.append(dict(test=f'azimuth {az2:.1f}', segment=segnames[k], **metrics(profile(seg==k, Z2))))
sens = pd.DataFrame(sens); sens.to_csv(os.path.join(O, 'swath_sensitivity.csv'), index=False)

# ---- along-strike tracking: 500 m sub-swaths
BIN = 500.0; nb = int(np.ceil(L/BIN)); trk = []
from scipy.ndimage import uniform_filter1d
for b in range(nb):
    mk = (SS >= b*BIN) & (SS < (b+1)*BIN)
    p = profile(mk); m = uniform_filter1d(p['mean'].values, 5, mode='nearest'); p['mean'] = m
    mt = metrics(p)
    sc = (b+0.5)*BIN; Et, Nt = C.from_frame(sc, mt['trough_x'])
    trk.append(dict(bin=b+1, s_centre=sc, segment=segnames[min(int(sc//(L/3)),2)+1], E_trough=Et, N_trough=Nt,
                    res_frac=inres[mk].mean(), **mt))
trk = pd.DataFrame(trk); trk.to_csv(os.path.join(O, 'swath_alongstrike_500m.csv'), index=False)

# ---- structures inside the segment-2 band (s within the central third)
s0, s1 = L/3, 2*L/3
band = Polygon([C.from_frame(a, b) for a, b in [(s0,-Wd/2),(s1,-Wd/2),(s1,Wd/2),(s0,Wd/2)]])
def xext(gdf):
    out = []
    for i, g in enumerate(gdf.geometry):
        gi = g.intersection(band)
        if gi.is_empty: continue
        geoms = getattr(gi, 'geoms', [gi]); xs = []
        for gg in geoms:
            cc = np.array(gg.exterior.coords if gg.geom_type == 'Polygon' else gg.coords)
            xs += list(C.to_frame(cc[:,0], cc[:,1])[1])
        out.append((i+1, min(xs), max(xs), gi.area/1e6 if gi.area else 0))
    return out
struct = []
for nm, lay in [('West fault zone','WEST FAULT ZONE'),('East fault zone','EAST FAULT ZONE'),('Pop-up','POPUP CENTER AREA')]:
    for i, a, b, ar in xext(C.shp(lay)): struct.append(dict(feature=nm, id=i, x_min=a, x_max=b, area_km2_in_band=ar))
mid = LineString([C.from_frame(L/2, -Wd/2), C.from_frame(L/2, Wd/2)])
for nm, lay in [('Strike-slip fault','STRIKE-SLIP FAULT'),('Flower-structure fault','FAULT INSIDE FLOWER STRUCTURE'),('Reverse fault','REVERSE FAULT')]:
    for i, g in enumerate(C.shp(lay).geometry):
        it = g.intersection(mid)
        for pt in getattr(it, 'geoms', [it]):
            if not pt.is_empty and pt.geom_type == 'Point':
                struct.append(dict(feature=nm, id=i+1, x_min=C.to_frame(pt.x, pt.y)[1], x_max=np.nan, area_km2_in_band=np.nan))
fr = []
for nm, lay in [('West','FRACTURE BARAT'),('East','FRACTURE TIMUR')]:
    g = C.shp(lay); c = g.geometry.interpolate(0.5, normalized=True)
    sv, xv = C.to_frame(c.x.values, c.y.values)
    fr.append(pd.DataFrame(dict(zone=nm, s=sv, x=xv, in_band=(sv>=s0)&(sv<s1), length=g.length.values)))
fr = pd.concat(fr); fr.to_csv(os.path.join(O, 'fracture_midpoints_frame.csv'), index=False)
struct = pd.DataFrame(struct); struct.to_csv(os.path.join(O, 'seg2_structures_x_extent.csv'), index=False)

# ---- GIS layers
lay = {}
corners = [(0,-Wd/2),(L,-Wd/2),(L,Wd/2),(0,Wd/2)]
lay['swath_rectangle'] = gpd.GeoDataFrame(dict(name=['swath'], az_deg=[AZ], len_m=[L], wid_m=[Wd]), geometry=[Polygon([C.from_frame(a,b) for a,b in corners])], crs=C.CRS)
lay['swath_axis'] = gpd.GeoDataFrame(dict(name=['axis N25.9E'], az_deg=[AZ]), geometry=[LineString([C.from_frame(0,0), C.from_frame(L,0)])], crs=C.CRS)
sg = []
for k in [1,2,3]:
    a0, a1 = (k-1)*L/3, k*L/3
    sg.append(dict(segment=segnames[k], **{kk: float(v) for kk, v in M[k].items()}, geometry=Polygon([C.from_frame(a,b) for a,b in [(a0,-Wd/2),(a1,-Wd/2),(a1,Wd/2),(a0,Wd/2)]])))
lay['swath_segments'] = gpd.GeoDataFrame(sg, crs=C.CRS)
bins = []
for _, r in trk.iterrows():
    a0, a1 = r.s_centre-BIN/2, min(r.s_centre+BIN/2, L)
    bins.append(Polygon([C.from_frame(a,b) for a,b in [(a0,-Wd/2),(a1,-Wd/2),(a1,Wd/2),(a0,Wd/2)]]))
lay['subswath_500m'] = gpd.GeoDataFrame(trk.drop(columns=['E_trough','N_trough']), geometry=bins, crs=C.CRS)
lay['trough_points'] = gpd.GeoDataFrame(trk, geometry=gpd.points_from_xy(trk.E_trough, trk.N_trough), crs=C.CRS)
lay['trough_line'] = gpd.GeoDataFrame(dict(name=['valley trough (mean-profile minimum)']), geometry=[LineString(list(zip(trk.E_trough, trk.N_trough)))], crs=C.CRS)
tl = [LineString([C.from_frame(a,-Wd/2), C.from_frame(a,Wd/2)]) for a in np.arange(0, L+1, 500)]
lay['transects_500m'] = gpd.GeoDataFrame(dict(s_m=np.arange(0, L+1, 500)), geometry=tl, crs=C.CRS)
lay['seg2_band'] = gpd.GeoDataFrame(dict(name=['segment-2 band']), geometry=[band], crs=C.CRS)
gp = os.path.join(O, 'swath_v3.gpkg')
if os.path.exists(gp): os.remove(gp)
for k, g in lay.items(): g.to_file(gp, layer=k, driver='GPKG')

# ---- figures
cols = {'mean':'k','p':'#9ecae1','mm':'#d9d9d9'}
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True, gridspec_kw=dict(wspace=0.06))
for ax, k in zip(axs, [1,2,3,0]):
    p = P[k]
    ax.fill_between(p.x_m, p['min'], p['max'], color=cols['mm'], lw=0, label='min–max')
    ax.fill_between(p.x_m, p.p10, p.p90, color=cols['p'], lw=0, label='P10–P90')
    ax.plot(p.x_m, p['mean'], 'k', lw=1, label='mean')
    ax.axvline(0, color='#b2182b', ls=':', lw=0.8)
    mt = M[k]; ax.plot(mt['trough_x'], mt['trough_z'], 'v', color='#2166ac', ms=4)
    ax.set_title({1:'Segment 1 (SW)',2:'Segment 2 (centre)',3:'Segment 3 (NE)',0:'All segments'}[k])
    ax.set_xticks([-2000, -1000, 0, 1000, 2000]); ax.set_xticklabels(['−2', '−1', '0', '1', '2'])
fig.supxlabel('Across-axis distance x (km), + = ESE', fontsize=8, y=-0.04)
axs[0].set_ylabel('Elevation (m a.s.l.)'); axs[0].legend(frameon=False, loc='upper left')
fig.savefig(os.path.join(O, 'Fig_swath_profiles.png')); plt.close(fig)

fig, ax = plt.subplots(3, 1, figsize=(4.8, 5.0), sharex=True, gridspec_kw=dict(hspace=0.12))
ax[0].axhline(0, color='#b2182b', ls=':', lw=0.8)
ax[0].plot(trk.s_centre/1000, trk.trough_x, 'o-', color='#2166ac', ms=3, lw=0.8)
for b in [L/3000, 2*L/3000]:
    for a in ax: a.axvline(b, color='0.6', lw=0.6, ls='--')
ax[0].set_ylabel('Trough x (m)\n+ = ESE of axis')
ax[0].set_title('Valley trough steps from west to east of the axis at the SW–centre segment boundary')
ax[1].bar(trk.s_centre/1000, trk.trough_depth, width=0.4, color='0.4')
ax[1].set_ylabel('Trough depth (m)')
ax[2].bar(trk.s_centre/1000, trk.E_minus_W, width=0.4, color=np.where(trk.E_minus_W>0,'#d6604d','#4393c3'))
ax[2].axhline(0, color='k', lw=0.5); ax[2].set_ylabel('East − West\nflank mean (m)')
ax[2].set_xlabel('Distance along axis s (km), SSW → NNE')
for a, t in zip(ax, 'abc'): FS.letter(a, t)
fig.savefig(os.path.join(O, 'Fig_swath_alongstrike.png')); plt.close(fig)

# segment-2 structure panel
p = P[2]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.0, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[1.3,1], hspace=0.05))
a1.fill_between(p.x_m, p['min'], p['max'], color='#e0e0e0', lw=0); a1.plot(p.x_m, p['mean'], 'k', lw=1)
a1.set_ylabel('Elevation (m)'); a1.set_title('Segment 2: ridge west of the axis, trough east of it (looking NNE)')
rows = [('West fault zone','#4393c3'),('East fault zone','#f4a582'),('Pop-up','0.45')]
yk = 0; yt = []; yl = []
for nm, c in rows:
    q = struct[struct.feature == nm]
    for _, r in q.iterrows():
        a2.barh(yk, r.x_max-r.x_min, left=r.x_min, color=c, height=0.6)
        a2.text(r.x_max+40, yk, f'{r.x_min:.0f} to {r.x_max:.0f} m', va='center', fontsize=6)
        yt.append(yk); yl.append(f'{nm}' + (f' {int(r.id)}' if nm=='Pop-up' else '')); yk += 1
for zn, c in [('West','#2166ac'),('East','#b35806')]:
    q = fr[(fr.zone==zn) & fr.in_band]
    a2.vlines(q.x, yk-0.3, yk+0.3, color=c, lw=0.8); yt.append(yk); yl.append(f'{zn} fracture midpoints (n={len(q)})'); yk += 1
for nm, mk in [('Strike-slip fault','v'),('Flower-structure fault','s')]:
    q = struct[struct.feature == nm]
    a2.plot(q.x_min, [yk]*len(q), mk, color='k', ms=4); yt.append(yk); yl.append(f'{nm} at s = L/2 (n={len(q)})'); yk += 1
a2.set_yticks(yt); a2.set_yticklabels(yl, fontsize=6.5); a2.set_xlabel('Across-axis x (m), + = ESE')
for a in (a1, a2): a.axvline(0, color='#b2182b', ls=':', lw=0.8)
a2.spines['left'].set_visible(False)
fig.savefig(os.path.join(O, 'Fig_swath_seg2_structures.png')); plt.close(fig)

json.dump({'axis_az_deg': AZ, 'L_m': L, 'W_m': Wd, 'grid_m': DS, 'n_samples': int(np.isfinite(Z).sum()),
           'reservoir_fraction': float(inres.mean())}, open(os.path.join(O, 'swath_params.json'), 'w'), indent=1)
print(met[['trough_x','trough_depth','E_minus_W','step500_W','step500_E','ridge_x','asym_index']].round(1).to_string())
print(trk[['bin','s_centre','trough_x','trough_depth','E_minus_W','res_frac']].round(1).to_string())
print(struct.round(0).to_string())
