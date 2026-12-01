"""14b_ksn_pointwise500_mean.py - VARIANT of 11: ksn = median of the published StreamObject.ksn (point-wise S*A^0.45 on the quantile-carved profile) over the 500 m downstream reach; no own Delta z / Delta chi window.
(11_ksn_topotoolbox.py original docstring follows)
11_ksn_topotoolbox.py - ksn P0 / E4 recomputed end-to-end with published TopoToolbox for Python functions:
FlowObject (D8 + sink carving), flow_accumulation, StreamObject (A >= 1 km2), quantcarve (Schwanghart & Scherler 2017),
chitransform (integral method, Perron & Royden 2013) and StreamObject.ksn (point-wise). The window ksn is the slope of the
z-chi relation over 25 stream nodes downstream: ksn = (z_i - z_j) / (chi_i - chi_j), j = 25 nodes downstream of i, A0 = 1 m2,
theta_ref = 0.45 (Wobus et al. 2006). Domain, axis, formations, East/West side and statistics are those of 02_ksn.py.
"""
import os, sys, json, time, numpy as np, pandas as pd, geopandas as gpd
import topotoolbox as tt
from shapely import contains_xy
from scipy.spatial import cKDTree
from scipy import stats
import statsmodels.formula.api as smf
sys.path.insert(0, os.path.dirname(__file__))
import common as C
O = C.outdir('14b_ksn_pointwise500_mean'); K = os.path.join(C.INP, 'SHP_ksn_sekitar_sesar')
t0 = time.time()
dem = tt.read_tif(C.DEM)
fd = tt.FlowObject(dem)                                  # D8, sink_resolution = 'carve' (TopoToolbox default)
acc = fd.flow_accumulation()                             # cells
S = tt.StreamObject(fd, units='km2', threshold=1.0)      # channels with A >= 1 km2
n = S.stream.size
z_raw = S.ezgetnal(dem)
for order in ('C', 'F'):
    r_, c_ = np.unravel_index(S.stream, dem.shape, order=order)
    if np.allclose(dem.z[r_, c_], z_raw, equal_nan=True): break
else: raise RuntimeError('cannot map stream nodes to grid cells')
tr = dem.transform; E = tr.c + (c_+0.5)*tr.a; N = tr.f + (r_+0.5)*tr.e
zs = S.quantcarve(dem, tau=0.5, mingradient=1e-4)        # median-carved profile (tau = 0.5)
chi = S.chitransform(acc, a0=1.0, mn=0.45, correctcellsize=True)   # A0 = 1 m2
A_m2 = S.ezgetnal(acc)*dem.cellsize**2
k_point = S.ksn(zs, acc, theta=0.45)                     # point-wise ksn = gradient * A^0.45
down = np.full(n, -1, dtype=np.int64); down[S.source] = S.target
STEPS = 62                                                # 62 nodes x 8 m = 496 m (~500 m reach, as in Liu et al. 2026)
cur = np.arange(n); M_ = np.full((n, STEPS), np.nan); alive = np.ones(n, bool)
cellA = dem.cellsize**2
for j in range(STEPS):
    M_[alive, j] = k_point[cur[alive]]
    nxt = np.where(cur >= 0, down[np.where(cur >= 0, cur, 0)], -1)
    alive = alive & (nxt >= 0); cur = np.where(alive, nxt, cur)
full = alive                                              # only nodes with complete 500 m downstream reach
k_win = np.where(full, np.nanmean(M_, axis=1), np.nan)  # median of the published S.ksn values over the reach
print('stream nodes', n, 'with 25-step window', int(np.isfinite(k_win).sum()), 'time', round(time.time()-t0, 1), 's')
# ---- domain, reservoir, formation, side
dom = gpd.read_file(os.path.join(K, 'batas_sekitar_sesar.shp')).to_crs(C.CRS).geometry.iloc[0]
res = C.shp('waduk').geometry.union_all()
cust = gpd.read_file(os.path.join(C.OUT, '02_ksn', 'ksn_v3.gpkg'), layer='ksn_points_all')
dres_min = float(cust.dres.min()) if 'dres' in cust.columns else 0.0
in_dom = contains_xy(dom, E, N)
from shapely import points, distance
dres = np.full(n, np.inf)
idxd = np.where(in_dom)[0]; dres[idxd] = distance(points(E[idxd], N[idxd]), res)
order = ['TPP', 'TMPB', 'TMP', 'KTOG', 'KTM', 'TOMT', 'TMPH', 'TMW', 'TMWT', 'QTLB', 'QTD', 'QTLC']      # QGIS draw order, top wins
form = np.full(n, '', dtype=object)
for f in order:
    g = gpd.read_file(os.path.join(C.INP, 'Formasi_rapi_v3_UTM49S_0', f + '.shp')).to_crs(C.CRS).geometry.union_all()
    m = (form == '') & contains_xy(g, E, N); form[m] = f
sd, xd = C.to_frame(E, N)
df = pd.DataFrame(dict(E=E, N=N, A_km2=A_m2/1e6, z=zs, ksn=k_win, ksn_point=k_point, formasi=form, s_ax=sd, n_ax=xd, dres=dres, in_dom=in_dom))
df['side_ax'] = np.where(df.n_ax > 0, 'E', 'W'); df['absn_km'] = df.n_ax.abs()/1000
df['cell'] = (df.E//2000).astype(int).astype(str) + '_' + (df.N//2000).astype(int).astype(str)
use = df[df.in_dom & (df.dres > max(dres_min, 0)) & np.isfinite(df.ksn) & (df.ksn > 0) & (df.ksn < 1000) & (df.formasi != '')].copy()
use['lnk'] = np.log(use.ksn)
print('nodes in domain', int(df.in_dom.sum()), '| used', len(use), '| reservoir exclusion (m)', round(dres_min, 1))
# ---- statistics (same as 02_ksn.py)
cc = use.groupby(['formasi', 'side_ax']).cell.nunique().unstack(fill_value=0)
P0F = [f for f in cc.index if cc.loc[f].get('E', 0) >= 3 and cc.loc[f].get('W', 0) >= 3]
d = use[use.formasi.isin(P0F)].copy(); d['lnk_n'] = d.lnk - d.formasi.map(d.groupby('formasi').lnk.median())
def ratio(df_):
    e = df_.lnk_n[df_.side_ax == 'E']; w = df_.lnk_n[df_.side_ax == 'W']
    return float(np.exp(np.median(e)-np.median(w))) if len(e) >= 5 and len(w) >= 5 else np.nan
def ratio_strat(df_, nmin=5):
    num = den = 0.0
    for f, q in df_.groupby('formasi'):
        e = q.lnk[q.side_ax == 'E']; w = q.lnk[q.side_ax == 'W']
        if len(e) < nmin or len(w) < nmin: continue
        wt = len(e)*len(w)/(len(e)+len(w)); num += wt*(np.median(e)-np.median(w)); den += wt
    return float(np.exp(num/den)) if den > 0 else np.nan
def boot(df_, fun, B=500, seed=42):
    rng = np.random.default_rng(seed); cells = df_.cell.unique(); g = {c: df_[df_.cell == c] for c in cells}; out = []
    for _ in range(B): out.append(fun(pd.concat([g[c] for c in rng.choice(cells, len(cells), replace=True)])))
    out = np.array(out, float); out = out[np.isfinite(out)]
    return (np.percentile(out, 2.5), np.percentile(out, 97.5), len(out)) if len(out) > 50 else (np.nan, np.nan, len(out))
res_rows = []
def add(code, test, r, lo, hi, q): res_rows.append(dict(code=code, test=test, ratio=r, ci_lo=lo, ci_hi=hi, n_seg=len(q), n_E=int((q.side_ax == 'E').sum()), n_W=int((q.side_ax == 'W').sum()), cells=q.cell.nunique(), formations=','.join(sorted(q.formasi.unique()))))
lo, hi, _ = boot(d, ratio); add('P0', 'main: East/West, formation-normalised, pooled', ratio(d), lo, hi, d)
lo, hi, _ = boot(d, ratio_strat); add('P0_strat', 'stratified estimator', ratio_strat(d), lo, hi, d)
for f in P0F:
    q = d[d.formasi == f]; lo, hi, _ = boot(q, ratio); add(f'P0_{f}', f'per formation {f}', ratio(q), lo, hi, q)
for a, b in [(0, 1), (1, 2), (2, 3), (3, 5)]:
    q = d[(d.absn_km >= a) & (d.absn_km < b)]; lo, hi, _ = boot(q, ratio_strat); add(f'E4_{a}-{b}km', f'E4 band {a}-{b} km (stratified)', ratio_strat(q), lo, hi, q)
def inter(df_):
    df_ = df_.assign(E=(df_.side_ax == 'E').astype(int))
    try: return float(np.exp(smf.ols('lnk_n ~ E*absn_km', df_).fit().params['E:absn_km']))
    except Exception: return np.nan
lo, hi, _ = boot(d, inter); add('E4_int', 'E4 side x |n| interaction (ratio per km)', inter(d), lo, hi, d)
R = pd.DataFrame(res_rows); R['CI_excludes_1'] = (R.ci_lo > 1) | (R.ci_hi < 1); R.to_csv(os.path.join(O, 'tt_ksn_P0_E4_results.csv'), index=False)
med = d.groupby(['formasi', 'side_ax']).ksn.median().unstack(); med.to_csv(os.path.join(O, 'tt_ksn_median_by_formation_side.csv'))
# ---- validation against the own-pipeline ksn at the same places
ct = cust.copy(); tree = cKDTree(np.c_[df.E, df.N]); dist, ix = tree.query(np.c_[ct.geometry.x, ct.geometry.y])
m = dist <= 12.0
v = pd.DataFrame(dict(own=ct.ksn.values[m], tt=df.ksn.values[ix[m]], tt_point=df.ksn_point.values[ix[m]], formasi=ct.formasi.values[m])).replace([np.inf, -np.inf], np.nan).dropna()
v = v[(v.own > 0) & (v.tt > 0)]
cmp = dict(n_custom_points=len(ct), matched_within_12m=int(m.sum()), n_compared=len(v),
           spearman_own_vs_tt=float(stats.spearmanr(v.own, v.tt).statistic), pearson_log=float(np.corrcoef(np.log(v.own), np.log(v.tt))[0, 1]),
           median_ratio_tt_over_own=float(np.median(v.tt/v.own)), iqr_ratio=[float(np.percentile(v.tt/v.own, 25)), float(np.percentile(v.tt/v.own, 75))],
           spearman_own_vs_pointwise=float(stats.spearmanr(v.own, v.tt_point).statistic),
           median_ksn_window=float(np.median(use.ksn)), median_ksn_pointwise=float(np.nanmedian(use.ksn_point[use.ksn_point > 0])))
json.dump(cmp, open(os.path.join(O, 'tt_ksn_vs_custom.json'), 'w'), indent=1)
# ---- GIS + CSV
use.drop(columns=['lnk']).to_csv(os.path.join(O, 'tt_ksn_nodes.csv'), index=False)
gp = os.path.join(O, 'ksn_topotoolbox.gpkg')
if os.path.exists(gp): os.remove(gp)
gpd.GeoDataFrame(use.drop(columns=['lnk']), geometry=gpd.points_from_xy(use.E, use.N), crs=C.CRS).to_file(gp, layer='tt_ksn_nodes', driver='GPKG')
gpd.GeoDataFrame(dict(name=['near-fault ksn domain']), geometry=[dom], crs=C.CRS).to_file(gp, layer='domain', driver='GPKG')
json.dump(dict(topotoolbox_version=getattr(tt, '__version__', 'unknown'), params=dict(sink_resolution='carve', threshold_km2=1.0, quantcarve_tau=0.5, mingradient=1e-4, chi_a0_m2=1.0, mn=0.45, window_nodes=25, reservoir_exclusion_m=dres_min, ksn_range=[0, 1000])), open(os.path.join(O, 'tt_ksn_params.json'), 'w'), indent=1)
print(cc.to_string()); print('P0 formations', P0F)
print(R[['code', 'ratio', 'ci_lo', 'ci_hi', 'n_seg', 'n_E', 'n_W', 'cells', 'CI_excludes_1']].round(3).to_string())
print(med.round(1).to_string()); print(json.dumps(cmp, indent=1)); print('total time', round(time.time()-t0, 1))
