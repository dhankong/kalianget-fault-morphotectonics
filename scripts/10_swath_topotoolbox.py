"""10_swath_topotoolbox.py - swath profiles with the published TopoToolbox for Python functions
compute_swath_distance_map + transverse_swath (Schwanghart & Scherler 2014; Python port topotoolbox).
Same axis, same rectangle and same metric definitions as 01_swath.py (which used own numpy code).
Outputs -> outputs/10_topotoolbox: tt_swath_profiles.csv, tt_swath_metrics.csv, tt_alongstrike_500m.csv,
tt_width_sensitivity.csv, tt_vs_custom.csv.
Sign convention: TopoToolbox distance is POSITIVE to the LEFT of the directed track; the axis is directed SW->NE,
so left = WNW and our across-axis coordinate x (+ = ESE) equals MINUS the TopoToolbox distance.
"""
import os, sys, json, numpy as np, pandas as pd
import topotoolbox as tt
sys.path.insert(0, os.path.dirname(__file__))
import common as C
O = C.outdir('10_topotoolbox')
dem = tt.read_tif(C.DEM)
L, Wd = C.AX_LEN, C.SW_WID; HW = Wd/2
# --- track: axis densified every 8 m, map coordinates
n = int(L//8)+1; s_tr = np.linspace(0, L, n)
tx, ty = C.from_frame(s_tr, np.zeros_like(s_tr))
HWMAX = 3100.0
dmap = tt.compute_swath_distance_map(dem, tx, ty, half_width=HWMAX, input_mode='coordinates', compute_signed=True)
d = np.array(dmap.z if hasattr(dmap, 'z') else dmap.distance_map.z, dtype='float64')
# along-axis coordinate s for every pixel (only used to give the rectangle square ends and to cut segments)
rows, cols = np.indices(dem.shape)
tr = dem.transform
E = tr.c + (cols+0.5)*tr.a; N = tr.f + (rows+0.5)*tr.e
S, X = C.to_frame(E, N)
sign_check = float(np.nanmedian(d[(X > 500) & (X < 1500) & (S > 1000) & (S < 8000)]))   # expected negative (ESE = right of track)
def swath(mask, hw=HW, res=8.0):
    dd = np.where(mask & (np.abs(d) <= hw), d, np.nan)
    r = tt.transverse_swath(dem, dd, half_width=hw, bin_resolution=res, percentiles=[10, 90])
    x = -np.asarray(r.distances)
    p = r.percentiles
    df = pd.DataFrame(dict(x_m=x, mean=r.means, min=r.mins, max=r.maxs, p10=np.asarray(p[10]), p90=np.asarray(p[90]), n=r.counts)).sort_values('x_m').reset_index(drop=True)
    return df
def metrics(p, thr=1000, win=1500):
    m = p['mean'].values; xv = p['x_m'].values
    ok = np.isfinite(m); fW = np.nanmean(m[xv <= -thr]); fE = np.nanmean(m[xv >= thr])
    w = (np.abs(xv) < win) & ok; i0 = np.where(w)[0][np.nanargmin(m[w])]
    zmin, xmin = m[i0], xv[i0]; mL = np.nanmax(m[:i0]); mR = np.nanmax(m[i0:])
    return dict(flank_W_mean=fW, flank_E_mean=fE, E_minus_W=fE-fW, trough_z=zmin, trough_x=xmin, trough_depth=min(mL, mR)-zmin)
Lthird = L/3
segs = {'Seg1_SW': (0, Lthird), 'Seg2_Centre': (Lthird, 2*Lthird), 'Seg3_NE': (2*Lthird, L+1), 'All': (0, L+1)}
prof, met = [], {}
for k, (a, b) in segs.items():
    p = swath((S >= a) & (S < b)); prof.append(p.assign(segment=k)); met[k] = metrics(p)
pd.concat(prof).to_csv(os.path.join(O, 'tt_swath_profiles.csv'), index=False)
M = pd.DataFrame(met).T; M.to_csv(os.path.join(O, 'tt_swath_metrics.csv'))
# --- along-strike tracking, 18 sub-swaths of 500 m
trk = []
for b in range(int(np.ceil(L/500))):
    p = swath((S >= b*500) & (S < (b+1)*500))
    mm = p['mean'].rolling(5, center=True, min_periods=1).mean(); p = p.assign(mean=mm)
    trk.append(dict(bin=b+1, s_centre=(b+0.5)*500, **metrics(p)))
T = pd.DataFrame(trk); T.to_csv(os.path.join(O, 'tt_alongstrike_500m.csv'), index=False)
# --- swath-width sensitivity (same distance map; trough search window = min(1.5 km, hw-0.25 km))
ws = []
for wkm in [2.0, 3.0, 4.2855, 5.0, 6.0]:
    hw = wkm*500
    for k, (a, b) in list(segs.items())[:3]:
        p = swath((S >= a) & (S < b), hw=hw)
        mt = metrics(p, thr=min(1000, hw*0.5), win=min(1500, hw-250)); ws.append(dict(width_km=wkm, segment=k, **mt))
W = pd.DataFrame(ws); W.to_csv(os.path.join(O, 'tt_width_sensitivity.csv'), index=False)
# --- comparison with the earlier own-numpy implementation
base = os.path.join(C.OUT, '01_swath')
cm = pd.read_csv(os.path.join(base, 'swath_metrics.csv'), index_col=0); cp = pd.read_csv(os.path.join(base, 'swath_profiles_8m.csv'))
rows = []
for k in segs:
    r = dict(segment=k)
    for q in ['trough_x', 'trough_depth', 'E_minus_W']:
        r[q+'_tt'] = M.loc[k, q]; r[q+'_own'] = cm.loc[k, q]; r[q+'_diff'] = M.loc[k, q]-cm.loc[k, q]
    a = pd.concat([x for x in prof if x.segment.iloc[0] == k]); b = cp[cp.segment == k]
    xi = np.arange(-1900, 1900, 8.0)
    ma = np.interp(xi, a.x_m, a['mean']); mb = np.interp(xi, b.x_m, b['mean'])
    r['profile_rmse_m'] = float(np.sqrt(np.nanmean((ma-mb)**2))); r['profile_maxabs_m'] = float(np.nanmax(np.abs(ma-mb)))
    r['profile_corr'] = float(np.corrcoef(ma, mb)[0, 1]); rows.append(r)
CM = pd.DataFrame(rows); CM.to_csv(os.path.join(O, 'tt_vs_custom.csv'), index=False)
ctrk = pd.read_csv(os.path.join(base, 'swath_alongstrike_500m.csv'))
json.dump(dict(sign_check_median_distance_ESE_side=sign_check, trough_x_mae_alongstrike_m=float(np.nanmean(np.abs(T.trough_x-ctrk.trough_x))),
               trough_depth_mae_alongstrike_m=float(np.nanmean(np.abs(T.trough_depth-ctrk.trough_depth))), tt_pixels=int(np.isfinite(d).sum())),
          open(os.path.join(O, 'tt_swath_check.json'), 'w'), indent=1)
print('sign check (expect <0):', round(sign_check, 1))
print(M.round(1).to_string()); print(CM.round(2).to_string()); print(W.round(0).to_string())
print(open(os.path.join(O, 'tt_swath_check.json')).read())
