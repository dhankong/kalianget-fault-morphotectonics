"""12_ksn_tt_matched.py - apples-to-apples check: TopoToolbox ksn evaluated only at the 4,628 places of the earlier own-pipeline segments."""
import os, sys, json, numpy as np, pandas as pd, geopandas as gpd
from scipy.spatial import cKDTree
import statsmodels.formula.api as smf
sys.path.insert(0, os.path.dirname(__file__))
import common as C
O = os.path.join(C.OUT, '11_ksn_topotoolbox')
tt = pd.read_csv(os.path.join(O, 'tt_ksn_nodes.csv'))
cust = gpd.read_file(os.path.join(C.OUT, '02_ksn', 'ksn_v3.gpkg'), layer='ksn_points_all')
tree = cKDTree(np.c_[cust.geometry.x, cust.geometry.y]); dist, ix = tree.query(np.c_[tt.E, tt.N])
tt['dist_to_custom'] = dist; tt['matched'] = dist <= 12.0
print('TT nodes used', len(tt), '| within 12 m of an own-pipeline segment', int(tt.matched.sum()))
um = tt[~tt.matched]; print('unmatched: A km2 median', round(um.A_km2.median(), 2), 'vs matched', round(tt[tt.matched].A_km2.median(), 2), '| by formation', um.formasi.value_counts().to_dict())
print('unmatched side', um.side_ax.value_counts().to_dict(), '| |n| km median', round(um.absn_km.median(), 2), 'vs', round(tt[tt.matched].absn_km.median(), 2))
def prep(df):
    df = df.copy(); df['lnk'] = np.log(df.ksn)
    cc = df.groupby(['formasi', 'side_ax']).cell.nunique().unstack(fill_value=0)
    F = [f for f in cc.index if cc.loc[f].get('E', 0) >= 3 and cc.loc[f].get('W', 0) >= 3]
    d = df[df.formasi.isin(F)].copy(); d['lnk_n'] = d.lnk - d.formasi.map(d.groupby('formasi').lnk.median()); return d, F
def ratio(q):
    e = q.lnk_n[q.side_ax == 'E']; w = q.lnk_n[q.side_ax == 'W']
    return float(np.exp(np.median(e)-np.median(w))) if len(e) >= 5 and len(w) >= 5 else np.nan
def ratio_strat(q, nmin=5):
    num = den = 0.0
    for f, g in q.groupby('formasi'):
        e = g.lnk[g.side_ax == 'E']; w = g.lnk[g.side_ax == 'W']
        if len(e) < nmin or len(w) < nmin: continue
        wt = len(e)*len(w)/(len(e)+len(w)); num += wt*(np.median(e)-np.median(w)); den += wt
    return float(np.exp(num/den)) if den > 0 else np.nan
def inter(q):
    q = q.assign(E=(q.side_ax == 'E').astype(int))
    try: return float(np.exp(smf.ols('lnk_n ~ E*absn_km', q).fit().params['E:absn_km']))
    except Exception: return np.nan
def boot(q, fun, B=500, seed=42):
    rng = np.random.default_rng(seed); cells = q.cell.unique(); g = {c: q[q.cell == c] for c in cells}; o = []
    for _ in range(B): o.append(fun(pd.concat([g[c] for c in rng.choice(cells, len(cells))])))
    o = np.array(o, float); o = o[np.isfinite(o)]
    return (np.percentile(o, 2.5), np.percentile(o, 97.5)) if len(o) > 50 else (np.nan, np.nan)
rows = []
for nm, sub in [('TT all nodes', tt), ('TT nodes at own-pipeline locations (matched)', tt[tt.matched]), ('TT nodes not in own pipeline', tt[~tt.matched])]:
    d, F = prep(sub)
    if len(F) == 0: rows.append(dict(set=nm, note='no formation with >=3 cells per side')); continue
    r = dict(set=nm, formations=','.join(F), n=len(d), nE=int((d.side_ax == 'E').sum()), nW=int((d.side_ax == 'W').sum()))
    r['P0'] = ratio(d); r['P0_lo'], r['P0_hi'] = boot(d, ratio)
    for a, b in [(0, 1), (1, 2), (2, 3)]:
        q = d[(d.absn_km >= a) & (d.absn_km < b)]; r[f'E4_{a}-{b}'] = ratio_strat(q); r[f'E4_{a}-{b}_lo'], r[f'E4_{a}-{b}_hi'] = boot(q, ratio_strat)
    r['E4_int'] = inter(d); r['E4_int_lo'], r['E4_int_hi'] = boot(d, inter); rows.append(r)
R = pd.DataFrame(rows); R.to_csv(os.path.join(O, 'tt_ksn_matched_check.csv'), index=False)
pd.set_option('display.width', 250); print(R.round(2).T.to_string())
