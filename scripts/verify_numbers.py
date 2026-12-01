"""verify_numbers.py - recompute the numbers of the article that are not produced by one of the analysis scripts
(geometry of the layers, block areas, null-model fractions, swath metrics, ksn counts, rotated-block interval)
from the files of this repository, and compare them with the values printed in the article.
Usage: python scripts/verify_numbers.py     (needs numpy, pandas, scipy, geopandas)
"""
import os, numpy as np, pandas as pd, geopandas as gpd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda *a: os.path.join(ROOT, *a)
rows = []
def chk(name, value, article, tol):
    ok = abs(value - article) <= tol
    rows.append((name, round(float(value), 3), article, 'OK' if ok else 'DIFFERENT'))
def lyr(f): return gpd.read_file(J('data', 'interpretation', f)).to_crs(32749)
def mrr_sides(g):
    c = list(g.minimum_rotated_rectangle.exterior.coords)[:4]
    s = [(np.hypot(c[i+1][0]-c[i][0], c[i+1][1]-c[i][1]), np.degrees(np.arctan2(c[i+1][0]-c[i][0], c[i+1][1]-c[i][1])) % 180) for i in range(2)]
    return sorted(s, key=lambda t: -t[0])
# Section 2 / 3.1: swath rectangle, axis, fault-zone polygons
sw = mrr_sides(lyr('03_swath_rectangle.shp').geometry.iloc[0])
chk('swath length (km)', sw[0][0]/1e3, 8.96, 0.01); chk('swath width (km)', sw[1][0]/1e3, 4.29, 0.01); chk('swath cells (thousand)', sw[0][0]*sw[1][0]/64/1e3, 600, 1)
ax = list(lyr('04_sumbu_swath.shp').geometry.iloc[0].coords); chk('swath axis azimuth (N..E)', np.degrees(np.arctan2(ax[-1][0]-ax[0][0], ax[-1][1]-ax[0][1])) % 180, 25.9, 0.05)
wz = lyr('WEST_FAULT_ZONE.shp').geometry.iloc[0]; ez = lyr('EAST_FAULT_ZONE.shp').geometry.iloc[0]
for nm, g, L, W, Y in (('west', wz, 6261, 939, 25.65), ('east', ez, 10983, 1217, 31.18)):
    s = mrr_sides(g); chk(f'{nm} zone length (m)', s[0][0], L, 1); chk(f'{nm} zone width (m)', s[1][0], W, 1); chk(f'{nm} zone Y (N..E)', s[0][1], Y, 0.01)
# Section 3.4 / 5.3: blocks
rb = lyr('Rotation_Block.shp').geometry.iloc[0]; ub = lyr('Unrotated_Block.shp').geometry.iloc[0]
chk('RB area (km2)', rb.area/1e6, 3.1, 0.05); chk('UB area (km2)', ub.area/1e6, 3.8, 0.05)
chk('UB to west zone (km)', ub.distance(wz)/1e3, 1.4, 0.05); chk('RB to west zone (m, touches)', rb.distance(wz), 0, 1); chk('RB to east zone (km)', rb.distance(ez)/1e3, 0.6, 0.05)
th = np.radians(25.654); dx, dy = rb.centroid.x-wz.centroid.x, rb.centroid.y-wz.centroid.y; chk('RB centroid to west-zone axis (km)', abs(dx*np.cos(th)-dy*np.sin(th))/1e3, 0.6, 0.05)
# Section 4.3: crest segments, Welch interval
sg = pd.read_csv(J('results', '4.3_rotated_block', 'crest_segments_500m.csv')); a = sg[sg.block == 'RB'].az_mean.values; u = sg[sg.block == 'UB'].az_mean.values
d = a.mean()-u.mean(); se = np.sqrt(a.var(ddof=1)/len(a)+u.var(ddof=1)/len(u)); df = se**4/((a.var(ddof=1)/len(a))**2/(len(a)-1)+(u.var(ddof=1)/len(u))**2/(len(u)-1)); t = stats.t.ppf(0.975, df)
chk('RB crest N..E', a.mean(), 42.5, 0.05); chk('UB crest N..E', u.mean(), 71.9, 0.05); chk('difference', d, -29.4, 0.05); chk('interval low', d-t*se, -43.8, 0.05); chk('interval high', d+t*se, -15.0, 0.05); chk('Welch df', df, 6.4, 0.05)
chk('RB crest length (m)', sg[sg.block == 'RB'].length_m.sum(), 1855, 1); chk('UB crest length (m)', sg[sg.block == 'UB'].length_m.sum(), 3410, 1)
chk('RB chords', sg[sg.block == 'RB'].n_chords.sum(), 19, 0); chk('UB chords', sg[sg.block == 'UB'].n_chords.sum(), 35, 0)
# Section 5.3: window null model
w = pd.read_csv(J('results', '4.3_rotated_block', 'null_windows_3p5km2.csv')); p = pd.read_csv(J('results', '4.3_rotated_block', 'null_pairs_2to3p5km.csv'))
chk('null windows', len(w), 3526, 0); chk('pairs with difference >= 30 deg (%)', (p.abs_dgrain >= 30).mean()*100, 55, 0.5); chk('pairs CCW >= 30 deg, near window (%)', (p.signed_near_minus_far <= -30).mean()*100, 29, 0.5)
# Section 4.1: swath
m = pd.read_csv(J('results', '4.1_swath', 'tt_alongstrike_500m.csv')); chk('jump of the trough (m)', m.trough_x.diff().abs().max(), 1504, 1)
chk('west trough min (m)', -m.trough_x[m.trough_x < 0].max(), 881, 1); chk('west trough max (m)', -m.trough_x[m.trough_x < 0].min(), 985, 1)
chk('east trough min (m)', m.trough_x[m.trough_x > 0].min(), 439, 1); chk('east trough max (m)', m.trough_x[m.trough_x > 0].max(), 847, 1)
sm = pd.read_csv(J('results', '4.1_swath', 'tt_swath_metrics.csv'), index_col=0)
for sname, tx, dp in (('Seg1_SW', -1001, 41), ('Seg2_Centre', 703, 119), ('Seg3_NE', 511, 141)): chk(f'{sname} trough x (m)', sm.loc[sname, 'trough_x'], tx, 1); chk(f'{sname} trough depth (m)', sm.loc[sname, 'trough_depth'], dp, 1)
pr = pd.read_csv(J('results', '4.1_swath', 'tt_swath_profiles.csv')); c = pr[(pr.segment == 'Seg2_Centre') & (pr.x_m < 0) & (pr.x_m > -1500)]; r = c.loc[c['mean'].idxmax()]
chk('central ridge crest x (m)', -r.x_m, 410, 2); chk('central ridge crest elevation (m)', r['mean'], 398, 1)
ne = pr[pr.segment == 'Seg3_NE'].set_index('x_m')['mean']; f = lambda x: ne.iloc[np.abs(ne.index-x).argmin()]; chk('NE drop between x = 0 and 500 m (m)', f(0)-f(500), 97, 1.5)
# Section 4.2: ksn
nd = pd.read_csv(J('results', '4.2_ksn', 'ksn_nodes_script14b.csv')); chk('ksn nodes of the near-fault domain', len(nd), 7919, 0)
k = pd.read_csv(J('results', '4.2_ksn', 'ksn_P0_E4_results_script14b.csv')).set_index('code'); chk('East/West ratio', k.loc['P0', 'ratio'], 2.10, 0.005); chk('ratio CI low', k.loc['P0', 'ci_lo'], 1.54, 0.005); chk('ratio CI high', k.loc['P0', 'ci_hi'], 3.09, 0.005); chk('segments in TMP and TPP', k.loc['P0', 'n_seg'], 6284, 0)
n = pd.read_csv(J('results', '4.2_ksn', 'ksn_P0_E4_results_numpy_script02.csv')).set_index('code'); chk('NumPy estimator ratio', n.loc['P0', 'ratio'], 2.18, 0.005)
# Section 4.4: fracture statistics (script 19)
fs = pd.read_csv(J('results', '4.4_fracture', 'fracture_statistics_results.csv')).set_index('quantity').value.astype(str)
print(f"fracture_statistics_results.csv: {len(fs)} quantities (compare with Table I and Table S2)")
out = pd.DataFrame(rows, columns=['quantity', 'recomputed', 'article', 'status']); print(out.to_string(index=False)); print('\n%d checks, %d different' % (len(out), (out.status != 'OK').sum()))
