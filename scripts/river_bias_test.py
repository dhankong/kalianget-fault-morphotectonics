"""River-bias test of fracture azimuth vs local channel azimuth, and Watson U2 re-test (West vs East).
Inputs: fractures_qgis.gpkg (layer fracture_lines, EPSG:32749) and streams_area_ge_0p1km2.shp (EPSG:32749).
Usage: python river_bias_test.py <fractures_qgis.gpkg> <streams.shp> <outdir>
Seed 42. Outputs: fracture_vs_channel.csv, river_bias_summary.csv, watson_retest_summary.csv"""
import sys, numpy as np, pandas as pd, geopandas as gpd
from shapely.strtree import STRtree
gpkg, shp, out = sys.argv[1:4]
rng = np.random.default_rng(42)
fl = gpd.read_file(gpkg, layer='fracture_lines')
s = gpd.read_file(shp)
from shapely.ops import linemerge, unary_union
sr0 = s[(s.reservoir == 0) & (s.geometry.length > 0)]
mg = linemerge(unary_union(list(sr0.geometry.values)))   # merge 8 m D8 steps into continuous channels
sr = gpd.GeoDataFrame(geometry=list(mg.geoms) if hasattr(mg, 'geoms') else [mg], crs=s.crs)
sr['area_km2'] = np.nan
tree = STRtree(sr.geometry.values)
az = lambda dx, dy: np.degrees(np.arctan2(dx, dy)) % 180
HALF = 150  # m, half-window along the merged channel; raw D8 steps give azimuths quantised to 45 deg
def chan_az(pt, half=HALF):
    i = tree.nearest(pt); ln = sr.geometry.iloc[i]
    d = ln.project(pt); a = ln.interpolate(max(d-half, 0)); b = ln.interpolate(min(d+half, ln.length))
    return ln.distance(pt), az(b.x-a.x, b.y-a.y), np.nan
rows = []
for _, r in fl.iterrows():
    ln = r.geometry; mid = ln.interpolate(0.5, normalized=True); c = list(ln.coords)
    fa = az(c[-1][0]-c[0][0], c[-1][1]-c[0][1]); dist, ca, A = chan_az(mid)
    d = abs(fa-ca) % 180; d = min(d, 180-d)
    rows.append(dict(side=r.side, line_id=r.line_id, length_m=r.length_m, frac_az=fa, chan_az=ca, dist_m=dist, A_km2=A, dang=d))
D = pd.DataFrame(rows); D.to_csv(f'{out}/fracture_vs_channel.csv', index=False)
dd = lambda f, c: np.minimum(np.abs(f-c) % 180, 180-np.abs(f-c) % 180)
def stat(sub, k=10000):
    f, c = sub.frac_az.values, sub.chan_az.values; o = dd(f, c); ms = []; ps = []
    for _ in range(k):
        q = dd(f, rng.permutation(c)); ms.append(q.mean()); ps.append((q <= 15).mean())
    ms, ps = np.array(ms), np.array(ps)
    return dict(n=len(f), mean_dang=round(o.mean(), 1), expected_random=round(ms.mean(), 1),
                p_more_parallel=round((ms <= o.mean()).mean(), 4), frac_le15=round((o <= 15).mean(), 2), exp_frac_le15=round(ps.mean(), 2))
W = D[D.side.str.startswith('West')]; E = D[D.side.str.startswith('East')]
rb = []
for nm, sub in [('West', W), ('East', E), ('East_dist<=25m', E[E.dist_m <= 25]), ('West_dist<=25m', W[W.dist_m <= 25])]:
    rb.append(dict(subset=nm, **stat(sub)))
pd.DataFrame(rb).to_csv(f'{out}/river_bias_summary.csv', index=False)
def watson(a, b):
    x = np.radians(2*a) % (2*np.pi); y = np.radians(2*b) % (2*np.pi); n, m = len(x), len(y); N = n+m
    z = np.r_[x, y]; lab = np.r_[np.zeros(n), np.ones(m)]; l = lab[np.argsort(z, kind='stable')]
    d = np.cumsum(l == 0)/n - np.cumsum(l == 1)/m
    return (n*m/N**2)*(np.sum(d**2)-np.sum(d)**2/N)
def perm(a, b, k=5000):
    u = watson(a, b); p = np.r_[a, b]; n = len(a); c = 0
    for _ in range(k):
        q = rng.permutation(p); c += watson(q[:n], q[n:]) >= u
    return round(u, 3), round((c+1)/(k+1), 4)
def axm(a):
    t = np.radians(2*a); C, S = np.cos(t).sum(), np.sin(t).sum(); return round((np.degrees(np.arctan2(S, C))/2) % 180, 1), round(np.hypot(C, S)/len(t), 2)
cases = [('All lines', W, E), ('East dang>15', W, E[E.dang > 15]), ('Both dang>15', W[W.dang > 15], E[E.dang > 15]),
         ('East dang>10', W, E[E.dang > 10]), ('East dang>20', W, E[E.dang > 20]), ('East dist>10m', W, E[E.dist_m > 10])]
wr = []
for nm, w, e in cases:
    u, p = perm(w.frac_az.values, e.frac_az.values); mw, Rw = axm(w.frac_az.values); me, Re = axm(e.frac_az.values)
    wr.append(dict(case=nm, n_west=len(w), n_east=len(e), U2=u, p_perm=p, west_mean=mw, west_R=Rw, east_mean=me, east_R=Re))
pd.DataFrame(wr).to_csv(f'{out}/watson_retest_summary.csv', index=False)
print(pd.DataFrame(rb).to_string()); print(pd.DataFrame(wr).to_string())
