"""19_fracture_statistics.py - Section 4.4 and Table 2 (fracture traces).

Reproduces every fracture statistic quoted in Section 4.4: sample description,
length-weighted axial mean, R, bootstrap intervals, Rayleigh and Monte-Carlo
uniformity tests, the west-east difference, the angle to Y, the formation check
(TMP only, polygon area per formation), the 90% distance, the sheet-fault directions within 250 m, the two-sample Watson U2 test and the stream-alignment check.

Inputs (same folder or path given as first argument):
  Fracture_data_complete_West_East.csv  one row per trace (zone, id, strike_deg, path_length_m, dist_core_m)
  Fracture_vertices_West_East.csv       trace vertices in UTM 49S (uid, vertex, E, N)
  fracture_vs_channel.csv               azimuth of the nearest stream cell per trace (chan_az, dang)
  01_formasi_geologi.shp                formations digitised from the geological sheets (column 'formasi')
  05_zona_sesar_interpretasi.shp        west and east fault-zone polygons
  02_sesar_peta_geologi.shp             fault lines of the geological sheets (column 'cek' = 1 marks doubtful lines)
Output: fracture_statistics_results.csv
Every test uses its own random generator with seed 42, so results do not depend on the order of the tests.
"""
import sys, os
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import LineString

B = sys.argv[1] if len(sys.argv) > 1 else '.'
NB, NP, SEED = 5000, 10000, 42
Y = {'West': 25.654, 'East': 31.178}          # long axes of the fault-zone polygons (deg)

def wrap(d):            # signed axial difference in (-90, 90]
    return ((np.asarray(d) + 90) % 180) - 90

def axial_mean(a, L):
    t = np.radians(2 * np.asarray(a)); C = (L * np.cos(t)).sum(); S = (L * np.sin(t)).sum()
    return (np.degrees(np.arctan2(S, C)) / 2) % 180, np.hypot(C, S) / L.sum()

def boot_dev(a, L, rng):  # bootstrap deviations of the axial mean from the sample mean
    mu, _ = axial_mean(a, L); n = len(a)
    return np.array([wrap(axial_mean(a[i], L[i])[0] - mu) for i in (rng.integers(0, n, n) for _ in range(NB))])

def rayleigh_p(a):        # Rayleigh test on doubled angles; p from Mardia & Jupp (2000) Eq. 6.3.7 (Wilkie 1983)
    t = np.radians(2 * np.asarray(a)); n = len(t); Rn = np.hypot(np.cos(t).sum(), np.sin(t).sum())
    return min(1.0, np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - Rn ** 2)) - (1 + 2 * n)))

def weighted_R_p(L, R, rng):
    sims = []
    for _ in range(NP):
        t = np.radians(2 * rng.uniform(0, 180, len(L)))
        sims.append(np.hypot((L * np.cos(t)).sum(), (L * np.sin(t)).sum()) / L.sum())
    return (np.sum(np.array(sims) >= R) + 1) / (NP + 1)

def watson_u2(x, y):
    x = np.radians(2 * np.asarray(x)) % (2 * np.pi); y = np.radians(2 * np.asarray(y)) % (2 * np.pi)
    n1, n2 = len(x), len(y); N = n1 + n2; z = np.concatenate([x, y]); g = np.concatenate([np.ones(n1), np.zeros(n2)])
    g = g[np.argsort(z, kind='stable')]; d = np.cumsum(g) / n1 - np.cumsum(1 - g) / n2
    return n1 * n2 / N ** 2 * ((d ** 2).sum() - d.sum() ** 2 / N)

def watson_perm(x, y, rng):
    u = watson_u2(x, y); z = np.concatenate([x, y]); c = 0
    for _ in range(NP):
        p = rng.permutation(len(z)); c += watson_u2(z[p[:len(x)]], z[p[len(x):]]) >= u
    return u, (c + 1) / (NP + 1)

def fmt(az):
    az = az % 180
    return f"N{az:.1f}E" if az <= 90 else f"N{180 - az:.1f}W"

fd = pd.read_csv(os.path.join(B, 'Fracture_data_complete_West_East.csv'))
fv = pd.read_csv(os.path.join(B, 'Fracture_vertices_West_East.csv'))
fc = pd.read_csv(os.path.join(B, 'fracture_vs_channel.csv'))
fm = gpd.read_file(os.path.join(B, '01_formasi_geologi.shp')).to_crs(32749)
fz = gpd.read_file(os.path.join(B, '05_zona_sesar_interpretasi.shp')).to_crs(32749)

# formation at the midpoint of each trace (along the digitised path)
lines = [(u, LineString(zip(g.sort_values('vertex').E, g.sort_values('vertex').N))) for u, g in fv.groupby('uid', sort=False)]
mid = gpd.GeoDataFrame({'uid': [u for u, _ in lines]}, geometry=[l.interpolate(0.5, normalized=True) for _, l in lines], crs=32749)
j = gpd.sjoin(mid, fm[['formasi', 'geometry']], how='left', predicate='within')
fd['fm'] = fd.uid.map(j[~j.index.duplicated()].set_index('uid').formasi)
fc['zone'] = fc.side.str.split().str[0]
fd = fd.merge(fc[['zone', 'line_id', 'chan_az', 'dang']], left_on=['zone', 'id'], right_on=['zone', 'line_id'], how='left')
assert len(fd) == 123 and fd.dang.notna().all() and fd.fm.notna().all()

out = []
def put(key, value): out.append((key, value))

for z in ('West', 'East'):
    s = fd[fd.zone == z]; a = s.strike_deg.values; L = s.path_length_m.values
    mu, R = axial_mean(a, L); dev = boot_dev(a, L, np.random.default_rng(SEED)); lo, hi = np.percentile(dev, [2.5, 97.5])
    put(f'{z} n', len(s)); put(f'{z} total length m', round(L.sum())); put(f'{z} median length m', round(np.median(L)))
    put(f'{z} median midpoint distance to polygon axis m', round(s.dist_core_m.median()))
    put(f'{z} axial mean', fmt(mu)); put(f'{z} axial mean deg', round(mu, 1)); put(f'{z} R', round(R, 3))
    put(f'{z} 95% interval of mean', f'{fmt(mu + lo)} to {fmt(mu + hi)}')
    put(f'{z} Rayleigh p (counts)', round(rayleigh_p(a), 4))
    put(f'{z} length-weighted R vs uniform p', round(weighted_R_p(L, R, np.random.default_rng(SEED)), 4))
    ang = (mu - Y[z]) % 180      # clockwise angle from Y
    put(f'{z} mean measured clockwise from Y deg (95%)', f'{ang:.0f} ({ang + lo:.0f} to {ang + hi:.0f})')
    put(f'{z} mean minus Y signed deg (95%)', f'{wrap(mu - Y[z]):.1f} ({wrap(mu - Y[z]) + lo:.0f} to {wrap(mu - Y[z]) + hi:.0f})')
    t = fd[(fd.zone == z) & (fd.fm == 'TMP')]; mt, Rt = axial_mean(t.strike_deg.values, t.path_length_m.values)
    put(f'{z} traces per formation', fd[fd.zone == z].fm.value_counts().to_dict()); put(f'{z} TMP only: n, mean, R', f'{len(t)}, {fmt(mt)}, {Rt:.3f}')

w = fd[fd.zone == 'West']; e = fd[fd.zone == 'East']
mw, _ = axial_mean(w.strike_deg.values, w.path_length_m.values); me, _ = axial_mean(e.strike_deg.values, e.path_length_m.values)
d0 = wrap(mw - me); rng = np.random.default_rng(SEED); bd = []
for _ in range(NB):
    i = rng.integers(0, len(w), len(w)); k = rng.integers(0, len(e), len(e))
    bd.append(wrap(wrap(axial_mean(w.strike_deg.values[i], w.path_length_m.values[i])[0] - axial_mean(e.strike_deg.values[k], e.path_length_m.values[k])[0]) - d0))
lo, hi = np.percentile(bd, [2.5, 97.5]); put('West minus East mean deg (95%)', f'{d0:.1f} ({d0 + lo:.0f} to {d0 + hi:.0f})')
u, p = watson_perm(w.strike_deg.values, e.strike_deg.values, np.random.default_rng(SEED)); put('Watson U2 all traces (p)', f'{u:.3f} ({p:.4f})')
u, p = watson_perm(w[w.fm == 'TMP'].strike_deg.values, e[e.fm == 'TMP'].strike_deg.values, np.random.default_rng(SEED)); put('Watson U2 TMP only (p)', f'{u:.3f} ({p:.4f})')

for z in ('West', 'East'):
    s = fd[fd.zone == z]; fa = s.strike_deg.values; ca = s.chan_az.values; d = np.abs(wrap(fa - ca)); rng = np.random.default_rng(SEED)
    sims = [np.abs(wrap(fa - rng.permutation(ca))) for _ in range(NP)]
    m_sim = np.array([x.mean() for x in sims]); f_sim = np.array([(x <= 15).mean() for x in sims])
    put(f'{z} mean acute angle to stream deg (expected)', f'{d.mean():.1f} ({m_sim.mean():.1f})')
    put(f'{z} p (more stream-parallel than chance)', round((np.sum(m_sim <= d.mean()) + 1) / (NP + 1), 4))
    put(f'{z} fraction within 15 deg (expected)', f'{(d <= 15).mean():.2f} ({f_sim.mean():.2f})')

for thr in (10, 15, 20):
    s = e[e.dang > thr]; a = s.strike_deg.values; L = s.path_length_m.values; mu, R = axial_mean(a, L)
    u, p = watson_perm(w.strike_deg.values, a, np.random.default_rng(SEED))
    put(f'East without traces within {thr} deg of stream: n, mean, R', f'{len(s)}, {fmt(mu)}, {R:.2f}')
    put(f'East without {thr} deg: Rayleigh p, length-weighted p', f'{rayleigh_p(a):.4f}, {weighted_R_p(L, R, np.random.default_rng(SEED)):.4f}')
    put(f'East without {thr} deg: Watson U2 vs West (p)', f'{u:.3f} ({p:.4f})')

# --- added 27 Nov 2026: remaining Section 2 / 4.4 / Table I quantities ---
sf = gpd.read_file(os.path.join(B, '02_sesar_peta_geologi.shp')).to_crs(32749)
for z, poly in zip(fz.zone.str.split().str[0], fz.geometry):
    s = fd[fd.zone == z].sort_values('dist_core_m'); c = s.path_length_m.cumsum() / s.path_length_m.sum()
    put(f'{z} distance within which 90% of trace length lies m', round(s.dist_core_m.values[np.searchsorted(c.values, 0.9)]))
    area = fm.geometry.intersection(poly).area.groupby(fm.formasi.values).sum() / poly.area * 100
    put(f'{z} polygon area per formation %', {k: round(v, 1) for k, v in area[area > 0.05].items()})
    # sheet faults within 250 m: pieces clipped to the 250 m buffer, doubtful lines (cek = 1) excluded,
    # each piece represented by its end-to-end chord and weighted by its length
    clip = sf[sf.cek == 0].geometry.intersection(poly.buffer(250)); clip = clip[~clip.is_empty]
    pa, pl = [], []
    for g in clip:
        for q in (g.geoms if hasattr(g, 'geoms') else [g]):
            (x0, y0), (x1, y1) = q.coords[0], q.coords[-1]; pa.append(np.degrees(np.arctan2(x1 - x0, y1 - y0)) % 180); pl.append(q.length)
    pa, pl = np.array(pa), np.array(pl); ms, _ = axial_mean(pa, pl)
    put(f'{z} sheet faults within 250 m: mean, pieces, length km', f'{fmt(ms)}, {len(pa)}, {pl.sum() / 1000:.1f}')
    put(f'{z} doubtful sheet-fault lines within 250 m', int(sf[sf.cek == 1].intersects(poly.buffer(250)).sum()))
    a = fd[fd.zone == z].strike_deg.values; L = fd[fd.zone == z].path_length_m.values; mu, _ = axial_mean(a, L)
    lo, hi = np.percentile(boot_dev(a, L, np.random.default_rng(SEED)), [2.5, 97.5])
    put(f'{z} mean minus sheet faults signed deg (95%)', f'{wrap(mu - ms):.1f} ({wrap(mu - ms) + lo:.0f} to {wrap(mu - ms) + hi:.0f})')

res = pd.DataFrame(out, columns=['quantity', 'value']); res.to_csv('fracture_statistics_results.csv', index=False)
print(res.to_string(index=False))
