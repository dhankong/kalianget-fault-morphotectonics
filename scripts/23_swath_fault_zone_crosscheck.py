"""23_swath_fault_zone_crosscheck.py - cross-check of Section 4.1 (supports text; no new evidence).
(1) Per 500 m sub-swath (TopoToolbox swath, same as script 10): all local minima of the mean profile within |x|<1.5 km (prominence >= 10 m).
    Question: is the 1.5 km jump a lateral shift of ONE valley or a switch between TWO co-existing minima?
(2) Per sub-swath: across-axis extent (x) of the west / east fault-zone polygons (own interpretation) and whether the trough lies inside one of them."""
import os, sys, numpy as np, pandas as pd
from scipy.signal import find_peaks
from shapely.geometry import Polygon, box
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '10_swath_topotoolbox.py'), encoding='utf8').read()
exec(src[:src.index('Lthird = L/3')])          # dem, d, S, X, swath(), metrics(), C
lay = {'WFZ': C.shp('WEST FAULT ZONE'), 'EFZ': C.shp('EAST FAULT ZONE')}
def frame_poly(g):
    out = []
    for geom in g.geometry:
        for pg in (geom.geoms if geom.geom_type == 'MultiPolygon' else [geom]):
            s, x = C.to_frame(np.array(pg.exterior.coords)[:, 0], np.array(pg.exterior.coords)[:, 1]); out.append(Polygon(np.c_[s, x]))
    return out
FP = {k: frame_poly(g) for k, g in lay.items()}
rows = []
for b in range(int(np.ceil(L/500))):
    p = swath((S >= b*500) & (S < (b+1)*500)); p = p.assign(mean=p['mean'].rolling(5, center=True, min_periods=1).mean())
    m = metrics(p); xv = p.x_m.values; z = p['mean'].values; w = (np.abs(xv) < 1500) & np.isfinite(z)
    xs, zs = xv[w], z[w]; pk, pr = find_peaks(-zs, prominence=10)
    order = np.argsort(zs[pk]); mins = [(xs[pk[i]], zs[pk[i]], pr['prominences'][i]) for i in order]
    r = dict(sub=b+1, s_centre_m=(b+0.5)*500, trough_x=m['trough_x'], trough_z=m['trough_z'], n_minima=len(mins))
    for j in range(2):
        if j < len(mins): r[f'min{j+1}_x'], r[f'min{j+1}_z'], r[f'min{j+1}_prom'] = [round(float(v), 1) for v in mins[j]]
    band = box(b*500, -5000, (b+1)*500, 5000)
    for k, polys in FP.items():
        xs_ = []
        for pg in polys:
            ii = pg.intersection(band)
            if not ii.is_empty:
                for gg in (ii.geoms if hasattr(ii, 'geoms') else [ii]):
                    if gg.geom_type == 'Polygon': xs_ += list(np.array(gg.exterior.coords)[:, 1])
        r[f'{k}_x_min'], r[f'{k}_x_max'] = (round(min(xs_), 1), round(max(xs_), 1)) if xs_ else (np.nan, np.nan)
    r['trough_inside'] = ';'.join(k for k in FP if r[f'{k}_x_min'] <= r['trough_x'] <= r[f'{k}_x_max'])
    rows.append(r)
R = pd.DataFrame(rows); O2 = C.outdir('23_swath_crosscheck'); R.to_csv(os.path.join(O2, 'swath_subswath_minima_and_fault_zones.csv'), index=False)
pd.set_option('display.width', 250); print(R.round(1).to_string())
