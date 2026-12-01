"""common.py - shared paths, frame transform and axial statistics (Wadaslintang Q2 v3).
All coordinates EPSG:32749 (UTM 49S). Azimuths in degrees clockwise from north.
"""
import os, numpy as np, geopandas as gpd, rasterio
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INP  = os.path.join(ROOT, '00_input')
OUT  = os.path.join(ROOT, 'outputs')
CRS  = 32749
DEM  = os.path.join(INP, 'DEMNAS_8m_UTM49S_Wadaslintang.tif')

def shp(name):
    """read an input layer by folder name and reproject to UTM 49S"""
    p = os.path.join(INP, name, name + '.shp')
    if name == 'SHP_ksn_sekitar_sesar':
        raise ValueError('use explicit path')
    return gpd.read_file(p).to_crs(CRS)

def outdir(sub):
    d = os.path.join(OUT, sub); os.makedirs(d, exist_ok=True); return d

def read_dem():
    with rasterio.open(DEM) as r:
        z = r.read(1).astype('float64'); tr = r.transform; nod = r.nodata; prof = r.profile
    if nod is not None: z[z == nod] = np.nan
    z[z < -100] = np.nan
    return z, tr, prof

def sample_bilinear(z, tr, E, N):
    """bilinear interpolation of grid z at map coordinates (E,N)"""
    from scipy.ndimage import map_coordinates
    col = (E - tr.c) / tr.a - 0.5
    row = (N - tr.f) / tr.e - 0.5
    zz = np.where(np.isnan(z), -9999, z)
    v = map_coordinates(zz, [row.ravel(), col.ravel()], order=1, mode='constant', cval=-9999).reshape(np.shape(E))
    v[v < -100] = np.nan
    return v

# ---------- swath / fault frame (Eq. 1 of the manuscript) ----------
# axis = centre line of SWATH_AREA_rect (N25.865 E, 8960 m); origin = SW end of the axis
AX_E0, AX_N0 = 368043.89, 9162997.45      # 'Sumbu Baru' vertex 1 (SW)
AX_E1, AX_N1 = 371952.88, 9171060.17      # 'Sumbu Baru' vertex 2 (NE)
AX_AZ = np.degrees(np.arctan2(AX_E1 - AX_E0, AX_N1 - AX_N0)) % 180
AX_LEN = np.hypot(AX_E1 - AX_E0, AX_N1 - AX_N0)
SW_WID = 4285.501239                       # rectangle width (m), from SWATH_AREA_rect.wid_m

def to_frame(E, N, az=None, E0=None, N0=None):
    """s = along-axis (NNE positive), x = across-axis (ESE positive)"""
    az = AX_AZ if az is None else az; E0 = AX_E0 if E0 is None else E0; N0 = AX_N0 if N0 is None else N0
    t = np.radians(az)
    s = (E - E0) * np.sin(t) + (N - N0) * np.cos(t)
    x = (E - E0) * np.cos(t) - (N - N0) * np.sin(t)
    return s, x

def from_frame(s, x, az=None, E0=None, N0=None):
    az = AX_AZ if az is None else az; E0 = AX_E0 if E0 is None else E0; N0 = AX_N0 if N0 is None else N0
    t = np.radians(az)
    E = E0 + s * np.sin(t) + x * np.cos(t)
    N = N0 + s * np.cos(t) - x * np.sin(t)
    return E, N

# ---------- axial (orientation) statistics, Mardia & Jupp 2000 ----------
def axial_mean(az, w=None):
    """length-weighted axial mean by doubled angles; returns mean (0-180), R, circular SD"""
    az = np.asarray(az, float); w = np.ones_like(az) if w is None else np.asarray(w, float)
    C = np.sum(w * np.cos(np.radians(2 * az))) / w.sum()
    S = np.sum(w * np.sin(np.radians(2 * az))) / w.sum()
    R = np.hypot(C, S); m = (np.degrees(np.arctan2(S, C)) / 2) % 180
    sd = np.degrees(np.sqrt(-2 * np.log(max(R, 1e-12)))) / 2
    return m, R, sd, C, S

def dang(a, b):
    """signed axial difference a-b in (-90, 90]; negative = a is counter-clockwise of b"""
    return ((np.asarray(a) - np.asarray(b) + 90) % 180) - 90

def seg_azimuth(geom):
    """end-to-end chord azimuth (0-180) of a LineString"""
    c = list(geom.coords); (e0, n0), (e1, n1) = c[0][:2], c[-1][:2]
    return np.degrees(np.arctan2(e1 - e0, n1 - n0)) % 180

def polygon_long_axis(poly):
    """azimuth (0-180) and length of the long side of the minimum rotated rectangle"""
    r = poly.minimum_rotated_rectangle; c = list(r.exterior.coords)
    sides = [(np.hypot(c[i+1][0]-c[i][0], c[i+1][1]-c[i][1]), np.degrees(np.arctan2(c[i+1][0]-c[i][0], c[i+1][1]-c[i][1])) % 180) for i in range(4)]
    L, az = max(sides); W = min(sides)[0]
    return az, L, W

def hillshade(z, dx=8.0, az=315, alt=45):
    gy, gx = np.gradient(z, dx)
    slope = np.arctan(np.hypot(gx, gy)); aspect = np.arctan2(-gx, gy)
    a = np.radians(360 - az + 90); el = np.radians(alt)
    hs = np.sin(el) * np.cos(slope) + np.cos(el) * np.sin(slope) * np.cos(a - aspect)
    return np.clip(hs, 0, 1)
