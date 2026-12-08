"""Real-terrain inputs: Copernicus GLO-90/30 DEM, ESA WorldCover water, Nile centrelines, chainage.

Everything is reprojected to UTM zone 36N (EPSG:32636) so distances are metres.
No barrage coordinates are read anywhere in this module.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.transform import from_origin, rowcol, xy
from rasterio.warp import reproject, transform as warp_transform, transform_bounds
from scipy import ndimage as ndi

UTM = "EPSG:32636"
WGS84 = "EPSG:4326"
WC_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
GDAL_ENV = dict(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4")

# Anchor points that only say where the river *is* (from the water mask), not where structures are.
ANCHORS = {
    "aswan": (32.895, 24.105),          # Nile at Aswan city, downstream of the dams
    "apex": (31.118, 30.200),           # Rosetta/Damietta bifurcation area
    "rosetta_mouth": (30.360, 31.455),
    "damietta_mouth": (31.845, 31.515),
}


def lonlat_to_utm(lon, lat):
    x, y = warp_transform(WGS84, UTM, np.atleast_1d(lon), np.atleast_1d(lat))
    return np.asarray(x), np.asarray(y)


def utm_to_lonlat(x, y):
    lon, lat = warp_transform(UTM, WGS84, np.atleast_1d(x), np.atleast_1d(y))
    return np.asarray(lon), np.asarray(lat)


def utm_grid(bounds_ll, res):
    l, b, r, t = transform_bounds(WGS84, UTM, *bounds_ll, densify_pts=50)
    l, b = np.floor(l / res) * res, np.floor(b / res) * res
    r, t = np.ceil(r / res) * res, np.ceil(t / res) * res
    W, H = int(round((r - l) / res)), int(round((t - b) / res))
    return from_origin(l, t, res, res), (H, W)


def dem_to_utm(tile_dir, bounds_ll, res=90.0):
    files = sorted(glob.glob(os.path.join(tile_dir, "*.tif")))
    srcs = [rasterio.open(f) for f in files]
    mosaic, mtrans = merge(srcs, bounds=bounds_ll, nodata=-9999)
    crs = srcs[0].crs
    for s in srcs:
        s.close()
    transform, shape = utm_grid(bounds_ll, res)
    dst = np.full(shape, np.nan, np.float32)
    reproject(mosaic[0].astype(np.float32), dst, src_transform=mtrans, src_crs=crs, src_nodata=-9999,
              dst_transform=transform, dst_crs=UTM, dst_nodata=np.nan, resampling=Resampling.bilinear)
    return dst, transform


def worldcover_water(bounds_ll, transform, shape, tiles=("N24E030", "N27E030", "N30E030", "N30E027"), ovr_factor=8):
    """Permanent-water fraction (class 80) on the UTM grid, read from COG overviews (~75 m)."""
    acc = np.zeros(shape, np.float32)
    with rasterio.Env(**GDAL_ENV):
        for tile in tiles:
            url = WC_URL.format(tile=tile)
            try:
                with rasterio.open(url) as src:
                    win = rasterio.windows.from_bounds(*bounds_ll, transform=src.transform)
                    win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
                    out_shape = (max(1, int(win.height // ovr_factor)), max(1, int(win.width // ovr_factor)))
                    cls = src.read(1, window=win, out_shape=out_shape, resampling=Resampling.nearest)
                    wtrans = rasterio.windows.transform(win, src.transform) * rasterio.Affine.scale(
                        win.width / out_shape[1], win.height / out_shape[0])
                    water = (cls == 80).astype(np.float32)
                    dst = np.zeros(shape, np.float32)
                    reproject(water, dst, src_transform=wtrans, src_crs=src.crs, dst_transform=transform,
                              dst_crs=UTM, resampling=Resampling.average, src_nodata=None, dst_nodata=0)
                    acc = np.maximum(acc, dst)
            except Exception as e:  # tile outside coverage
                print(f"  worldcover {tile}: skipped ({e.__class__.__name__})")
    return acc


def least_cost_path(cost, start_rc, end_rc):
    from skimage.graph import MCP_Geometric
    m = MCP_Geometric(cost, fully_connected=True)
    m.find_costs([start_rc], [end_rc])
    return np.array(m.traceback(end_rc))


def snap_to_water(water, rc, radius=40):
    r, c = rc
    r0, r1 = max(0, r - radius), min(water.shape[0], r + radius + 1)
    c0, c1 = max(0, c - radius), min(water.shape[1], c + radius + 1)
    sub = water[r0:r1, c0:c1]
    if not sub.any():
        return rc
    rr, cc = np.nonzero(sub)
    k = np.argmin((rr + r0 - r) ** 2 + (cc + c0 - c) ** 2)
    return int(rr[k] + r0), int(cc[k] + c0)


def resample_line(xs, ys, step):
    d = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]
    s = np.arange(0, d[-1], step)
    return np.interp(s, d, xs), np.interp(s, d, ys), s


def smooth_line(xs, ys, win_m, step):
    k = max(3, int(win_m / step) | 1)
    ker = np.ones(k) / k
    pad = k // 2
    xp = np.pad(xs, pad, mode="edge")
    yp = np.pad(ys, pad, mode="edge")
    return np.convolve(xp, ker, "valid"), np.convolve(yp, ker, "valid")


def centreline(water, dem, transform, a_ll, b_ll, coarse=2, step=200.0, smooth_m=1000.0, prefer_wide=True):
    """Least-cost path through the water mask between two anchor points (coarsened for speed)."""
    wet = water > 0.3
    wide = ndi.binary_erosion(wet, structure=np.ones((3, 3)), iterations=1)      # >= ~270 m wide: channels, not canals
    wide = ndi.binary_dilation(wide, structure=np.ones((3, 3)), iterations=1) & wet
    wc = wet[::coarse, ::coarse]
    wd = wide[::coarse, ::coarse]
    dc = dem[::coarse, ::coarse]
    land = 40.0 + np.clip(np.nan_to_num(dc, nan=500.0) - np.nanpercentile(dc, 5), 0, 200)
    cost = np.where(wd, 1.0, np.where(wc, 6.0 if prefer_wide else 1.0, land))
    ends = []
    for lon, lat in (a_ll, b_ll):
        x, y = lonlat_to_utm(lon, lat)
        r, c = rowcol(transform, x[0], y[0])
        ends.append(snap_to_water(wc, (r // coarse, c // coarse)))
    path = least_cost_path(cost, ends[0], ends[1])
    rows, cols = path[:, 0] * coarse + coarse // 2, path[:, 1] * coarse + coarse // 2
    xs, ys = xy(transform, rows, cols)
    xs, ys, _ = resample_line(np.asarray(xs), np.asarray(ys), step)
    xs, ys = smooth_line(xs, ys, smooth_m, step)
    xs, ys, s = resample_line(xs, ys, step)
    return xs, ys, s


def rasterize_line(xs, ys, transform, shape):
    r, c = rowcol(transform, xs, ys)
    r, c = np.clip(np.asarray(r), 0, shape[0] - 1), np.clip(np.asarray(c), 0, shape[1] - 1)
    idx = np.full(shape, -1, np.int32)
    idx[r, c] = np.arange(len(xs), dtype=np.int32)
    return idx


def assign_to_lines(lines, transform, shape, res):
    """Nearest centreline station for every pixel: (line_id, station_idx, distance_m)."""
    lab = np.full(shape, -1, np.int32)
    sta = np.full(shape, -1, np.int32)
    for k, (xs, ys) in enumerate(lines):
        idx = rasterize_line(xs, ys, transform, shape)
        m = idx >= 0
        lab[m], sta[m] = k, idx[m]
    dist, (ri, ci) = ndi.distance_transform_edt(lab < 0, sampling=res, return_indices=True)
    return lab[ri, ci], sta[ri, ci], dist.astype(np.float32)


def section_metrics(water, transform, xs, ys, half_width_m=3000.0, res=90.0, every=1):
    """Per-station channel width, number of wet threads and floodplain fraction along the normal."""
    tx, ty = np.gradient(xs), np.gradient(ys)
    nrm = np.hypot(tx, ty) + 1e-9
    nx, ny = -ty / nrm, tx / nrm
    offs = np.arange(-half_width_m, half_width_m + res / 2, res / 2)
    W, threads = np.zeros(len(xs)), np.zeros(len(xs))
    inv = ~transform
    for k in range(0, len(xs), every):
        px, py = xs[k] + offs * nx[k], ys[k] + offs * ny[k]
        cc, rr = inv * (px, py)
        rr, cc = np.clip(rr.astype(int), 0, water.shape[0] - 1), np.clip(cc.astype(int), 0, water.shape[1] - 1)
        wet = water[rr, cc] > 0.5
        mid = len(offs) // 2
        lab, nlab = ndi.label(wet)
        W[k] = wet.sum() * (res / 2)
        threads[k] = nlab
    return W, threads


def sinuosity(xs, ys, s, half_m=2000.0):
    out = np.ones(len(xs))
    step = s[1] - s[0]
    k = int(half_m / step)
    for i in range(len(xs)):
        a, b = max(0, i - k), min(len(xs) - 1, i + k)
        chord = np.hypot(xs[b] - xs[a], ys[b] - ys[a])
        out[i] = (s[b] - s[a]) / max(chord, 1.0)
    return out
