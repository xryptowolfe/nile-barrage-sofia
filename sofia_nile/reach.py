"""Real-terrain Nile main stem as a channel-fitted (s, n) strip, with barrage scenarios.

Geometry
    s = along-channel chainage of the blind-test centreline (Aswan -> Delta apex), n = offset
    along the normal of a 2 km-smoothed copy of that line.  GLO-90 elevation and the ESA
    WorldCover water mask are sampled bilinearly onto the strip.  The strip is solved as a
    Cartesian grid: curvature metric terms (1 - kappa n) are neglected.  `extract_strip` reports
    max |kappa n| over the wet cells so the approximation is quantified, not hidden.

Bathymetry (no ground truth, no modern water surface)
    Copernicus DEM stores a flattened water surface, not a bed, and today's surface already
    contains the backwater of the real barrages.  The bed is therefore built only from the
    land-based floodplain profile Z_fp(s) of the siting model:
        low water   z_lw(s) = Z_fp(s) - D_low                   (same D_low as the siting model)
        channel bed z_b     = z_lw - d_ch * min(1, e / e0)^0.5  (e = distance to the bank)
        land        z_b     = max(DEM, z_lw + freeboard)
Barrage
    A frictionless broad crest across the channel, crest = z_lw + H - 1.5 h_c(Q) so that at the
    design low flow the upstream pool sits at z_lw + H (the siting model's assumption), plus
    embankments H + 2 m above low water over the land cells of the same row.
Reference
    `gvf_profile` is an independent 1-D gradually-varied-flow (standard-step) solution on the
    same sections: it is the real-terrain cross-check of the 2-D Warp solver.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import geo

G = 9.81


# ----------------------------------------------------------------------------- geometry
def extract_strip(C, s_from, s_to, ds, dn, half_width, smooth_m=2000.0):
    """Strip whose axis is the 2 km-smoothed centreline, sampled uniformly in the smoothed arc length
    sigma (the solver's x).  `s` keeps the raw along-channel chainage of every station: the channel
    meanders inside the strip, so the 2-D flow path is ~ the raw length while the axis is shorter."""
    xs, ys, ss = C.lines["main"]
    step = float(np.median(np.diff(ss)))
    xsm = ndi.gaussian_filter1d(xs.astype(float), smooth_m / step, mode="nearest")
    ysm = ndi.gaussian_filter1d(ys.astype(float), smooth_m / step, mode="nearest")
    sig_st = np.r_[0.0, np.cumsum(np.hypot(np.diff(xsm), np.diff(ysm)))]
    a, b = np.interp([s_from, s_to], ss, sig_st)
    sig = np.arange(a, b + 0.5 * ds, ds)
    s = np.interp(sig, sig_st, ss)
    cx, cy = np.interp(sig, sig_st, xsm), np.interp(sig, sig_st, ysm)
    tx, ty = np.gradient(cx, sig), np.gradient(cy, sig)
    nrm = np.hypot(tx, ty) + 1e-12
    tx, ty = tx / nrm, ty / nrm
    kappa = tx * np.gradient(ty, sig) - ty * np.gradient(tx, sig)
    nn = int(round(2 * half_width / dn)) | 1
    n = (np.arange(nn) - (nn - 1) / 2) * dn
    X = cx[:, None] - n[None, :] * ty[:, None]          # left normal = (-ty, tx)
    Y = cy[:, None] + n[None, :] * tx[:, None]
    inv = ~C.T
    col, row = inv * (X.ravel(), Y.ravel())
    coords = [np.asarray(row).reshape(X.shape) - 0.5, np.asarray(col).reshape(X.shape) - 0.5]
    dem = np.where(np.isfinite(C.dem), C.dem, np.nan).astype(np.float32)
    fill = float(np.nanmax(dem))
    z = ndi.map_coordinates(np.nan_to_num(dem, nan=fill), coords, order=1, mode="nearest")
    w = ndi.map_coordinates(C.water.astype(np.float32), coords, order=1, mode="nearest") > 0.5
    lon_c, lat_c = geo.utm_to_lonlat(cx, cy)
    return {"s": s, "sigma": sig, "n": n, "ds": float(ds), "dn": float(dn), "X": X.astype(np.float64),
            "Y": Y.astype(np.float64), "dem": z.astype(np.float32), "water": w, "zfp": C.zfp_at("main", s),
            "kappa": kappa, "tx": tx, "ty": ty, "cx": cx, "cy": cy,
            "lon_c": np.asarray(lon_c), "lat_c": np.asarray(lat_c)}


def channel_mask(water):
    """Face-connected river channel: diagonal-only links (impassable for a finite-volume grid) are
    bridged by one cell, then the largest 4-connected component is kept."""
    wet = water.copy()
    for _ in range(2):
        a = wet[:-1, :-1] & wet[1:, 1:] & ~wet[1:, :-1] & ~wet[:-1, 1:]
        wet[1:, :-1] |= a
        b = wet[:-1, 1:] & wet[1:, :-1] & ~wet[:-1, :-1] & ~wet[1:, 1:]
        wet[:-1, :-1] |= b
    lab, _ = ndi.label(wet)
    sz = np.bincount(lab.ravel())
    sz[0] = 0
    keep = lab == sz.argmax()
    gaps = np.nonzero(~keep.any(1))[0]
    return keep, gaps


def bathymetry(strip, d_low=6.0, d_ch=3.0, e0=150.0, freeboard=0.5):
    s, n, ds, dn = strip["s"], strip["n"], strip["ds"], strip["dn"]
    zlw = strip["zfp"] - d_low
    wet, gaps = channel_mask(strip["water"])
    if gaps.size:                                       # report, never silently patch
        raise ValueError(f"channel not continuous at {gaps.size} sections, e.g. s={s[gaps[:5]] / 1000} km")
    e = ndi.distance_transform_edt(wet, sampling=(ds, dn))
    zch = zlw[:, None] - d_ch * np.minimum(1.0, e / e0) ** 0.5
    zb = np.where(wet, zch, np.maximum(strip["dem"], zlw[:, None] + freeboard))
    metric = np.abs(strip["kappa"][:, None] * n[None, :])[wet]
    return {"zb": zb.astype(np.float32), "wet": wet, "zlw": zlw, "channel_cells": int(wet.sum()),
            "metric_max": float(metric.max()), "metric_p99": float(np.percentile(metric, 99)),
            "channel_width_m": wet.sum(1) * dn}


def barrage_bed(bathy, s, sites_km, Q, H=4.0, embank=2.0):
    """Add barrages; returns (zb, sill mask, list of crest records)."""
    zb = bathy["zb"].copy()
    wet, zlw = bathy["wet"], bathy["zlw"]
    sill = np.zeros_like(wet)
    recs = []
    for s0 in sorted(sites_km):
        i = int(np.argmin(np.abs(s - s0 * 1000.0)))
        if i <= 1 or i >= len(s) - 2:
            continue
        W = float(bathy["channel_width_m"][i])
        hc = ((Q / W) ** 2 / G) ** (1.0 / 3.0)
        crest = float(zlw[i] + H - 1.5 * hc)
        zb[i, wet[i]] = np.maximum(zb[i, wet[i]], crest)
        zb[i, ~wet[i]] = np.maximum(zb[i, ~wet[i]], zlw[i] + H + embank)
        sill[i, wet[i]] = True
        recs.append({"site_km": float(s0), "i": i, "s_km": float(s[i] / 1000), "crest": crest, "hc": float(hc),
                     "width_m": W, "target_pool": float(zlw[i] + H)})
    return zb, sill, recs


# ----------------------------------------------------------------------------- 1-D reference
def _conveyance(zrow, e, dn, n_man):
    h = np.maximum(e - zrow, 0.0)
    return ((h ** (5.0 / 3.0)) / n_man).sum() * dn


def gvf_profile(zb, s, dn, n_man, Q, eta_out, sills):
    """Standard-step backwater from the outlet, with critical control at each frictionless crest.

    s: along-channel chainage of each section (true channel length between sections);
    n_man: scalar or per-cell (ns, nn) Manning roughness (frictionless crest cells are skipped)."""
    ns = len(s)
    nm = np.broadcast_to(np.asarray(n_man, float), zb.shape)
    nm = np.where(nm > 0, nm, 1e-3)
    eta = np.empty(ns)
    eta[-1] = eta_out
    crest_at = {r["i"]: r for r in sills}
    for i in range(ns - 2, -1, -1):
        if i in crest_at:                        # crest cell: no friction, critical if free
            r = crest_at[i]
            eta[i] = max(eta[i + 1], r["crest"] + r["hc"])
            continue
        if (i + 1) in crest_at:                  # upstream face of a crest: energy control
            r = crest_at[i + 1]
            eta[i] = max(eta[i + 1], r["crest"] + 1.5 * r["hc"])
            continue
        ds = float(s[i + 1] - s[i])
        K1 = _conveyance(zb[i + 1], eta[i + 1], dn, nm[i + 1])
        lo = max(eta[i + 1], float(zb[i].min()) + 1e-3)
        hi = lo + 30.0
        for _ in range(60):                      # eta_i - eta_{i+1} = ds Q^2/2 (1/K_i^2 + 1/K_{i+1}^2)
            mid = 0.5 * (lo + hi)
            Ki = _conveyance(zb[i], mid, dn, nm[i])
            f = mid - eta[i + 1] - 0.5 * ds * Q * Q * (1.0 / max(Ki, 1e-9) ** 2 + 1.0 / max(K1, 1e-9) ** 2)
            if f > 0:
                hi = mid
            else:
                lo = mid
        eta[i] = 0.5 * (lo + hi)
    return eta


def initial_state(zb, wet, eta1d, dn, Q):
    """2-D initial state from the 1-D profile: fill cells hydraulically connected to the channel."""
    under = zb < eta1d[:, None]
    lab, _ = ndi.label(under)
    keep = np.unique(lab[wet & under])
    conn = np.isin(lab, keep[keep > 0])
    eta = np.where(conn, eta1d[:, None], zb)
    h = np.maximum(eta - zb, 0.0)
    k = h ** (5.0 / 3.0)
    qx = Q * k / np.maximum(k.sum(1, keepdims=True) * dn, 1e-9)
    return eta.astype(np.float32), qx.astype(np.float32)


def inflow_profile(zb_row, eta_row, dn, Q):
    h = np.maximum(eta_row - zb_row, 0.0)
    k = h ** (5.0 / 3.0)
    return (Q * k / max(k.sum() * dn, 1e-9)).astype(np.float32)


# ----------------------------------------------------------------------------- diagnostics
def section_discharge(qx, dn):
    return qx.sum(-1) * dn


def channel_level(eta, h, wet):
    """Mean water level over wet channel cells of each section (NaN if dry)."""
    m = wet & (h > 0.05)
    num = np.where(m, eta, 0.0).sum(-1)
    den = m.sum(-1)
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def backwater_length(s, eta_b, eta_0, s_barrage, tol=0.1):
    """Distance upstream of the barrage over which the level rise exceeds `tol`."""
    i0 = int(np.argmin(np.abs(s - s_barrage)))
    rise = eta_b[:i0] - eta_0[:i0]
    up = np.nonzero(rise < tol)[0]
    j = up[-1] if up.size else 0
    return float(s[i0] - s[j])
