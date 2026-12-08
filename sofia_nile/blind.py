"""Blind-test protocol: seal predictions (SHA-256 commitment) -> unblind -> score against null models."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import geo


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def seal(pred_path, seal_path, extra=None):
    rec = {"predictions_file": pred_path.split("/")[-1], "sha256": sha256_file(pred_path),
           "sealed_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
           "note": "ground truth was not read by any code that produced the predictions"}
    rec.update(extra or {})
    with open(seal_path, "w") as f:
        json.dump(rec, f, indent=2)
    return rec


def verify_seal(pred_path, seal_path):
    rec = json.load(open(seal_path))
    ok = rec["sha256"] == sha256_file(pred_path)
    if not ok:
        raise RuntimeError("prediction file changed after sealing — blind test invalid")
    return rec


def project_structures(C, sites, max_dist_m=3000.0):
    """Unified chainage (km) of each ground-truth site = mean over its structures' nearest stations."""
    out = []
    for site in sites:
        ch, d_off = [], []
        for st in site["structures"]:
            x, y = geo.lonlat_to_utm(st["lon"], st["lat"])
            best = None
            for name in ("main", "rosetta", "damietta"):
                xs, ys, ss = C.lines[name]
                dd = np.hypot(xs - x[0], ys - y[0])
                i = int(np.argmin(dd))
                u = ss[i] if name == "main" else C.s_apex + ss[i]
                if best is None or dd[i] < best[0]:
                    best = (dd[i], u, name)
            ch.append(best[1] / 1000.0)
            d_off.append(best[0])
        out.append({"site": site["site"], "chainage_km": float(np.mean(ch)), "structures_km": [float(c) for c in ch],
                    "line": best[2], "offset_from_centreline_m": float(np.max(d_off))})
    return out


def match(pred_km, gt_km):
    """Optimal one-to-one assignment (min total |chainage error|). Returns per-GT errors."""
    P, G = np.asarray(pred_km, float), np.asarray(gt_km, float)
    cost = np.abs(G[:, None] - P[None, :])
    r, c = linear_sum_assignment(cost)
    err = np.full(len(G), np.inf)
    err[r] = cost[r, c]
    return err, c


def null_uniform(gt_km, K, lo_km, hi_km, n, seed, tolerances):
    rng = np.random.default_rng(seed)
    G = np.asarray(gt_km, float)
    mean_err = np.empty(n)
    hits = {t: np.empty(n, int) for t in tolerances}
    for k in range(n):
        P = np.sort(rng.uniform(lo_km, hi_km, K))
        e, _ = match(P, G)
        mean_err[k] = e.mean()
        for t in tolerances:
            hits[t][k] = int((e <= t).sum())
    return mean_err, hits


def null_equal_spacing_random_phase(gt_km, K, lo_km, hi_km, n, seed, tolerances):
    """Stronger null: engineering-like regular spacing with a random phase."""
    rng = np.random.default_rng(seed + 1)
    G = np.asarray(gt_km, float)
    span = hi_km - lo_km
    gap = span / K
    mean_err = np.empty(n)
    hits = {t: np.empty(n, int) for t in tolerances}
    for k in range(n):
        ph = rng.uniform(0, gap)
        jit = rng.normal(0, 0.15 * gap, K)
        P = np.clip(lo_km + ph + gap * np.arange(K) + jit, lo_km, hi_km)
        e, _ = match(P, G)
        mean_err[k] = e.mean()
        for t in tolerances:
            hits[t][k] = int((e <= t).sum())
    return mean_err, hits


def score(pred_km, gt_km, tolerances):
    e, assign = match(pred_km, gt_km)
    return {"per_site_error_km": [float(v) for v in e], "assignment": [int(a) for a in assign],
            "mean_abs_error_km": float(e.mean()), "median_abs_error_km": float(np.median(e)),
            "hits": {str(t): int((e <= t).sum()) for t in tolerances}}


def p_values(sc, null_mean, null_hits, tolerances):
    out = {"p_mean_error": float((np.sum(null_mean <= sc["mean_abs_error_km"]) + 1) / (len(null_mean) + 1))}
    for t in tolerances:
        h = sc["hits"][str(t)]
        out[f"p_hits@{t}km"] = float((np.sum(null_hits[t] >= h) + 1) / (len(null_hits[t]) + 1))
    return out
