"""Blind barrage siting from physics: gravity-command dynamic programme + local hydraulic refinement.

Tier 1 (macro, valley scale)
    A barrage at chainage s0 lifts the low-water level by `head` and feeds a main canal that
    runs downstream at `canal_slope`, flatter than the valley.  A valley-floor pixel p
    (chainage s_p > s0) is commanded by gravity if
        z(p) < Z_fp(s0) - D_low + head - S_c (s_p - s0)
    where Z_fp is a smooth *floodplain* profile (land only, so modern barrage steps in the river
    surface never enter).  K sites are placed by dynamic programming to maximise total
    commanded area, each canal serving until the next barrage (or `canal_max_length`).
Tier 2 (micro, reach scale)
    Inside +/- `micro_window` of each macro site, among positions that keep >= (1 - tol) of
    the macro objective, choose the station with the best local hydraulics: narrow,
    single-thread, straight channel with floodplain on the banks for the head regulators.
Nothing in this module reads ground truth.
"""
from __future__ import annotations

import json

import numpy as np
from rasterio.transform import Affine
from scipy import ndimage as ndi

from . import geo

LINES = ("main", "rosetta", "damietta")


def _rank(a, higher_better=True):
    a = np.asarray(a, float)
    r = np.argsort(np.argsort(a if higher_better else -a))
    return r / max(len(a) - 1, 1)


class Corridor:
    def __init__(self, npz_path, cfg):
        d = np.load(npz_path)
        self.cfg = cfg
        self.dem = d["dem"].astype(np.float32)
        self.water = d["water_kept"].astype(bool)
        self.T = Affine(*d["transform"])
        self.res = float(d["res"])
        self.shape = self.dem.shape
        self.lines = {k: (d[f"{k}_x"], d[f"{k}_y"], d[f"{k}_s"]) for k in LINES}
        self.s_apex = float(self.lines["main"][2][-1])
        lab, sta, dist = geo.assign_to_lines([self.lines[k][:2] for k in LINES], self.T, self.shape, self.res)
        self.lab, self.sta, self.dist = lab, sta, dist
        s_local = np.zeros(self.shape, np.float32)
        for k, name in enumerate(LINES):
            m = lab == k
            s_local[m] = self.lines[name][2][sta[m]]
        self.s_local = s_local
        self.chain = np.where(lab == 0, s_local, self.s_apex + s_local).astype(np.float32)   # unified chainage [m]
        self._profiles()
        self._valley()

    # ------------------------------------------------------------------ profiles
    def _profiles(self):
        c = self.cfg
        b_m = c["profile_bin_km"] * 1000
        lo, hi = c["floodplain_band_m"]
        # floodplain = flat land hydraulically connected to the river through flat land
        # (excludes cliffs and the desert plateau above them in gorge-like reaches)
        gy, gx = np.gradient(np.nan_to_num(self.dem, nan=1e4), self.res)
        flat = np.hypot(gx, gy) < c.get("floodplain_max_slope", 0.02)
        labf, _ = ndi.label(flat | self.water)
        keep = np.unique(labf[self.water & (self.dist < 3 * self.res)])
        flat_conn = np.isin(labf, keep[keep > 0]) & flat
        land = (~self.water) & np.isfinite(self.dem) & (self.dist > lo) & (self.dist < hi) & flat_conn
        wet = self.water & (self.dist < 2 * self.res) & np.isfinite(self.dem)
        self.profile = {}
        for k, name in enumerate(LINES):
            s = self.lines[name][2]
            nb = int(np.ceil(s[-1] / b_m)) + 1
            centers = (np.arange(nb) + 0.5) * b_m
            sel = land & (self.lab == k)
            bins = (self.s_local[sel] // b_m).astype(int)
            z = self.dem[sel]
            zfp = np.full(nb, np.nan)
            zws = np.full(nb, np.nan)
            order = np.argsort(bins)
            bs, zs = bins[order], z[order]
            cuts = np.searchsorted(bs, np.arange(nb + 1))
            for b in range(nb):
                seg = zs[cuts[b]:cuts[b + 1]]
                if seg.size > 20:
                    zfp[b] = np.percentile(seg, c["floodplain_percentile"])
            selw = wet & (self.lab == k)
            bw = (self.s_local[selw] // b_m).astype(int)
            for b in np.unique(bw):
                zws[b] = np.median(self.dem[selw][bw == b])
            good = np.isfinite(zfp)
            zfp = np.interp(centers, centers[good], zfp[good])
            w = max(3, int(c["profile_smooth_km"] / c["profile_bin_km"]) | 1)
            zmed = ndi.median_filter(zfp, size=w, mode="nearest")
            zsm = ndi.gaussian_filter1d(zmed, sigma=w / 4, mode="nearest")
            self.profile[name] = {"s": centers, "z_fp_raw": zfp, "z_fp": zsm, "z_water_dem": zws}
        # tie the branches to the main stem at the apex (continuity of the smooth profile)
        z_apex = self.profile["main"]["z_fp"][-1]
        for name in ("rosetta", "damietta"):
            p = self.profile[name]
            off = z_apex - p["z_fp"][0]
            taper = np.exp(-p["s"] / 20000.0)
            p["z_fp"] = p["z_fp"] + off * taper

    def zfp_at(self, name, s):
        p = self.profile[name]
        return np.interp(s, p["s"], p["z_fp"])

    # ------------------------------------------------------------------ valley floor
    def _valley(self):
        c = self.cfg
        zfp_px = np.full(self.shape, np.nan, np.float32)
        for k, name in enumerate(LINES):
            m = self.lab == k
            zfp_px[m] = self.zfp_at(name, self.s_local[m])
        rel = self.dem - zfp_px
        cand = np.isfinite(rel) & (rel < c["valley_max_rel_height_m"]) & (self.dist < c["valley_max_distance_km"] * 1000)
        lab, n = ndi.label(cand | self.water)
        river_labels = np.unique(lab[self.water & (self.dist < 3 * self.res)])
        river_labels = river_labels[river_labels > 0]
        self.valley = np.isin(lab, river_labels) & cand & (~self.water)
        self.rel = rel

    # ------------------------------------------------------------------ tier 1
    def command_tables(self):
        """Per-line, per-bin sorted command levels w = z + S_c * (canal distance from Aswan)."""
        c = self.cfg
        b_m = c["profile_bin_km"] * 1000
        Sc = c["canal_slope_m_per_km"] / 1000.0
        self.px_area_km2 = (self.res / 1000.0) ** 2
        self.bins = {}
        for k, name in enumerate(LINES):
            sel = self.valley & (self.lab == k)
            w = self.dem[sel] + Sc * self.chain[sel]
            bins = (self.s_local[sel] // b_m).astype(int)
            nb = int(np.ceil(self.lines[name][2][-1] / b_m)) + 1
            order = np.lexsort((w, bins))
            bs, ws = bins[order], w[order]
            cuts = np.searchsorted(bs, np.arange(nb + 1))
            local_c = (np.arange(nb) + 0.5) * b_m
            self.bins[name] = {"w": [ws[cuts[b]:cuts[b + 1]] for b in range(nb)], "local": local_c,
                               "unified": local_c if name == "main" else self.s_apex + local_c}

    def Lambda(self, s0, line="main"):
        c = self.cfg
        s_unified = s0 if line == "main" else self.s_apex + s0
        return (self.zfp_at(line, s0) - c["low_water_below_floodplain_m"] + c["head_m"]
                + c["canal_slope_m_per_km"] / 1000.0 * s_unified)

    def _count(self, name, lam, s_from_unified, s_to_unified):
        B = self.bins[name]
        out = np.zeros(len(B["w"]))
        for b, ws in enumerate(B["w"]):
            u = B["unified"][b]
            if s_from_unified <= u < s_to_unified and ws.size:
                out[b] = np.searchsorted(ws, lam) * self.px_area_km2
        return out

    def command_profile(self, s0):
        """Commanded area per bin (main bins, then Rosetta, then Damietta) for a main-stem barrage at s0."""
        L = self.cfg["canal_max_length_km"] * 1000
        lam = self.Lambda(s0)
        return np.concatenate([self._count(n, lam, s0, s0 + L) for n in LINES])

    def branch_gain(self, line, s_last_main, step_km=2.0):
        """Extra area a barrage on a Delta branch commands beyond the canal of the last main-stem barrage."""
        L = self.cfg["canal_max_length_km"] * 1000
        lam_up = self.Lambda(s_last_main)
        s_end = self.lines[line][2][-1]
        cands = np.arange(2000.0, s_end - 5000.0, step_km * 1000)
        gains = []
        for sb in cands:
            u0 = self.s_apex + sb
            own = self._count(line, self.Lambda(sb, line), u0, u0 + L)
            up = self._count(line, lam_up, u0, s_last_main + L)
            gains.append(float(np.maximum(own - up, 0).sum()))
        return cands, np.array(gains)

    def macro_dp(self, K, cand_step_km=None):
        c = self.cfg
        step = (cand_step_km or c["profile_bin_km"]) * 1000
        cands = np.arange(c["candidate_start_km"] * 1000, self.s_apex + 1, step)
        prof = np.array([self.command_profile(s) for s in cands])           # (M, nbins_all)
        unified = np.concatenate([self.bins[n]["unified"] for n in LINES])
        M = len(cands)
        # A[i, j]: area served by barrage i until barrage j (j == M -> to the end of its canal)
        A = np.zeros((M, M + 1))
        for i in range(M):
            A[i, M] = prof[i].sum()
            for j in range(i + 1, M):
                A[i, j] = prof[i][unified < cands[j]].sum()
        best = np.full((K + 1, M), -np.inf)
        arg = np.full((K + 1, M), -1, int)
        best[1, :] = 0.0
        for k in range(2, K + 1):
            for j in range(M):
                vals = best[k - 1, :j] + A[:j, j]
                if vals.size:
                    i = int(np.argmax(vals))
                    best[k, j], arg[k, j] = vals[i], i
        tot = best[K, :] + A[:, M]
        j = int(np.argmax(tot))
        seq = [j]
        for k in range(K, 1, -1):
            j = arg[k, j]
            seq.append(j)
        seq = seq[::-1]
        self._dp = {"cands": cands, "A": A, "prof": prof, "unified": unified}
        return [float(cands[i]) for i in seq], float(tot.max()), self._dp

    def macro_dp_all_K(self, Kmax):
        """Optimal sites for every K <= Kmax (reuses the A matrix)."""
        A, cands = self._dp["A"], self._dp["cands"]
        M = len(cands)
        out = {}
        best = np.full((Kmax + 1, M), -np.inf)
        arg = np.full((Kmax + 1, M), -1, int)
        best[1, :] = 0.0
        for k in range(1, Kmax + 1):
            if k >= 2:
                for j in range(M):
                    vals = best[k - 1, :j] + A[:j, j]
                    if vals.size:
                        i = int(np.argmax(vals))
                        best[k, j], arg[k, j] = vals[i], i
            tot = best[k, :] + A[:, M]
            j = int(np.argmax(tot))
            seq = [j]
            for kk in range(k, 1, -1):
                j = arg[kk, j]
                seq.append(j)
            out[k] = {"sites_km": [float(cands[i] / 1000) for i in seq[::-1]], "area_km2": float(tot.max())}
        return out

    def objective(self, sites):
        """Total commanded area for a sorted list of main-stem barrage chainages."""
        A, cands = self._dp["A"], self._dp["cands"]
        idx = [int(np.argmin(np.abs(cands - s))) for s in sites]
        M = len(cands)
        return float(sum(A[idx[k], idx[k + 1] if k + 1 < len(idx) else M] for k in range(len(idx))))

    # ------------------------------------------------------------------ tier 2
    def station_features(self):
        xs, ys, s = self.lines["main"]
        W, thr = geo.section_metrics(self.water, self.T, xs, ys, half_width_m=3000.0, res=self.res)
        k = 5                                                               # +/- 1 km (200 m stations)
        Wm = ndi.median_filter(W, size=2 * k + 1, mode="nearest")
        Tm = ndi.median_filter(thr, size=2 * k + 1, mode="nearest")
        sin = geo.sinuosity(xs, ys, s, half_m=2000.0)
        # floodplain on the banks: valley-floor fraction within 3 km either side
        tx, ty = np.gradient(xs), np.gradient(ys)
        nrm = np.hypot(tx, ty) + 1e-9
        nx_, ny_ = -ty / nrm, tx / nrm
        offs = np.r_[np.arange(-3000, -200, self.res), np.arange(300, 3001, self.res)]
        inv = ~self.T
        bank = np.zeros(len(xs))
        for i in range(len(xs)):
            cc, rr = inv * (xs[i] + offs * nx_[i], ys[i] + offs * ny_[i])
            rr = np.clip(rr.astype(int), 0, self.shape[0] - 1)
            cc = np.clip(cc.astype(int), 0, self.shape[1] - 1)
            bank[i] = self.valley[rr, cc].mean()
        self.feat = {"s": s, "width": Wm, "threads": Tm, "sinuosity": sin, "bank_floodplain": bank,
                     "width_raw": W, "threads_raw": thr}
        return self.feat

    def refine(self, macro_sites):
        c = self.cfg
        f = self.feat
        cands = self._dp["cands"]
        base = self.objective(macro_sites)
        out = []
        for k, s0 in enumerate(macro_sites):
            win = np.abs(f["s"] - s0) <= c["micro_window_km"] * 1000
            idx = np.nonzero(win)[0]
            ok = []
            for i in idx:
                trial = sorted(macro_sites[:k] + [float(f["s"][i])] + macro_sites[k + 1:])
                ok.append(self.objective(trial) >= (1 - c["micro_macro_tolerance"]) * base)
            ok = np.array(ok)
            idx = idx[ok] if ok.any() else idx
            score = (_rank(f["width"][idx], False) + _rank(f["threads"][idx], False)
                     + _rank(f["sinuosity"][idx], False) + _rank(f["bank_floodplain"][idx], True)) / 4.0
            best = idx[int(np.argmax(score))]
            out.append({"macro_chainage_km": s0 / 1000, "chainage_km": float(f["s"][best] / 1000),
                        "station": int(best), "micro_score": float(score.max()),
                        "width_m": float(f["width"][best]), "threads": float(f["threads"][best]),
                        "sinuosity": float(f["sinuosity"][best]), "bank_floodplain": float(f["bank_floodplain"][best])})
        return out

    def station_lonlat(self, name, idx):
        xs, ys, _ = self.lines[name]
        lon, lat = geo.utm_to_lonlat(xs[idx], ys[idx])
        return float(lon[0]), float(lat[0])

    def chainage_lonlat(self, s):
        xs, ys, ss = self.lines["main"]
        if s <= ss[-1]:
            i = int(np.argmin(np.abs(ss - s)))
            return self.station_lonlat("main", i)
        xs, ys, ss = self.lines["damietta"]
        i = int(np.argmin(np.abs(ss - (s - self.s_apex))))
        return self.station_lonlat("damietta", i)


def load_cfg(path):
    with open(path) as f:
        return json.load(f)
