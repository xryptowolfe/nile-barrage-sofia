"""Stage A of the blind test: predict barrage sites WITHOUT ground truth, then seal the predictions.

Writes results/siting/predictions.json, results/siting/SEAL.json, results/siting/curves.json.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sofia_nile import blind  # noqa: E402
from sofia_nile.siting import Corridor, _rank, load_cfg  # noqa: E402

OUT = os.path.join(ROOT, "results", "siting")


def top_peaks(s_km, val, k, min_sep_km):
    order = np.argsort(val)[::-1]
    picks = []
    for i in order:
        if all(abs(s_km[i] - s_km[j]) >= min_sep_km for j in picks):
            picks.append(i)
        if len(picks) == k:
            break
    return sorted(picks, key=lambda i: s_km[i])


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    cfg = load_cfg(os.path.join(ROOT, "configs", "siting_prereg.json"))
    C = Corridor(os.path.join(ROOT, "data_cache", "corridor90.npz"), cfg)
    C.command_tables()
    f = C.station_features()
    K = cfg["n_sites_main_stem"]
    print(f"corridor + features in {time.time() - t0:.1f}s (main stem {C.s_apex / 1000:.1f} km)")

    macro, area, dp = C.macro_dp(K)
    allK = C.macro_dp_all_K(8)
    full = C.refine(macro)
    print("macro (km):", [round(s / 1000, 1) for s in macro], f"area={area:.0f} km2")
    print("refined (km):", [round(r["chainage_km"], 1) for r in full])

    # ---- pre-registered baselines (sealed together with the model) --------------------
    s_km = f["s"] / 1000.0
    micro_global = (_rank(f["width"], False) + _rank(f["threads"], False) + _rank(f["sinuosity"], False)
                    + _rank(f["bank_floodplain"], True)) / 4.0
    valid = s_km >= cfg["candidate_start_km"]
    mg = np.where(valid, micro_global, -1)
    micro_only = [float(s_km[i]) for i in top_peaks(s_km, mg, K, 100.0)]
    lo, hi = cfg["candidate_start_km"], C.s_apex / 1000.0
    equal = [float(lo + (k + 0.5) * (hi - lo) / K) for k in range(K)]

    # ---- speculative predictions ------------------------------------------------------
    sites_full = sorted(r["chainage_km"] * 1000 for r in full)
    base_obj = C.objective(sites_full)
    cands = dp["cands"]
    marginal = np.array([C.objective(sorted(sites_full + [float(s)])) - base_obj for s in cands])
    spec_main = [float(cands[i] / 1000) for i in top_peaks(cands / 1000, marginal, 3, 60.0)]
    branch = {}
    for line in ("rosetta", "damietta"):
        cb, gb = C.branch_gain(line, sites_full[-1])
        i = int(np.argmax(gb))
        lon, lat = C.station_lonlat(line, int(np.argmin(np.abs(C.lines[line][2] - cb[i]))))
        branch[line] = {"branch_chainage_km": float(cb[i] / 1000), "gain_km2": float(gb[i]), "lon": lon, "lat": lat,
                        "curve_km": [float(v / 1000) for v in cb], "curve_gain_km2": [float(v) for v in gb]}

    def ll(km):
        lon, lat = C.chainage_lonlat(km * 1000)
        return {"chainage_km": round(float(km), 3), "lon": round(lon, 5), "lat": round(lat, 5)}

    for r in full:
        r.update(ll(r["chainage_km"]))
    pred = {
        "model": "gravity-command DP (tier 1) + local hydraulic refinement (tier 2)",
        "config_sha256": blind.sha256_file(os.path.join(ROOT, "configs", "siting_prereg.json")),
        "corridor_sha256": blind.sha256_file(os.path.join(ROOT, "data_cache", "corridor90.npz")),
        "K": K, "main_stem_km": C.s_apex / 1000,
        "predictions": {"full": full, "macro_only": [ll(s / 1000) for s in macro],
                        "micro_only": [ll(s) for s in micro_only], "equal_spacing": [ll(s) for s in equal]},
        "commanded_area_km2": {"full": base_obj, "macro_only": area},
        "K_sweep": allK,
        "speculative": {"next_main_stem_sites": [dict(ll(s), marginal_gain_km2=float(marginal[np.argmin(np.abs(cands / 1000 - s))])) for s in spec_main],
                        "branch_barrages": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("curve")} for k, v in branch.items()}},
    }
    pp = os.path.join(OUT, "predictions.json")
    with open(pp, "w") as fh:
        json.dump(pred, fh, indent=2)
    rec = blind.seal(pp, os.path.join(OUT, "SEAL.json"))
    print("sealed:", rec["sha256"][:16], rec["sealed_utc"])

    # ---- curves for the web page (not part of the sealed object) ----------------------
    pm = C.profile["main"]
    curves = {"profile_main": {"s_km": (pm["s"] / 1000).round(2).tolist(), "z_fp": np.round(pm["z_fp"], 2).tolist(),
                               "z_fp_raw": np.round(pm["z_fp_raw"], 2).tolist(),
                               "z_water_dem": [None if not np.isfinite(v) else round(float(v), 2) for v in pm["z_water_dem"]]},
              "marginal_5th": {"s_km": (cands / 1000).round(2).tolist(), "gain_km2": np.round(marginal, 2).tolist()},
              "stations": {"s_km": s_km[::5].round(2).tolist(), "width_m": np.round(f["width"][::5], 0).tolist(),
                           "threads": f["threads"][::5].tolist(), "sinuosity": np.round(f["sinuosity"][::5], 3).tolist(),
                           "bank_floodplain": np.round(f["bank_floodplain"][::5], 3).tolist(),
                           "micro_global": np.round(micro_global[::5], 3).tolist()},
              "single_barrage_area": {"s_km": (cands / 1000).round(2).tolist(),
                                      "area_km2": np.round(dp["A"][:, -1], 1).tolist()},
              "branch_curves": {k: {"s_km": v["curve_km"], "gain_km2": v["curve_gain_km2"]} for k, v in branch.items()}}
    with open(os.path.join(OUT, "curves.json"), "w") as fh:
        json.dump(curves, fh)
    lines = {}
    for name, (xs, ys, ss) in C.lines.items():
        from sofia_nile.geo import utm_to_lonlat
        lon, lat = utm_to_lonlat(xs[::5], ys[::5])
        lines[name] = {"lon": np.round(lon, 5).tolist(), "lat": np.round(lat, 5).tolist(), "s_km": (ss[::5] / 1000).round(2).tolist()}
    with open(os.path.join(OUT, "centrelines.json"), "w") as fh:
        json.dump(lines, fh)
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
