"""Compile compact JSON for web/index.html from results/ (run after the experiments)."""
import glob
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "web", "data")

CITIES = [("Aswan", 32.90, 24.09), ("Kom Ombo", 32.93, 24.47), ("Luxor", 32.64, 25.69), ("Qena", 32.72, 26.16),
          ("Sohag", 31.69, 26.56), ("Assiut", 31.18, 27.18), ("Minya", 30.74, 28.11), ("Beni Suef", 31.10, 29.07),
          ("Cairo", 31.24, 30.04), ("Rosetta", 30.42, 31.40), ("Damietta", 31.81, 31.42)]


def r(x, n=2):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


def cities_with_km(cl):
    lon, lat, sk = (np.array(cl["main"][k]) for k in ("lon", "lat", "s_km"))
    out = []
    for n, lo, la in CITIES:
        d = np.hypot((lon - lo) * np.cos(np.radians(la)), lat - la) * 111.0
        i = int(np.argmin(d))
        out.append({"name": n, "lon": lo, "lat": la, "km": r(sk[i], 0) if d[i] < 15 else None})
    return out


def load(p):
    return json.load(open(os.path.join(RES, p)))


def posthoc():
    p = os.path.join(RES, "siting", "speculative_posthoc.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    for k in ("given_real", "given_tier1"):
        c = d[k]["curve"]
        d[k]["curve"] = {"s_km": c["s_km"], "gain_km2": [r(v, 0) for v in c["gain_km2"]]}
    return d


def site_data():
    pred, ev, cur, cl = (load("siting/predictions.json"), load("siting/evaluation.json"),
                         load("siting/curves.json"), load("siting/centrelines.json"))
    seal = load("siting/SEAL.json")
    gt = json.load(open(os.path.join(ROOT, "data", "ground_truth", "nile_barrages_osm.json")))

    def gt_rows(group, proj):
        out = []
        for g, p in zip(gt[group], proj):
            lat = np.mean([s["lat"] for s in g["structures"]])
            lon = np.mean([s["lon"] for s in g["structures"]])
            out.append({"site": g["site"], "built": g.get("built", ""), "purpose": g.get("purpose", ""),
                        "lat": r(lat, 4), "lon": r(lon, 4), "km": r(p["chainage_km"], 1), "line": p["line"],
                        "osm": [s["osm"] for s in g["structures"]]})
        return out

    lines = {k: {"lon": v["lon"][::2], "lat": v["lat"][::2], "s_km": v["s_km"][::2]} for k, v in cl.items()}
    variants = {}
    for k, v in ev["variants"].items():
        variants[k] = {"mean_km": r(v["mean_abs_error_km"], 1), "median_km": r(v["median_abs_error_km"], 1),
                       "hits": v["hits"], "p_uniform": r(v["p_vs_uniform"]["p_mean_error"], 4),
                       "p_regular": r(v["p_vs_regular_spacing"]["p_mean_error"], 4),
                       "p_hits10_uniform": r(v["p_vs_uniform"]["p_hits@10.0km"], 4),
                       "pairs": v["pairs"]}
    preds = {k: [{"km": r(s["chainage_km"], 1), "lon": r(s["lon"], 4), "lat": r(s["lat"], 4)} for s in v]
             for k, v in pred["predictions"].items()}
    return {
        "seal": {"sha256": seal["sha256"], "utc": seal["sealed_utc"], "config_sha256": pred["config_sha256"],
                 "gt_sha256": ev["ground_truth_sha256"]},
        "main_km": r(pred["main_stem_km"], 1), "K": pred["K"],
        "gt_main": gt_rows("main_stem", ev["ground_truth_main_stem"]),
        "gt_branch": gt_rows("branches", ev["ground_truth_branches"]),
        "excluded": gt.get("excluded_upstream_dams", []),
        "pred": preds, "variants": variants,
        "nulls": {k: {"median_km": r(v["mean_error_median_km"], 1), "p05_km": r(v["mean_error_p05_km"], 1)}
                  for k, v in ev["null_models"].items() if isinstance(v, dict)},
        "null_hist": ev["null_hist"], "draws": ev["null_models"]["draws"],
        "branches": ev["branches"], "branch_pred": pred["speculative"]["branch_barrages"],
        "speculative": ev["speculative_main_stem"],
        "posthoc": posthoc(),
        "k_sweep": {k: {"sites": [r(x, 0) for x in v["sites_km"]], "area": r(v["area_km2"], 0),
                        "err": v.get("gt_errors_km")} for k, v in ev["K_sweep"].items()},
        "area": {k: r(v, 0) for k, v in pred["commanded_area_km2"].items()},
        "curves": {"single": cur["single_barrage_area"], "marginal": cur["marginal_5th"],
                   "profile": {"s_km": cur["profile_main"]["s_km"], "z_fp": cur["profile_main"]["z_fp"]}},
        "lines": lines, "cities": cities_with_km(cl),
    }


def vv_data():
    reps = {}
    for p in sorted(glob.glob(os.path.join(RES, "vv", "vv_report_*.json")) + glob.glob(os.path.join(RES, "gpu", "vv_report_*.json"))):
        reps[os.path.basename(p)[10:-5]] = json.load(open(p))
    out = {}
    for name, rep in reps.items():
        G = rep["gates"]
        rows = []
        for k, g in G.items():
            rows.append({"key": k, "name": g["name"], "status": g["status"], "criterion": g.get("criterion", ""),
                         "wall_s": g.get("wall_s")})
        conv = {}
        db = G["G3_dambreak"]
        conv["dambreak"] = {"Ns": db["Ns"], "series": {f"{case} · {row['scheme']}-{row['order']}": row["L1"]
                                                       for case, rws in db["cases"].items() for row in rws}}
        mm = G["G6_mms_order"]
        conv["mms"] = {"Ns": mm["Ns"], "series": {f"{row['scheme']}-{row['order']} {row['limiter']}": row["L1"] for row in mm["rows"]},
                       "orders": {f"{row['scheme']}-{row['order']} {row['limiter']}": row["pairwise"] for row in mm["rows"]}}
        bp = G["G4_bump"]
        conv["bump"] = {"Ns": bp["Ns"], "series": {f"{row['scheme']}-{row['order']}": row["L1"] for row in bp["rows"]},
                        "profile": bp["rows"][-1].get("profile")}
        th = G["G5_thacker"]
        conv["thacker"] = {"Ns": [row["N"] for row in th["rows"]], "series": {"hll-2": [row["L1_h"] for row in th["rows"]]}}
        out[name] = {"device": rep["device"], "level": rep["level"], "platform": rep.get("platform"),
                     "precision": rep.get("precision", "f32"), "note": rep.get("note"),
                     "passed": sum(g["status"] == "PASS" for g in G.values()),
                     "graded": sum(g["status"] != "INFO" for g in G.values()),
                     "total_s": rep.get("total_wall_s"), "rows": rows, "conv": conv,
                     "facts": {"lake_max_q": max(x["max_abs_q"] for x in G["G1_lake_at_rest"]["rows"]),
                               "mass_drift": G["G2_mass_wetdry"]["rel_mass_drift"],
                               "normal_dev": G["G7_normal_depth"]["max_rel_dev"],
                               "adjoint": [G["G8_adjoint"]["dLdn_adjoint"], G["G8_adjoint"]["dLdn_fd"], G["G8_adjoint"]["rel_err"]],
                               "rate": G["G9_performance"]["cell_updates_per_s"], "rate_cells": G["G9_performance"]["cells"],
                               "thacker_order": th["observed_order"],
                               "dambreak_finest": db["finest_L1"],
                               "bump": [bp["rows"][-1]["observed_order"], bp["rows"][-1]["max_rel_q_dev"][-1]],
                               "mms_orders": {f"{row['scheme']}-{row['order']} {row['limiter']}": row["pairwise"][-1] for row in mm["rows"]}}}
    return out


def transient_data():
    files = {k: os.path.join(RES, "reach", f"transient_150_{k}.json") for k in ("natural", "ground_truth", "sealed_macro")}
    if not all(os.path.exists(f) for f in files.values()):
        return None
    opt = os.path.join(RES, "reach", "transient_150_gt_plus_speculative.json")
    if os.path.exists(opt):                              # real barrages + post-hoc forecast site
        files["gt_plus_speculative"] = opt
    SC = [k for k in files if k != "natural"]
    T = {k: json.load(open(f)) for k, f in files.items()}
    nat = T["natural"]
    s = np.array(nat["s_km"])
    step = max(1, int(round(1.0 / np.median(np.diff(s)))))
    idx = np.arange(0, len(s), step)
    times = nat["t_h"]
    lev = {k: np.array(v["level"][k]) for k, v in T.items()}
    rise = {k: np.round(np.nan_to_num(lev[k][:, idx] - lev["natural"][:, idx], nan=0.0), 2).tolist()
            for k in SC}
    q = {k: np.array(v["discharge"][k]) for k, v in T.items()}
    flows = {k: {"q_out": np.round(q[k][:, -5], 0).tolist(), "q_mid": np.round(q[k][:, len(s) // 2], 0).tolist()} for k in q}
    pools = {}
    for k in SC:
        rows = []
        for site in T[k]["sites"][k]:
            i = int(np.argmin(np.abs(s - site["s_km"])))
            up = slice(max(0, i - 14), i - 1)
            lvl = float(np.nanmean(lev[k][-1, up]))
            rr = lev[k][-1, :i] - lev["natural"][-1, :i]
            below = np.nonzero(~(rr >= 0.1))[0]
            bw = float(s[i] - s[below[-1]]) if below.size else float(s[i] - s[0])
            rows.append({"km": r(site["s_km"], 1), "target": r(site["target_pool"], 2), "pool": r(lvl, 2),
                         "head": r(lvl - float(np.nanmean(lev["natural"][-1, i + 2:i + 15])), 2),
                         "backwater_km": r(bw, 1)})
        pools[k] = rows
    return {"t_h": times, "s_km": np.round(s[idx], 2).tolist(), "rise": rise,
            "zfp": np.round(np.array(nat["zfp"])[idx], 2).tolist(), "zlw": np.round(np.array(nat["zlw"])[idx], 2).tolist(),
            "thalweg": np.round(np.array(nat["thalweg"])[idx], 2).tolist(),
            "nat_final": np.round(lev["natural"][-1, idx], 2).tolist(),
            "sites": {k: T[k]["sites"][k] for k in SC},
            "pools": pools, "flows": flows, "grid": nat["grid"], "Q": nat["Q"],
            "wall_s": {k: r(v["wall_s"], 0) for k, v in T.items()}, "steps": nat["steps"],
            "budget": {k: v["budget_m3"] for k, v in T.items()}, "volume": {k: v["volume_m3"] for k, v in T.items()},
            "closure": {k: closure(v) for k, v in T.items()}}


def closure(run):
    """|dV - integral(Qin - Qout)| / integral(Qin) over the whole run."""
    v = [x[0] if isinstance(x, list) else x for x in run["volume_m3"]]
    b = run["budget_m3"][0]
    return float(abs((v[-1] - v[0]) - sum(b)) / abs(b[0]))


def strip_windows(windows=(("nag_hammadi", 285.0, 365.0), ("assiut", 455.0, 548.0))):
    files = {k: os.path.join(RES, "reach", f"transient_150_{k}_strip.npz") for k in ("natural", "ground_truth", "sealed_macro")}
    if not all(os.path.exists(f) for f in files.values()):
        return None
    import run_nile_reach as R
    from sofia_nile import reach
    st = R.load_strip(150, 150)
    bathy = reach.bathymetry(st)
    Z = {k: np.load(f) for k, f in files.items()}
    s = st["s"] / 1000
    out = {"t_h": Z["natural"]["t_h"].tolist(), "dn": st["dn"], "windows": {}}
    lon, lat = None, None
    from sofia_nile.geo import utm_to_lonlat
    for name, a, b in windows:
        m = (s >= a) & (s <= b)
        rec = {"s_km": np.round(s[m], 2).tolist(), "n_m": st["n"].tolist(), "wet": bathy["wet"][m].astype(np.uint8).ravel().tolist(),
               "shape": [int(m.sum()), len(st["n"])]}
        nat = Z["natural"]["natural"][:, m].astype(np.float32)
        for k in ("ground_truth", "sealed_macro"):
            d = Z[k][k][:, m].astype(np.float32) - nat
            d = np.where(np.isfinite(d), d, -9)
            q = np.clip(np.round((d + 0.5) / 0.025), 0, 254).astype(np.uint8)
            q[d <= -8] = 255
            rec[k] = [bytes(f.ravel()).hex() for f in q]
        x, y = st["X"][m][:, [0, -1]], st["Y"][m][:, [0, -1]]
        lo, la = utm_to_lonlat(x.ravel(), y.ravel())
        rec["edges_lonlat"] = np.round(np.stack([lo, la], -1).reshape(-1, 2, 2), 5).tolist()
        out["windows"][name] = rec
    return out


def steady75_data():
    """Mixed-precision whole-river run: 150 m donor, then two 75 m legs (warm start, continuation).
    Profiles and final fields come from the last leg; the balance history is joined on one time axis."""
    legs = [p for p in ("gpu/steady_75_mixed.json", "gpu/steady_75_mixed_cont.json") if os.path.exists(os.path.join(RES, p))]
    if not legs:
        return None
    L = [load(p) for p in legs]
    out = dict(L[-1])
    t0, wall, steps, hist = 0.0, 0.0, 0, {k: [] for k in out["scenarios"]}
    for d in L:
        for k in hist:
            hist[k] += [dict(h, t_h=h["t_h"] + t0) for h in d["scenarios"][k]["steady_hist"]]
        t0 += d["hours"]; wall += d["wall_s"]; steps += d["steps"]
    out["scenarios"] = {k: dict(v, steady_hist=hist[k]) for k, v in out["scenarios"].items()}
    out.update(hours=t0, wall_s=wall, steps=steps, legs=[{"hours": d["hours"], "stop": d["stop"], "wall_s": d["wall_s"]} for d in L])
    dp = os.path.join(RES, "gpu", "steady_150_mixed.json")
    if os.path.exists(dp):
        D = load("gpu/steady_150_mixed.json")
        out["donor"] = {"ds": 150, "hours": D["hours"], "stop": D["stop"], "wall_s": D["wall_s"], "cells": D["grid"]["ns"] * D["grid"]["nn"],
                        "balance_rel": {k: v["steady_hist"][-1]["balance_rel"] for k, v in D["scenarios"].items()},
                        "rms_2d_minus_1d_m": {k: v["rms_2d_minus_1d_m"] for k, v in D["scenarios"].items()}}
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    json.dump(site_data(), open(os.path.join(OUT, "site.json"), "w"))
    json.dump(vv_data(), open(os.path.join(OUT, "vv.json"), "w"))
    for f in ("stoker.json", "thacker.json"):
        shutil.copy(os.path.join(RES, "anim", f), os.path.join(OUT, f))
    tr = transient_data()
    if tr:
        json.dump(tr, open(os.path.join(OUT, "transient.json"), "w"))
    sw = strip_windows()
    if sw:
        json.dump(sw, open(os.path.join(OUT, "strips.json"), "w"))
    extra = {}
    for name, p in (("gci", "reach/gci_assiut_mixed.json"), ("gci_gpu", "gpu/gci_assiut_mixed.json"), ("audit", "audit/original_claim_null.json")):
        if os.path.exists(os.path.join(RES, p)):
            extra[name] = load(p)
    st = steady75_data()
    if st:
        extra["steady75"] = st
    cmd = os.path.join(RES, "reach", "command_sim.json")
    if os.path.exists(cmd):
        extra["command"] = json.load(open(cmd))
    json.dump(extra, open(os.path.join(OUT, "checks.json"), "w"))
    print({f: os.path.getsize(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT))})


if __name__ == "__main__":
    main()
