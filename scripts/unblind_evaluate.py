"""Stage B of the blind test: verify the seal, unblind ground truth, score vs null models."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sofia_nile import blind, geo  # noqa: E402

OUT = os.path.join(ROOT, "results", "siting")


class Lines:
    def __init__(self, npz):
        d = np.load(npz)
        self.lines = {k: (d[f"{k}_x"], d[f"{k}_y"], d[f"{k}_s"]) for k in ("main", "rosetta", "damietta")}
        self.s_apex = float(self.lines["main"][2][-1])


def main():
    pp = os.path.join(OUT, "predictions.json")
    rec = blind.verify_seal(pp, os.path.join(OUT, "SEAL.json"))
    pred = json.load(open(pp))
    cfg = json.load(open(os.path.join(ROOT, "configs", "siting_prereg.json")))
    tol = cfg["tolerances_km"]
    gt_path = os.path.join(ROOT, "data", "ground_truth", "nile_barrages_osm.json")
    gt = json.load(open(gt_path))
    L = Lines(os.path.join(ROOT, "data_cache", "corridor90.npz"))

    main_gt = blind.project_structures(L, gt["main_stem"])
    br_gt = blind.project_structures(L, gt["branches"])
    gkm = [g["chainage_km"] for g in main_gt]
    lo, hi = cfg["candidate_start_km"], pred["main_stem_km"]
    K = pred["K"]
    n = cfg["null_draws"]
    nu_mean, nu_hits = blind.null_uniform(gkm, K, lo, hi, n, cfg["seed"], tol)
    ne_mean, ne_hits = blind.null_equal_spacing_random_phase(gkm, K, lo, hi, n, cfg["seed"], tol)

    variants = {}
    for name, sites in pred["predictions"].items():
        pk = [s["chainage_km"] for s in sites]
        sc = blind.score(pk, gkm, tol)
        sc["p_vs_uniform"] = blind.p_values(sc, nu_mean, nu_hits, tol)
        sc["p_vs_regular_spacing"] = blind.p_values(sc, ne_mean, ne_hits, tol)
        sc["pairs"] = [{"gt": main_gt[g]["site"], "gt_km": round(gkm[g], 2), "pred_km": round(pk[sc["assignment"][g]], 2),
                        "error_km": round(sc["per_site_error_km"][g], 2)} for g in range(len(gkm))]
        variants[name] = sc

    # branch barrages (Zifta = irrigation head, in scope; Idfina/Faraskur = salinity structures, out of scope)
    branch_eval = {}
    for line, info in pred["speculative"]["branch_barrages"].items():
        cands = [g for g in br_gt if g["line"] == line]
        pk = L.s_apex / 1000 + info["branch_chainage_km"]
        rows = [{"gt": g["site"], "gt_branch_km": round(g["chainage_km"] - L.s_apex / 1000, 2),
                 "error_km": round(abs(g["chainage_km"] - pk), 2)} for g in cands]
        rng = np.random.default_rng(cfg["seed"] + 7)
        Lb = L.lines[line][2][-1] / 1000
        best = min(r["error_km"] for r in rows) if rows else None
        null = np.array([min(abs(g["chainage_km"] - L.s_apex / 1000 - u) for g in cands) for u in rng.uniform(2, Lb - 5, 20000)])
        branch_eval[line] = {"pred_branch_km": round(info["branch_chainage_km"], 2), "vs": rows,
                             "p_nearest_vs_uniform": float((np.sum(null <= best) + 1) / (len(null) + 1)) if rows else None}

    # speculative sites: anything farther than 25 km from every known structure is a prediction of an unknown site
    all_gt_km = gkm + [g["chainage_km"] for g in br_gt]
    spec = []
    for s in pred["speculative"]["next_main_stem_sites"]:
        d = min(abs(s["chainage_km"] - g) for g in all_gt_km)
        spec.append(dict(s, nearest_known_km=round(d, 1), status="novel candidate" if d > 25 else "near known site"))
    kswe = {}
    for k, v in pred["K_sweep"].items():
        e, _ = blind.match(v["sites_km"], gkm) if int(k) >= len(gkm) else blind.match(v["sites_km"], gkm)
        kswe[k] = dict(v, gt_errors_km=[None if not np.isfinite(x) else round(float(x), 1) for x in e])

    ev = {"seal": rec, "ground_truth_sha256": blind.sha256_file(gt_path),
          "ground_truth_main_stem": main_gt, "ground_truth_branches": br_gt,
          "null_models": {"uniform": {"mean_error_median_km": float(np.median(nu_mean)),
                                      "mean_error_p05_km": float(np.percentile(nu_mean, 5))},
                          "regular_spacing": {"mean_error_median_km": float(np.median(ne_mean)),
                                              "mean_error_p05_km": float(np.percentile(ne_mean, 5))},
                          "draws": n},
          "null_hist": {"uniform": np.histogram(nu_mean, bins=60, range=(0, 300))[0].tolist(),
                        "regular_spacing": np.histogram(ne_mean, bins=60, range=(0, 300))[0].tolist(), "range_km": [0, 300]},
          "variants": variants, "branches": branch_eval, "speculative_main_stem": spec, "K_sweep": kswe}
    with open(os.path.join(OUT, "evaluation.json"), "w") as fh:
        json.dump(ev, fh, indent=2)
    print("GT main-stem chainage (km):", [(g["site"], round(g["chainage_km"], 1)) for g in main_gt])
    for name, sc in variants.items():
        print(f"{name:14s} mean|err|={sc['mean_abs_error_km']:7.1f} km  hits={sc['hits']}  "
              f"p_unif={sc['p_vs_uniform']['p_mean_error']:.4f}  p_reg={sc['p_vs_regular_spacing']['p_mean_error']:.4f}")
        print("               ", [(p["gt"], p["pred_km"], p["error_km"]) for p in sc["pairs"]])
    print("null uniform median mean|err|:", round(float(np.median(nu_mean)), 1), "| regular:", round(float(np.median(ne_mean)), 1))
    print("branches:", json.dumps(branch_eval))
    print("speculative:", spec)
    print("K sweep:", {k: (v["sites_km"], v["gt_errors_km"]) for k, v in kswe.items()})


if __name__ == "__main__":
    main()
