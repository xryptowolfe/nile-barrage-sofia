"""Post-hoc (after unblinding, NOT sealed) speculative analysis.

The sealed `speculative.next_main_stem_sites` were marginal gains relative to the micro-refined set, so
two of them mostly undo the micro shifts (36.4 -> 58, 845.8 -> 854).  Here the same frozen objective is
asked two cleaner questions:
  1. given the sealed tier-1 sites, where would a 5th barrage add most?
  2. given the four REAL barrages, where would a 5th add most?  (forecast of an unbuilt site)
Writes results/siting/speculative_posthoc.json."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import run_nile_reach as R  # noqa: E402


def top_peaks(x, y, k, sep):
    order, out = np.argsort(-y), []
    for i in order:
        if y[i] <= 0:
            break
        if all(abs(x[i] - x[j]) >= sep for j in out):
            out.append(i)
        if len(out) == k:
            break
    return out


def main():
    C = R.load_corridor()
    if not hasattr(C, "bins"):
        C.command_tables()
    if not hasattr(C, "_dp"):
        C.macro_dp(4)
    cands = C._dp["cands"]
    pred = json.load(open(os.path.join(ROOT, "results", "siting", "predictions.json")))
    ev = json.load(open(os.path.join(ROOT, "results", "siting", "evaluation.json")))
    tier1 = [s["chainage_km"] * 1000 for s in pred["predictions"]["macro_only"]]
    gt = [min(g["chainage_km"] * 1000, C.s_apex) for g in ev["ground_truth_main_stem"]]
    known = [g["chainage_km"] for g in ev["ground_truth_main_stem"]] + [0.0]       # + Aswan dams at chainage ~0
    out = {"note": "post-hoc, after unblinding; same frozen objective and config; not part of the seal",
           "candidate_step_km": float(np.median(np.diff(cands)) / 1000)}
    for name, base in (("given_tier1", tier1), ("given_real", gt)):
        b0 = C.objective(sorted(base))
        gain = np.array([C.objective(sorted(base + [float(s)])) - b0 for s in cands])
        pk = top_peaks(cands / 1000, gain, 3, 60.0)
        sites = []
        for i in pk:
            lon, lat = C.chainage_lonlat(float(cands[i]))
            near = min(abs(cands[i] / 1000 - k) for k in known)
            sites.append({"chainage_km": round(float(cands[i] / 1000), 1), "lon": round(lon, 5), "lat": round(lat, 5),
                          "gain_km2": round(float(gain[i]), 1), "gain_rel": round(float(gain[i] / b0), 4),
                          "nearest_known_km": round(float(near), 1)})
        out[name] = {"base_km": [round(s / 1000, 1) for s in sorted(base)], "base_area_km2": round(float(b0), 1),
                     "sites": sites, "curve": {"s_km": (cands / 1000).round(1).tolist(), "gain_km2": gain.round(1).tolist()}}
        print(name, "base", round(b0), [(s["chainage_km"], s["gain_km2"], s["nearest_known_km"]) for s in sites])
    json.dump(out, open(os.path.join(ROOT, "results", "siting", "speculative_posthoc.json"), "w"))


if __name__ == "__main__":
    main()
