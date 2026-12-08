"""Null-model audit of the original project's headline: "top physics candidates landed 1.22 km from the
Rosetta Barrage and 0.69 km from the Damietta Barrage" (24 km x 19 km box around the Delta apex).

Usage: python scripts/audit_original_claim.py ../colab_files.zip
Reads nile_domain_60m.npz and nile_barrage_candidates.npz from the original Colab bundle (allow_pickle=False).
"""
import io
import json
import os
import sys
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAT_MIN, LAT_MAX, LON_MIN = 30.005, 30.225, 31.060          # the original notebook's domain
M_LAT = 111_320.0
M_LON = 111_320.0 * np.cos(np.radians(0.5 * (LAT_MIN + LAT_MAX)))
BARRAGES = {"Rosetta": (31.1190, 30.1835), "Damietta": (31.1365, 30.1865)}   # original blind_ground_truth.json


def main(zpath):
    z = zipfile.ZipFile(zpath)
    d = np.load(io.BytesIO(z.read("nile_domain_60m.npz")), allow_pickle=False)
    c = np.load(io.BytesIO(z.read("nile_barrage_candidates.npz")), allow_pickle=False)
    X, Y = np.meshgrid(d["xc"], d["yc"], indexing="ij")
    dist = {k: np.hypot(X - (lo - LON_MIN) * M_LON, Y - (la - LAT_MIN) * M_LAT) / 1000 for k, (lo, la) in BARRAGES.items()}
    dmin = np.minimum(dist["Rosetta"], dist["Damietta"])
    picks = [(int(i), int(j)) for i, j, _ in c["macro_picks"]]
    claimed = [float(dmin[p]) for p in picks]
    rng = np.random.default_rng(20261208)
    out = {"claim_km": claimed[:2], "domain_km": [float(d["xc"][-1] / 1000), float(d["yc"][-1] / 1000)],
           "barrage_distance_to_domain_north_edge_km": float((LAT_MAX - 30.185) * M_LAT / 1000), "nulls": {}}
    for name, mask in (("any_water_cell", d["water_mask"]), ("any_scored_cell", c["J_macro"] > 0)):
        idx = np.argwhere(mask)
        n = 200_000
        draw = idx[rng.integers(0, len(idx), size=(n, 3))]
        dR = dist["Rosetta"][draw[..., 0], draw[..., 1]]
        dD = dist["Damietta"][draw[..., 0], draw[..., 1]]
        dm = np.minimum(dR, dD)
        both = ((dR[:, 0] <= claimed[0]) & (dD[:, 1] <= claimed[1])) | ((dD[:, 0] <= claimed[1]) & (dR[:, 1] <= claimed[0]))
        out["nulls"][name] = {
            "cells": int(len(idx)),
            "p_one_random_pick_within_claim": float((dm[:, 0] <= claimed[0]).mean()),
            "p_best_of_3_within_claim": float((dm.min(1) <= claimed[0]).mean()),
            "p_two_picks_match_both_barrages": float(both.mean()),
            "median_distance_km": float(np.median(dm[:, 0]))}
    out["verdict"] = ("The box was drawn around the bifurcation with the barrages ~4 km from its north edge, so a random "
                      "river cell is often close. One pick within 1.22 km happens ~12% of the time by chance; the joint "
                      "two-barrage match is rarer (see p_two_picks_match_both_barrages) but the domain choice itself was "
                      "not blind, so neither number is a clean blind-test p-value.")
    os.makedirs(os.path.join(ROOT, "results", "audit"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "results", "audit", "original_claim_null.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "..", "colab_files.zip"))
