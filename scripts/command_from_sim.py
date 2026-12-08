"""SWE-in-the-loop objective: commanded area when each canal starts at the SIMULATED pool level
(end of the 4-day transient) instead of the idealised Z_fp - D_low + H.  Writes results/reach/command_sim.json."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import run_nile_reach as R  # noqa: E402


def main(tag="150"):
    C = R.load_corridor()
    out = {}
    for k in ("ground_truth", "sealed_macro"):
        T = json.load(open(os.path.join(ROOT, "results", "reach", f"transient_{tag}_{k}.json")))
        s = np.array(T["s_km"]) * 1000
        lev = np.array(T["level"][k][-1])
        sim, ideal = [], []
        for site in T["sites"][k]:
            i = int(np.argmin(np.abs(s - site["s_km"] * 1000)))
            sim.append((s[i], float(np.nanmean(lev[max(0, i - 14):i - 1]))))
            ideal.append((s[i], site["target_pool"]))
        if T["outlet_stage"][k] > np.array(T["zlw"])[-1] + 1:           # Delta barrage pool at the outlet
            sim.append((s[-1], T["outlet_stage"][k]))
            ideal.append((s[-1], T["outlet_stage"][k]))
        a_sim, per_sim = R.gravity_command(C, sim)
        a_id, per_id = R.gravity_command(C, ideal)
        out[k] = {"sites_km": [round(x / 1000, 1) for x, _ in sim], "pool_sim": [round(v, 2) for _, v in sim],
                  "pool_ideal": [round(v, 2) for _, v in ideal], "area_sim_km2": round(a_sim), "area_ideal_km2": round(a_id),
                  "per_site_sim_km2": [round(v) for v in per_sim], "per_site_ideal_km2": [round(v) for v in per_id],
                  "t_h": T["t_h"][-1]}
    json.dump(out, open(os.path.join(ROOT, "results", "reach", "command_sim.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
