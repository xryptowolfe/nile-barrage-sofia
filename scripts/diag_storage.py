"""Where does the slow inflow-outflow imbalance go?  Split the stored volume of a transient into the
river channel (channel mask) and off-channel land cells, frame by frame.  Writes results/reach/storage_<scen>.json."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import run_nile_reach as R  # noqa: E402
from sofia_nile import reach  # noqa: E402


def main(scen="natural", tag="150"):
    st = R.load_strip(150, 150)
    bathy = reach.bathymetry(st)
    T = json.load(open(os.path.join(ROOT, "results", "reach", f"transient_{tag}_{scen}.json")))
    Z = np.load(os.path.join(ROOT, "results", "reach", f"transient_{tag}_{scen}_strip.npz"))
    case = R.make_case(st, bathy, R.scenarios()[scen], T["Q"], 4.0)
    zb_rel = case["zb"].astype(np.float64) - bathy["zlw"][:, None]
    A = st["ds"] * st["dn"]
    wet = bathy["wet"]
    t = Z["t_h"]
    ch, off, off_area = [], [], []
    for f in Z[scen].astype(np.float64):
        h = np.where(np.isfinite(f), np.maximum(f - zb_rel, 0.0), 0.0)
        ch.append(h[wet].sum() * A)
        off.append(h[~wet].sum() * A)
        off_area.append(float(((h > 0.01) & ~wet).sum() * A / 1e6))
    ch, off = np.array(ch), np.array(off)
    vol = np.array(T["volume_m3"])[:, 0]
    dt = np.diff(t) * 3600
    out = {"scen": scen, "t_h": t.tolist(), "Q": T["Q"],
           "dVdt_total": (np.diff(vol) / dt).round(2).tolist(),
           "dVdt_channel": (np.diff(ch) / dt).round(2).tolist(),
           "dVdt_offchannel": (np.diff(off) / dt).round(2).tolist(),
           "offchannel_area_km2": np.round(off_area, 2).tolist(),
           "offchannel_volume_m3": off.round(0).tolist()}
    json.dump(out, open(os.path.join(ROOT, "results", "reach", f"storage_{scen}.json"), "w"))
    for i in range(0, len(dt), max(1, len(dt) // 12)):
        print(f"t={t[i + 1]:5.0f} h  dV/dt total {out['dVdt_total'][i]:8.1f}  channel {out['dVdt_channel'][i]:8.1f}"
              f"  off-channel {out['dVdt_offchannel'][i]:8.1f} m3/s   wet land {off_area[i + 1]:6.1f} km2")


if __name__ == "__main__":
    main(*sys.argv[1:])
