"""Build the Aswan -> Mediterranean corridor: UTM DEM, water mask, centrelines, chainage.

Output: data_cache/corridor90.npz  (no barrage information is used or stored).
"""
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sofia_nile import geo  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data_cache")
BOUNDS = (29.80, 23.95, 32.98, 31.62)
RES = 90.0


def main():
    t0 = time.time()
    dem, T = geo.dem_to_utm(os.path.join(CACHE, "dem90"), BOUNDS, RES)
    print(f"DEM {dem.shape} in {time.time() - t0:.1f}s; range {np.nanmin(dem):.1f}..{np.nanmax(dem):.1f} m")
    wf = geo.worldcover_water(BOUNDS, T, dem.shape)
    water = wf > 0.3
    # bridge decks / structures are a few pixels wide: close them so the river is one connected body
    water = ndi.binary_closing(water, structure=np.ones((5, 5)), iterations=1) | water
    lab, nl = ndi.label(water)
    sizes = ndi.sum(water, lab, index=np.arange(1, nl + 1))
    keep = np.isin(lab, 1 + np.nonzero(sizes * RES * RES > 2e6)[0])
    print(f"water: {water.sum()} px, kept {keep.sum()} px in large bodies; {time.time() - t0:.1f}s")

    lines = {}
    # Damietta branch is narrower than the 'wide channel' filter, so it uses plain water connectivity
    for name, a, b, wide in (("main", "aswan", "apex", True), ("rosetta", "apex", "rosetta_mouth", True),
                             ("damietta", "apex", "damietta_mouth", False)):
        xs, ys, s = geo.centreline(keep.astype(np.float32), dem, T, geo.ANCHORS[a], geo.ANCHORS[b], coarse=2,
                                   prefer_wide=wide)
        lines[name] = (xs, ys, s)
        print(f"  {name:9s}: {s[-1] / 1000:7.1f} km, {len(s)} stations ({time.time() - t0:.1f}s)")

    np.savez_compressed(os.path.join(CACHE, "corridor90.npz"), dem=dem, water=wf.astype(np.float16),
                        water_kept=keep, transform=np.array(T)[:6], res=RES, bounds=np.array(BOUNDS),
                        **{f"{k}_x": v[0] for k, v in lines.items()}, **{f"{k}_y": v[1] for k, v in lines.items()},
                        **{f"{k}_s": v[2] for k, v in lines.items()})
    print(f"saved corridor90.npz in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
