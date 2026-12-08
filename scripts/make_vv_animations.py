"""Frames for the HTML playback of two verification cases (solver vs exact solution)."""
import base64
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sofia_nile import analytic as A  # noqa: E402
from sofia_nile.solver import SWESolver  # noqa: E402

OUT = os.path.join(ROOT, "results", "anim")


def stoker(N=400, t_end=0.06, nf=40):
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    frames = {"x": np.round(x, 4).tolist(), "t": [], "exact": [], "hll_o2": [], "rusanov_o1": []}
    sol = {}
    for key, scheme, order in (("hll_o2", "hll", 2), ("rusanov_o1", "rusanov", 1)):
        s = SWESolver(np.zeros((N, 2)), dx, dx, order=order, scheme=scheme, bc={"W": "transmissive", "E": "transmissive"})
        s.set_state(np.where(x < 0.5, 1.0, 0.1)[:, None] * np.ones((1, 2)))
        sol[key] = s
    for k in range(nf + 1):
        t = t_end * k / nf
        for key, s in sol.items():
            if t > 0:
                s.run_until(t, chunk=2)
            frames[key].append(np.round(s.state()["h"][0, :, 0], 4).tolist())
        he = A.stoker(x, max(t, 1e-9), 1.0, 0.1, 0.5)[0] if t > 0 else np.where(x < 0.5, 1.0, 0.1)
        frames["exact"].append(np.round(he, 4).tolist())
        frames["t"].append(round(t, 5))
    return frames


def thacker(N=128, nf=48):
    L = 4.0
    dx = L / N
    xs = (np.arange(N) + 0.5) * dx
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    h0, u0, v0, zb, T = A.thacker_planar(X, Y, 0.0)
    # float64 build with 1e-5 m thin-film thresholds, as in gate G5 (the production 1e-3 m thresholds strand
    # visible films outside the exact shoreline)
    s = SWESolver(zb, dx, dx, n=0.0, order=2, scheme="hll", precision="f64", h_dry=1e-5, eps_h=1e-5)
    s.set_state(zb + h0, h0 * u0, h0 * v0)
    m0 = s.mass()[0]
    hmax = 0.2
    fr, ex, ts, err, mass = [], [], [], [], []
    for k in range(nf + 1):
        t = T * k / nf
        if t > 0:
            s.run_until(t, chunk=2)
        h = s.state()["h"][0]
        he = A.thacker_planar(X, Y, t)[0]
        fr.append(base64.b64encode(np.clip(h / hmax * 255, 0, 255).astype(np.uint8).tobytes()).decode())
        ex.append(base64.b64encode((he > 1e-4).astype(np.uint8).tobytes()).decode())
        ts.append(round(t, 4))
        err.append(float(np.mean(np.abs(h - he))))
        mass.append(float(s.mass()[0] / m0 - 1))
    j = N // 2
    return {"N": N, "L": L, "hmax": hmax, "period_s": T, "t": ts, "h_u8_b64": fr, "wet_exact_b64": ex,
            "L1": err, "mass_rel": mass, "precision": "f64", "film_thresholds_m": 1e-5, "zb_mid": np.round(zb[:, j], 4).tolist()}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    json.dump(stoker(), open(os.path.join(OUT, "stoker.json"), "w"))
    json.dump(thacker(), open(os.path.join(OUT, "thacker.json"), "w"))
    print("ok", {f: os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT)})
