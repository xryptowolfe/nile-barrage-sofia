"""Mass-closure and filling-front diagnostic for the full-river 2-D strip (natural river by default).

Why: the 75 m float32 steady run kept inflow - outflow at 42 % of Q for 288 h. At 150 m the gap is a slow
filling front (the 2-D model needs more depth than the 1-D initial profile), but at 75 m the level changes
look too small to store that much water. The prognostic variable is the surface level eta (20-90 m); in
float32 half an ulp there is ~3.8e-6 m, comparable to the per-step increments, so round-off may swallow
part of every step while the float64 boundary budget keeps counting.

This logs, every snapshot:
  closure   = (V(t) - V0) - integral(Q_in - Q_out) dt   [m3]   (V from sum h dA in float64)
  dVdt, qin, qout over the interval                     [m3/s]
  front_km  = farthest face from the inflow still carrying >= 90 % of Q
  Q at fixed chainages

    python scripts/diag_mass_front.py --ds 75 --dn 75 --precision f32 --hours 48 --snap-hours 6 --out results/gpu/diag_75_f32.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_nile_reach as R  # noqa: E402
from sofia_nile import reach  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ds", type=float, default=75.0)
    p.add_argument("--dn", type=float, default=75.0)
    p.add_argument("--scen", default="natural")
    p.add_argument("--precision", default="mixed", choices=["f32", "mixed", "f64"])
    p.add_argument("--hours", type=float, default=48.0)
    p.add_argument("--snap-hours", type=float, default=6.0)
    p.add_argument("--stop-balance", type=float, default=0.0, help="stop once |in-out|/Q stays below this for 2 snaps")
    p.add_argument("--max-wall-s", type=float, default=1e12)
    p.add_argument("--Q", type=float, default=700.0)
    p.add_argument("--H", type=float, default=4.0)
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    from sofia_nile.solver import SWESolver
    st = R.load_strip(a.ds, a.dn)
    bathy = reach.bathymetry(st)
    c = R.make_case(st, bathy, R.scenarios()[a.scen], a.Q, a.H)
    inflow = reach.inflow_profile(c["zb"][0], c["eta0"][0], st["dn"], a.Q)[None]
    stage = np.full((1, len(st["n"])), c["eta_out"], np.float32)
    sv = SWESolver(c["zb"][None], st["ds"], st["dn"], n=c["nman"][None],
                   bc={"W": ("inflow", inflow), "E": ("stage", stage), "S": "wall", "N": "wall"},
                   order=2, scheme="hll", device=a.device, precision=a.precision)
    sv.set_state(c["eta0"][None], c["qx0"][None], 0.0)
    s_km = st["s"] / 1000.0
    probes = [50, 100, 200, 300, 400, 500, 600, 700, 800, 900]
    A = st["ds"] * st["dn"]

    def vol():
        return float(sv.state()["h"][0].sum(dtype=np.float64) * A)

    V0, b0 = vol(), sv.budget_np()[0].copy()
    hist, prev = [], (V0, b0.copy(), 0.0)
    t0, k, calm = time.time(), 0, 0
    T = a.hours * 3600.0
    print(f"diag ds={a.ds} {a.precision} cells={st['dem'].shape} V0={V0:.4e}", flush=True)
    while sv.time < T - 1.0:
        k += 1
        sv.run_until(min(T, k * a.snap_hours * 3600.0), chunk=400)
        t, V, bud = sv.time, vol(), sv.budget_np()[0].copy()
        dt = max(t - prev[2], 1e-9)
        qin, qout = (bud[0] - prev[1][0]) / dt, -(bud[1] - prev[1][1]) / dt
        net = (bud[0] - b0[0]) + (bud[1] - b0[1]) + (bud[2] - b0[2]) + (bud[3] - b0[3])
        Qs = sv.face_discharge_x()[0]
        ok = np.where(Qs >= 0.9 * a.Q)[0]
        front = float(s_km[min(ok.max(), len(s_km) - 1)]) if len(ok) else float(s_km[0])
        S = sv.state()
        rec = {"t_h": t / 3600, "V_m3": V, "net_in_m3": float(net), "closure_m3": float((V - V0) - net),
               "closure_rel_of_net": float(((V - V0) - net) / max(abs(net), 1.0)),
               "dVdt": (V - prev[0]) / dt, "qin": qin, "qout": qout, "balance_rel": abs(qin - qout) / a.Q,
               "leak_m3s": (qin - qout) - (V - prev[0]) / dt, "front_km": front,
               "Q_probe": {str(km): float(Qs[min(np.searchsorted(s_km, km), len(Qs) - 1)]) for km in probes},
               "min_h": float(S["h"][0].min()), "steps": sv.steps, "wall_s": time.time() - t0}
        hist.append(rec)
        print(f"t={rec['t_h']:7.1f}h  in={qin:6.1f} out={qout:6.1f} dV/dt={rec['dVdt']:7.1f}  leak={rec['leak_m3s']:7.2f} m3/s"
              f"  closure={rec['closure_rel_of_net'] * 100:+.3f}%  front={front:6.1f} km  wall={rec['wall_s']:.0f}s", flush=True)
        prev = (V, bud, t)
        calm = calm + 1 if (a.stop_balance and rec["balance_rel"] < a.stop_balance) else 0
        out = {"ds": a.ds, "dn": a.dn, "scen": a.scen, "precision": a.precision, "Q": a.Q, "hours_target": a.hours,
               "cells": list(st["dem"].shape), "device": str(sv.device), "V0_m3": V0, "hist": hist,
               "cell_updates_per_s": st["dem"].size * sv.steps / max(time.time() - t0, 1e-9)}
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"))
        if calm >= 2 or time.time() - t0 > a.max_wall_s:
            break
    print("done", a.out, f"steps={sv.steps} wall={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
