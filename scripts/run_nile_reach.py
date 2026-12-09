"""Real-terrain Nile simulations on the Warp solver (CPU or CUDA).

  strip      build channel-fitted strips from the corridor (needs data_cache/corridor_obj.pkl or corridor90.npz)
  steady     barrage scenarios at design low flow: 2-D SWE vs 1-D standard-step, discharge + mass gates,
             SWE-in-the-loop commanded area
  transient  "close the gates": start from the natural 2-D steady state, add the barrages, watch pools fill
  gci        3-grid convergence (Roache GCI) of pool level / backwater length on one barrage reach

Scenarios are read from the SEALED prediction file and the OSM ground truth; nothing is tuned here.
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sofia_nile import reach  # noqa: E402

CACHE = os.path.join(ROOT, "data_cache")
N_CH, N_LAND = 0.03, 0.05


def strip_path(ds, dn, tag="main"):
    return os.path.join(CACHE, f"strip_{tag}_{int(ds)}_{int(round(dn * 10))}.npz")


def load_corridor():
    p = os.path.join(CACHE, "corridor_obj.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    from sofia_nile.siting import Corridor, load_cfg
    C = Corridor(os.path.join(CACHE, "corridor90.npz"), load_cfg(os.path.join(ROOT, "configs", "siting_prereg.json")))
    return C


def build_strip(ds, dn, s_from=10e3, s_to=None, half_width=2000.0, tag="main", C=None):
    C = C or load_corridor()
    s_to = s_to or C.s_apex
    st = reach.extract_strip(C, s_from, s_to, ds, dn, half_width)
    np.savez_compressed(strip_path(ds, dn, tag), **{k: v for k, v in st.items()})
    return st


def load_strip(ds, dn, tag="main"):
    d = np.load(strip_path(ds, dn, tag))
    st = {k: d[k] for k in d.files}
    st["ds"], st["dn"] = float(st["ds"]), float(st["dn"])
    return st


def scenarios():
    pred = json.load(open(os.path.join(ROOT, "results", "siting", "predictions.json")))
    ev = json.load(open(os.path.join(ROOT, "results", "siting", "evaluation.json")))
    gt = [g["chainage_km"] for g in ev["ground_truth_main_stem"]]
    ph = os.path.join(ROOT, "results", "siting", "speculative_posthoc.json")
    if os.path.exists(ph):                         # post-hoc forecast: best 5th site given the REAL barrages
        spec = [json.load(open(ph))["given_real"]["sites"][0]["chainage_km"]]
    else:
        spec = [s["chainage_km"] for s in ev["speculative_main_stem"] if s["status"] == "novel candidate"]
    return {
        "natural": {"sites": [], "outlet_pool": False},
        "ground_truth": {"sites": gt, "outlet_pool": True},                 # Delta barrage just below the apex
        "sealed_macro": {"sites": [s["chainage_km"] for s in pred["predictions"]["macro_only"]], "outlet_pool": False},
        "sealed_full": {"sites": [s["chainage_km"] for s in pred["predictions"]["full"]], "outlet_pool": False},
        "gt_plus_speculative": {"sites": sorted(gt + spec), "outlet_pool": True},
    }


def make_case(st, bathy, sc, Q, H):
    s = st["s"]
    inside = [x for x in sc["sites"] if s[1] / 1000 < x < s[-2] / 1000]
    zb, sill, recs = reach.barrage_bed(bathy, s, inside, Q, H=H)
    eta_out = float(bathy["zlw"][-1] + (H if sc["outlet_pool"] else 0.0))
    nman = np.where(bathy["wet"], N_CH, N_LAND).astype(np.float32)
    nman[sill] = 0.0
    eta1d = reach.gvf_profile(zb, s, st["dn"], nman, Q, eta_out, recs)
    eta0, qx0 = reach.initial_state(zb, bathy["wet"], eta1d, st["dn"], Q)
    return dict(zb=zb, sill=sill, recs=recs, eta_out=eta_out, eta1d=eta1d, nman=nman, eta0=eta0, qx0=qx0)


def make_solver(st, cases, Q, device=None):
    from sofia_nile.solver import SWESolver
    zb = np.stack([c["zb"] for c in cases])
    inflow = np.stack([reach.inflow_profile(c["zb"][0], c["eta0"][0], st["dn"], Q) for c in cases])
    stage = np.stack([np.full(len(st["n"]), c["eta_out"], np.float32) for c in cases])
    sv = SWESolver(zb, st["ds"], st["dn"], n=np.stack([c["nman"] for c in cases]),
                   bc={"W": ("inflow", inflow), "E": ("stage", stage), "S": "wall", "N": "wall"},
                   order=2, scheme="hll", device=device)
    sv.set_state(np.stack([c["eta0"] for c in cases]), np.stack([c["qx0"] for c in cases]),
                 np.stack([np.broadcast_to(c.get("qy0", 0.0), c["zb"].shape) for c in cases]))
    return sv


def warm_state(donor_path, st, cases, names, h_wet=1e-3):
    """Prolong a converged coarse-grid state onto this strip (same channel-fitted s, n coordinates).
    Level and velocity are interpolated, never depth or discharge: eta from wet donor cells (dry cells take the
    nearest wet level), h = max(0, eta - zb) on the fine bed; u, v likewise, then q = h u. Fine cells whose nearest
    donor cell is neither wet nor next to a wet cell stay dry, so water is not lifted onto banks the coarse grid
    kept dry. Scenarios missing from the donor keep their 1-D start. Returns the list of warm-started names."""
    from scipy import ndimage as ndi
    from scipy.interpolate import RegularGridInterpolator
    D = np.load(donor_path, allow_pickle=False)
    dnames = [str(x) for x in D["names"]]
    sd, nd = D["s"].astype(np.float64), D["n"].astype(np.float64)
    S, N = np.meshgrid(st["s"].astype(np.float64), st["n"].astype(np.float64), indexing="ij")
    pts = np.stack([np.clip(S, sd[0], sd[-1]), np.clip(N, nd[0], nd[-1])], -1)
    i_lo = np.clip(np.searchsorted(sd, S), 1, len(sd) - 1) - 1          # nearest donor cell of every fine cell
    i_n = np.where(np.abs(sd[i_lo] - S) <= np.abs(sd[i_lo + 1] - S), i_lo, i_lo + 1)
    j_lo = np.clip(np.searchsorted(nd, N), 1, len(nd) - 1) - 1
    jnear = np.abs(nd[j_lo] - N) <= np.abs(nd[j_lo + 1] - N)
    j_n = np.where(jnear, j_lo, j_lo + 1)
    done = []
    for b, name in enumerate(names):
        if name not in dnames:
            continue
        k = dnames.index(name)
        h, eta = D["h"][k].astype(np.float64), D["eta"][k].astype(np.float64)
        wet = h > h_wet
        idx = ndi.distance_transform_edt(~wet, return_distances=False, return_indices=True)
        fill = lambda f: f[idx[0], idx[1]]
        u = np.where(wet, D["qx"][k] / np.maximum(h, h_wet), 0.0)
        v = np.where(wet, D["qy"][k] / np.maximum(h, h_wet), 0.0)
        I = lambda f: RegularGridInterpolator((sd, nd), fill(f), method="linear")(pts)
        near_wet = ndi.binary_dilation(wet, iterations=1)[i_n, j_n]
        zb = cases[b]["zb"].astype(np.float64)
        h_f = np.where(near_wet, np.maximum(I(eta) - zb, 0.0), 0.0)
        ok = h_f > h_wet
        cases[b]["eta0"] = zb + np.where(ok, h_f, 0.0)
        cases[b]["qx0"] = np.where(ok, h_f * I(u), 0.0)
        cases[b]["qy0"] = np.where(ok, h_f * I(v), 0.0)
        done.append(name)
    return done


def gravity_command(C, recs_levels, intake_loss=0.3):
    """Commanded area (km2) when each barrage's canal starts at the SIMULATED pool level."""
    if not hasattr(C, "bins"):
        C.command_tables()
    cfg = C.cfg
    Sc = cfg["canal_slope_m_per_km"] / 1000.0
    L = cfg["canal_max_length_km"] * 1000
    sites = sorted(recs_levels, key=lambda r: r[0])
    tot, per = 0.0, []
    for k, (s0, lev) in enumerate(sites):
        s_next = sites[k + 1][0] if k + 1 < len(sites) else 1e12
        lam = lev - intake_loss + Sc * s0
        a = sum(C._count(name, lam, s0, min(s0 + L, s_next)).sum() for name in ("main", "rosetta", "damietta"))
        per.append(float(a))
        tot += a
    return tot, per


# ----------------------------------------------------------------------------- commands
def cmd_steady(a):
    st = load_strip(a.ds, a.dn)
    bathy = reach.bathymetry(st)
    scs = scenarios()
    names = a.scen.split(",")
    cases = [make_case(st, bathy, scs[k], a.Q, a.H) for k in names]
    warm = warm_state(a.warm_from, st, cases, names) if a.warm_from else []
    if warm:
        print(f"warm start from {a.warm_from}: {warm}", flush=True)
    sv = make_solver(st, cases, a.Q, a.device)
    V0 = sv.state()["h"].sum(axis=(1, 2), dtype=np.float64) * st["ds"] * st["dn"]
    T = a.hours * 3600.0
    hist = []
    t0 = time.time()
    snap_prev = None

    bud_prev = [sv.budget_np().copy(), 0.0, V0]

    def cb(s):
        nonlocal snap_prev
        S = s.state()
        bud, t = s.budget_np(), s.time
        V = S["h"].sum(axis=(1, 2), dtype=np.float64) * st["ds"] * st["dn"]
        if snap_prev is not None:
            dt_s = max(t - bud_prev[1], 1e-9)
            qin = (bud[:, 0] - bud_prev[0][:, 0]) / dt_s
            qout = -(bud[:, 1] - bud_prev[0][:, 1]) / dt_s
            net = bud.sum(1)                       # cumulative boundary inflow, all four sides [m3]
            hist.append({"t_h": t / 3600,
                         "max_deta_m": float(np.abs(np.where(S["h"] > 0.05, S["eta"] - snap_prev, 0)).max()),
                         "max_deta_m_per": np.abs(np.where(S["h"] > 0.05, S["eta"] - snap_prev, 0)).max((1, 2)).round(5).tolist(),
                         "balance_rel": (np.abs(qin - qout) / np.maximum(qin, 1e-9)).round(5).tolist(),
                         "q_in": qin.round(3).tolist(), "q_out": qout.round(3).tolist(),
                         "dVdt": ((V - bud_prev[2]) / dt_s).round(3).tolist(),
                         "V_m3": V.round(1).tolist(), "net_in_m3": net.round(1).tolist(),
                         "closure_rel": ((V - V0 - net) / np.maximum(np.abs(net), 1.0)).tolist(),
                         "wall_s": round(time.time() - t0, 1)})
            print(f"   t={t / 3600:7.1f} h  max|deta|={hist[-1]['max_deta_m']:.4f}  in-out={hist[-1]['balance_rel']}  "
                  f"closure={max(abs(x) for x in hist[-1]['closure_rel']):.1e}  wall={time.time() - t0:.0f}s", flush=True)
        snap_prev = S["eta"].copy()
        bud_prev[0], bud_prev[1] = bud.copy(), t
        bud_prev[2] = V

    k, stop = 0, "hours"
    while sv.time < T - 1.0:
        k += 1
        sv.run_until(min(T, k * a.snap_hours * 3600.0), chunk=400)
        cb(sv)
        if a.stop_balance > 0 and hist and max(hist[-1]["balance_rel"]) < a.stop_balance:
            stop = "balance"
            break
        if a.max_wall_s and time.time() - t0 > a.max_wall_s:
            stop = "wall"
            break
    el = time.time() - t0
    S = sv.state()
    budget = sv.budget_np()
    out = {"grid": {"ds": st["ds"], "dn": st["dn"], "ns": len(st["s"]), "nn": len(st["n"]), "B": len(names)},
           "Q": a.Q, "H": a.H, "hours": sv.time / 3600.0, "hours_cap": a.hours, "stop": stop,
           "stop_balance": a.stop_balance, "precision": sv.precision, "warm_from": a.warm_from or None,
           "warm_started": warm, "wall_s": el, "steps": sv.steps, "device": str(sv.device),
           "cell_updates_per_s": len(names) * len(st["s"]) * len(st["n"]) * sv.steps / el,
           "metric_max": bathy["metric_max"], "metric_p99": bathy["metric_p99"], "scenarios": {}}
    C = load_corridor() if a.command else None
    s = st["s"]
    lvl_nat = None
    for b, k in enumerate(names):
        c = cases[b]
        eta, h, qx = S["eta"][b], S["h"][b], S["qx"][b]
        lev2 = reach.channel_level(eta, h, bathy["wet"])
        Qs = sv.face_discharge_x()[b]
        dev = np.abs(Qs[1:-1] - a.Q) / a.Q
        pools = []
        for r in c["recs"]:
            i = r["i"]
            pools.append({"site_km": r["site_km"], "target": r["target_pool"], "pool_2d": float(np.nanmean(lev2[i - 3:i - 1])),
                          "pool_1d": float(np.mean(c["eta1d"][i - 3:i - 1])), "crest": r["crest"]})
        rec = {"sites_km": scs[k]["sites"], "pools": pools,
               "max_rel_discharge_dev": float(dev.max()), "p95_rel_discharge_dev": float(np.percentile(dev, 95)),
               "rms_2d_minus_1d_m": float(np.sqrt(np.nanmean((lev2 - c["eta1d"]) ** 2))),
               "max_abs_2d_minus_1d_m": float(np.nanmax(np.abs(lev2 - c["eta1d"]))),
               "budget_W_E": budget[b].tolist(),
               "level_2d": np.round(lev2, 3).tolist(), "level_1d": np.round(c["eta1d"], 3).tolist(),
               "discharge": np.round(Qs, 2).tolist(),
               "steady_hist": [{"t_h": hh["t_h"], "max_deta_m": hh["max_deta_m_per"][b], "balance_rel": hh["balance_rel"][b],
                                "q_in": hh["q_in"][b], "q_out": hh["q_out"][b], "dVdt": hh["dVdt"][b], "V_m3": hh["V_m3"][b],
                                "net_in_m3": hh["net_in_m3"][b], "closure_rel": hh["closure_rel"][b]} for hh in hist]}
        if k == "natural":
            lvl_nat = lev2
        if C is not None and c["recs"]:
            lv = [(r["s_km"] * 1000, p["pool_2d"]) for r, p in zip(c["recs"], pools)]
            if scs[k]["outlet_pool"]:
                lv.append((s[-1], c["eta_out"]))
            tot, per = gravity_command(C, lv)
            rec["command_area_sim_km2"], rec["command_area_per_site_km2"] = tot, per
            lv_ideal = [(r["s_km"] * 1000, r["target_pool"]) for r in c["recs"]]
            if scs[k]["outlet_pool"]:
                lv_ideal.append((s[-1], c["eta_out"]))
            rec["command_area_ideal_km2"] = gravity_command(C, lv_ideal)[0]
        out["scenarios"][k] = rec
    if lvl_nat is not None:
        for b, k in enumerate(names):
            if k == "natural":
                continue
            r = out["scenarios"][k]
            lv = np.array(r["level_2d"])
            r["backwater_km"] = [reach.backwater_length(s, lv, lvl_nat, p["site_km"] * 1000) / 1000 for p in r["pools"]]
    out["s_km"] = np.round(s / 1000, 3).tolist()
    out["zlw"] = np.round(bathy["zlw"], 3).tolist()
    out["zfp"] = np.round(st["zfp"], 3).tolist()
    out["thalweg"] = np.round(np.stack([c["zb"] for c in cases])[0].min(1), 3).tolist()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"))
    np.savez_compressed(a.out.replace(".json", "_state.npz"), names=np.array(names), s=st["s"], n=st["n"],
                        ds=st["ds"], dn=st["dn"], t_h=sv.time / 3600.0,
                        eta=S["eta"], h=S["h"], qx=S["qx"], qy=S["qy"], zb=np.stack([c["zb"] for c in cases]))
    print(f"steady {names} grid {len(s)}x{len(st['n'])} steps={sv.steps} wall={el:.0f}s "
          f"rate={out['cell_updates_per_s'] / 1e6:.1f}M/s")
    for k, r in out["scenarios"].items():
        print(f"  {k:20s} maxdQ={r['max_rel_discharge_dev']:.4f} rms(2d-1d)={r['rms_2d_minus_1d_m']:.3f} m "
              f"pools={[(round(p['site_km'], 1), round(p['pool_2d'] - p['target'], 2), round(p['pool_2d'] - p['pool_1d'], 2)) for p in r['pools']]} "
              f"bw={r.get('backwater_km')} cmd={r.get('command_area_sim_km2')}/{r.get('command_area_ideal_km2')}")


def cmd_transient(a):
    """'Close the gates' at t=0 on the natural 1-D initial state.  Run every scenario INCLUDING 'natural'
    from the same initial state and the same frame times, so barrage effect = eta_scen(t) - eta_nat(t)."""
    st = load_strip(a.ds, a.dn)
    bathy = reach.bathymetry(st)
    scs = scenarios()
    tgt = a.scen.split(",")
    nat = make_case(st, bathy, scs["natural"], a.Q, a.H)
    cases = [make_case(st, bathy, scs[k], a.Q, a.H) for k in tgt]
    sv = make_solver(st, cases, a.Q, a.device)
    sv.set_bc_profile("W", reach.inflow_profile(nat["zb"][0], nat["eta0"][0], st["dn"], a.Q))
    sv.set_state(np.stack([np.maximum(nat["eta0"], c["zb"]) for c in cases]),
                 np.stack([np.where(c["sill"], 0.0, nat["qx0"]) for c in cases]), 0.0)
    wet, zlw = bathy["wet"], bathy["zlw"]
    prof = {k: [] for k in tgt}
    qprof = {k: [] for k in tgt}
    strip = {k: [] for k in tgt}
    times, vol = [], []

    def snap(s):
        S = s.state()
        times.append(s.time / 3600.0)
        vol.append((S["h"].sum(axis=(1, 2), dtype=np.float64) * st["ds"] * st["dn"]).tolist())
        for b, k in enumerate(tgt):
            prof[k].append(np.round(reach.channel_level(S["eta"][b], S["h"][b], wet), 3))
            qprof[k].append(np.round(reach.section_discharge(S["qx"][b], st["dn"]), 1))
            strip[k].append(np.where(S["h"][b] > 0.01, S["eta"][b] - zlw[:, None], np.nan).astype(np.float16))

    snap(sv)
    t0 = time.time()
    T = a.days * 86400.0
    for kf in range(1, int(round(T / (a.frame_hours * 3600))) + 1):
        sv.run_until(kf * a.frame_hours * 3600.0, chunk=200)
        snap(sv)
        print(f"  t={sv.time / 3600:7.1f} h  wall={time.time() - t0:6.0f}s", flush=True)
    out = {"scenarios": tgt, "t_h": times, "s_km": np.round(st["s"] / 1000, 3).tolist(),
           "zlw": np.round(zlw, 3).tolist(), "zfp": np.round(st["zfp"], 3).tolist(),
           "thalweg": np.round(bathy["zb"].min(1), 3).tolist(), "level_1d_initial": np.round(nat["eta1d"], 3).tolist(),
           "sites": {k: [{"s_km": r["s_km"], "crest": r["crest"], "target_pool": r["target_pool"]} for r in c["recs"]]
                     for k, c in zip(tgt, cases)},
           "outlet_stage": {k: c["eta_out"] for k, c in zip(tgt, cases)},
           "level": {k: [v.tolist() for v in vv] for k, vv in prof.items()},
           "discharge": {k: [v.tolist() for v in vv] for k, vv in qprof.items()},
           "volume_m3": vol, "budget_m3": sv.budget_np().tolist(), "wall_s": time.time() - t0, "steps": sv.steps,
           "device": str(sv.device), "Q": a.Q, "grid": {"ds": st["ds"], "dn": st["dn"], "ns": len(st["s"]), "nn": len(st["n"])}}
    json.dump(out, open(a.out, "w"))
    np.savez_compressed(a.out.replace(".json", "_strip.npz"), t_h=np.array(times),
                        **{k: np.stack(v) for k, v in strip.items()})
    print("transient done", a.out, f"wall={out['wall_s']:.0f}s steps={sv.steps}")


def cmd_strip(a):
    C = load_corridor()
    for spec in a.grids.split(";"):
        ds, dn = (float(v) for v in spec.split(","))
        st = build_strip(ds, dn, C=C, half_width=a.half_width)
        b = reach.bathymetry(st)
        print(f"strip ds={ds} dn={dn}: {st['dem'].shape} metric max={b['metric_max']:.2f} p99={b['metric_p99']:.2f}")


def cmd_gci(a):
    """Nested grids (constant ratio) on one barrage reach with grid sequencing: each grid starts from the
    previous grid's 2-D level profile and runs until steady (max |d eta| < tol per check AND discharge
    uniform to `dq_tol`).  Reports pool level, backwater length, 2-D vs 1-D, mass budget; Roache GCI."""
    from sofia_nile.verify import gci3
    scs = scenarios()
    site = float(a.site_km)
    res, prev_prof = [], None
    for spec in a.grids.split(";"):
        ds, dn = (float(v) for v in spec.split(","))
        st = load_strip(ds, dn)
        m = (st["s"] >= (site - a.up_km) * 1000) & (st["s"] <= (site + a.down_km) * 1000)
        sub = {k: (v[m] if (isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(st["s"])) else v) for k, v in st.items()}
        bathy = reach.bathymetry(sub)
        cases = [make_case(sub, bathy, scs["natural"], a.Q, a.H),
                 make_case(sub, bathy, {"sites": [site], "outlet_pool": False}, a.Q, a.H)]
        if prev_prof is not None:                    # grid sequencing from the coarser 2-D solution
            for b, c in enumerate(cases):
                lvl = np.interp(sub["s"], prev_prof[0], prev_prof[1][b])
                lvl = np.maximum(lvl, c["eta1d"] - 5.0)
                c["eta0"], c["qx0"] = reach.initial_state(c["zb"], bathy["wet"], lvl, dn, a.Q)
        sv = make_solver(sub, cases, a.Q, a.device)
        t0 = time.time()
        hist, prev, hours = [], sv.state()["eta"].copy(), 0.0
        bud_prev = sv.budget_np().copy()
        steady = False
        cap = a.hours if prev_prof is None else a.hours_fine
        while hours < cap:
            hours += a.check_hours
            sv.run_until(hours * 3600.0, chunk=200)
            S = sv.state()
            wetm = S["h"] > 0.05
            d = float(np.abs(np.where(wetm, S["eta"] - prev, 0.0)).max())
            bud = sv.budget_np()
            dt_s = a.check_hours * 3600.0
            qin, qout = (bud[:, 0] - bud_prev[:, 0]) / dt_s, -(bud[:, 1] - bud_prev[:, 1]) / dt_s
            bal = [float(abs(qin[b] - qout[b]) / qin[b]) for b in range(2)]
            Qf = sv.face_discharge_x()
            dQ = [float(np.abs(Qf[b, 1:-1] - a.Q).max() / a.Q) for b in range(2)]
            hist.append({"t_h": hours, "max_deta_m": d, "balance_rel": bal, "q_in": qin.tolist(), "q_out": qout.tolist(),
                         "face_ripple_rel": dQ})
            prev, bud_prev = S["eta"].copy(), bud.copy()
            print(f"   grid {ds:g} m  t={hours:5.0f} h  max|deta|={d:.4f} m  in-out={bal[0]:.4f},{bal[1]:.4f}  ripple={dQ[0]:.3f},{dQ[1]:.3f}", flush=True)
            if d < a.tol and max(bal) < a.dq_tol:
                steady = True
                break
        lv = [reach.channel_level(S["eta"][b], S["h"][b], bathy["wet"]) for b in range(2)]
        prev_prof = (sub["s"], [np.where(np.isfinite(x), x, np.nan_to_num(c["eta1d"])) for x, c in zip(lv, cases)])
        i = cases[1]["recs"][0]["i"]
        k2 = max(1, int(2000 / ds))
        pool = float(np.nanmean(lv[1][i - k2:i]))
        bw = reach.backwater_length(sub["s"], lv[1], lv[0], cases[1]["recs"][0]["s_km"] * 1000) / 1000
        bud = sv.budget_np()
        vol = S["h"].sum(axis=(1, 2), dtype=np.float64) * ds * dn
        vol0 = np.array([np.maximum(c["eta0"] - c["zb"], 0).sum(dtype=np.float64) * ds * dn for c in cases])
        res.append({"ds": ds, "dn": dn, "cells": int(m.sum() * len(st["n"])), "channel_cells": bathy["channel_cells"],
                    "steady": steady, "hours": hours, "pool_m": pool, "backwater_km": bw,
                    "pool_minus_target_m": pool - cases[1]["recs"][0]["target_pool"],
                    "pool_1d_m": float(np.mean(cases[1]["eta1d"][i - k2:i])),
                    "balance_rel": hist[-1]["balance_rel"], "face_ripple_rel": hist[-1]["face_ripple_rel"],
                    "rms_2d_minus_1d_m": [float(np.sqrt(np.nanmean((lv[b] - cases[b]["eta1d"]) ** 2))) for b in range(2)],
                    "mean_2d_minus_1d_m": [float(np.nanmean(lv[b] - cases[b]["eta1d"])) for b in range(2)],
                    "mass_closure_rel": [float(abs((vol[b] - vol0[b]) - (bud[b].sum())) / max(abs(bud[b][0]), 1.0)) for b in range(2)],
                    "hist": hist, "wall_s": time.time() - t0, "steps": sv.steps,
                    "s_km": np.round(sub["s"] / 1000, 3).tolist(), "level_2d": [np.round(x, 3).tolist() for x in lv],
                    "level_1d": [np.round(c["eta1d"], 3).tolist() for c in cases]})
        print({k: v for k, v in res[-1].items() if k not in ("hist", "s_km", "level_2d", "level_1d")}, flush=True)
    r = res[0]["ds"] / res[1]["ds"]
    out = {"site_km": site, "Q": a.Q, "grids": res, "tol_m": a.tol, "dq_tol": a.dq_tol,
           "gci_pool": gci3([x["pool_m"] for x in res], r),
           "gci_backwater": gci3([x["backwater_km"] for x in res], r)}
    json.dump(out, open(a.out, "w"))
    print(json.dumps({k: out[k] for k in ("gci_pool", "gci_backwater")}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("strip")
    p.add_argument("--grids", default="400,125")
    p.add_argument("--half-width", type=float, default=2000.0)
    for name in ("steady", "transient", "gci"):
        p = sp.add_parser(name)
        p.add_argument("--ds", type=float, default=400.0)
        p.add_argument("--dn", type=float, default=125.0)
        p.add_argument("--Q", type=float, default=700.0)
        p.add_argument("--H", type=float, default=4.0)
        p.add_argument("--device", default=None)
        p.add_argument("--out", required=True)
    sp.choices["steady"].add_argument("--scen", default="natural,ground_truth,sealed_macro,sealed_full,gt_plus_speculative")
    sp.choices["steady"].add_argument("--hours", type=float, default=12.0)
    sp.choices["steady"].add_argument("--snap-hours", type=float, default=2.0)
    sp.choices["steady"].add_argument("--command", action="store_true")
    sp.choices["steady"].add_argument("--stop-balance", type=float, default=0.0,
                                      help="stop when |Q_in - Q_out| / Q_in over a snapshot is below this in every scenario")
    sp.choices["steady"].add_argument("--max-wall-s", type=float, default=0.0)
    sp.choices["steady"].add_argument("--warm-from", default=None,
                                      help="*_state.npz of a coarser steady run on the same strip family (prolonged)")
    sp.choices["transient"].add_argument("--scen", default="ground_truth,sealed_macro")
    sp.choices["transient"].add_argument("--days", type=float, default=4.0)
    sp.choices["transient"].add_argument("--frame-hours", type=float, default=3.0)
    sp.choices["gci"].add_argument("--grids", default="212.1,212.1;150,150;106.1,106.1")
    sp.choices["gci"].add_argument("--site-km", default="529.4")
    sp.choices["gci"].add_argument("--up-km", type=float, default=100.0)
    sp.choices["gci"].add_argument("--down-km", type=float, default=15.0)
    sp.choices["gci"].add_argument("--hours", type=float, default=336.0)
    sp.choices["gci"].add_argument("--check-hours", type=float, default=6.0)
    sp.choices["gci"].add_argument("--tol", type=float, default=0.01)
    sp.choices["gci"].add_argument("--dq-tol", type=float, default=0.01)
    sp.choices["gci"].add_argument("--hours-fine", type=float, default=96.0)
    a = ap.parse_args()
    {"strip": cmd_strip, "steady": cmd_steady, "transient": cmd_transient, "gci": cmd_gci}[a.cmd](a)


if __name__ == "__main__":
    main()
