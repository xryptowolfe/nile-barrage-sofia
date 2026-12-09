"""Sofia-style verification gates: every generated solver must pass these before it is used.

Each gate is "a short script, a run, and a check" against an exact solution or an
exact invariant.  `run_all(level)` returns a JSON-serialisable report; `level`
"quick" fits a laptop CPU / CI, "full" is meant for a GPU (T4).
"""
from __future__ import annotations

import time

import numpy as np
import warp as wp

from . import analytic as A
from .dsl import manufactured_source, shallow_water
from .solver import NG, SWESolver, default_device

G = 9.81


def _order(errs, Ns):
    e, N = np.asarray(errs, float), np.asarray(Ns, float)
    p = np.polyfit(np.log(1.0 / N), np.log(e), 1)[0]
    pairs = [float(np.log(e[k] / e[k + 1]) / np.log(N[k + 1] / N[k])) for k in range(len(N) - 1)]
    return float(p), pairs


def _down(a, n=200):
    a = np.asarray(a, float)
    idx = np.linspace(0, len(a) - 1, min(n, len(a))).astype(int)
    return [round(float(v), 5) for v in a[idx]]


# ----------------------------------------------------------------------------- G1
def gate_lake_at_rest(nx=96, ny=72, steps=600):
    xs, ys = (np.arange(nx) + 0.5) / nx, (np.arange(ny) + 0.5) / ny
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    zb = 0.8 * np.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / 0.01) + 0.3 * np.sin(7 * X) * np.cos(5 * Y) + 0.2
    rows = []
    for scheme in ("hll", "rusanov"):
        for order in (1, 2):
            s = SWESolver(zb, 1 / nx, 1 / ny, n=0.03, order=order, scheme=scheme)
            s.set_state(1.0)
            s.run_steps(steps, chunk=200)
            st = s.state()
            wet = st["h"] > 0
            rows.append({"scheme": scheme, "order": order,
                         "max_abs_q": float(max(np.abs(st["qx"]).max(), np.abs(st["qy"]).max())),
                         "max_abs_deta": float(np.abs(st["eta"][wet] - 1.0).max()),
                         "dry_cells": int((~wet).sum())})
    # well-balanced = lake at rest kept to round-off (Audusse et al. 2004).  The first version demanded
    # max|q| == 0 exactly; that held on CPU but not on a T4, where fused multiply-adds leave ~1e-7 in the
    # Rusanov solvers.  Criterion now scales with the machine epsilon of the precision actually run.
    eps = float(np.finfo(s.npt).eps)
    hmax = float(st["h"].max())
    q_tol = 10.0 * eps * hmax * np.sqrt(9.81 * hmax)
    e_tol = 10.0 * eps * 1.0
    ok = all(r["max_abs_q"] <= q_tol and r["max_abs_deta"] <= max(e_tol, 1e-12) for r in rows)
    return {"name": f"Lake at rest over rough bed with emerged island ({ {'f64': 'float64', 'mixed': 'mixed precision'}.get(s.precision, 'float32') })",
            "status": "PASS" if ok else "FAIL", "q_tol": q_tol,
            "criterion": "max|q| <= 10 eps h_max sqrt(g h_max) and max|d eta| <= 10 eps (round-off) for all 4 generated solvers",
            "rows": rows}


# ----------------------------------------------------------------------------- G2
def gate_mass_wetdry(n=128, t_end=3.0):
    L = 4.0
    xs = (np.arange(n) + 0.5) * L / n
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    zb = 0.25 * ((X - 2) ** 2 + (Y - 2) ** 2) - 0.6 + 0.1 * np.sin(3 * X) * np.cos(2 * Y)
    eta0 = 0.15 * np.exp(-((X - 1.4) ** 2 + (Y - 2.3) ** 2) / 0.1)
    s = SWESolver(zb, L / n, L / n, n=0.0, order=2, scheme="hll")
    s.set_state(eta0)
    m0 = s.mass()[0]
    hmin = [np.inf]

    def cb(sv):
        hmin[0] = min(hmin[0], float(sv.state()["h"].min()))

    s.run_until(t_end, chunk=100, callback=cb)
    rel = float(abs(s.mass()[0] - m0) / m0)
    return {"name": "Mass conservation, closed bowl with moving shorelines", "status": "PASS" if rel < 1e-5 and hmin[0] >= 0 else "FAIL",
            "criterion": "|dM|/M < 1e-5 and h >= 0 everywhere", "rel_mass_drift": rel, "min_h": hmin[0], "steps": s.steps}


# ----------------------------------------------------------------------------- G3/G4 dam breaks
def _dambreak(Ns, exact, hl, hr, t_end, scheme, order):
    errs, last = [], None
    for N in Ns:
        dx = 1.0 / N
        x = (np.arange(N) + 0.5) * dx
        s = SWESolver(np.zeros((N, 2)), dx, dx, order=order, scheme=scheme,
                      bc={"W": "transmissive", "E": "transmissive"})
        s.set_state(np.where(x < 0.5, hl, hr)[:, None] * np.ones((1, 2)))
        s.run_until(t_end, chunk=100)
        h = s.state()["h"][0, :, 0]
        he, _ = exact(x, t_end)
        errs.append(float(np.mean(np.abs(h - he))))
        last = (x, h, he)
    return errs, last


def gate_dambreak(Ns=(100, 200, 400, 800), t_end=0.05):
    out = {}
    for label, exact, hl, hr in (("ritter_dry", lambda x, t: A.ritter(x, t, 1.0, 0.5), 1.0, 0.0),
                                 ("stoker_wet", lambda x, t: A.stoker(x, t, 1.0, 0.1, 0.5), 1.0, 0.1)):
        rows = []
        for scheme, order in (("rusanov", 1), ("hll", 1), ("hll", 2)):
            errs, (x, h, he) = _dambreak(Ns, exact, hl, hr, t_end, scheme, order)
            p, pairs = _order(errs, Ns)
            rows.append({"scheme": scheme, "order": order, "L1": errs, "observed_order": p, "pairwise": pairs,
                         "profile": {"x": _down(x), "h": _down(h), "h_exact": _down(he)}})
        out[label] = rows
    best = {k: min(r["L1"][-1] for r in v) for k, v in out.items()}
    ok = all(r["observed_order"] > 0.55 for v in out.values() for r in v) and \
        all(v[2]["L1"][-1] < v[0]["L1"][-1] for v in out.values())
    return {"name": "Dam break: Ritter (dry bed) and Stoker (wet bed, shock) vs exact Riemann solutions",
            "status": "PASS" if ok else "FAIL", "Ns": list(Ns), "t_end": t_end,
            "criterion": "every solver converges (order > 0.55 with discontinuities); HLL-MUSCL beats Rusanov-1",
            "cases": out, "finest_L1": best}


# ----------------------------------------------------------------------------- G5 bump
def gate_bump(Ns=(100, 200, 400), t_end=300.0):
    q, hout, L = 4.42, 2.0, 25.0
    rows = []
    for scheme, order in (("rusanov", 1), ("hll", 2)):
        errs, qerr, prof = [], [], None
        for N in Ns:
            dx = L / N
            x = (np.arange(N) + 0.5) * dx
            zb = A.bump_bed(x)
            s = SWESolver(np.repeat(zb[:, None], 2, 1), dx, dx, n=0.0, order=order, scheme=scheme,
                          bc={"W": ("inflow", np.full(2, q)), "E": ("stage", np.full(2, hout))})
            s.set_state(np.full((N, 2), hout), np.full((N, 2), q))
            s.run_until(t_end, chunk=500)
            st = s.state()
            h, qx = st["h"][0, :, 0], st["qx"][0, :, 0]
            he, _ = A.bump_subcritical(x, q, hout)
            errs.append(float(np.mean(np.abs(h - he))))
            qerr.append(float(np.max(np.abs(qx - q)) / q))
            prof = {"x": _down(x), "eta": _down(h + zb), "eta_exact": _down(he + zb), "zb": _down(zb), "q": _down(qx)}
        p, _ = _order(errs, Ns)
        rows.append({"scheme": scheme, "order": order, "L1": errs, "observed_order": p, "max_rel_q_dev": qerr,
                     "profile": prof})
    ok = rows[1]["max_rel_q_dev"][-1] < 2e-3 and rows[1]["L1"][-1] < rows[0]["L1"][-1] and rows[1]["observed_order"] > 1.3
    return {"name": "Steady subcritical flow over a bump (Bernoulli exact)", "status": "PASS" if ok else "FAIL",
            "criterion": "steady discharge uniform to 0.2%; 2nd-order solver converges at order > 1.3",
            "Ns": list(Ns), "rows": rows}


# ----------------------------------------------------------------------------- G6 Thacker
def gate_thacker(Ns=(50, 100, 200), periods=1.0):
    L = 4.0
    rows, snaps = [], None
    for N in Ns:
        dx = L / N
        xs = (np.arange(N) + 0.5) * dx
        X, Y = np.meshgrid(xs, xs, indexing="ij")
        h0, u0, v0, zb, T = A.thacker_planar(X, Y, 0.0)
        # thin-film thresholds 1e-5 m: with the production 1e-3 m (KP desingularisation + dry cut-off) films
        # strand on the retreating slope and the error floors at ~3e-4 m for every grid (found on the T4 in
        # float64, 2026-12-08: L1 3.96e-4, 3.06e-4, 3.03e-4, 3.13e-4 at N = 100..800).  That floor is a
        # modelling parameter, reported separately; the gate tests the discretisation.
        from . import solver as _sv
        # f32 keeps the production thresholds (10 um films lose mass to float32 round-off); mixed carries the
        # level as hi + lo and conserves mass like f64, so it uses the fine thresholds too
        thr = 1e-5 if _sv.DEFAULT_PRECISION in ("f64", "mixed") else 1e-3
        s = SWESolver(zb, dx, dx, n=0.0, order=2, scheme="hll", h_dry=thr, eps_h=thr)
        s.set_state(zb + h0, h0 * u0, h0 * v0)
        m0 = s.mass()[0]
        tt = periods * T
        s.run_until(tt, chunk=100)
        h = s.state()["h"][0]
        he, *_ = A.thacker_planar(X, Y, tt)
        rows.append({"N": N, "L1_h": float(np.mean(np.abs(h - he))), "rel_mass": float(abs(s.mass()[0] - m0) / m0),
                     "min_h": float(h.min())})
        if N == Ns[-1]:
            j = N // 2
            snaps = {"x": _down(xs), "h": _down(h[:, j]), "h_exact": _down(he[:, j]), "zb": _down(zb[:, j]), "period_s": T}
    p, _ = _order([r["L1_h"] for r in rows], Ns)
    ok = p > 0.7 and all(r["min_h"] >= 0 and r["rel_mass"] < 1e-5 for r in rows)
    return {"name": "Thacker planar surface in a paraboloid (2-D moving wet/dry shoreline)",
            "status": "PASS" if ok else "FAIL",
            "criterion": "converges (order > 0.7), h >= 0, mass to 1e-5",
            "film_thresholds_m": thr,
            "film_floor_note": "with production thresholds 1e-3 m the L1 error floors at ~3e-4 m (stranded films)",
            "rows": rows, "observed_order": p, "section": snaps}


# ----------------------------------------------------------------------------- G7 MMS
def gate_mms(Ns=(16, 32, 64, 128), t_end=0.2):
    law = shallow_water()
    he, ue, ve, zbe = A.mms_fields()
    S = manufactured_source(law, {law.prim[0]: he, law.prim[1]: ue, law.prim[2]: ve}, zbe)
    import sympy as sp
    from .dsl import x as xs_, y as ys_, t as ts_
    fh = sp.lambdify((xs_, ys_, ts_), he, "numpy")
    fu = sp.lambdify((xs_, ys_, ts_), ue, "numpy")
    fv = sp.lambdify((xs_, ys_, ts_), ve, "numpy")
    fz = sp.lambdify((xs_, ys_), zbe, "numpy")
    rows = []
    for scheme, order, lim in (("hll", 1, "minmod"), ("hll", 2, "minmod"), ("hll", 2, "mc"), ("rusanov", 2, "mc")):
        errs = []
        for N in Ns:
            dx = 1.0 / N
            c = (np.arange(N) + 0.5) * dx
            X, Y = np.meshgrid(c, c, indexing="ij")
            zb = fz(X, Y)
            h0 = fh(X, Y, 0.0)
            s = SWESolver(zb, dx, dx, order=order, scheme=scheme, limiter=lim, mms_source=S, cfl=0.4,
                          bc={k: "periodic" for k in "WESN"})
            s.set_state(zb + h0, h0 * fu(X, Y, 0.0), h0 * fv(X, Y, 0.0))
            s.run_until(t_end, chunk=100)
            h = s.state()["h"][0]
            errs.append(float(np.mean(np.abs(h - fh(X, Y, t_end)))))
        p, pairs = _order(errs, Ns)
        rows.append({"scheme": scheme, "order": order, "limiter": lim, "L1": errs, "observed_order": p, "pairwise": pairs})
    ok = abs(rows[0]["pairwise"][-1] - 1) < 0.3 and rows[2]["pairwise"][-1] > 1.7 and rows[1]["pairwise"][-1] > 1.7
    return {"name": "Method of manufactured solutions (source derived symbolically from the DSL)",
            "status": "PASS" if ok else "FAIL", "Ns": list(Ns),
            "criterion": "asymptotic (finest-pair) order: 1st-order solver 1 +/- 0.3; MUSCL+SSP-RK2 > 1.7",
            "rows": rows, "source_terms": [str(sp.count_ops(si)) + " ops" for si in S]}


# ----------------------------------------------------------------------------- G8 normal depth
def gate_normal_depth(N=400, S0=1e-3, q=2.0, n=0.03, Lx=4000.0):
    hn = A.normal_depth(q, n, S0)
    dx = Lx / N
    x = (np.arange(N) + 0.5) * dx
    zb = -S0 * x
    zb2 = np.repeat(zb[:, None], 2, 1)
    out_stage = zb[-1] + hn
    s = SWESolver(zb2, dx, dx, n=n, order=2, scheme="hll",
                  bc={"W": ("inflow", np.full(2, q)), "E": ("stage", np.full(2, out_stage))})
    s.set_state(zb2 + hn, np.full((N, 2), q))
    s.run_until(6 * 3600.0, chunk=1000)
    h = s.state()["h"][0, :, 0]
    mid = slice(N // 4, 3 * N // 4)
    rel = float(np.max(np.abs(h[mid] - hn)) / hn)
    return {"name": "Manning uniform flow (friction source vs normal depth)", "status": "PASS" if rel < 0.01 else "FAIL",
            "criterion": "|h - h_n|/h_n < 1% over the middle half of the reach", "h_normal": float(hn),
            "max_rel_dev": rel}


# ----------------------------------------------------------------------------- G9 adjoint
def gate_adjoint(nx=40, ny=12, steps=120, dt=0.5, dx=20.0):
    """Reverse-mode gradient of a stage misfit w.r.t. Manning n through the generated kernels (wp.Tape)."""
    xs = (np.arange(nx) + 0.5) * dx
    zb = np.repeat((-1e-3 * xs)[:, None], ny, 1) + 0.3 * np.exp(-((np.arange(ny) - ny / 2) ** 2) / 8.0)[None, :]
    q_in, h_out = 1.5, 1.2
    base = SWESolver(zb, dx, dx, n=0.03, order=2, scheme="hll", precision="f32",    # adjoint harness is float32
                     bc={"W": ("inflow", np.full(ny, q_in)), "E": ("stage", np.full(ny, zb[-1].mean() + h_out))})
    m, dev = base.mod, base.device
    sh = (1, base.Nx, base.Ny)
    eta0 = np.maximum(np.full((nx, ny), zb[-1].mean() + h_out), zb)
    base.set_state(eta0, q_in, 0.0)
    U0 = [wp.array(u.numpy(), dtype=float, device=dev) for u in base.U[0]]
    base.dt_arr.assign(np.array([dt], np.float32))
    gauge = (slice(NG + 3, NG + nx - 3, 6), slice(NG + ny // 2, NG + ny // 2 + 1))

    def forward(n_val, tape_on):
        n_arr = wp.array(np.full(sh, n_val, np.float32), dtype=float, device=dev, requires_grad=tape_on)
        tape = wp.Tape() if tape_on else None
        if tape:
            tape.__enter__()
        U = [wp.array(u.numpy(), dtype=float, device=dev, requires_grad=tape_on) for u in U0]
        for _ in range(steps):
            sx, sy, fx, fy = (wp.zeros(sh, dtype=wp.vec4, device=dev, requires_grad=tape_on) for _ in range(4))
            sx2, sy2, fx2, fy2 = (wp.zeros(sh, dtype=wp.vec4, device=dev, requires_grad=tape_on) for _ in range(4))
            U1 = [wp.zeros(sh, dtype=float, device=dev, requires_grad=tape_on) for _ in range(3)]
            U2 = [wp.zeros(sh, dtype=float, device=dev, requires_grad=tape_on) for _ in range(3)]
            for Ubase, Uin, Uout, al, toff, S in ((U, U, U1, 0.0, 0.0, (sx, sy, fx, fy)), (U, U1, U2, 0.5, 1.0, (sx2, sy2, fx2, fy2))):
                wp.launch(m.bc_kernel, dim=sh, inputs=[*Uin, base.zb, base.bct, base.bcv], device=dev)
                wp.launch(m.slopes_kernel, dim=sh, inputs=[*Uin, base.zb, S[0], S[1]], device=dev)
                wp.launch(m.flux_x_kernel, dim=sh, inputs=[*Uin, base.zb, S[0], G, S[2]], device=dev)
                wp.launch(m.flux_y_kernel, dim=sh, inputs=[*Uin, base.zb, S[1], G, S[3]], device=dev)
                wp.launch(m.update_kernel, dim=sh, inputs=[*Ubase, *Uin, base.zb, n_arr, S[0], S[1], S[2], S[3],
                                                          base.dt_arr, base.t_arr, al, 0.5, toff, dx, dx, G, 0.0, 0.0,
                                                          *Uout, base.budget], device=dev)
            U = U2
        e = U[0]
        return e, n_arr, tape

    e_obs = forward(0.035, False)[0].numpy()[0][gauge].copy()
    obs = wp.array(e_obs.astype(np.float32).ravel(), dtype=float, device=dev)

    @wp.kernel
    def misfit(e: wp.array3d(dtype=float), obs: wp.array(dtype=float), i0: int, di: int, j0: int, n_g: int,
               loss: wp.array(dtype=float)):
        k = wp.tid()
        d = e[0, i0 + k * di, j0] - obs[k]
        wp.atomic_add(loss, 0, d * d)

    n_g = e_obs.size
    i0, di, j0 = NG + 3, 6, NG + ny // 2

    def loss_of(n_val, grad=False):
        e, n_arr, tape = forward(n_val, grad)
        loss = wp.zeros(1, dtype=float, device=dev, requires_grad=grad)
        wp.launch(misfit, dim=n_g, inputs=[e, obs, i0, di, j0, n_g, loss], device=dev)
        if grad:
            tape.__exit__(None, None, None)
            tape.backward(loss=loss)
            gsum = float(n_arr.grad.numpy()[0, NG:-NG, NG:-NG].sum())
            return float(loss.numpy()[0]), gsum
        return float(loss.numpy()[0]), None

    n0, eps = 0.028, 2e-4
    L0, g_ad = loss_of(n0, True)
    Lp, _ = loss_of(n0 + eps)
    Lm, _ = loss_of(n0 - eps)
    g_fd = (Lp - Lm) / (2 * eps)
    rel = abs(g_ad - g_fd) / max(abs(g_fd), 1e-30)
    return {"name": "Reverse-mode adjoint through generated Warp kernels (wp.Tape) vs central FD",
            "status": "PASS" if rel < 0.02 else "FAIL", "criterion": "relative gradient error < 2%",
            "dLdn_adjoint": g_ad, "dLdn_fd": g_fd, "rel_err": rel, "steps": steps}


# ----------------------------------------------------------------------------- perf
def gate_performance(n=512, steps=400):
    """Throughput of the production kernel (mixed precision) and, for comparison, plain float32."""
    zb = np.zeros((n, n))
    xs = np.arange(n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    rates = {}
    for prec in ("mixed", "f32"):
        s = SWESolver(zb, 10.0, 10.0, n=0.03, order=2, scheme="hll", bc={k: "wall" for k in "WESN"}, precision=prec)
        s.set_state(1.0 + 0.5 * np.exp(-((X - n / 2) ** 2 + (Y - n / 2) ** 2) / (n / 10) ** 2))
        s.run_steps(20)
        el = s.run_steps(steps, chunk=steps)
        rates[prec] = (el, n * n * steps / el)
    return {"name": "Throughput (2nd-order HLL, SSP-RK2)", "status": "INFO", "device": str(s.device),
            "cells": n * n, "steps": steps, "precision": "mixed", "seconds": rates["mixed"][0],
            "cell_updates_per_s": rates["mixed"][1], "cell_updates_per_s_f32": rates["f32"][1]}


LEVELS = {
    "quick": dict(dambreak=dict(Ns=(100, 200, 400, 800)), bump=dict(Ns=(100, 200, 400)),
                  thacker=dict(Ns=(40, 80, 160)), mms=dict(Ns=(16, 32, 64, 128)), perf=dict(n=256, steps=100)),
    "full": dict(dambreak=dict(Ns=(200, 400, 800, 1600, 3200)), bump=dict(Ns=(100, 200, 400, 800, 1600)),
                 thacker=dict(Ns=(100, 200, 400, 800)), mms=dict(Ns=(32, 64, 128, 256, 512)), perf=dict(n=2048, steps=400)),
}


def run_all(level="quick", log=print):
    cfg = LEVELS[level]
    report = {"level": level, "device": default_device(), "gates": {}}
    gates = [("G1_lake_at_rest", lambda: gate_lake_at_rest()),
             ("G2_mass_wetdry", lambda: gate_mass_wetdry()),
             ("G3_dambreak", lambda: gate_dambreak(**cfg["dambreak"])),
             ("G4_bump", lambda: gate_bump(**cfg["bump"])),
             ("G5_thacker", lambda: gate_thacker(**cfg["thacker"])),
             ("G6_mms_order", lambda: gate_mms(**cfg["mms"])),
             ("G7_normal_depth", lambda: gate_normal_depth()),
             ("G8_adjoint", lambda: gate_adjoint()),
             ("G9_performance", lambda: gate_performance(**cfg["perf"]))]
    for key, fn in gates:
        t0 = time.time()
        r = fn()
        r["wall_s"] = round(time.time() - t0, 2)
        report["gates"][key] = r
        log(f"[{r['status']:>4}] {key:18s} {r['wall_s']:7.1f}s  {r['name']}")
    return report


# ----------------------------------------------------------------------------- GCI
def gci3(values_coarse_to_fine, r=2.0, Fs=1.25):
    """Roache grid-convergence index from three grids with constant refinement ratio r."""
    f3, f2, f1 = (float(v) for v in values_coarse_to_fine)
    e32, e21 = f3 - f2, f2 - f1
    out = {"f_coarse": f3, "f_medium": f2, "f_fine": f1, "r": r}
    if abs(e21) < 1e-12:
        out.update(kind="converged", p=None, gci_fine_rel=0.0, f_extrapolated=f1)
        return out
    ratio = e32 / e21
    if ratio <= 0:
        out.update(kind="oscillatory", p=None, gci_fine_rel=Fs * abs(e21) / max(abs(f1), 1e-12),
                   f_extrapolated=None)
        return out
    p = np.log(ratio) / np.log(r)
    pe = min(max(p, 0.5), 4.0)
    out.update(kind="monotone" if p >= 0.5 else "monotone, not asymptotic (p < 0.5)", p=float(p), f_extrapolated=f1 + (f1 - f2) / (r ** pe - 1),
               gci_fine_rel=Fs * abs(e21 / max(abs(f1), 1e-12)) / (r ** pe - 1),
               gci_fine_abs=Fs * abs(e21) / (r ** pe - 1))
    return out
