"""Deterministic lowering: continuous `Law` -> numerical flux -> CSE -> NVIDIA Warp module.

Pass 1  (discretisation): hydrostatic reconstruction (Audusse et al. 2004) of the
        face states + an approximate Riemann solver (Rusanov or HLL) built
        *symbolically* from the law's flux vectors and speed bounds.
Pass 2  (optimisation):   SymPy common-subexpression elimination.
Pass 3  (code emission):  float32 Warp `@wp.func`s spliced into finite-volume
        kernel templates (ghost-cell BCs, MUSCL slopes, face fluxes, update with
        semi-implicit Manning friction, SSP-RK2 combination, device-side CFL).

The emitted module is written to `sofia_nile/generated/` so a human can read it.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import re
import sys

import sympy as sp
from sympy.printing.pycode import PythonCodePrinter

from .dsl import Law, x as X_SYM, y as Y_SYM, t as T_SYM

GEN_DIR = os.path.join(os.path.dirname(__file__), "generated")


# --------------------------------------------------------------------------- printer
class WarpPrinter(PythonCodePrinter):
    """SymPy -> strictly float32 Warp expressions."""

    def _print_Max(self, e):
        out = self._print(e.args[0])
        for a in e.args[1:]:
            out = f"wp.max({out}, {self._print(a)})"
        return out

    def _print_Min(self, e):
        out = self._print(e.args[0])
        for a in e.args[1:]:
            out = f"wp.min({out}, {self._print(a)})"
        return out

    def _print_Abs(self, e):
        return f"wp.abs({self._print(e.args[0])})"

    def _print_Integer(self, e):
        return f"{float(e):.1f}"

    def _print_Rational(self, e):
        return repr(float(e))

    def _print_Float(self, e):
        return repr(float(e))

    def _print_Pi(self, e):
        return "3.14159265358979"

    def _print_sin(self, e):
        return f"wp.sin({self._print(e.args[0])})"

    def _print_cos(self, e):
        return f"wp.cos({self._print(e.args[0])})"

    def _print_exp(self, e):
        return f"wp.exp({self._print(e.args[0])})"

    def _print_Pow(self, e):
        b = self._print(e.base)
        if e.exp.is_Number:
            p = float(e.exp)
            if p == 0.5:
                return f"wp.sqrt({b})"
            if p == -0.5:
                return f"(1.0 / wp.sqrt({b}))"
            if p.is_integer() and 1 <= abs(p) <= 4:
                prod = " * ".join([f"({b})"] * int(abs(p)))
                return f"({prod})" if p > 0 else f"(1.0 / ({prod}))"
        return f"wp.pow({b}, {self._print(e.exp)})"


def to_warp(expr) -> str:
    return WarpPrinter().doprint(expr)


def emit_func(name: str, args: list[str], exprs, ret: str = "wp.vec4", prefix: str = "t") -> tuple[str, int]:
    repl, reduced = sp.cse(list(exprs), symbols=sp.numbered_symbols(prefix), optimizations="basic")
    lines = ["@wp.func", f"def {name}(" + ", ".join(f"{a}: float" for a in args) + f") -> {ret}:"]
    for s, e in repl:
        lines.append(f"    {s} = {to_warp(e)}")
    lines.append(f"    return {ret}(" + ", ".join(to_warp(r) for r in reduced) + ")")
    return "\n".join(lines) + "\n", len(repl)


# --------------------------------------------------------------------------- pass 1
def numerical_flux(law: Law, axis: str, scheme: str):
    """Hydrostatically reconstructed numerical flux for one face, built symbolically.

    Inputs (face-reconstructed): etaL, hL, uL, vL | etaR, hR, uR, vR.
    Returns 4 outputs: [mass, mom_x, mom_y] fluxes as seen by the LEFT cell
    (normal-momentum pressure P(hL*) removed) and Delta = P(hR*) - P(hL*),
    so the RIGHT cell's normal momentum flux is out[n] - Delta.
    Lake-at-rest (eta const, u=v=0) gives exactly zero in floating point.
    """
    h, u, v = law.prim
    g = law.params["g"]
    eL, hL, uL, vL, eR, hR, uR, vR = sp.symbols("etaL hL uL vL etaR hR uR vR", real=True)
    zL, zR = eL - hL, eR - hR                       # face bed implied by the reconstruction
    zs = sp.Max(zL, zR)
    hLs = sp.Max(sp.Float(0.0), eL - zs)
    hRs = sp.Max(sp.Float(0.0), eR - zs)

    def state(hh, uu, vv):
        return {h: hh, u: uu, v: vv}

    sL, sR = state(hLs, uL, vL), state(hRs, uR, vR)
    UL = [sp.sympify(c).subs(sL) for c in law.cons]
    UR = [sp.sympify(c).subs(sR) for c in law.cons]
    FL = [sp.sympify(f).subs(sL) for f in law.flux[axis]]
    FR = [sp.sympify(f).subs(sR) for f in law.flux[axis]]
    lamL = [sp.sympify(s).subs(sL) for s in law.speeds[axis]]
    lamR = [sp.sympify(s).subs(sR) for s in law.speeds[axis]]

    if scheme == "rusanov":
        a = sp.Max(sp.Abs(lamL[0]), sp.Abs(lamL[1]), sp.Abs(lamR[0]), sp.Abs(lamR[1]))
        Fs = [sp.Rational(1, 2) * (FL[k] + FR[k]) - sp.Rational(1, 2) * a * (UR[k] - UL[k])
              for k in range(3)]
    elif scheme == "hll":
        SL = sp.Min(lamL[0], lamR[0], sp.Float(0.0))
        SR = sp.Max(lamL[1], lamR[1], sp.Float(0.0))
        den = SR - SL + sp.Float(1e-12)
        # centred form keeps lake-at-rest bit-exact: F = (FL+FR)/2 - (SR+SL)/(2 den)(FR-FL) + SR SL/den (UR-UL)
        Fs = [sp.Rational(1, 2) * (FL[k] + FR[k])
              - sp.Rational(1, 2) * (SR + SL) / den * (FR[k] - FL[k])
              + SR * SL / den * (UR[k] - UL[k]) for k in range(3)]
    else:
        raise ValueError(scheme)

    nidx = 1 if axis == "x" else 2
    PL = sp.sympify(law.pressure[axis][nidx]).subs(sL)
    PR = sp.sympify(law.pressure[axis][nidx]).subs(sR)
    out = list(Fs)
    out[nidx] = Fs[nidx] - PL
    return out + [PR - PL]


# --------------------------------------------------------------------------- kernel templates
TEMPLATE = r'''# AUTO-GENERATED by sofia_nile.lower — do not edit by hand.
# law: {law_name}
# scheme: {scheme} | order: {order} | limiter: {limiter} | mms: {mms}
# spec-hash: {spec_hash}
import warp as wp

NG = 2

{flux_x}
{flux_y}
{mms_func}

@wp.func
def desing_u(h: float, q: float) -> float:
    # Kurganov-Petrova velocity desingularisation (finite as h -> 0)
    h4 = h * h * h * h
    return 1.41421356 * h * q / wp.sqrt(h4 + wp.max(h4, {eps4}))


@wp.func
def limiter(a: float, b: float) -> float:
{limiter_body}


@wp.kernel
def bc_kernel(eta: wp.array3d(dtype=float), qx: wp.array3d(dtype=float), qy: wp.array3d(dtype=float),
              zb: wp.array3d(dtype=float), bct: wp.array(dtype=int), bcv: wp.array3d(dtype=float)):
    # bct: 0 wall | 1 transmissive | 2 inflow unit-discharge | 3 stage | 4 periodic   (sides W,E,S,N)
    b, i, j = wp.tid()
    Nx = eta.shape[1]
    Ny = eta.shape[2]
    inx = (i >= NG) and (i < Nx - NG)
    iny = (j >= NG) and (j < Ny - NG)
    if (not inx) and iny:
        side = 0
        if i >= NG:
            side = 1
        typ = bct[side]
        src = 2 * NG - 1 - i
        sgn = 1.0
        if side == 1:
            src = 2 * (Nx - NG) - 1 - i
            sgn = -1.0
        if typ == 4:
            if side == 0:
                src = i + (Nx - 2 * NG)
            else:
                src = i - (Nx - 2 * NG)
        e = eta[b, src, j]
        a = qx[b, src, j]
        c = qy[b, src, j]
        if typ == 0:
            a = -a
        if typ == 2:
            a = sgn * bcv[b, side, j]
            c = 0.0
        if typ == 3:
            e = bcv[b, side, j]
        eta[b, i, j] = wp.max(e, zb[b, i, j])
        qx[b, i, j] = a
        qy[b, i, j] = c
    if inx and (not iny):
        side = 2
        if j >= NG:
            side = 3
        typ = bct[side]
        src = 2 * NG - 1 - j
        sgn = 1.0
        if side == 3:
            src = 2 * (Ny - NG) - 1 - j
            sgn = -1.0
        if typ == 4:
            if side == 2:
                src = j + (Ny - 2 * NG)
            else:
                src = j - (Ny - 2 * NG)
        e = eta[b, i, src]
        a = qx[b, i, src]
        c = qy[b, i, src]
        if typ == 0:
            c = -c
        if typ == 2:
            c = sgn * bcv[b, side, i]
            a = 0.0
        if typ == 3:
            e = bcv[b, side, i]
        eta[b, i, j] = wp.max(e, zb[b, i, j])
        qx[b, i, j] = a
        qy[b, i, j] = c


@wp.kernel
def slopes_kernel(eta: wp.array3d(dtype=float), qx: wp.array3d(dtype=float), qy: wp.array3d(dtype=float),
                  zb: wp.array3d(dtype=float), sx: wp.array3d(dtype=wp.vec4), sy: wp.array3d(dtype=wp.vec4)):
    b, i, j = wp.tid()
    Nx = eta.shape[1]
    Ny = eta.shape[2]
    ec = eta[b, i, j]
    hc = wp.max(ec - zb[b, i, j], 0.0)
    uc = desing_u(hc, qx[b, i, j])
    vc = desing_u(hc, qy[b, i, j])
    sxv = wp.vec4(0.0, 0.0, 0.0, 0.0)
    syv = wp.vec4(0.0, 0.0, 0.0, 0.0)
    if i >= 1 and i <= Nx - 2:
        em = eta[b, i - 1, j]
        ep = eta[b, i + 1, j]
        hm = wp.max(em - zb[b, i - 1, j], 0.0)
        hp = wp.max(ep - zb[b, i + 1, j], 0.0)
        if hm > {h_dry} and hc > {h_dry} and hp > {h_dry}:
            um = desing_u(hm, qx[b, i - 1, j])
            up = desing_u(hp, qx[b, i + 1, j])
            vm = desing_u(hm, qy[b, i - 1, j])
            vp = desing_u(hp, qy[b, i + 1, j])
            sxv = wp.vec4(limiter(ep - ec, ec - em), limiter(hp - hc, hc - hm),
                          limiter(up - uc, uc - um), limiter(vp - vc, vc - vm))
    if j >= 1 and j <= Ny - 2:
        em = eta[b, i, j - 1]
        ep = eta[b, i, j + 1]
        hm = wp.max(em - zb[b, i, j - 1], 0.0)
        hp = wp.max(ep - zb[b, i, j + 1], 0.0)
        if hm > {h_dry} and hc > {h_dry} and hp > {h_dry}:
            um = desing_u(hm, qx[b, i, j - 1])
            up = desing_u(hp, qx[b, i, j + 1])
            vm = desing_u(hm, qy[b, i, j - 1])
            vp = desing_u(hp, qy[b, i, j + 1])
            syv = wp.vec4(limiter(ep - ec, ec - em), limiter(hp - hc, hc - hm),
                          limiter(up - uc, uc - um), limiter(vp - vc, vc - vm))
    sx[b, i, j] = sxv
    sy[b, i, j] = syv


@wp.kernel
def flux_x_kernel(eta: wp.array3d(dtype=float), qx: wp.array3d(dtype=float), qy: wp.array3d(dtype=float),
                  zb: wp.array3d(dtype=float), sx: wp.array3d(dtype=wp.vec4), g: float,
                  fx: wp.array3d(dtype=wp.vec4)):
    b, i, j = wp.tid()
    Nx = eta.shape[1]
    Ny = eta.shape[2]
    if i < NG - 1 or i > Nx - NG - 1 or j < NG or j > Ny - NG - 1:
        return
    eL = eta[b, i, j]
    hL = wp.max(eL - zb[b, i, j], 0.0)
    sL = sx[b, i, j]
    eR = eta[b, i + 1, j]
    hR = wp.max(eR - zb[b, i + 1, j], 0.0)
    sR = sx[b, i + 1, j]
    fx[b, i, j] = hydro_flux_x(eL + 0.5 * sL[0], wp.max(hL + 0.5 * sL[1], 0.0),
                               desing_u(hL, qx[b, i, j]) + 0.5 * sL[2], desing_u(hL, qy[b, i, j]) + 0.5 * sL[3],
                               eR - 0.5 * sR[0], wp.max(hR - 0.5 * sR[1], 0.0),
                               desing_u(hR, qx[b, i + 1, j]) - 0.5 * sR[2], desing_u(hR, qy[b, i + 1, j]) - 0.5 * sR[3],
                               g)


@wp.kernel
def flux_y_kernel(eta: wp.array3d(dtype=float), qx: wp.array3d(dtype=float), qy: wp.array3d(dtype=float),
                  zb: wp.array3d(dtype=float), sy: wp.array3d(dtype=wp.vec4), g: float,
                  fy: wp.array3d(dtype=wp.vec4)):
    b, i, j = wp.tid()
    Nx = eta.shape[1]
    Ny = eta.shape[2]
    if j < NG - 1 or j > Ny - NG - 1 or i < NG or i > Nx - NG - 1:
        return
    eL = eta[b, i, j]
    hL = wp.max(eL - zb[b, i, j], 0.0)
    sL = sy[b, i, j]
    eR = eta[b, i, j + 1]
    hR = wp.max(eR - zb[b, i, j + 1], 0.0)
    sR = sy[b, i, j + 1]
    fy[b, i, j] = hydro_flux_y(eL + 0.5 * sL[0], wp.max(hL + 0.5 * sL[1], 0.0),
                               desing_u(hL, qx[b, i, j]) + 0.5 * sL[2], desing_u(hL, qy[b, i, j]) + 0.5 * sL[3],
                               eR - 0.5 * sR[0], wp.max(hR - 0.5 * sR[1], 0.0),
                               desing_u(hR, qx[b, i, j + 1]) - 0.5 * sR[2], desing_u(hR, qy[b, i, j + 1]) - 0.5 * sR[3],
                               g)


@wp.kernel
def update_kernel(eta0: wp.array3d(dtype=float), qx0: wp.array3d(dtype=float), qy0: wp.array3d(dtype=float),
                  eta: wp.array3d(dtype=float), qx: wp.array3d(dtype=float), qy: wp.array3d(dtype=float),
                  zb: wp.array3d(dtype=float), nman: wp.array3d(dtype=float),
                  sx: wp.array3d(dtype=wp.vec4), sy: wp.array3d(dtype=wp.vec4),
                  fx: wp.array3d(dtype=wp.vec4), fy: wp.array3d(dtype=wp.vec4),
                  dt_arr: wp.array(dtype=float), t_arr: wp.array(dtype=float),
                  alpha: float, wbud: float, toff: float, dx: float, dy: float, g: float,
                  x0: float, y0: float,
                  eta_out: wp.array3d(dtype=float), qx_out: wp.array3d(dtype=float), qy_out: wp.array3d(dtype=float),
                  budget: wp.array2d(dtype=wp.float64)):
    b, i, j = wp.tid()
    Nx = eta.shape[1]
    Ny = eta.shape[2]
    if i < NG or i > Nx - NG - 1 or j < NG or j > Ny - NG - 1:
        return
    dt = dt_arr[0]
    zc = zb[b, i, j]
    ec = eta[b, i, j]
    hc = wp.max(ec - zc, 0.0)
    fE = fx[b, i, j]
    fW = fx[b, i - 1, j]
    fN = fy[b, i, j]
    fS = fy[b, i, j - 1]
    dmass = (fE[0] - fW[0]) / dx + (fN[0] - fS[0]) / dy
    dmx = (fE[1] - (fW[1] - fW[3])) / dx + (fN[1] - fS[1]) / dy
    dmy = (fE[2] - fW[2]) / dx + (fN[2] - (fS[2] - fS[3])) / dy
    # second-order well-balanced correction: g/2 (h_a + h_b) (eta_a - eta_b) per direction
    sxv = sx[b, i, j]
    syv = sy[b, i, j]
    dmx = dmx + 0.5 * g * (wp.max(hc + 0.5 * sxv[1], 0.0) + wp.max(hc - 0.5 * sxv[1], 0.0)) * sxv[0] / dx
    dmy = dmy + 0.5 * g * (wp.max(hc + 0.5 * syv[1], 0.0) + wp.max(hc - 0.5 * syv[1], 0.0)) * syv[0] / dy
    e_s = ec - dt * dmass
    mx_s = qx[b, i, j] - dt * dmx
    my_s = qy[b, i, j] - dt * dmy
{mms_apply}
    e_s = wp.max(e_s, zc)
    h_s = e_s - zc
    # semi-implicit Manning friction (unconditionally stable on shallow banks)
    nn = nman[b, i, j]
    qm = wp.sqrt(mx_s * mx_s + my_s * my_s)
    hf = wp.max(h_s, 1.0e-6)
    damp = 1.0 / (1.0 + dt * g * nn * nn * qm / wp.pow(hf, 2.33333333))
    mx_s = mx_s * damp
    my_s = my_s * damp
    e_n = alpha * eta0[b, i, j] + (1.0 - alpha) * e_s
    mx_n = alpha * qx0[b, i, j] + (1.0 - alpha) * mx_s
    my_n = alpha * qy0[b, i, j] + (1.0 - alpha) * my_s
    e_n = wp.max(e_n, zc)
    if e_n - zc < 1.0e-6:
        mx_n = 0.0
        my_n = 0.0
    eta_out[b, i, j] = e_n
    qx_out[b, i, j] = mx_n
    qy_out[b, i, j] = my_n
    # boundary mass budget (positive = into domain), float64 accumulation
    if i == NG:
        wp.atomic_add(budget, b, 0, wp.float64(wbud * dt * fW[0] * dy))
    if i == Nx - NG - 1:
        wp.atomic_add(budget, b, 1, wp.float64(-wbud * dt * fE[0] * dy))
    if j == NG:
        wp.atomic_add(budget, b, 2, wp.float64(wbud * dt * fS[0] * dx))
    if j == Ny - NG - 1:
        wp.atomic_add(budget, b, 3, wp.float64(-wbud * dt * fN[0] * dx))


@wp.kernel
def speed_kernel(eta: wp.array3d(dtype=float), qx: wp.array3d(dtype=float), qy: wp.array3d(dtype=float),
                 zb: wp.array3d(dtype=float), g: float, dx: float, dy: float, smax: wp.array(dtype=float)):
    b, i, j = wp.tid()
    Nx = eta.shape[1]
    Ny = eta.shape[2]
    if i < NG or i > Nx - NG - 1 or j < NG or j > Ny - NG - 1:
        return
    h = wp.max(eta[b, i, j] - zb[b, i, j], 0.0)
    if h < 1.0e-5:
        return
    c = wp.sqrt(g * h)
    s = (wp.abs(desing_u(h, qx[b, i, j])) + c) / dx + (wp.abs(desing_u(h, qy[b, i, j])) + c) / dy
    wp.atomic_max(smax, 0, s)


@wp.kernel
def dt_kernel(smax: wp.array(dtype=float), dt_arr: wp.array(dtype=float), t_arr: wp.array(dtype=float),
              cfl: float, dt_max: float, t_end: float):
    s = wp.max(smax[0], 1.0e-12)
    dt = wp.min(cfl / s, dt_max)
    dt = wp.min(dt, wp.max(t_end - t_arr[0], 0.0))
    dt_arr[0] = dt
    t_arr[1] = t_arr[0]
    t_arr[0] = t_arr[0] + dt
    smax[0] = 0.0
'''

LIMITERS = {
    "minmod": "    if a * b <= 0.0:\n        return 0.0\n    if wp.abs(a) < wp.abs(b):\n        return a\n    return b",
    "vanleer": "    if a * b <= 0.0:\n        return 0.0\n    return 2.0 * a * b / (a + b)",
    "mc": ("    if a * b <= 0.0:\n        return 0.0\n    s = 1.0\n    if a < 0.0:\n        s = -1.0\n"
           "    return s * wp.min(wp.min(2.0 * wp.abs(a), 2.0 * wp.abs(b)), 0.5 * wp.abs(a + b))"),
}


_LIT = re.compile(r"(?<![\w.])(\d+\.\d*(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![\w.])")


def to_float64(src: str) -> str:
    """Rewrite an emitted float32 module into float64: scalar/vector types, casts and every float literal
    (Warp types bare literals as float32 and refuses mixed-precision arithmetic)."""
    out = []
    for line in src.splitlines():
        if line.lstrip().startswith("#") or line.startswith(("import", "NG =")):
            out.append(line)
            continue
        line = re.sub(r"(?<![\w.])float\(", "wp.float64(", line)
        line = re.sub(r"dtype=float\b", "dtype=wp.float64", line)
        line = re.sub(r":\s*float\b", ": wp.float64", line)
        line = re.sub(r"->\s*float\b", "-> wp.float64", line)
        line = re.sub(r"\bwp\.vec([34])\b", r"wp.vec\1d", line)
        line = _LIT.sub(r"wp.float64(\1)", line)
        out.append(line)
    return "\n".join(out) + "\n"


# float32 state with a float32 remainder for the water level, combined in float64 inside the update only.
# eta is an absolute level (20-90 m on the Nile), where half a float32 ulp (2-4 um) exceeds the per-step change
# dt * div(q) in slowly filling reaches; plain float32 rounds those changes away, losing mass and stalling fronts.
_MIXED_EDITS = [
    ("                  budget: wp.array2d(dtype=wp.float64)):",
     "                  budget: wp.array2d(dtype=wp.float64),\n"
     "                  eta0_lo: wp.array3d(dtype=float), eta_lo: wp.array3d(dtype=float),\n"
     "                  eta_out_lo: wp.array3d(dtype=float)):"),
    ("    e_s = ec - dt * dmass\n",
     "    e_s = wp.float64(ec) + wp.float64(eta_lo[b, i, j]) - wp.float64(dt * dmass)\n"),
    ("    e_s = e_s + dt * S[0]", "    e_s = e_s + wp.float64(dt * S[0])"),
    ("    e_s = wp.max(e_s, zc)\n    h_s = e_s - zc\n",
     "    e_s = wp.max(e_s, wp.float64(zc))\n    h_s = wp.float32(e_s - wp.float64(zc))\n"),
    ("    e_n = alpha * eta0[b, i, j] + (1.0 - alpha) * e_s\n",
     "    e_n = wp.float64(alpha) * (wp.float64(eta0[b, i, j]) + wp.float64(eta0_lo[b, i, j])) "
     "+ wp.float64(1.0 - alpha) * e_s\n"),
    ("    e_n = wp.max(e_n, zc)\n    if e_n - zc < 1.0e-6:",
     "    e_n = wp.max(e_n, wp.float64(zc))\n    if e_n - wp.float64(zc) < wp.float64(1.0e-6):"),
    # the clock in float64 too: at t ~ 3e6 s (900 h) a float32 clock rounds every t += dt by up to 0.125 s against
    # dt ~ 5 s, so time and every rate computed as volume / elapsed time drift by percent
    ("                  dt_arr: wp.array(dtype=float), t_arr: wp.array(dtype=float),\n                  alpha",
     "                  dt_arr: wp.array(dtype=float), t_arr: wp.array(dtype=wp.float64),\n                  alpha"),
    ("t_arr[1] + toff * dt, g)", "wp.float32(t_arr[1]) + toff * dt, g)"),
    ("def dt_kernel(smax: wp.array(dtype=float), dt_arr: wp.array(dtype=float), t_arr: wp.array(dtype=float),\n"
     "              cfl: float, dt_max: float, t_end: float):",
     "def dt_kernel(smax: wp.array(dtype=float), dt_arr: wp.array(dtype=float), t_arr: wp.array(dtype=wp.float64),\n"
     "              cfl: float, dt_max: float, t_end: wp.float64):"),
    ("    dt = wp.min(dt, wp.max(t_end - t_arr[0], 0.0))\n",
     "    dt = wp.min(dt, wp.float32(wp.max(t_end - t_arr[0], wp.float64(0.0))))\n"),
    ("    t_arr[0] = t_arr[0] + dt\n", "    t_arr[0] = t_arr[0] + wp.float64(dt)\n"),
    ("    eta_out[b, i, j] = e_n\n",
     "    e_hi = wp.float32(e_n)\n    eta_out[b, i, j] = e_hi\n"
     "    eta_out_lo[b, i, j] = wp.float32(e_n - wp.float64(e_hi))\n"),
]


def to_mixed(src: str) -> str:
    """float32 module whose update_kernel carries the water level as hi + lo (two float32 arrays) and does the
    level update in float64. Every other kernel reads only the hi part (off by at most half an ulp), so fluxes
    and speed are unchanged; the stored state is exact to ~1e-13 m and mass is conserved to float64 round-off."""
    for old, new in _MIXED_EDITS:
        if ("S[0]" in old or "toff * dt, g)" in old) and "mms_source(" not in src:   # MMS-only lines
            continue
        if src.count(old) != 1:
            raise RuntimeError(f"mixed-precision edit does not match exactly once: {old[:60]!r}")
        src = src.replace(old, new)
    return src


def generate_module(law: Law, scheme: str = "hll", order: int = 2, limiter: str = "minmod",
                    mms_source=None, h_dry: float = 1e-3, eps_h: float = 1e-3, precision: str = "f32"):
    """Lower `law` into a Warp module; returns (imported module, path, stats).
    precision: 'f32', 'mixed' (float32 fluxes, float32 hi + lo water level updated in float64; mass-conservative
    on long runs) or 'f64' (verification below the float32 round-off floor)."""
    if precision not in ("f32", "mixed", "f64"):
        raise ValueError(precision)
    args = ["etaL", "hL", "uL", "vL", "etaR", "hR", "uR", "vR", "g"]
    fx_src, nx_ops = emit_func("hydro_flux_x", args, numerical_flux(law, "x", scheme), prefix="ax")
    fy_src, ny_ops = emit_func("hydro_flux_y", args, numerical_flux(law, "y", scheme), prefix="ay")
    if mms_source is not None:
        g = law.params["g"]
        xs, ys, ts, gs = sp.symbols("xx yy tt gg", real=True)
        exprs = [sp.sympify(s).subs({X_SYM: xs, Y_SYM: ys, T_SYM: ts, g: gs}) for s in mms_source]
        mms_src, _ = emit_func("mms_source", ["xx", "yy", "tt", "gg"], exprs, ret="wp.vec3", prefix="ms")
        mms_apply = ("    xc = x0 + (float(i - NG) + 0.5) * dx\n"
                     "    yc = y0 + (float(j - NG) + 0.5) * dy\n"
                     "    S = mms_source(xc, yc, t_arr[1] + toff * dt, g)\n"
                     "    e_s = e_s + dt * S[0]\n    mx_s = mx_s + dt * S[1]\n    my_s = my_s + dt * S[2]")
    else:
        mms_src, mms_apply = "", "    pass"
    spec = f"{law.name}|{scheme}|{order}|{limiter}|{mms_source}|{h_dry}|{eps_h}" + ("" if precision == "f32" else "|" + precision)
    spec_hash = hashlib.sha256(spec.encode()).hexdigest()[:12]
    src = TEMPLATE.format(law_name=law.name, scheme=scheme, order=order, limiter=limiter,
                          mms=mms_source is not None, spec_hash=spec_hash, flux_x=fx_src, flux_y=fy_src,
                          mms_func=mms_src, eps4=f"{eps_h ** 4:.6e}", limiter_body=LIMITERS[limiter],
                          h_dry=f"{h_dry:.6g}", mms_apply=mms_apply)
    if precision == "f64":
        src = to_float64(src)
    elif precision == "mixed":
        src = to_mixed(src)
    mod_name = (f"swe_{scheme}_o{order}_{limiter}{'_mms' if mms_source is not None else ''}"
                f"{'' if precision == 'f32' else '_' + precision}_{spec_hash}")
    path = os.path.join(GEN_DIR, mod_name + ".py")
    if not os.path.exists(path) or open(path).read() != src:
        with open(path, "w") as f:
            f.write(src)
    full = f"sofia_nile.generated.{mod_name}"
    if full in sys.modules:
        mod = sys.modules[full]
    else:
        spec_ = importlib.util.spec_from_file_location(full, path)
        mod = importlib.util.module_from_spec(spec_)
        sys.modules[full] = mod
        spec_.loader.exec_module(mod)
    stats = {"module": mod_name, "path": path, "flux_cse_ops_x": nx_ops, "flux_cse_ops_y": ny_ops,
             "kernel_lines": src.count("\n"), "spec_hash": spec_hash, "precision": precision}
    return mod, path, stats
