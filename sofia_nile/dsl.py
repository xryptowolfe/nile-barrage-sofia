"""Sofia-style DSL: physics written as index-free SymPy conservation laws.

A `Law` holds only continuous mathematics: the primitive variables, the
conserved quantities, the flux vectors in each direction, the part of each
flux that is hydrostatic pressure (needed for well-balanced lowering), the
characteristic speed bounds and the source terms.  No grid, no indices, no
array layout.  `sofia_nile.lower` turns a `Law` into NVIDIA Warp kernels.

The 2-D nonlinear shallow-water (Saint-Venant) system used for the Nile is
defined in `shallow_water()` and is about a dozen lines of equations.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import sympy as sp

# Continuous coordinates (used by manufactured solutions)
x, y, t = sp.symbols("x y t", real=True)


@dataclass
class Law:
    name: str
    prim: tuple                 # primitive symbols, e.g. (h, u, v)
    cons: tuple                 # conserved quantities as expressions of prim
    flux: dict                  # 'x'/'y' -> tuple of flux expressions (len == len(cons))
    pressure: dict              # 'x'/'y' -> tuple: hydrostatic-pressure part of flux
    speeds: dict                # 'x'/'y' -> (lambda_min, lambda_max)
    depth: sp.Symbol            # primitive that is the water depth (for hydrostatic reconstruction)
    bed_coeff: tuple            # source = -bed_coeff * grad(z_b) per equation (x and y share coefficient)
    friction: tuple             # friction source per equation, in prim and roughness n
    params: dict = field(default_factory=dict)   # name -> Symbol

    def describe(self) -> str:
        lines = [f"Law: {self.name}", "  primitive: " + ", ".join(map(str, self.prim))]
        names = ["mass", "x-momentum", "y-momentum"]
        for k, c in enumerate(self.cons):
            fx, fy = self.flux["x"][k], self.flux["y"][k]
            lines.append(f"  d/dt[{c}] + d/dx[{fx}] + d/dy[{fy}] = "
                         f"-({self.bed_coeff[k]})*grad(zb) + {self.friction[k]}   ({names[k]})")
        lines.append(f"  speeds_x = {self.speeds['x']}")
        return "\n".join(lines)


def shallow_water() -> Law:
    """2-D Saint-Venant equations with bed slope and Manning friction."""
    h, u, v = sp.symbols("h u v", real=True)
    g = sp.Symbol("g", positive=True)
    n = sp.Symbol("n", nonnegative=True)
    c = sp.sqrt(g * h)
    P = g * h**2 / 2                                   # hydrostatic pressure
    mag = sp.sqrt(u**2 + v**2)
    return Law(
        name="2-D nonlinear shallow water (Saint-Venant)",
        prim=(h, u, v),
        cons=(h, h * u, h * v),
        flux={"x": (h * u, h * u**2 + P, h * u * v),
              "y": (h * v, h * u * v, h * v**2 + P)},
        pressure={"x": (0, P, 0), "y": (0, 0, P)},
        speeds={"x": (u - c, u + c), "y": (v - c, v + c)},
        depth=h,
        bed_coeff=(0, g * h, g * h),
        friction=(0, -g * n**2 * mag * u / h**sp.Rational(1, 3),
                  -g * n**2 * mag * v / h**sp.Rational(1, 3)),
        params={"g": g, "n": n},
    )


def manufactured_source(law: Law, exact: dict, bed, include_friction: bool = False):
    """Method of manufactured solutions: derive the forcing that makes `exact` solve `law`.

    exact: {h: h_e(x,y,t), u: u_e(x,y,t), v: v_e(x,y,t)}; bed: z_b(x,y).
    Returns a tuple of SymPy expressions S_k(x, y, t, g) such that
        dU/dt + dF/dx + dG/dy = -bed_coeff*grad(zb) + friction + S
    is satisfied exactly by the manufactured fields.
    """
    sub = {p: exact[p] for p in law.prim}
    zx, zy = sp.diff(bed, x), sp.diff(bed, y)
    S = []
    for k in range(len(law.cons)):
        U = law.cons[k].subs(sub)
        F = sp.sympify(law.flux["x"][k]).subs(sub)
        G = sp.sympify(law.flux["y"][k]).subs(sub)
        bed_term = sp.sympify(law.bed_coeff[k]).subs(sub)
        lhs = sp.diff(U, t) + sp.diff(F, x) + sp.diff(G, y)
        rhs = -bed_term * (zx if k == 1 else zy if k == 2 else 0)
        if include_friction:
            rhs += sp.sympify(law.friction[k]).subs(sub)
        S.append(sp.simplify(lhs - rhs) if k == 0 else lhs - rhs)
    return tuple(S)
