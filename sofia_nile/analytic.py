"""Exact reference solutions used as verification ground truth (cf. SWASHES, Delestre et al. 2013)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

G = 9.81


def ritter(x, t, hl=1.0, x0=0.5, g=G):
    """Dam break on a dry bed."""
    cl = np.sqrt(g * hl)
    xi = (x - x0) / max(t, 1e-12)
    h = np.where(xi <= -cl, hl, np.where(xi >= 2 * cl, 0.0, (2 * cl - xi) ** 2 / (9 * g)))
    u = np.where((xi > -cl) & (xi < 2 * cl), 2.0 / 3.0 * (xi + cl), 0.0)
    return h, u


def stoker(x, t, hl=1.0, hr=0.1, x0=0.5, g=G):
    """Dam break on a wet bed (rarefaction + shock)."""
    cl, cr2 = np.sqrt(g * hl), g * hr
    f = lambda cm: -8 * cr2 * cm**2 * (cl - cm) ** 2 + (cm**2 - cr2) ** 2 * (cm**2 + cr2)
    cm = brentq(f, np.sqrt(cr2) * (1 + 1e-9), cl * (1 - 1e-12))
    xA = x0 - t * cl
    xB = x0 + t * (2 * cl - 3 * cm)
    xC = x0 + t * (2 * cm**2 * (cl - cm)) / (cm**2 - cr2)
    h = np.where(x <= xA, hl, np.where(x <= xB, 4 / (9 * g) * (cl - (x - x0) / (2 * t)) ** 2,
                                     np.where(x <= xC, cm**2 / g, hr)))
    u = np.where(x <= xA, 0.0, np.where(x <= xB, 2 / 3 * ((x - x0) / t + cl),
                                      np.where(x <= xC, 2 * (cl - cm), 0.0)))
    return h, u


def thacker_planar(X, Y, t, L=4.0, a=1.0, h0=0.1, eta=0.5, g=G):
    """Planar free surface oscillating in a paraboloid bowl (moving wet/dry shoreline)."""
    r2 = (X - L / 2) ** 2 + (Y - L / 2) ** 2
    z = -h0 * (1 - r2 / a**2)
    w = np.sqrt(2 * g * h0) / a
    h = eta * h0 / a**2 * (2 * (X - L / 2) * np.cos(w * t) + 2 * (Y - L / 2) * np.sin(w * t) - eta) - z
    h = np.maximum(h, 0.0)
    u = -eta * w * np.sin(w * t) * np.ones_like(X)
    v = eta * w * np.cos(w * t) * np.ones_like(X)
    return h, u, v, z, 2 * np.pi / w


def bump_bed(x):
    return np.where((x > 8) & (x < 12), 0.2 - 0.05 * (x - 10) ** 2, 0.0)


def bump_subcritical(x, q=4.42, h_out=2.0, g=G):
    """Steady subcritical flow over a parabolic bump (Goutal & Maurel 1997): Bernoulli + continuity."""
    z = bump_bed(x)
    E = q**2 / (2 * g * h_out**2) + h_out
    hc = (q**2 / g) ** (1 / 3)
    out = np.empty_like(x, dtype=float)
    for k, zk in enumerate(z):
        f = lambda h: q**2 / (2 * g * h**2) + h + zk - E
        out[k] = brentq(f, hc * (1 + 1e-9), 10.0)          # subcritical branch
    return out, z


def normal_depth(q, n, S0):
    """Manning uniform-flow depth for a wide channel."""
    return (n * q / np.sqrt(S0)) ** 0.6


def mms_fields():
    """Smooth periodic manufactured solution on [0,1]^2 (exact, used by the order test)."""
    import sympy as sp
    from .dsl import x, y, t
    two_pi = 2 * sp.pi
    h = 1 + sp.Rational(1, 10) * sp.sin(two_pi * x) * sp.cos(two_pi * y) * sp.cos(two_pi * t)
    u = sp.Rational(3, 10) + sp.Rational(1, 10) * sp.sin(two_pi * y) * sp.cos(two_pi * t)
    v = -sp.Rational(1, 5) + sp.Rational(1, 10) * sp.cos(two_pi * x) * sp.sin(two_pi * t)
    zb = sp.Rational(1, 10) * sp.sin(two_pi * x) * sp.sin(two_pi * y)
    return h, u, v, zb
