"""Real-terrain helpers (1-D reference, barrage crest) and blind-test integrity."""
import os

import numpy as np

from sofia_nile import blind, reach

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _prismatic(ns=400, nn=9, ds=200.0, dn=100.0, S=8e-5, depth=3.0):
    s = np.arange(ns) * ds
    zlw = 50.0 - S * s
    zb = np.repeat((zlw - depth)[:, None], nn, 1).astype(np.float32)
    wet = np.ones_like(zb, bool)
    return s, zb, wet, zlw


def test_gvf_reaches_normal_depth_far_upstream():
    s, zb, wet, zlw = _prismatic()
    Q, n, dn, S = 700.0, 0.03, 100.0, 8e-5
    W = zb.shape[1] * dn
    hn = (n * Q / (W * np.sqrt(S))) ** 0.6
    eta = reach.gvf_profile(zb, s, dn, n, Q, float(zb[-1, 0] + hn + 1.0), [])
    h_up = eta[5] - zb[5, 0]
    assert abs(h_up - hn) / hn < 0.01, (h_up, hn)


def test_barrage_pool_hits_design_level():
    s, zb, wet, zlw = _prismatic()
    bathy = {"zb": zb, "wet": wet, "zlw": zlw, "channel_width_m": wet.sum(1) * 100.0}
    zb2, sill, recs = reach.barrage_bed(bathy, s, [40.0], 700.0, H=4.0)
    eta = reach.gvf_profile(zb2, s, 100.0, 0.03, 700.0, float(zlw[-1] - 1.0), recs)
    i = recs[0]["i"]
    assert abs(eta[i - 1] - recs[0]["target_pool"]) < 0.02


def test_blind_seal_intact():
    rec = blind.verify_seal(os.path.join(ROOT, "results", "siting", "predictions.json"),
                            os.path.join(ROOT, "results", "siting", "SEAL.json"))
    assert len(rec["sha256"]) == 64


def test_null_models_are_calibrated():
    gt = [158.4, 348.6, 529.4, 935.3]
    m, _ = blind.null_uniform(gt, 4, 10.0, 932.2, 2000, 1, [5.0])
    assert 80 < np.median(m) < 200
