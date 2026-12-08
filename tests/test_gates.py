"""Fast versions of the Sofia-style verification gates (CPU Warp, ~1 min total)."""
import numpy as np
from sofia_nile import analytic as A
from sofia_nile import verify
from sofia_nile.dsl import shallow_water
from sofia_nile.lower import generate_module
from sofia_nile.solver import SWESolver


def test_codegen_emits_compact_flux():
    law = shallow_water()
    for scheme in ("hll", "rusanov"):
        mod, path, stats = generate_module(law, scheme=scheme, order=2)
        assert hasattr(mod, "flux_x_kernel") and hasattr(mod, "update_kernel")
        assert path.endswith(".py")


def test_lake_at_rest_is_bit_exact():
    r = verify.gate_lake_at_rest(nx=48, ny=36, steps=200)
    assert r["status"] == "PASS", r


def test_mass_conserved_with_moving_shorelines():
    r = verify.gate_mass_wetdry(n=64, t_end=1.0)
    assert r["status"] == "PASS", r


def test_stoker_dambreak_converges():
    errs = []
    for N in (100, 200, 400):
        dx = 1.0 / N
        x = (np.arange(N) + 0.5) * dx
        s = SWESolver(np.zeros((N, 2)), dx, dx, order=2, scheme="hll", bc={"W": "transmissive", "E": "transmissive"})
        s.set_state(np.where(x < 0.5, 1.0, 0.1)[:, None] * np.ones((1, 2)))
        s.run_until(0.05, chunk=50)
        errs.append(np.mean(np.abs(s.state()["h"][0, :, 0] - A.stoker(x, 0.05, 1.0, 0.1, 0.5)[0])))
    assert errs[-1] < errs[0] / 2.5, errs


def test_mms_second_order():
    r = verify.gate_mms(Ns=(16, 32, 64), t_end=0.1)
    second = [row for row in r["rows"] if row["order"] == 2]
    assert second and all(row["pairwise"][-1] > 1.6 for row in second), second


def test_adjoint_matches_finite_differences():
    r = verify.gate_adjoint()
    assert r["rel_err"] < 0.02, r


def test_gci_recovers_second_order():
    f = [1.0 + 0.4 * h ** 2 for h in (4.0, 2.0, 1.0)]
    g = verify.gci3(f, 2.0)
    assert g["kind"] == "monotone" and abs(g["p"] - 2.0) < 1e-9
    assert abs(g["f_extrapolated"] - 1.0) < 1e-9


def test_run_until_terminates_on_float32_unrepresentable_time():
    s = SWESolver(np.zeros((8, 8)), 0.1, 0.1, order=1, scheme="hll")
    s.set_state(np.ones((8, 8)))
    T = 4.485701465466374                        # Thacker period: not exact in float32
    s.run_until(T, chunk=2, max_steps=10**5)
    assert s.steps < 10**5 and abs(s.time - T) < 1e-5


def test_float64_build_is_well_balanced_and_converges():
    """The f64 rewrite of the generated module compiles, keeps the lake at rest, and the MUSCL
    solver keeps 2nd order on the manufactured solution (G6 at full level runs in f64 on GPU)."""
    from sofia_nile import solver
    old = solver.DEFAULT_PRECISION
    solver.DEFAULT_PRECISION = "f64"
    try:
        r = verify.gate_lake_at_rest(nx=32, ny=24, steps=100)
        assert r["status"] == "PASS", r
        m = verify.gate_mms(Ns=(16, 32, 64))
        mus = [x for x in m["rows"] if x["order"] == 2]
        assert all(x["pairwise"][-1] > 1.7 for x in mus), mus
    finally:
        solver.DEFAULT_PRECISION = old
