# Mass-closure diagnostic: 75 m natural river, float32 vs float64

`scripts/diag_mass_front.py --ds 75 --dn 75 --hours 12 --snap-hours 2`, run on Apple-silicon CPU (Warp, 2026-12-08)
because no Colab GPU could be assigned at the time. Same strip, same 1-D initial state, same 18 000 steps.

leak = (Q_in - Q_out) - dV/dt, with V = sum(h) dA in float64 and Q_in, Q_out from the float64 boundary-flux budget.

| t (h) | Q_in | Q_out f64 | Q_out f32 | leak f64 (m3/s) | leak f32 (m3/s) | closure f32 | front (km) |
|---|---|---|---|---|---|---|---|
| 2  | 697.5 | 426.9 | 427.0 | 0.00 | -3.9 | +1.44 % | 13.7 |
| 4  | 698.0 | 403.4 | 403.5 | 0.00 | -17.0 | +3.69 % | 15.7 |
| 6  | 698.2 | 389.9 | 390.3 | 0.00 | -6.0 | +3.08 % | 18.6 |
| 8  | 698.3 | 389.9 | 389.8 | 0.00 | +23.1 | +0.32 % | 22.2 |
| 10 | 698.4 | 395.0 | 394.8 | 0.00 | +39.6 | -2.41 % | 25.2 |
| 12 | 698.5 | 400.4 | 399.8 | 0.00 | +79.6 | -6.47 % | 27.0 |

Findings
1. The ~42 % inflow-outflow gap is physical: float64, which closes mass to round-off, shows the same
   outflow (~400 m3/s against 700 in). The 2-D river needs more depth than the 1-D initial profile, so it
   fills behind a front that moves ~1.3 km/h at 75 m (km 13.7 -> 27.0 in 10 h); at that pace it would take
   on the order of 700 h to reach the outlet. The 288 h steady run was therefore far from steady.
2. float32 does not conserve mass on this problem, and the error grows as the flow slows: it first gains
   water, then loses it at 80 m3/s by 12 h (closure -6.5 %), still rising. The prognostic variable is the
   surface level eta (20-90 m), where half a float32 ulp (~3.8e-6 m) is comparable to per-step changes.
   This explains why the 288 h float32 run's level changes were too small to hold the stored volume its
   own boundary budget implied. Boundary fluxes and the front position are almost unaffected so far.
3. Consequence: float32 full-river results over hundreds of hours (steady_75) are not mass-conservative and
   should be treated as qualitative; pool levels near the barrages, set by the crests, are less sensitive.


# Step 2: whole river at 150 m to the outlet, float64 vs float32 (T4)

`scripts/diag_mass_front.py --ds 150 --dn 150 --hours 900 --snap-hours 24 --stop-balance 0.01`, Colab Tesla T4,
2026-12-08/09, cells DIAG150F64 then DIAG150F32 of `colab/nile_sofia_diag.ipynb` (5847 x 27 cells, natural river,
Q = 700 m3/s, same 1-D initial state). Neither run met the 1 % balance stop; both ran the full 900 h.
float64: 707,200 steps in 45 min; float32: 682,800 steps in 7 min.
Files: `gpu_150_f64.json`, `gpu_150_f32.json` (every 24 h snapshot; cell logs are not committed).

| t (h) | Q_in | Q_out f64 (% of in) | front f64 (km) | leak f64 (m3/s) | Q_out f32 | front f32 (km) | leak f32 (m3/s) | closure f32 |
|---|---|---|---|---|---|---|---|---|
| 24 | 698.5 | 346.2 (49.6 %) | 30 | -0.00 | 346.0 | 30 | -1.4 | +0.39 % |
| 96 | 699.0 | 355.5 (50.9 %) | 136 | 0.00 | 355.3 | 131 | -5.0 | +1.17 % |
| 192 | 699.1 | 357.7 (51.2 %) | 229 | 0.00 | 356.6 | 179 | +65.4 | -7.01 % |
| 288 | 699.1 | 368.3 (52.7 %) | 318 | 0.00 | 365.2 | 202 | +84.7 | -11.74 % |
| 384 | 699.1 | 385.2 (55.1 %) | 433 | 0.00 | 376.7 | 218 | +121.1 | -16.45 % |
| 480 | 699.1 | 401.3 (57.4 %) | 555 | -0.00 | 408.6 | 232 | +138.4 | -21.46 % |
| 600 | 699.1 | 460.7 (65.9 %) | 702 | 0.00 | 459.6 | 244 | +142.5 | -26.98 % |
| 720 | 699.1 | 567.6 (81.2 %) | 829 | 0.00 | 500.1 | 255 | +152.8 | -32.32 % |
| 816 | 699.1 | 633.5 (90.6 %) | 932 | -0.00 | 510.2 | 262 | +155.7 | -36.27 % |
| 900 | 699.1 | 667.8 (95.5 %) | 932 | -0.00 | 513.8 | 268 | +154.3 | -39.32 % |

Findings
4. Confirmed: the gap is a filling front, and it closes when the front arrives. In float64 (closure better than
   2e-12 of the inflow volume throughout) the front travels 1.0-1.4 km/h and reaches the outlet (km 932) at about
   816 h. Outflow is flat at 346-360 m3/s while the front is upstream, then climbs once it nears the outlet:
   461 m3/s at 600 h, 634 at 816 h, 668 m3/s (95.5 % of inflow) at 900 h. It is still rising by ~5 m3/s per day, so
   the 1 % criterion needs on the order of another 100-200 h. At 288 h (the length of steady_75) float64 gives 368
   m3/s out, 53 % of inflow, a 47 % gap, close to the 42-44 % steady_75 reported (different grid and precision),
   so that gap is the filling, not a solver fault.
5. float32 fails badly on long runs, also at 150 m. Mass closure is within ~1 % for the first ~100 h (which is why
   the 96 h `results/reach/transient_150_natural.json` run closed to about 1 %), then the leak grows to a steady
   ~155 m3/s, the volume error reaches -39 % at 900 h, and the front stalls near km
   268 instead of reaching the outlet. Its outflow (514 m3/s at 900 h) rises for the wrong reason.
   float32 is 6.5x faster on the T4, which is why it was the production default.
6. Consequences. steady_75 (float32, 288 h, 75 m) cannot be trusted for anything that depends on the stored volume or
   on levels between barrages; its pools at the crests are the least affected quantity. Any long float32 run is
   suspect, possibly including part of the 1-5 % in-out residual of the 115 km reach convergence runs (not yet
   checked). Verification gates were already run in float64 and are unaffected.
   Next (step 3 of the plan): keep the state update in float64 (mixed precision) or add compensated summation,
   re-run the gates, then warm-start 75 m from the converged 150 m float64 field.

# Step 3: the fix, `precision="mixed"`

`sofia_nile/lower.py` (`to_mixed`) and `sofia_nile/solver.py`. Arrays stay float32, but each state buffer gets a
float32 remainder `eta_lo` for the water level, and only the level update inside `update_kernel` runs in float64:
eta = eta_hi + eta_lo, e_new = eta - dt * div(q) (+ RK2 average), then hi = float32(e_new), lo = float32(e_new - hi).
All other kernels (boundary conditions, slopes, fluxes, wave speed) read only eta_hi, at most half an ulp off, so the
float32 fluxes are unchanged. The fluxes are conservative whatever their values, so mass now closes to float64 round-off.
The plain f32 and f64 kernels are textually unchanged (same spec hashes).

75 m whole river, 12 h, CPU (`--precision mixed`, `diag_75_mixed_cpu.json`), against the step 1 runs:

| t (h) | Q_out f64 | Q_out mixed | Q_out f32 | leak mixed (m3/s) | leak f32 (m3/s) | front f64 / mixed / f32 (km) | wall f64 / mixed / f32 (s) |
|---|---|---|---|---|---|---|---|
| 2  | 426.9 | 426.9 | 427.0 | 0.000 | -3.9 | 13.7 / 13.7 / 13.7 | 310 / 295 / 286 |
| 6  | 389.9 | 389.9 | 390.3 | 0.000 | -6.0 | 18.6 / 18.6 / 18.5 | 929 / 885 / 855 |
| 12 | 400.4 | 400.4 | 399.8 | 0.000 | +79.6 | 27.0 / 27.0 / 26.9 | 1971 / 1944 / 1820 |

Mixed matches float64 to 0.1 m3/s at every snapshot; largest |leak| 5e-6 m3/s, largest closure error 5e-9 of the net
inflow (float32: -6.5 %). On CPU it costs 7 % over float32. Quick verification level in mixed precision on CPU
(`results/vv/vv_report_cpu_quick_mixed.json`): all gates pass; the wet/dry mass gate G2 drifts 8.8e-12 against
1.1e-8 in float32; G8 (adjoint) is float32 by design. `pytest tests`: 13 passed.
T4 confirmation (cells VVMIX and DIAG150MIX of `colab/nile_sofia_diag.ipynb`, 2026-12-09):

150 m whole river, 900 h, mixed precision (`gpu_150_mixed.json`) against float64 and float32 (`gpu_150_f64.json`, `gpu_150_f32.json`):

| t (h) | Q_in f64 / mixed | Q_out f64 / mixed / f32 | front f64 / mixed / f32 (km) | leak mixed (m3/s) | closure mixed |
|---|---|---|---|---|---|
| 96 | 699.0 / 699.0 | 355.5 / 355.5 / 355.3 | 136 / 136 / 131 | 0.00 | -7.1e-08 % |
| 288 | 699.1 / 699.1 | 368.3 / 368.3 / 365.2 | 318 / 318 / 202 | -0.00 | -1.7e-09 % |
| 600 | 699.1 / 699.1 | 460.7 / 460.7 / 459.6 | 702 / 702 / 244 | 0.00 | -7.5e-08 % |
| 816 | 699.1 / 699.1 | 633.5 / 633.5 / 510.2 | 932 / 932 / 262 | 0.00 | -2.4e-07 % |
| 900 | 699.1 / 699.1 | 667.8 / 667.8 / 513.8 | 932 / 932 / 268 | 0.00 | -3.2e-07 % |

Mixed reproduces float64 at every snapshot to the printed digit and takes the same 707,200 steps, in
7.1 min against 45 min for float64 and 6.9 min for float32: the float64 level update is
practically free on the T4 because the step is memory-bound.

Two fixes were needed on the way, both found by these runs:
- The clock. The first T4 mixed run (`gpu_150_mixed_f32clock.json`) kept t in float32. At t ~ 3e6 s each t += dt
  rounds by up to 0.125 s against dt ~ 5 s, so the clock ran ~1 % fast (699 600 steps to "900 h" against 707 200)
  and every rate computed as volume / elapsed time drifted: Q_in fell to 683 m3/s although the river carried
  699.1 m3/s at km 50. Mixed mode now keeps t in float64. Plain float32 has the same clock error (its Q_in
  wanders 690-701 m3/s); it is left as is and documented here.
- The stop tolerance of the float64 clock was first 1 ms, which ended the 0.05 s dam break up to 25 steps early
  on the finest grids (full G3 failed at N = 1600/3200 in the second T4 mixed run, whose report was replaced;
  `vv_report_gpu_full_mixed_v1.json`, from before the clock change, passed G3). It is now 1 us.

Full verification level in mixed precision on the T4 (`results/gpu/vv_report_gpu_full_mixed.json`): all gates pass.
G3 gives the float64 errors and orders (HLL-MUSCL p = 1.00). G5 Thacker now runs with the fine 1e-5 m film thresholds
(as in float64; float32 needs 1e-3 m and floors at ~3e-4 m, which is why G5 fails in the float32 full run):
order 0.92, mass to 4e-10.

Done (2026-12-09): mixed is the production default everywhere except the adjoint gate (pinned to float32).
The long runs were repeated in mixed on the T4: the Assiut ladder (`results/gpu/gci_assiut_mixed.json`, all
grids steady), a 150 m five-scenario donor run to balance < 1 % (1,080 h), and the 75 m run warm-started from it
(432 h + 228 h to balance < 1 %). See `results/gpu/README.md`.
