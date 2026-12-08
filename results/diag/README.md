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
