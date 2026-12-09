# sofia-nile: a blind, verified search for Nile barrage sites

A Sofia-style pipeline, inspired by Fermioniq's
[From Prompt to Validated Solver](https://fermioniq.com/research-post.html?slug=from-prompt-to-validated-solver-sofia).
It runs **symbolic PDE → generated NVIDIA Warp kernels → automated verification gates → real-terrain
simulation**, and uses the result for a **sealed blind test**: can physics alone say where Egypt's irrigation
barrages sit on the 932 km Nile between Aswan and the Delta apex? (The simulated strip covers km 10–932
of that centreline, so it is 922 km long.)

**Live results page: https://xryptowolfe.github.io/nile-barrage-sofia/**

**Film of the study (2½ min):**
[![Film of the study over Sentinel-2 satellite imagery](web/media/nile_study_poster.jpg)](https://xryptowolfe.github.io/nile-barrage-sofia/media/nile_study.mp4)
It opens with the Sofia-style flow that inspired the project (Fermioniq's Sofia; independent, not affiliated), then covers the verification gates, a flight down the Nile past every real and predicted barrage, the pools
filling, the blind score, the forecast site and the GPU runs. `python scripts/make_video.py` renders it. The
imagery is Sentinel-2 cloudless 2016 by EOX (s2maps.eu, CC BY 4.0) and contains modified Copernicus Sentinel
data 2016. The music is an original score synthesized in code by `scripts/make_music.py` (no samples).
The full-quality 1080p master is on the [film-v2 release](https://github.com/xryptowolfe/nile-barrage-sofia/releases/tag/film-v2).
GitHub Pages builds it from `web/` on every push. To serve it locally, run `python -m http.server -d web`
after `python scripts/build_web_data.py`. It plays back simulated pools filling, maps predicted against real sites,
and lists every gate with its numbers.

![Simulated pools filling behind the real barrages, the sealed prediction and the forecast site along 922 km of the Nile](docs/media/nile_pools.gif)

<table>
<tr>
<td width="50%"><img src="docs/media/siting_map.png" alt="Map of sealed predictions against held-out real barrages"></td>
<td width="50%"><img src="docs/media/stoker_dambreak.gif" alt="Stoker dam break: solver against exact solution"><br><br><img src="docs/media/thacker_wetdry.gif" alt="Thacker 2-D wet/dry oscillation in a paraboloid"></td>
</tr>
</table>

![Convergence on a Tesla T4: float32 floor against the float64 build](docs/media/verification_t4.png)

These figures come from `python scripts/make_readme_media.py`, which renders the built web data and the GPU
reports.
* **Top:** the 2-D transient after the gates close. It is the same run as the page's long profile.
* **Left:** the sealed blind test on the map.
* **Right:** two verification gates against their exact solutions.
* **Bottom:** the T4 verification run. Float32 hits a round-off floor at the finest grids; the float64 build
  of the same kernels keeps converging.

The Thacker animation comes from the float32 `quick` run, with 1 mm film thresholds. The thin films stranded
at the rim are what limit its accuracy (see the GPU verification section below).

## Headline results (honest version)

| | Tier-1 model (sealed) | + micro refinement (sealed) | Random sites | Regular spacing |
|---|---:|---:|---:|---:|
| Mean siting error | **49.9 km** | 62.0 km | 143.5 km (median) | 78.4 km (median) |
| Real barrages within 10 km | **2 / 4** (Nag Hammadi 5.4 km, Assiut 8.6 km) | 1 / 4 | | |
| p (mean error) | | | **0.017** vs random | 0.085 vs regular spacing |

* The predictions were SHA-256 sealed (`results/siting/SEAL.json`) **before** the ground-truth file was read.
  The parameters (`configs/siting_prereg.json`) come from the engineering literature and were never tuned
  against the answer.
* **Misses:**
  * Esna is missed by 104 km: the model picks the head of the Kom Ombo plain.
  * The Delta barrage is predicted 81 km upstream: the model has no bifurcation-control term.
  * Both branch barrages fail.
  * Micro refinement made the blind score worse.

  All of these are reported, not dropped.
* **Forecast of an unbuilt site** (post-hoc, after unblinding; `scripts/speculative_posthoc.py`). Given the
  four *real* barrages, the frozen objective's best fifth barrage is at **830 km (29.387 N, 31.232 E)**:
  * +702 km² of gravity command (+4.2 % on the 16,853 km² the real set commands in the model);
  * 105 km from the nearest existing barrage, in the 406 km Assiut–Delta gap;
  * it sits where a 300 km canal from Assiut (the pre-registered limit) stops reaching.

  The runners-up (764 km, 634 km) are in the same gap, so they are alternatives, not additions. Given the
  sealed tier-1 sites, a fifth barrage adds only 22 km² (0.1 %): the model's own set is saturated. This is a
  prediction of the model's objective, not a finding, and it is not sealed.
* **Correction to the sealed speculative list.** `predictions.json` also lists speculative sites at 58, 336 and
  854 km. They were scored against the micro-refined set (36.4 / 375.4 / 539.2 / 845.8 km), so 58 and 854 km
  mostly undo the micro shifts back to the tier-1 sites at 54 and 854 km. The list stays in the sealed file
  for the record, but it is not an independent prediction.

## Study status (final, 2026-12-09)

**Done**
* **Blind test.** Sealed before the ground truth was read, unblinded, and scored against random and
  regular-spacing nulls.
* **Verification.** 8/8 graded gates on CPU (quick level) and on a T4 (full level) in float64 and in mixed
  precision, the production setting. The float32 floor failures are kept on record.
* **Mixed precision.** Long float32 runs lost water to rounding (at 150 m about 155 of 700 m³/s, see
  [`results/diag/`](results/diag/README.md)). Every terrain run is now mixed precision and closes its water
  balance to 1e-7 or better.
* **Assiut reach.** Grid convergence on CPU (212/150/106 m) and on the T4 (106/75/53 m). Every grid is steady.
  The pool level converges (GCI ±1.3 cm on CPU; under 1 mm from 75 to 53 m on the T4).
* **Whole river steady at 75 m.** Warm-started from a steady 150 m run, steady after 660 h: inflow = outflow
  within 1 % in all five scenarios.
* **Transients.** 96 h at 150 m for four scenarios.
* **Forecast.** A post-hoc forecast of an unbuilt fifth site, checked in the steady 2-D simulation: +707 km²
  simulated against +702 km² forecast.
* **GPU results.** Every Colab run is in `results/gpu/`, indexed in [`results/gpu/README.md`](results/gpu/README.md).

**Open (reported, not hidden)**
* **Level criterion on the whole river.** The 75 m run meets the 1 % inflow/outflow criterion, but the natural
  run still moves up to 5 cm over its last 12 h at one or more cells, so the < 1 cm per 6 h level criterion is
  not met everywhere.
* **Backwater length.** It is not grid-converged on the Assiut reach: it shrinks as the channel gets more
  cells across. Read it as ±10 km or so.
* **Inflow reading.** The 150 m sealed scenarios read about 712 m³/s at the inflow face instead of 700 (about
  702 at 75 m). Not yet explained; it is a 1–2 % effect on a coarse grid.
* **Misses.** Esna and the Delta barrage are missed. The model has no bifurcation term.

## Pipeline

```
SymPy conservation law (dsl.py)
  └─ lower.py: Audusse hydrostatic reconstruction + HLL / Rusanov, MUSCL (minmod / van Leer / MC),
              SSP-RK2, semi-implicit Manning, KP velocity desingularisation; CSE → @wp.func / @wp.kernel
       └─ solver.py: batched (B, Nx, Ny) states, device-side CFL dt, CUDA-graph stepping on GPU,
                     float64 boundary mass budget, exact face-discharge diagnostic, wp.Tape adjoint
            ├─ verify.py: 9 Sofia-style gates against exact solutions (below)
            ├─ siting.py + blind.py: gravity-command DP → seal → unblind → null models
            └─ reach.py: 922 km channel-fitted Nile strip, barrage crests, 1-D standard-step reference
```

### Verification gates (`python scripts/run_vv.py --level quick`, all PASS on CPU Warp 1.20; full level on a T4 below)

| Gate | Test | Result |
|---|---|---|
| G1 | Lake at rest over a rough bed with an emerged island, float32, 4 generated solvers | max \|q\| = 0 exactly |
| G2 | Mass in a closed bowl with moving shorelines | \|ΔM\|/M = 1.1e-8, h ≥ 0 |
| G3 | Ritter and Stoker dam breaks vs exact Riemann solutions | converges; HLL-MUSCL beats Rusanov |
| G4 | Subcritical flow over a bump vs Bernoulli | discharge uniform to 0.2 %, order > 1.3 |
| G5 | Thacker planar surface in a paraboloid (2-D wet/dry) | order 1.04, mass to 1e-5 |
| G6 | Manufactured solution, source derived symbolically from the DSL | MUSCL orders 2.02–2.12 |
| G7 | Manning normal depth | 0.22 % |
| G8 | Reverse-mode adjoint through generated kernels vs central FD | 0.03 % |
| G9 | Throughput | 5.9 M cell-updates/s single-thread CPU; 353–380 M/s on a T4 |

`pytest -q` runs fast versions in about 15 s, including a regression test for a float32 clock bug found here.
That bug made `run_until` spin forever on targets that float32 cannot represent.

### On the GPU (Colab, `--level full`)

The full level uses grids up to 16× finer than `quick`. The first T4 run failed 4 of 8 gates. They are kept
unedited in `results/gpu/vv_report_gpu_full_run1.json`. The failures and their causes:

| Gate | What failed on the T4 (float32) | Cause | Fix |
|---|---|---|---|
| G1 | Rusanov kept max \|q\| ≈ 3e-7 instead of 0 | GPU fused multiply-add: the two hydrostatic flux halves no longer cancel bit-for-bit | Criterion is now round-off relative (10 ε of the flux scale). Float64 gives \|q\| ≈ 6e-16. |
| G4 | L1 error rises from N = 400 to 1600 | Discretisation error falls below the float32 round-off floor | Float64 build of the same generated kernels (`lower.to_float64`, `run_vv.py --precision f64`) |
| G6 | MC-limiter pairwise order falls to 0.8 at N = 512 | Same float32 floor (L1 ≈ 1e-6) | Float64: orders 2.00–2.04 on every pair |
| G5 | Thacker error stalls at L1 ≈ 3e-4 m | Not precision: the same stall happens in float64. It is the 1 mm thin-film threshold (`h_dry`, `eps_h`) | Thresholds scale with precision: 1e-5 m in float64, 1e-3 m in float32 (where 1e-5 breaks mass conservation) |

**Float64 on the T4 passes all 8 graded gates** (G1–G8; G9 is a throughput measurement) (`results/gpu/vv_report_gpu_full_f64.json`, 536 s):

| Gate | Float64 result |
|---|---|
| G1 | lake at rest: max \|q\| = 6e-16 (tolerance 8e-15) |
| G2 | closed-bowl mass drift 0, h ≥ 0 |
| G3 | dam breaks: HLL-MUSCL order 1.00, Rusanov 0.73 (shocks limit both to ~1) |
| G4 | flow over a bump: order 1.97, L1 = 2.0e-6 at N = 1600 |
| G5 | Thacker wet/dry: order 0.92, L1 = 3.3e-5 m, mass 2e-16 |
| G6 | manufactured solution: finest-pair orders 2.00–2.04 |
| G7 | Manning normal depth within 0.22 % |
| G8 | adjoint gradient vs finite differences: 0.03 % |
| G9 | throughput (information only, not graded): 380 M cell-updates/s |

The float32 report (`vv_report_gpu_full.json`) keeps its G4/G5/G6 failures as the honest record of float32's floor.

**Mixed precision passes 8/8 at the full level on the T4** (`vv_report_gpu_full_mixed.json`, 183 s). The
arrays stay float32, plus a float32 remainder on the water level; the two are combined in float64 at every
update, and the clock is float64. This is the production setting. Its first run failed G5 because it still
used the float32 1 mm film thresholds (`vv_report_gpu_full_mixed_v1.json`, kept); a later run failed G3
because `run_until` stopped up to 25 steps early (1 ms tolerance, now 1 µs). Throughput on the T4
(2nd-order HLL, 4.2 M cells) is **353–380 M cell-updates/s**, about 60× the single-thread CPU.

### Real-terrain simulation

* The main stem is resampled from Copernicus GLO-90 and ESA WorldCover onto a channel-fitted (s, n) strip:
  * the axis is a 2 km-smoothed centreline;
  * the channel is face-connected, with diagonal-only links bridged;
  * the bed is synthetic: floodplain profile minus 6 m, plus a 3 m channel. No modern water surface is used,
    so the barrage steps in today's river cannot leak in.
* Barrages are frictionless broad crests set for a 4 m design head at low flow (700 m³/s).
* **Transient:** natural, real-barrage and sealed-prediction scenarios start from the same natural state.
  Their difference is the pool, played back over 4 days.
* **Steady + grid convergence:** three nested grids (212 → 150 → 106 m, r = √2) on the Assiut reach, with
  grid sequencing. Each grid runs until levels change < 1 cm per 6 h and inflow = outflow within 1 %. The
  1-D standard-step solution on the same sections is the independent reference.
* **Stated approximations:**
  * curvature metric terms are neglected (|κn| p99 ≈ 0.46 on wet cells);
  * at 106–212 m the channel is only 2–9 cells wide, so 2-D levels sit above the 1-D backwater.

* **Results** (Assiut reach, Q = 700 m³/s, design pool 50.10 m, mixed precision):

  | Grids | Pool (coarse → fine) | Order p | GCI (fine grid) | Backwater length |
  |---|---|---:|---:|---|
  | CPU 212 / 150 / 106 m | 50.681 → 50.528 → 50.498 m | 4.7 | ±1.3 cm | 96.1 → 92.8 → 80.5 km: not asymptotic |
  | T4 106 / 75 / 53 m | 50.491 → 50.479 → 50.479 m | oscillatory | – | 79.6 → 74.5 → 68.5 km: not asymptotic |

  * Every grid meets the steady criterion (levels < 1 cm per 6 h, inflow = outflow within 1 %), and the
    water-balance audit closes to about 1e-8. The earlier float32 ladders lost 2–4 % of their water and met it
    on no grid.
  * On CPU the pool converges monotonically (order 4.7, GCI ±1.3 cm). On the T4 it changes by 12 mm from 106
    to 75 m and by under 1 mm from 75 to 53 m; the sign changes, so no order is fitted there. The two 106 m
    runs agree to 7 mm (50.498 against 50.491 m).
  * The backwater length does not converge yet. It shrinks as the channel gets more cells across.
  * The 2-D pool sits about 0.4 m above the 1-D design level: the 2-D surface itself sits above the 1-D
    backwater on these narrow (2–9 cell) channels.
* **Transient pools** at 150 m, 96 h after closing the gates. Design pool vs simulated pool:

  | Site | Design pool | Simulated pool |
  |---|---:|---:|
  | Esna | 77.82 m | 77.93 m |
  | Nag Hammadi | 65.87 m | 65.54 m |
  | Assiut | 50.10 m | 49.86 m |
  | Forecast site, 830 km | 23.04 m | 22.93 m |

  Heads are 3.9–5.0 m and backwaters run 44–98 km. All four runs are mixed precision and close their water
  balance to 1e-9. After 96 h the river is still filling from its 1-D start (it needs over 1,000 h), so these
  are a snapshot of filling, read against the natural run at the same moment; the steady pools are below.
* **Whole river at 75 m on the T4** (`results/gpu/steady_75_mixed.json` + `steady_75_mixed_cont.json`), mixed
  precision, five scenarios batched on one GPU:
  * A 150 m run (157,869 cells) from the natural 1-D state reached steady in 1,080 simulated hours (47 min);
    `results/gpu/steady_150_mixed.json`.
  * Its water surface seeded the 75 m grid (11,694 × 53 cells). The prolongation interpolates the water level
    and the velocities (not depth or discharge), keeps dry cells dry, and resets the clock and the budgets.
  * The 75 m grid ran 660 h in two legs (432 h + 228 h; the first stopped at its wall-time cap), 1,262,400
    steps in 203 min at 321 M cell-updates/s. **It is steady**: inflow = outflow within 0.6–0.9 % in every
    scenario, and the water-balance audit closes to 3e-7.
  * Pools sit 0.27–0.53 m above their 1-D design levels (real barrages +0.27 / +0.38 / +0.34 m). The natural
    2-D surface sits 1.00 m RMS above the 1-D profile too, so this is the 2-D model's own level, not an effect
    of the barrages.
  * Command areas from the simulated surface are 2.2–2.6 % above those from the design levels.
  * Adding the forecast site at 830 km raises the simulated command area by **707 km²**, against 702 km² from
    the post-hoc forecast.

  The earlier float32 run (`steady_75.json`, superseded) seemed to store 42–44 % of the inflow after 288 h.
  Most of that was the float32 leak; the rest was real but slow filling to the 2-D surface, which takes over
  1,000 h from a 1-D start. On the 75 m grid the warm-started river first drained a little (outflow up to
  15 % above inflow, from km 500–932) before settling.
* **Where the water goes** (`scripts/diag_storage.py`, float32 era). After 96 h the whole river is still
  filling its own channel, at about 350 m³/s. Overbank storage is under 1 m³/s, on 4.7 km² of wet land. An earlier guess that
  water was leaking onto the floodplain was wrong.

### Corrections to the original project (`scripts/audit_original_claim.py`)

The audit's result is committed in `results/audit/original_claim_null.json`. To rerun it you need the original
project's Colab archive, which is not part of this repository:
`python scripts/audit_original_claim.py <path to colab_files.zip>`.

The original README claimed top candidates "1.22 km from the Rosetta Barrage and 0.69 km from the Damietta
Barrage". That claim came from a 19 × 24 km box drawn around the bifurcation.

* A random river cell in that box lands within 1.22 km of a barrage **11.8 %** of the time.
* The best of three random picks does so **31 %** of the time.
* The joint two-barrage match has a 0.33 % chance, but the domain was chosen knowing where the barrages are.

So the claim shows that the score finds the bifurcation neck. It is not a blind discovery.

## Reproduce

```bash
pip install -e ".[geo,test]"
pytest -q
python scripts/run_vv.py --level quick
bash scripts/fetch_dem90.sh && python scripts/build_corridor.py      # public GLO-90 + WorldCover
python scripts/run_siting_blind.py                                   # predict + seal (no ground truth)
python scripts/unblind_evaluate.py                                   # verify seal, unblind, score
python scripts/run_nile_reach.py strip --grids "212.1,212.1;150,150;106.1,106.1"
for s in natural ground_truth sealed_macro gt_plus_speculative; do
  python scripts/run_nile_reach.py transient --ds 150 --dn 150 --scen $s --out results/reach/transient_150_$s.json
done
python scripts/run_nile_reach.py gci --hours-fine 336 --out results/reach/gci_assiut_mixed.json
python scripts/build_web_data.py
python scripts/make_readme_media.py                                  # README GIFs / figures
python scripts/make_video.py                                         # film (pip install -e ".[video]"; fetches EOX tiles; muxes the score from make_music.py)
```

GPU: `python scripts/make_colab_notebook.py` writes `colab/nile_sofia_t4_selfcontained.ipynb`. The code is
embedded, so the notebook needs no clone or upload. Open it on a GPU runtime and choose Run all. It runs:
* the full verification level, in float64 and float32;
* the corridor build from public AWS open data;
* the 106/75/53 m convergence ladder;
* a 75 m full-river run with command areas (the original 288 h float32 run).

`--mixed` writes `colab/nile_sofia_mixed.ipynb`, the production batch: the full verification level in mixed
precision, the 106/75/53 m ladder, the 150 m five-scenario run to steady, and the 75 m run warm-started from
it (if it stops at its wall-time cap, rerun it with `--warm-from results/gpu/steady_75_mixed_state.npz`).
`scripts/colab_mixed_batch.sh` runs the same steps detached under `nohup`, which survives Colab kernel resets.

Each cell prints a `@@TAG@@{json}@@END@@` summary. These summaries are copied into `results/gpu/`.
`--vv-only` writes a short notebook with just the two verification runs.

## Layout

```
sofia_nile/   dsl, lower (codegen), solver, analytic, verify, geo, siting, blind, reach
scripts/      run_vv, build_corridor, run_siting_blind, unblind_evaluate, run_nile_reach,
              speculative_posthoc, diag_storage, command_from_sim, make_vv_animations,
              audit_original_claim, build_web_data, make_readme_media, make_video, make_music, make_colab_notebook
configs/      siting_prereg.json (pre-registered parameters with rationale)
data/ground_truth/nile_barrages_osm.json   held-out OSM barrage structures (ODbL)
results/      siting (sealed predictions, evaluation), vv, reach, anim, audit
web/          index.html + data/ (built)
docs/media/   README animations and figures (make_readme_media.py)
colab/        nile_sofia_t4_selfcontained.ipynb, nile_sofia_vv_only.ipynb (generated)
tests/        pytest gates
```

## Data and licences

* Copernicus GLO-90 DEM: © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under
  COPERNICUS by the European Union and ESA.
* ESA WorldCover 2021: CC BY 4.0.
* Barrage locations: © OpenStreetMap contributors, ODbL 1.0.

Code: MIT (see `LICENSE`). The data licences above still apply to the data and to results derived from it.

This is an independent reimplementation of the Sofia workflow idea. It is not Fermioniq's software.
