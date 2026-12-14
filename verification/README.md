# Verification

Scripts reproduce each study; results below are from the macOS CPU build (float64).
Run from the repository root with `conda run -n pyvista env PYTHONPATH=src python verification/<script>.py`.

## Phase 1: code verification

| Study | Script | Result |
|---|---|---|
| Free-stream preservation (curvilinear, reoriented 2-block grid, 3 partitions, far field / slip, all dissipation modes) | `tests/test_numerics.py` | max deviation ≤ 1.2e-14 |
| MMS, Navier–Stokes (Sutherland), periodic + block interface + Dirichlet, `mms_order.py` | `mms_order.py` | L2 order 1.94–2.10 (all variables), n = 8/16/32 |
| MMS, Euler | `mms_order.py --euler` | L2 order 1.93–2.05 |
| MMS, NS + Roe + `ducros_pressure` sensor | `mms_order.py --dissipation roe` | L2 order 1.89–2.14 (plain `ducros` sensor: ~1.0) |
| Sod / Lax / 1000:1 shock tubes, n = 200 | `shock_tube.py --case ... --plot` | ρ L1 rel. error 1.08e-2 / 3.67e-2 / 1.21e-1; plots in `results/` |
| Couette with viscous heating (isothermal walls, moving wall) | `couette.py` | u exact to 1e-14; T error order 2.02, 2.00 |
| Inviscid Taylor–Green, KEEP-PE conservation | `tgv.py` | KE exchange ∝ M² (1.5e-3, 3.7e-4, 9.1e-5 for M = 0.2, 0.1, 0.05), no drift; mass/momentum/energy conserved to 1e-14; Roe + sensor changes KE by < 1e-6 |
| Decomposition consistency | `tests/test_numerics.py::test_partition_independence_bitwise` | bitwise identical for 1/3/5 partitions and staged (cross-device) halos |

Notes
- The default shock sensor is Ducros × Jameson-type pressure/density second-difference sensor, compression only, with a regularized Ducros (→ 1 where there are no velocity gradients). Plain Ducros is O(1) in irrotational smooth flow and makes the scheme first order there.
- Contact discontinuities receive dissipation only through the density term of the sensor; small oscillations remain near contacts, as expected from a minimally dissipative scheme.

Not yet done in Phase 1: isentropic vortex long-time transport, laminar compressible flat plate, CPU-vs-GPU comparison (needs the g6e node).

## Phase 2: SGS and compressible turbulence

| Study | Script | Result |
|---|---|---|
| SGS kernels (Vreman, WALE, Smagorinsky) vs numpy reference, random gradients | `tests/test_sgs.py` | agreement to 1e-12; Vreman/WALE vanish in pure shear |
| Taylor–Green vortex, Re = 1600, M = 0.1, Roe + `ducros_pressure` | `tgv.py --re 1600`, `plot_tgv.py` | see table below and `results/tgv_re1600_dissipation.png` |
| Decaying compressible isotropic turbulence, Mt = 0.6, Re_λ = 100 (Johnsen et al. 2010 setup) | `isotropic.py --n 32/64` | stable with shocklets; k/k0 at t/τ = 4: 0.289 (32³), 0.289 (64³); T_rms 2.9e-2 / 3.1e-2; sensor-active cells 14% → 6% with refinement |
| Wall-resolved channel Re_τ = 180 (pipeline) | `cases/channel_retau180`, `channel_profiles.py` | 2000-step CPU smoke run stable; u_τ from wall shear (0.08643) and from mass-flux forcing (0.08641) agree, i.e. the global momentum balance closes. Statistically converged profiles need a GPU run (~3×10⁵ steps) |
| Multi-GPU throughput / scaling | `benchmark.py` | to be run on the g6e.48xlarge (8× L40S) |

TGV Re = 1600 peak dissipation rate ε = −dk/dt (DNS: 0.0127 at t ≈ 9.0, van Rees et al. 2011):

| grid | no SGS | Vreman | WALE |
|---|---|---|---|
| 32³ | 0.0094 at t = 10.75 | 0.0116 at t = 6.45 | 0.0123 at t = 7.25 |
| 64³ | 0.0110 at t = 8.45 | 0.0104 at t = 7.55 | 0.0106 at t = 7.95 |

At t = 0 the no-SGS run reproduces the laminar dissipation ν⟨|ω|²⟩ = 0.75/1600 = 4.7e-4. Vreman and WALE add about 7e-4 in the laminar/transitional phase (neither vanishes for the 3D initial TGV field), which moves the peak earlier on coarse grids. This SGS contribution at t = 0 drops from 7.4e-4 (32³) to 1.9e-4 (64³), the expected Δ² scaling.

At 64³ the curves move toward the DNS, but none has converged: all peak about 15% low and about 1 time unit early. A second-order scheme needs about 128³ for this case (GPU run). In this low-Re transitional flow the no-SGS run (KEEP-PE with the sensor essentially inactive) is closest to the DNS at 64³, because Vreman and WALE over-dissipate during transition (shoulder near t ≈ 6). This is a property of the case, not of wall-bounded high-Re WMLES, where the SGS model is still needed.

## Phase 3: wall models

| Study | Script / test | Result |
|---|---|---|
| Warp wall-model kernel vs numpy reference (equilibrium ODE and algebraic; isothermal/adiabatic; both wall sides; exchange by cell index or distance) | `tests/test_wallmodel.py` | τ_w and q_w agree to 1e-10 |
| A priori, Lee & Moser Re_τ = 5200: DNS mean velocity at y = h → model u_τ (DNS u_τ/U_b = 0.04149) | `tests/test_wallmodel.py` | equilibrium: +0.01% (h = 0.05), +0.4% (0.1), +0.8% (0.2), +1.6% (0.3); algebraic (Reichardt): −3.0%, −2.5%, −1.9%, −1.6% |
| Fixed-point convergence (equilibrium model) | — | undamped: rel. error 2e-3 after 4 iterations, 1e-5 after 10 (cold start, 30 iterations by default; 4 with warm start) |
| Momentum balance in the solver: mass-flux forcing = modeled wall traction / volume | `tests/test_wallmodel.py::test_wall_traction_balances_forcing` | equal to 1e-10 for both models |
| WMLES channel Re_τ = 5200, UMD grids | `cases/channel/case.yaml`, `channel_profiles.py --utau forcing --lm ...` | ar2 grid 64×32×48 cells (extruded to 4.8h), M = 0.2, Re_b = 125 000, Vreman, exchange at cell 3 (h ≈ 0.067, h⁺ ≈ 350), isothermal walls, 60 000 steps (t ≈ 169 h/U_b), statistics over t ≈ 70–169: **equilibrium ODE u_τ/U_b = 0.0407 (−1.9%, Re_τ 5075)**; algebraic 0.0397 (−4.3%, Re_τ 4957). Both show the log-layer mismatch typical of coarse WMLES (u⁺ ≈ 3 low at the first cell, slope too steep) and an overpredicted u_rms⁺ near the wall; the outer region (y⁺ > 1000) matches DNS. Last three time-window averages of u_τ agree to ±0.5%. Plots: `results/channel_re5200_wm_compare_ar2.png` (+ per-model `.png`/`.txt`) |
| WMLES channel Re_τ = 5200, GPU sweep (1× A10G, float32, 200 000 steps, statistics from step 50 000) | `channel_sweep_1gpu.sh` | ar2 equilibrium cell 3: −2.2% (float64 CPU: −1.9%, so float32/GPU agrees). ar1 equilibrium, exchange cell 1/2/3/4/5 (h = 0.013/0.039/0.067/0.098/0.134, h⁺ = 65/200/346/509/697): **−15.9% / −8.0% / −3.9% / −1.4% / −0.04%**; ar1 algebraic cell 3: −6.1%. The exchange location dominates the error (log-layer mismatch); the finer streamwise grid costs about 2 points for both models at cell 3. About 70 Mcell-steps/s on the ar1 grid. Plot: `results/channel_re5200_exchange_sensitivity.png` |
| Wall-face diagnostics: force monitor, mean surface samples (p, τ_w, q) assembled across partitions, time-based sampling, statistics and wall-model state carried through a restart onto a different partitioning | `tests/test_wall_stats.py` | force equals a host recomputation to 1e-12; surface means equal the host averages; the restarted run reproduces the uninterrupted statistics to 1e-12 |
| A-airfoil near stall (α = 13.3°, Re_c = 1e7, M = 0.15), reference WRLES Tamaki & Kawai (AIAA J. 2023) | `cases/a_airfoil/case.yaml`, `cases/a_airfoil/coarsen.py`, `airfoil_surface.py` | set up. CPU smoke test on a 4×2×9-coarsened grid (516 k cells, 6 partitions): connectivity (wake cut, 3 block joins, spanwise periodicity) correct, GCL 1e-16, stable for 3000 steps (0.1 CTU) of the impulsive start, residuals down about 20×. Production run (36.7 M cells, 30 CTU, averaging over the last 10) pending on the GPU node |

## RANS-SA (docs/plan_rans.md stages R0–R6)

| Study | Script / test | Result |
|---|---|---|
| Grid input: TMR Plot3D+NMF vs CGNS (ADF), patch splitting, zero-thickness plate | `tests/test_grid_import.py` | identical blocks, cuts, interfaces and walls for 2DZP/2DB/2DCJ |
| Wall distance: analytic plate/cylinder, brute force, ridge near-ties | `tests/test_wall_distance.py` | ≤ 1e-12 relative (float64); FP32 BVH alone up to 857 % off near a ridge, 7e-9 with the FP64 re-check |
| Implicit core: Couette to machine zero, approximate Jacobian vs finite differences | `tests/test_implicit.py` | 1e-12 in < 60 iterations, matches the explicit steady state; line blocks within 6–8 % of the FD Jacobian |
| Steady MMS, Roe-MUSCL + negative SA (μ_t in the mean flow, analytic wall distance), reoriented 2-block grid, 3 partitions | `sa_mms.py` | L2 order, n = 8/16/32: mean flow 2.06–2.50, ν̃ 0.95–0.96 (first-order upwind convection, as designed); each grid converged in ≤ 91 iterations |
| Laminar flat plate, Re = 1e5 per unit length, TMR 2DZP grids | `tests/test_sa.py::test_blasius` | C_f/C_f,Blasius within 2.6 % (69×49) and 1.3 % (137×97) for 0.1 < x < 1.6; converged to 1e-11 in 164–214 iterations |
| TMR 2DZP flat plate, SA, M = 0.2, Re = 5e6 | `sa_flatplate.py` | see below |
| TMR coarse-grid regressions (2DCJ 1280 cells, 2DB 89×41, NACA 0012 II.7) | `tests/test_tmr.py` | 2DCJ centreline u within 0.0015 a_ref of CFL3D; 2DB C_f within 1.5 % of CFL3D |
| TMR open BCs: inflow_total (p0, T0, direction, R+), back pressure; linearized ghosts vs FD Jacobian; wall data | `tests/test_open_bcs.py` | conditions to 1e-12; boundary blocks within 6 % of FD (85 % with frozen ghosts) |
| TMR NACA 0012, α = 10°, SA, family II | `sa_naca0012.py` | see below |
| FGMRES / Jacobian-free Newton–Krylov (R4): operator solve, product vs central differences, coupled SA, partitioning | `tests/test_krylov.py`; `--rans '{linear_solver: fgmres}'` on the `sa_*.py` scripts | true linear residual 1e-9; product within 1e-6; bitwise partition-independent; 2DZP SA 526/245/246 → 79/89/126 iterations, same C_f (CPU wall time not lower yet, plan_rans.md R4) |
| Multigrid coarse levels (R4 M1): coarsening rules, aligned cuts, nested TMR family, partitioning, CRM L1 | `tests/test_multigrid.py` | coarsened 2DZP 69×49 = 35×25 file bit for bit (and identical implicit iterations); coarse residuals bitwise equal for 1 and 4 partitions; CRM L1 5 levels (638 976 → 288 cells), all 78 interfaces matched, positive volumes |
| Multigrid transfers (R4 M2): restriction, prolongation, state restriction | `tests/test_multigrid.py` | restriction equals the block sums and is the transpose of the injection (⟨r, P e⟩ = ⟨Pᵀ r, e⟩ to 1e-12); restricted U, μ_t volume-weighted to 1e-13; coarse operators and restricted FP32 vectors bitwise equal for 1 and 4 partitions |
| Multigrid coarse operators (R4 M3): rediscretization on every level | `tests/test_multigrid.py` | coarse operator of 2DZP 69×49 (fine state constant over coarse cells) = operator on the 35×25 file (1e-11 relative); line relaxation solves every level for the restricted residual (SA plate, CFL 10 and 1000) |
| Device reductions of the implicit loop (maxima, residual norms) | `tests/test_reductions.py` | equal to numpy; residual norms bitwise equal for 1 and 4 partitions; no field copied to the host in an iteration (relax, FGMRES) |
| Implicit solver on a GPU: correctness, data races, timings, memory | `gpu_check.py` | A10G (`results/gpu_check_cuda0.json`): repeatable and identical for 1 and 4 partitions bit for bit, within 2e-8 of the CPU after 10 iterations; 2.1 M cells, SA: relax iteration 118 ms, multigrid 137 ms, FGMRES 172 ms (plan_rans.md R4). 2DZP vs CPU passed on the first run, not repeated since the sweep changes; L40S to be run |
| Impermeable-wall flux (roe_muscl): wall/slip faces carry (0, p_w S, 0), p_w of the reflecting-wall Riemann problem; its linearization in the implicit operator | `tests/test_wall_flux.py` | face flux equals the formula to 1e-13 (compression and expansion walls); operator wall term equals the finite-difference Jacobian to 1e-6 on both branches and at u.n = 0 |
| Non-finite linear correction retried at a tenth of the CFL | `tests/test_implicit.py::test_nonfinite_linear_correction_is_retried_at_lower_cfl` | the state never sees the NaN; same converged solution |
| SA-RC f_r1 (Green-Gauss DS/Dt = u·∇S) vs analytic f_r1 of a quadratic velocity field; QCR2000 face flux vs the formula | `tests/test_sa_variants.py` | f_r1 to 1e-11 on a uniform grid; QCR momentum and energy flux differences to 1e-12; plain SA bitwise unchanged (all earlier regressions) |
| TMR NACA 0012 SA-RC validation, α = 0/10/15°, family II.4 | `sa_naca0012.py --turbulence sa-rc` | see below |
| TMR 3D supersonic square duct (3DSSD), SA-QCR2000 validation, M = 3.9 | `sa_duct.py` | see below |
| Dual time stepping (R6): BDF coefficients, time term in residuals, operators, JFNK product and multigrid mass term, partitioning, restart | `tests/test_unsteady.py` | time term exact to 1e-12 (JFNK 1e-6); bitwise for 1 and 3 partitions (relax, FGMRES, multigrid) and across a restart |
| Dual time, temporal order: isentropic vortex vs SSP-RK3 on the same grid | `vortex.py` | BDF1 0.97, BDF2 2.00; see below |
| Dual time, temporal order with SA: oscillating manufactured solution | `sa_mms.py --unsteady` | second order in Δt for all variables including ν̃ |
| Laminar cylinder shedding, Re = 100, M = 0.2 | `cylinder.py` | see below |
| URANS-SA with large steps from the free stream vs steady RANS: 2DZP 35×25, NACA 0012 II.7 | `urans_steady.py` | C_D of the plate to 1e-12; C_L, C_D, C_My of the airfoil to 3e-9 |
| Force/moment stopping criterion (`rans.force_convergence`): half-range window, sampling, all criteria together | `tests/test_sa_variants.py` | stop iteration equals a brute-force evaluation; NACA 0012 II.7 stops on C_L 1e-5 / C_D 1e-6 (window 40) after 156 instead of 356 iterations, C_L within 5e-6 of the converged value |
| CRM wing-body, DPW-5 grid L1 (development, fixed alpha = 2.5 deg, `cfl_max` 200) | `crm_l1.py` | 300 iterations without CFL retries, residual drop 1.6e-5 (limiter plateau), C_L 0.569, C_D 0.0345 (not a DPW result: no C_L driver, unconverged, coarsest grid) |

All TMR runs use `numerics.flux: roe_muscl` with `numerics.limiter: none` (unlimited κ = 1/3 MUSCL, as
CFL3D runs these subsonic cases). The default van Albada limiter clips smooth peaks: on the NACA 0012
it gave +59 % pressure drag on family II.6 (C_Dp 0.0141 vs CFL3D 0.0089), on the TMR bump and plate it
mainly degraded the coarse grids.

The tables below were rerun after the wall/slip faces switched from the central average of mirrored
states to the impermeable-wall flux (R4, found on the CRM): on the finest grids every printed digit
is unchanged; on the coarse grids the changes are at most 0.1 % (2DCJ 1 280-cell C_D) and shrink with
refinement, and several runs need fewer iterations.

TMR 2DZP with SA, TMR boundary conditions (inflow_total: p0/p∞ = 1.02828, T0/T∞ = 1.008; back
pressure p/p∞ = 1; Riemann far field), C_f from the two-cell wall derivative (`post/surface.py`),
C_D = ½∫₀² C_f dx, each grid converged to a 1e-10 residual drop (545×385 from the CGNS file):

| N cells | iterations | C_f(0.97) | CFL3D | FUN3D | C_D | CFL3D | FUN3D |
|---|---|---|---|---|---|---|---|
| 816 | 526 | 2.7719e-3 | 2.7957e-3 | 2.6674e-3 | 2.9343e-3 | 2.9544e-3 | 2.7739e-3 |
| 3 264 | 244 | 2.7214e-3 | 2.7284e-3 | 2.6950e-3 | 2.8800e-3 | 2.8844e-3 | 2.8226e-3 |
| 13 056 | 246 | 2.7088e-3 | 2.7112e-3 | 2.7022e-3 | 2.8653e-3 | 2.8662e-3 | 2.8400e-3 |
| 52 224 | 339 | 2.7059e-3 | 2.7067e-3 | 2.7045e-3 | 2.8612e-3 | 2.8613e-3 | 2.8479e-3 |
| 208 896 | 623 | 2.7053e-3 | 2.7056e-3 | 2.7054e-3 | 2.8599e-3 | 2.8599e-3 | 2.8525e-3 |

On every grid C_f and C_D are within 0.3 % of CFL3D's values on the same grid; on the finest, C_f is
within 0.01 % of CFL3D and FUN3D and C_D equals CFL3D's to 4 digits. With the earlier simplified inflow
(ρ, u fixed, p extrapolated) the results were 0.65 % high: the boundary-layer displacement raised the
inflow pressure by 1.9e-4 p∞, which a total-pressure inflow turns into a 0.34 % lower edge velocity.
The wall-shear order (first cell vs two cells) changes C_f by < 0.1 %.

TMR 2DB bump-in-channel with SA (`sa_bump.py`; same inflow/outflow BCs, symmetry top), C_f from the
two-cell wall derivative, converged to a 1e-10 residual drop:

| N cells | iterations | C_f(0.632) | CFL3D | FUN3D | C_f(0.75) | CFL3D | FUN3D | C_f(0.868) | CFL3D | FUN3D |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 520 | 202 | 5.2645e-3 | 5.3364e-3 | 4.9695e-3 | 5.7109e-3 | 5.7348e-3 | 5.6779e-3 | 2.6804e-3 | 2.7536e-3 | 3.1110e-3 |
| 14 080 | 223 | 5.1701e-3 | 5.2153e-3 | 5.1715e-3 | 6.0455e-3 | 6.0531e-3 | 5.9986e-3 | 2.6595e-3 | 2.7025e-3 | 2.7786e-3 |
| 56 320 | 388 | 5.1600e-3 | 5.1889e-3 | 5.1906e-3 | 6.1254e-3 | 6.1231e-3 | 6.1055e-3 | 2.6601e-3 | 2.6840e-3 | 2.6995e-3 |
| 225 280 | 615 | 5.1618e-3 | 5.1853e-3 | 5.1885e-3 | 6.1479e-3 | 6.1422e-3 | 6.1398e-3 | 2.6628e-3 | 2.6787e-3 | 2.6852e-3 |

TMR finest grid (901 120 cells): 5.185e-3, 6.149e-3, 2.678e-3. C_f(0.75) follows CFL3D on every grid
(within 0.4 %; 0.1 % on 705×321). C_f(0.632) and C_f(0.868) converge to values about 0.45 % and 0.55 %
below the TMR ones (Richardson from the two finest grids: 5.162e-3, 6.155e-3, 2.664e-3). Open: the
cause of these offsets upstream and downstream of the crest; not the limiter (the limited scheme gave
the same fine-grid values) and not the grid. 705×321: 34 min on one CPU core. The 353×161 grid needed
1457 iterations with the former 32-sweep cap (see plan_rans.md, R3, 2DB convergence).

TMR 2DCJ coflowing jet with SA (`sa_jet.py`): M_ref = 0.5, Re = 5e4, two `inflow_total` streams (inner
jet p0/p_ref = 1.1862, T0/T_ref = 1.05; outer 1.046, 1.0), back pressure, zero-thickness plate
(−10 < x < 0, both sides viscous), 4 blocks after patch splitting. C_D = skin friction on both plate
sides / (½ρU²·10); u over a_ref on the centreline (y = 0):

| N cells | iterations | C_D | CFL3D | FUN3D | u(2.716) | CFL3D | FUN3D | u(29.25) | CFL3D | FUN3D | u(95.50) | CFL3D | FUN3D |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 280 | 244 | 7.341e-3 | 6.710e-3 | 5.609e-3 | 0.50225 | 0.50220 | 0.50057 | 0.40655 | 0.40750 | 0.39202 | 0.32666 | 0.32680 | 0.32070 |
| 5 120 | 239 | 5.965e-3 | 6.011e-3 | 5.530e-3 | 0.50156 | 0.50165 | 0.50065 | 0.41312 | 0.41385 | 0.40487 | 0.32750 | 0.32765 | 0.32435 |
| 20 480 | 263 | 5.757e-3 | 5.847e-3 | 5.545e-3 | 0.50116 | 0.50121 | 0.50052 | 0.41562 | 0.41602 | 0.41124 | 0.32759 | 0.32768 | 0.32593 |
| 81 920 | 414 | 5.719e-3 | 5.791e-3 | 5.607e-3 | 0.50083 | 0.50081 | 0.50044 | 0.41665 | 0.41685 | 0.41455 | 0.32754 | 0.32759 | 0.32671 |

TMR finest (327 680 cells): C_D 5.766e-3 (CFL3D) / 5.665e-3 (FUN3D); u 0.50060 / 0.50050, 0.41717 /
0.41625, 0.32748 / 0.32712. The centreline velocities follow CFL3D on every grid (within 0.0011 a_ref,
0.0002 on 81 920 cells); u(x, y = 0) is within 0.0008 a_ref of the CFL3D finest-grid profile. C_D
converges to about 5.71e-3, between CFL3D's and FUN3D's finest values (which differ by 1.8 %).
81 920 cells: 482 s on one CPU core.

TMR NACA 0012 (`sa_naca0012.py`; validation-case numerics comparison, SA without point vortex):
M = 0.15, Re_c = 6e6, α = 10°, Riemann far field at ~500 c, family II C-grids (wake cut as a 1-to-1
self-interface). Forces per unit span over ½ρU²c, C_m about c/4 (nose-up positive). CFL3D (SA,
1st-order turbulence advection, as ours) on the same cells; FUN3D/TAU (SA-neg, 2nd order) are listed
at the same node count in the script output:

| grid | cells | iterations | C_L | CFL3D | C_D | CFL3D | C_Dp | CFL3D | C_Dv | CFL3D | C_m | CFL3D |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| II.7 | 3 584 | 356 | 1.05430 | – | 0.02439 | – | 0.01900 | – | 0.00539 | – | 0.00283 | – |
| II.6 | 14 336 | 322 | 1.08261 | 1.08291 | 0.014725 | 0.014992 | 0.008728 | 0.008877 | 0.005997 | 0.006116 | 0.00638 | 0.00619 |
| II.5 | 57 344 | 418 | 1.08715 | 1.08735 | 0.012719 | 0.012828 | 0.006596 | 0.006646 | 0.006124 | 0.006183 | 0.00713 | 0.00705 |
| II.4 | 229 376 | 797 | 1.08848 | 1.08850 | 0.012315 | 0.012362 | 0.006155 | 0.006172 | 0.006160 | 0.006190 | 0.00721 | 0.00719 |

TMR infinite-grid bounds (2nd-order turbulence advection): C_L 1.0909–1.0911, C_D 0.012270–0.012275,
C_Dp 0.006060–0.006070, C_Dv 0.006205–0.006206, C_m 0.00676–0.00680. On II.4 C_L agrees with CFL3D on
the same grid to 0.003 %, C_D to 0.4 % (pressure 0.3 %, viscous 0.5 % below), C_m to 0.2 %; the viscous
drag is consistently 0.5–2 % below CFL3D's. II.4: 39 min on one CPU core.

TMR NACA 0012 with SA-RC (`sa_naca0012.py --levels 4 --alpha 0,10,15 --turbulence sa-rc`; TMR
naca0012_val_sarc.html). The TMR codes ran the validation 897×257 grid; family II.4 has the same size
and far field (500 c) but a finer trailing edge, and TMR states that no numerics family is identical
to the validation grid, so the SA → SA-RC change on the same grid is the sharper check. CFL3D from
`n0012clcd_cfl3d_sa(rc).dat` (point-vortex far field on); α = 0 stalls near a 1e-9 residual drop but
its forces are converged to 1e-8 after ~2000 of the 3000 iterations:

| α | C_L | CFL3D | C_D | CFL3D | NTS | FUN3D | ΔC_L SA→RC | CFL3D | ΔC_D SA→RC | CFL3D | iterations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0° | 0 | 0 | 0.007896 | 0.007926 | 0.00792 | 0.00790 | – | – | −2.6 % | −3.3 % | 3000 |
| 10° | 1.09119 | 1.09474 | 0.011796 | 0.011794 | 0.01193 | 0.01191 | +0.0027 | +0.0038 | −4.2 % | −4.2 % | 855 |
| 15° | 1.54964 | 1.55603 | 0.020743 | 0.020662 | 0.02043 | 0.02099 | +0.0091 | +0.0099 | −2.7 % | −2.7 % | 1113 |

C_D is within 0.4 % of CFL3D at every angle. The C_L offset (−0.004 to −0.006) is the grid: plain SA
on II.4 has the same offset against CFL3D's SA (1.08848 vs 1.09091 at 10°, 1.54059 vs 1.54610 at 15°).
On II.7 all four variants converge to 1e-10 in 356–415 iterations (regression in
`tests/test_sa_variants.py`).

TMR 3DSSD with SA-QCR2000 (`sa_duct.py`; Davis & Gessner 1989): M = 3.9, Re = 508 000 per duct width D,
T = 520 R, quarter duct 52 D long (supersonic inflow, extrapolation outflow, adiabatic walls y, z = 0,
symmetry y, z = D/2). Our 241×41×41 (coarsest TMR grid, 384 000 cells) against FUN3D SA-QCR2000 (first-
order turbulence advection, as ours) on the next grid, 481×81×81, and its finest; centreline u/a∞ at
y = z = D/2, C_D = quarter-duct wall drag / (q∞ D²). Both runs stopped on the C_D criterion (half-range
2e-6 over 100 iterations), residual drop ~3e-6, 46–49 min on one CPU core:

| | u/a (x/D = 40) | u/a (x/D = 50) | C_D | max μ_t/μ∞ | iterations |
|---|---|---|---|---|---|
| ours SA-QCR2000, 241 | 3.4163 | 3.0382 | 0.09505 | 1664 | 480 |
| ours SA (Boussinesq), 241 | 3.4625 | 3.0987 | 0.09233 | 1667 | 510 |
| FUN3D SA-QCR2000, 481 | 3.4120 | 3.0080 | 0.09526 | 1654 | – |
| FUN3D SA-QCR2000, finest (1.6e9 nodes) | 3.4187 | 3.0133 | 0.09551 | 1660 | – |

QCR2000 produces the corner vortex pair (in-plane velocity up to 0.028 a∞ at x/D = 50, 0.003 with
Boussinesq SA), which brings the diagonal u/u_CL profile and the near-corner C_f onto FUN3D and the
experiment; Boussinesq SA misses both and its centreline velocity is 3 % high at x/D = 50
(`results/sa_duct_241_sa-qcr2000.png`, `results/sa_duct_241_sa.png`). Open: near the wall centre
(2z/D → 1) FUN3D's C_f dips to 1.82e-3 and ours keeps rising (2.16e-3 at the last cell), to be checked
on the 481 grid on the GPU (`cases/tmr/3DSSD/case_saqcr.yaml`). The duct needs `rans.jacobian:
rusanov`: the Roe implicit operator diverges within ~20 iterations of the M = 3.9 start even at CFL 2
(laminar too).

Isentropic vortex (`vortex.py --dts 0.1,0.05,0.025,0.0125`), 32×32 cells, M = 0.5, t = 2, rms error of ρv
against SSP-RK3 with Δt = 0.0025 on the same grid and flux, subiterations converged to 1e-8:

| Δt | BDF1 | order | BDF2 | order |
|---|---|---|---|---|
| 0.1 | 1.486e-2 | – | 2.264e-3 | – |
| 0.05 | 7.970e-3 | 0.90 | 5.853e-4 | 1.95 |
| 0.025 | 4.133e-3 | 0.95 | 1.474e-4 | 1.99 |
| 0.0125 | 2.105e-3 | 0.97 | 3.688e-5 | 2.00 |

With the default subiteration settings at Δt = 0.1 the iteration error is 2.0e-5, 1 % of the time error.

Laminar cylinder, Re_D = 100, M = 0.2 (`cylinder.py --rans '{linear_solver: fgmres}' --t-end 200`), O-grid to
50 D, last 5 shedding periods. References (incompressible): St 0.164–0.166, C_D 1.32–1.35, C_L amplitude
0.32–0.34:

| grid (first cell) | Δt | St | C_D | C_L amplitude | subiterations |
|---|---|---|---|---|---|
| 64×40 (0.02) | 0.1 | 0.1471 | 1.3006 | 0.3204 | 3.1 |
| 128×80 (0.01) | 0.1 | 0.1607 | 1.3499 | 0.3351 | 3.0 |
| 192×120 (0.0067) | 0.1 | 0.1627 | 1.3547 | 0.3300 | 3.8 |
| 256×160 (0.005), t = 170 | 0.1 | 0.1632 | 1.3556 | 0.3283 | 3.0 |
| 128×80 (0.01) | 0.2 | 0.1587 | 1.3471 | 0.3293 | 4.0 |
| 128×80 (0.01) | 0.05 | 0.1611 | 1.3502 | 0.3361 | 3.0 |

St rises by 0.0020 and 0.0005 over the last two refinements of the grid, and by 0.0020 and 0.0004 when Δt is
halved. Second-order extrapolation in both (estimated from these runs, not computed) gives St ≈ 0.164.
C_D is 0.4 % above the reference range (M = 0.2 here, incompressible references).

## R8: beam solver and mesh deformation

| Study | Script | Result |
|---|---|---|
| Frame element vs closed form (cantilever tip force, moment, torque, axial; Euler–Bernoulli and shear-flexible), offsets = rigid links, rotation invariance, rigid-body null space, tip-mass frequency, CONM2 rigid-body mass | `tests/test_beam.py` | agreement to 1e-10 |
| Transfer: rigid motions reproduced, force and moment conserved, ⟨Hq, F⟩ = ⟨q, HᵀF⟩, cubic bending exact, prescribed twist/bending on a rectangular wing | `tests/test_transfer.py` | to round-off |
| IDW: translation exact, interfaces stay matched (bitwise), slip nodes stay on the plane; `update_grid` = fresh Solver (residual, coarse metrics, multigrid iteration bitwise); `set_incidence` = fresh Solver | `tests/test_deform.py` | bitwise |
| Coupling loop (mocked flow): C_L driver and beam fixed point, restart | `tests/test_aeroelastic.py` | converged to 1e-6 |
| Moving grids: swept volumes = change of the cell volumes; uniform flow on a randomly moving two-block grid (BDF1, BDF2, variable step); Galilean invariance of the mean-flow and SA residuals and of the forces on a translating grid (M 0.6 and 1.2, wall, slip, far field) | `tests/test_motion.py` | to round-off (rms R/V < 2e-12) |
| Vortex on a deforming grid, BDF2 (self-convergence); SA plate with a moving wall: 1 vs 4 partitions and restart; grid at rest vs static run | `tests/test_motion.py` | second order; bitwise |
| Motion modes: rigid displacement of the walls, lift and moment as generalized forces, beam modes = derivative of the deformed grid about the aeroelastic shape; forced-motion restart | `tests/test_modes.py` | round-off; bitwise |
| CRM equivalent beam vs NASTRAN SOL 101/103 (deck as-is, `--shear bdf`) | `beam_nastran.py` | displacements 7.8e-8 (translations), 1.1e-7 (rotations); frequencies and MO 1.6e-7; Euler–Bernoulli differs by up to 1.19 % (mode 6, fore-aft bending) |
| CRM L1 deformed by the beam (16 mm model tip bending) | — | positive volumes; IDW 160 s on the CPU |
| LFD solver: against a dense complex solve; right-hand side second order in the grid and velocity steps; small-amplitude dual time stepping at the BDF2 symbol; k = 0 vs steady differences; 1 vs 8 partitions, state and grid restored; driver files and resume | `tests/test_lfd.py`, `tests/test_harmonic.py` | to solver tolerance; 2e-4 (time stepping); 1e-5 (k = 0); bitwise |
| Generalized force of a beam mode = mode shape · beam load vector (structure units) | `tests/test_modes.py` | 0.7 %, 0.18 %, 0.05 % on three refinements (second order: face quadrature) |
| p-k flutter: frequency coalescence in closed form; single mode with damping, divergence; plunge–pitch section with Theodorsen aerodynamics against det(−ω²M + K − qG) = 0 | `tests/test_flutter.py` | 1e-6; 1e-8; 3e-4 (12 frequencies interpolated) |

### LFD on the NACA 0012 (`lfd_naca0012.py`)

TMR family II grids, Re 6e6, SA, van Albada, `entropy_fix_linear` 0.05, pitch about c/4 (amplitudes per radian,
C_M nose up). The steady states are converged to 1e-11. LFD and URANS use the same residual.

**II.7 (3584 cells), M 0.8, α 1.25° (shock), k = ωc/2U = 0.2.** The LFD solution at the BDF2 symbol of the time
step has the time error of the URANS run, so the two must agree for small amplitudes.

| | C_L | C_M |
|---|---|---|
| k = 0: LFD | 8.59589 | −0.41458 |
| k = 0: steady solutions at ±1e-4 rad | 8.59560 (3e-5) | −0.41472 (3e-4) |
| LFD, s = iω | 5.61635 − 1.67620i | −0.57538 − 0.19350i |
| LFD, BDF2 symbol, 32 steps per period | 5.58727 − 1.67390i | −0.57240 − 0.19386i |
| URANS, amplitude 0.001 rad | 5.58815 − 1.67658i (5e-4) | −0.57253 − 0.19399i (3e-4) |
| URANS, amplitude 0.01 rad | 5.54764 − 1.70440i (9e-3) | −0.56110 − 0.16278i (6e-2) |
| URANS, amplitude 0.03 rad | 5.27988 − 1.82321i (6e-2) | −0.52164 − 0.07175i (2e-1) |

In parentheses: relative difference from the LFD value (BDF2 symbol). At 0.001 rad it is at the level of the
subiteration tolerance (1e-4 per step); above that it grows with the amplitude, about quadratically in C_L and
more slowly in C_M (shock motion). An LFD solution takes 325 vectors and 11 s, six URANS periods 430 s (CPU).

**II.6 (14 336 cells), M 0.6, α 1° (subsonic), k = 0.2.**

| | C_L | C_M |
|---|---|---|
| k = 0: LFD | 8.11694 | 0.08736 |
| k = 0: steady solutions at ±1e-4 rad | 8.12022 (4e-4) | 0.08665 (8e-3) |
| LFD, s = iω | 4.97877 − 0.64440i | 0.09689 − 0.32008i |
| LFD, BDF2 symbol, 32 steps per period | 4.96606 − 0.62413i | 0.09675 − 0.32432i |
| URANS, amplitude 0.001 rad | 4.96785 − 0.62549i (4e-4) | 0.09608 − 0.32410i (2e-3) |

The static C_M slope about c/4 is small: its difference of 7e-4 is 1e-4 of the lift slope. 616 vectors and 66 s for
the LFD solution, 2477 s for the URANS run.

**II.6, M 0.15, α 0: frequency sweep against Theodorsen's flat plate** (incompressible, inviscid: the trend, not a
reference value). The steady state stopped at 400 iterations with a residual drop of 3.7e-10.

| k | pitch C_L: LFD | Theodorsen | pitch C_M: LFD | Theodorsen | plunge C_L: LFD | Theodorsen |
|---|---|---|---|---|---|---|
| 0 | 6.476 | 6.283 | 0.006 | 0 | 0 | 0 |
| 0.05 | 5.860 − 0.560i | 5.749 − 0.378i | 0.012 − 0.050i | 0.002 − 0.079i | −0.084 − 0.580i | −0.066 − 0.571i |
| 0.1 | 5.346 − 0.514i | 5.320 − 0.246i | 0.023 − 0.106i | 0.006 − 0.157i | −0.202 − 1.043i | −0.154 − 1.045i |
| 0.2 | 4.670 − 0.001i | 4.746 + 0.358i | 0.051 − 0.227i | 0.024 − 0.314i | −0.338 − 1.772i | −0.223 − 1.829i |
| 0.4 | 3.965 + 1.302i | 4.090 + 1.791i | 0.125 − 0.480i | 0.094 − 0.628i | −0.071 − 2.936i | 0.176 − 3.142i |
| 0.8 | 3.049 + 3.799i | 3.062 + 4.567i | 0.375 − 0.989i | 0.377 − 1.257i | 2.293 − 5.078i | 2.850 − 5.571i |

### LFD on the NACA 64A010, AGARD CT case 6 (`ct6.py --plot`)

M 0.796, Re 1.30e7, α_m −0.21°, pitch about 0.248 c at k = 0.202, amplitude 1.01° in the experiment (AGARD R-702,
table 2.10, transcribed in `cases/naca64a010/agard_ct6_*.dat`). C-mesh with 120 320 cells, SA, van Albada.

| | C_L | C_M about 0.25 c | C_D |
|---|---|---|---|
| steady, 120 320 cells | −0.0467 | 0.0039 | 0.00787 |
| steady, every other grid line (30 080) | −0.0461 | 0.0041 | 0.00838 |

Harmonic per radian, C_M about the pitch axis (0.248 c), nose up:

| | C_L | C_M |
|---|---|---|
| LFD, 120 320 cells | 5.352 − 2.134i | −0.425 − 0.435i |
| LFD, 30 080 cells | 5.398 − 2.130i | −0.464 − 0.423i |

![CT6](results/lfd_naca64a010_ct6.png)

- *Away from the shock* (x/c < 0.41 or > 0.6) the rms difference from the measured harmonic is 0.49 (Re) and 0.67 (Im)
  per radian, for data of rms 2.6 and 2.9. The largest differences are in Im near the nose (x/c < 0.15): 13 to 21 % low on the
  upper side, 24 to 37 % low on the lower one.
- *At the shock* the linear peaks (45 and 68 per radian, about 0.013 c wide) are far above the measured 12 to 13. The
  solution implies a shock motion of about ±0.07 to 0.09 c at 1.01°, several times the width of the peak, so the
  experiment is not linear there. The steady shock profile moved by that amount has a first harmonic of 6 (upper) and
  13 (lower) per radian. That is an estimate; forced-motion URANS at 1.01° would test it.
- *Steady C_p*: the computed upper shock is at x/c 0.44, the lower one at 0.49; the measured C_p puts both near or aft
  of 0.49. The measured sides nearly coincide ahead of the shock, the computed ones differ by about 0.1: the data look
  like a mean angle closer to 0° than −0.21° (or a section that is not quite symmetric).
- *Convergence*: the steady run stopped at 200 iterations with a residual drop of 8e-5 (relative to the injected
  state), C_L and C_M constant to 1e-6. On the half grid nearly all of the remaining residual is in the first cells
  at the wake cut. The LFD solution stopped at 1200 vectors and 1.3e-5 (3982 s, CPU); on the half grid C_L and C_M
  changed by less than 2e-4 between 3.4e-5 and 1.1e-5. This steady run used 150 half-grid iterations; `ct6.py` now
  adds 100 at the CFL of the case, which gives the fine grid a better start.

### CRM L1 (`lfd_flutter.py`)

Smoke test only, not a result: 300 steady iterations on the jig shape (C_L 0.566 and still moving by ±0.004,
residual drop 1.5e-5), first beam mode (41.2 Hz), k = 0.1, tolerance 1e-3: 43 vectors, 183 s on the CPU
(0.64 M cells), GAF₁₁ = −1.456 − 0.724i. The signs are physical: bending up unloads the swept wing, and the motion is
damped. The volume displacement of the mode (IDW) takes 165 s and the right-hand side 52 s. The production run is
`bash verification/lfd_flutter_gpu.sh`.

## R10: overset grids

| Study | Script / test | Result |
|---|---|---|
| Connectivity: trilinear inversion, donor search vs brute force, hole cutting (mirror, extrusion), cylinder O-grid in a background, overlapping Cartesian blocks, near-wall projection | `tests/test_overset.py` | no orphans; linear fields exact at the receivers; donor stencils of field cells only; projected near-wall donors within 1 % of the wall distance |
| Solver integration: free stream, linear exactness, idempotent ghost fill, partitioning and staged (multi-device) path, frozen receivers and holes (explicit, implicit, SA + JFNK) | `tests/test_overset_solver.py` | free stream to 1e-12; linear fields to 1e-11; bitwise equal for 1/2/3 partitions and the staged path; zero corrections at receivers and holes |
| Unsteady Navier–Stokes MMS on a background box with a finer patch rotated about z and x (six overset faces), explicit, 3 partitions | `mms_order.py --overset` | see below |
| TMR NACA 0012, α = 10°, SA: inner family II C-grid in a Cartesian background vs the point-matched grid of the same level | `overset_naca0012.py` | see below |
| Off-body bricks (O4): merged boxes partition the bricks with full shared faces, levels nest and reach the far field, face conditions; cylinder and rotated cube through the solver | `tests/test_offbody.py` | exact partition; every level covers the finer one plus its buffer; free stream to 1e-12 in 3D levels of several boxes; implicit iterations bitwise equal for 1 and 3 partitions |
| TMR NACA 0012 as above with off-body bricks instead of the stretched background | `overset_naca0012.py --offbody` | see below |
| Ames DPW-8 CRM L1 near-body grids (67, 7.84 M cells) with off-body bricks from `$GBRICK` (DS 8.14 in, DFAR 120 000 in, y = 0 symmetry; 16-cell bricks) and the aircraft cut (offset 33 in = XDELTA, mirror y = 0) | development script (not in the repository) | 11 levels, 356 blocks, 2.79 M off-body cells, 1 506 interfaces (0.1 s); classification 483 s on the CPU, 23 fringe iterations. Orphans 8 426, all near the wall in near-body grids (92 % in the first 15 cell layers), against 183 839 without off-body grids (172 k beyond the outer faces); none in the off-body grids; no near-wall receiver takes an off-body donor |

MMS (`mms_order.py --overset`; background n³ on [0, 1]³, patch n³ on a cube of side 0.4, dt = 0.02/n),
L2 order of ρ, u, v, w, p between n = 16 and 32: 1.96, 2.12, 2.10, 2.07, 2.03 (Roe dissipation:
1.94–2.13). L∞ orders are 1.30–2.26, against 1.54–2.34 on the point-matched two-block MMS; the
maximum p error moves from the background's Dirichlet boundary (n = 16) to a patch edge cell next to
its receiver ghosts (n = 32).

NACA 0012 (`overset_naca0012.py --levels 7,6,5`): the near-body grid is the family II.level C-grid
up to 0.5 c from the wall and x = 1.5 c in the wake (three blocks, the wake cut a 1-to-1 interface),
in a Cartesian background with core spacing 0.0667 · 2^(level−6) c on [−0.8, 1.8] × [−0.8, 0.8],
stretched by 1.15 to ±500 c. SA, `roe_muscl` unlimited, relaxation (as `sa_naca0012.py`). Every run
converged to a residual drop below 5e-12 with no orphans:

| level | near-body + background cells | receivers / holes | iterations (matched) | C_L overset | matched | C_D overset | matched | C_Dp overset | matched | C_Dv overset | matched | C_m overset | matched |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| II.7 | 1 548 + 11 118 | 64 / 32 | 444 (356) | 1.03847 | 1.05431 | 0.024611 | 0.024391 | 0.019269 | 0.019003 | 0.005341 | 0.005387 | 0.00270 | 0.00283 |
| II.6 | 6 192 + 17 236 | 146 / 290 | 429 (321) | 1.07752 | 1.08261 | 0.015084 | 0.014725 | 0.009092 | 0.008728 | 0.005992 | 0.005997 | 0.00631 | 0.00638 |
| II.5 | 24 768 + 29 704 | 374 / 1 576 | 428 (418) | 1.08747 | 1.08715 | 0.012769 | 0.012719 | 0.006642 | 0.006596 | 0.006127 | 0.006124 | 0.00710 | 0.00713 |

The overset − matched difference falls from −0.0158 to −0.0051 to +0.0003 in C_L and is below the
level-to-level change of the matched results at every level (C_L II.6 → II.5: 0.0045; C_D: 0.0020).
On II.5 it is 0.03 % in C_L, 0.4 % in C_D and 0.3 % in C_m. The C_D difference is pressure drag
on every level (viscous drag within 0.9 %, 0.08 %, 0.05 %); its source (the outer field and the wake
beyond 1.5 c are resolved by a different grid) has not been isolated. CPU, one core: II.5 284 s
(matched 204 s).

NACA 0012 with off-body bricks (`overset_naca0012.py --levels 7,6,5 --offbody`; 16-cell bricks, level-1
spacing equal to the background core spacing, far field at 500 c; 9–10 levels, one block each in 2D):

| level | off-body cells | iterations (background) | C_L bricks | background | matched | C_D bricks | background | matched |
|---|---|---|---|---|---|---|---|---|
| II.7 | 13 312 | 1 022 (444) | 1.03776 | 1.03847 | 1.05431 | 0.024779 | 0.024611 | 0.024391 |
| II.6 | 14 848 | 963 (429) | 1.07812 | 1.07752 | 1.08261 | 0.015129 | 0.015084 | 0.014725 |
| II.5 | 39 936 | 915 (428) | 1.08773 | 1.08747 | 1.08715 | 0.012731 | 0.012769 | 0.012719 |

The bricks and the single background agree to 0.0007 in C_L and 0.7 % in C_D at every level; on II.5 the
bricks are within 0.0006 (C_L) and 0.1 % (C_D) of the point-matched grid. Every run converged to a
residual drop below 5e-12 with no orphans, but in about 2.2 times the iterations: the far field reaches
the airfoil through 9 overset level boundaries, each lagged by one iteration, where the background was one
block with lines across it. Jacobian-free FGMRES (default settings) did not help: 2 033 iterations on II.7,
with the bricks still unmerged.
