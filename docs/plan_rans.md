# Plan: RANS-SA extension (steady RANS, URANS, DDES)

This document holds the roadmap for adding Spalart–Allmaras (SA) RANS modes to the WMLES solver. The
LES roadmap is in [plan.md](plan.md), and code conventions are in [CLAUDE.md](../CLAUDE.md).

## Goal

- Add steady RANS, URANS and DDES modes with the SA model, in the same package as the WMLES solver.
- The modes reuse the grid, connectivity, halo, BC, I/O, `Params` and `make_kernels` flux functions.
- The mode is selected by `solver.mode: les | rans | urans | ddes`.
- The production target is the transonic NASA Common Research Model (CRM).
- Mesh deformation comes before the adjoint. It starts with jig → flight shape and then becomes a
  transposable surface → volume operator.
- Gradient-based shape optimization (discrete adjoint) is a future target. The design decisions
  that enable it are taken from the first stage on.
- Chimera (overset) grids are the last item, for wing/fuselage/tail configurations.

## Status

| Stage | Content | Status |
|---|---|---|
| R0 | Prerequisites: grid input (CGNS, NMF, formatted Plot3D), FP64 metrics, GPU wall distance, line-aware partitioner, mixed-precision kernels | done (branch `rans-r0`) |
| R1 | Pseudo-time implicit core (mixed-precision defect correction, line relaxation) | done (laminar; branch `rans-r0`) |
| R2 | Dissipative steady residual, then the SA model (negative-SA) | done (branch `rans-r2`) |
| R3 | TMR verification: flat plate (2DZP), coflowing jet (2DCJ), bump (2DB), then NACA 0012 | in progress (branch `rans-r3`): TMR open BCs, unlimited κ-MUSCL; 2DZP, 2DB, 2DCJ, NACA 0012 α = 10° done (2DB ~0.5 % offsets open) |
| R4 | Acceleration: FGMRES and geometric multigrid | in progress (branch `rans-r4`): FGMRES (Jacobian-free or on the line operator), coupled (Q, ν̃) Newton–Krylov done; geometric linear multigrid preconditioner (decided; AMG rejected, FAS deferred): M1 coarse levels, M2 transfers, M3 coarse operators and M4 cycle (linear solver and FGMRES preconditioner) done, M5 (measurements) next |
| R5 | Production steady RANS: NASA CRM (DPW-5/6) | started (branch `rans-r4`): force/moment stopping criterion; SA-RC and SA-QCR2000, validated on TMR NACA 0012 (SA-RC) and 3DSSD (SA-QCR2000) |
| R6 | Dual-time stepping (URANS) | in progress (branch `rans-r6`): `solver.mode: urans`, BDF2, verified on the isentropic vortex, an unsteady SA MMS, cylinder shedding at Re = 100 and the steady TMR cases; OAT15A buffet set up, URANS runs to be done on the GPU node |
| R7 | DDES / IDDES | not started |
| R8 | Mesh deformation: jig → flight mesh (twist and bending about an elastic axis), static aeroelastic coupling with an equivalent beam, then general surface → volume | in progress (branch `rans-r8`): beam solver (BDF reader, 12×12 frame elements, modal), beam ↔ surface transfer, IDW volume deformation, `Solver.update_grid`/`set_incidence`, prescribed tables (step 1), the coupling loop with a C_L driver and the NASTRAN SOL 101/103 verification done; `rans-r6` merged; moving-grid URANS and motion modes done, linearized frequency domain (LFD) solver, generalized aerodynamic forces and p-k flutter done; open: the CRM Case 2a run, the CRM GAFs and flutter (GPU node), BSCW (grid to be supplied), forced-motion URANS of the NACA 64A010 CT6 |
| R9 | Discrete adjoint and shape gradients | target; design rules apply from R0 |
| R10 | Chimera (overset) grids for wing/fuselage/tail configurations | started (branch `rans-r10` from `rans-r8`): O0 done (the OVERFLOW files of the NASA Ames DPW-8 jig wing-body L1 decoded and read: `grid.overflow`, `io/overflow.py`); O1 done (`grid/overset.py`: hole cutting, overlap minimization, donor search with near-wall projection); O2 done (`overset` BC and `overset:` config, `parallel/overset.py` interpolation and masks in the explicit, line, FGMRES and SA paths; iblank output); O3 done (MMS second order across overset boundaries, NACA 0012 overset vs point-matched within the discretization error); O4 done (`grid/offbody.py`: levels of lattice bricks merged into boxes, `overset.offbody`; donors never inside a component's cut region); O5 (overlapping walls) next |

## Hardware

| Instance | GPU | Memory | Bandwidth | FP32 | FP64 |
|---|---|---|---|---|---|
| g5 | A10G | 24 GB | 600 GB/s | 31 TF | ~0.5 TF (1/64) |
| g6e | L40S | 48 GB | 864 GB/s | 92 TF | ~1.4 TF (1/64) |

Both GPUs run FP64 at 1/64 of the FP32 rate, which drives the mixed-precision design below.

## Solver strategy: mixed-precision defect correction

- **Outer loop:** FP64 residual R(Q).
- **Inner loop:** FP32 linear relaxation on an approximate first-order Jacobian.
- The precision of the inner solve only changes how fast the solver converges. The converged state
  satisfies R₆₄(Q) = 0. SU2 and FUN3D use the same mixed-precision idea.

**Data types**

| Data | Warp type | Frequency |
|---|---|---|
| Grid metrics (volumes, face vectors, wall distance) | differenced in FP64, stored in residual precision | once at setup |
| Conservative state Q and residual R(Q) | `wp.float64` | once per outer step |
| Line blocks L, D, U | `wp.types.matrix((5, 5), wp.float32)` | every 1–5 outer steps |
| Correction δQ and RHS | `wp.types.vector(5, wp.float32)` | 5–10 inner sweeps |
| SA working variable ν̃ | `wp.float64` state, FP32 scalar line solve | segregated, right after the mean flow |

**Design rules**

1. **Smoother: wall-normal line-implicit, not point relaxation.**
   - On y⁺ ≈ 1 grids at Re 10⁶–10⁷, cell aspect ratios reach 10³–10⁵. Point Jacobi or point
     red-black Gauss–Seidel stall in the boundary layer.
   - Solver: line Gauss–Seidel with **red-black (zebra) line coloring**, colored by the parity of the
     parent-block (i, k) indices.
   - One thread per line runs a 5×5 block-tridiagonal Thomas solve in FP32.
   - Off-line neighbours are applied matrix-free (Rusanov-split A±·δQ).
   - Line-Jacobi is implemented first and stays available as an option.
2. **Metrics are differenced in FP64 and stored in the residual precision.**
   - In FP32, a 10⁻⁶c first cell with coordinates up to 30c loses all significant digits.
   - Done: `compute_metrics` ([grid/metrics.py](../src/wmles_wrap/grid/metrics.py)) differences
     in FP64 and casts the results; the GCL diagnostic is evaluated on the stored face vectors.
   - Still open for FP32 residuals: the flux face-gradient correction and the wall-model exchange
     height use differences of the stored centroids `xc`, so they lose the same digits. If
     `rans.residual_precision: float32` is pursued, store FP64-differenced cell-to-cell
     displacement vectors per face (and the wall distance from R0) instead.
3. **The partitioner keeps lines intact.**
   - `split_blocks` ([grid/partition.py](../src/wmles_wrap/grid/partition.py)) must not bisect a
     parent block along its line axis.
   - This keeps convergence and results independent of the partitioning, as the existing tests
     require.
   - Done: `parallel.keep_lines: true` (default off, so LES partitioning is unchanged). The line
     axis of a parent block is its wall-normal axis, or, without walls (wake, outer blocks), the
     axis of the high-aspect-ratio cells; one-cell-thick axes are never line axes. Lines still
     end at parent-block boundaries, including the cuts made by the patch splitting (e.g. the
     2DCJ downstream block at k = 16); those do not depend on the partitioning.
4. **Residual precision is a switch, and its cost is measured first.**
   - Estimated budget per outer step: 1 FP64 residual (~3–8 units), Jacobian assembly every 1–5
     steps (~2 units), and 5–10 sweeps (~1 unit each). The FP64 residual is then ~20–40 % of the
     cost.
   - Measure with `verification/benchmark.py --precision float64` vs `--precision float32` on g5
     and g6e.
   - Option `rans.residual_precision: float64 | float32`. FP32 residuals stall near 10⁻⁶ relative.
5. **Start simple:** plain defect correction with a switched-evolution-relaxation (SER) CFL ramp.
   Accelerators come in R4.

## Wall distance on the GPU (done)

`scipy.spatial.cKDTree` runs only on the CPU, and the nearest-centroid distance is inexact near the
wall. [grid/wall_distance.py](../src/wmles_wrap/grid/wall_distance.py) uses Warp's BVH instead
(`Solver.wall_distance()`, computed on first use; output field `wall_distance`):

1. Collect all wall faces of all parent blocks (BC `wall` / `wall_modeled`) and split each quad
   into two triangles; zero-area triangles of collapsed faces are dropped.
   - One `wp.Mesh` per device; every device holds the full wall surface.
   - Coordinates are shifted by the centre of the wall surface before the FP32 cast.
2. `k_select`, one thread per padded cell: `wp.mesh_query_point_no_sign` at the FP32-rounded
   centroid gives a closest triangle. FP32 rounding can pick the wrong one near edges between
   faces at an angle, so a FP32 box query of half-size d + 4δ (δ bounds the FP32 rounding of
   the coordinates) re-checks the candidates in FP64. The loop is capped at 256 candidates; a
   partial check can only lower d.
   - The original assumption that near-ties do not matter was wrong: 30 units from the surface
     centre, points 10⁻⁷–10⁻⁵ above a sharp ridge get up to 857 % error from the FP32 selection
     alone, and 7×10⁻⁹ (FP64 rounding) with the re-check.
3. `k_distance`: FP64 point-to-triangle distance (Ericson) to the selected triangle, from FP64
   centroids and vertices, stored in the run precision. The selected triangle is kept, so d(X)
   with frozen faces is a separate differentiable kernel (adjoint design rule 3).
4. Tests ([tests/test_wall_distance.py](../tests/test_wall_distance.py)):
   - Exact analytic distances: flat plate with a run-in (float64: 10⁻¹³; float32 storage 30 units
     out with a 10⁻⁶ first cell: FP32 rounding only), faceted cylinder (10⁻¹²), TMR 2DZP grid.
   - A brute-force numpy reference on a curvilinear two-block grid, partitioning independence, the
     ridge near-tie case, no walls, collapsed faces.
   - 2DCJ: both sides of the zero-thickness plate match the analytic strip distance to 7×10⁻¹⁴.
   - Cost on the CPU build: 2.3 s for the finest 2DZP grid (1.08M padded cells), compile included.

## Stages

### R0: prerequisites

- **FP64 metric differencing (done):** face vectors, volumes and centroids are computed in FP64
  and stored in the run precision. On a 10⁻⁶ first cell 30 units from the origin, the FP32 volume
  error drops from 138 % (with zero volumes) to 4×10⁻⁸. Float64 runs are bitwise unchanged.
- **Line-axis constraint in the partitioner (done):** `line_axes` and `split_blocks(keep_axes=...)`
  in [grid/partition.py](../src/wmles_wrap/grid/partition.py), see design rule 3.
- **Mixed-precision kernel sets (done):** `MixedPrecision` / `get_mixed(residual, solve)` in
  [precision.py](../src/wmles_wrap/precision.py) (cached by `kernel_factory` like `Precision`;
  `Precision.mat55` is the 5×5 block type), and [numerics/mixed.py](../src/wmles_wrap/numerics/mixed.py):
  - `k_rhs` (rhs = −R, residual → solve precision) and `k_correct` (Q += δQ, solve → residual
    precision) on the interior cells.
  - `block_solve`, a 5×5 Gaussian elimination with partial pivoting: `wp.inverse` only goes up to
    4×4, and the block-tridiagonal Thomas solve of R1 needs 5×5 diagonal-block solves.
  - The `rans.residual_precision` option comes with the R1 solver.
- **GPU wall distance (done, above).**
- **Grid input with patch information (done, branch `rans-r0`):**
  - Structured CGNS reader [io/cgns.py](../src/wmles_wrap/io/cgns.py) for both storage formats:
    HDF5 through `h5py` (ICEM/ANSA/Pointwise exports), and ADF through a small pure-Python reader of
    the ADF on-disk layout (the TMR CGNS files are ADF, written in 2009). It reads structured zones,
    `GridCoordinates`, `ZoneBC` (vertex `PointRange`, family names) and `GridConnectivity1to1`.
    `PointList`, general `GridConnectivity_t` and links are rejected with a clear error.
  - NASA neutral map file reader [io/nmf.py](../src/wmles_wrap/io/nmf.py) (`grid.nmf`), including
    swapped and reversed 1-to-1 ranges.
  - Formatted (ASCII) Plot3D in [io/plot3d.py](../src/wmles_wrap/io/plot3d.py), detected
    automatically.
  - [grid/patches.py](../src/wmles_wrap/grid/patches.py) splits blocks at every patch boundary and
    carries the cuts through the 1-to-1 interfaces until no new cut appears. Every patch then
    covers whole faces, so the existing full-face connectivity code is unchanged; the imported
    1-to-1 list only checks the geometric matching.
  - BCs select faces by patch label (`boundaries[].patches`: NMF names; CGNS BC names, BC types and
    families). Faces with a BC patch are never matched geometrically except through periodicity,
    so the two coincident wall faces of the zero-thickness 2DCJ plate stay walls.
  - The BC kernel handles blocks thinner than the ghost layers (the one-cell-thick TMR grids).
  - Verified: the TMR Plot3D+NMF and CGNS versions of 2DZP, 2DB and 2DCJ give identical blocks,
    splits, interfaces and walls; a 2DCJ explicit run is bitwise partition-independent.
  - The TMR files are already 3D, two planes thick in i, so they need no `grid.extrude`; the i
    faces are symmetry (slip) or periodic.

### R1: pseudo-time implicit core (`numerics/implicit.py`) — done

`solver.mode: rans` with a `rans:` block (`turbulence: none` for now). Each outer iteration solves
one backward-Euler pseudo-time step, (V/Δτ − ∂R/∂Q) δQ = R, approximately; Q += α δQ.

- **Local time stepping and SER:** V/Δτ = λ/CFL from the explicit spectral radius;
  CFL = cfl_start·(res₀/res)^β up to cfl_max, rounded to 4 significant digits so the round-off of
  the global norm cannot make runs partitioning-dependent. A per-cell α ≤ 1 limits the relative
  density and pressure change (`relax_limit`).
- **Approximate Jacobian (FP32 by default, `rans.solve_precision`):**
  - Inviscid: ½A(Q_j, S) per face (exact Euler flux Jacobian); the cell's own central terms
    cancel by the GCL.
  - Dissipation: Rusanov or Roe (`rans.jacobian`; R2 made `auto` the default: Roe for a Roe residual), scaled by
    `rans.implicit_dissipation`.
  - Viscous: thin-layer, linear in V = (ρ, u, T): K_f = |S|²/V_f [μ(I + nnᵀ/3) on u, κ on T, work
    term], so K ∂V/∂U couples the energy equation to ρ and ρu through T. A scalar viscous
    coefficient on ρE was tested first: it misses dRes_E/dρ (about 3× the diagonal on Couette) and
    the iteration stalls.
  - Wall and slip faces: the linearized ghost state δQ_g = B δQ_i (isothermal ρ_g = p/(R T_g)
    included) and no dissipation, as in the residual. The operator then conserves mass like the
    residual; with dissipation or viscous mass terms at walls the corrections pumped mass along
    the residual's null space (Couette mass 1.0 → 1.045, then 12.9) and convergence stalled.
  - Farfield, inflow and outflow are explicit (δQ_ghost = 0).
  - Checked against finite-difference Jacobians of the residual (tests).
- **Line relaxation:** only the two line blocks are stored; off-line neighbours (and line
  neighbours across block interfaces) are matrix-free products with the latest δQ. One thread
  per line runs a 5×5 block Thomas solve (`block_inverse`). `zebra` (default) colours lines by
  the parity of the parent-block off-line indices; `line_jacobi` double-buffers. δQ halos are
  exchanged after every colour/sweep. The partitioner keeps lines whole automatically.
- **Results** (tests in [tests/test_implicit.py](../tests/test_implicit.py)):
  - Compressible Couette (isothermal walls, viscous heating): 10⁻¹² drop in < 60 iterations
    (32 with `implicit_dissipation: 0`); u matches the exact linear profile to 10⁻¹⁰; u, T and
    ρ/ρ̄ match the explicit solver's steady state.
  - Laminar flat plate (Re = 10⁴, TMR 2DZP 35×25 grid and a synthetic one), Rusanov residual and
    Jacobian: 10⁻¹² in 163 iterations (zebra), 294 (line-Jacobi), 221 on the 69×49 grid.
  - Bitwise independent of the partitioning; converged states independent of the smoother and
    of the solve precision (FP32 vs FP64) to 10⁻⁸.
  - Local pseudo-time stepping conserves Σ(V/Δτ)δρ, not the total mass: in closed domains
    (Couette) the converged mass level can differ slightly from the explicit one.
- **Findings that shape R2/R3:**
  - The convergence rate is set by how well the operator matches the residual, not by the
    sweeps or the CFL. With the LES residual (central KEEP-PE + sensor-weighted dissipation) the
    implicit dissipation that stability needs damps modes the residual does not, and steady
    convergence is slow (plate: 5×10⁻⁷ after 400 iterations). A Roe residual with the Rusanov
    operator converges at ~0.98 per iteration.
  - The Roe operator matched the Roe residual closely but limit-cycled near 10⁻⁷. Attributed
    here to the |u·n| kink; R2 found the cause in the far-field BC switching at u_n = 0.
  - Hence the dissipative, smooth steady residual added to R2 below.
- Not done yet: GPU timing and memory per cell, implicit far-field/inflow/outflow BCs.

### R2: dissipative steady residual, then the SA model (`numerics/sa.py`) — done

- **Steady residual** `numerics.flux: roe_muscl`: van Albada primitive MUSCL (smooth;
  `numerics.muscl_eps` relative to free-stream scales) and Roe flux; first-order mirrored states and
  no dissipation on wall/slip faces; first-order fallback if a reconstructed ρ or p is not
  positive. The LES residual (`keep_pe`) is bitwise unchanged. Optional Harten fix on the
  entropy/shear waves (`numerics.entropy_fix_linear`, default 0: 0.05 raised C_f by 5–20 %).
- **Negative SA** (Allmaras, Johnson & Spalart 2012, with f_t2, no trip; `rans.turbulence: sa`):
  ν̃ is a separate padded scalar (`Solver.turbulence.nut`) with its own ghosts (wall −ν̃, slip +ν̃,
  far field ν̃∞ inflow / extrapolation outflow) and halo exchange; μ_t = ρν̃f_v1 replaces the SGS
  viscosity in `Integrator.rhs`; first-order upwind convection, diffusion
  ∇·((ν + ν̃f_n + c_b2ν̃)∇ν̃) − c_b2ν̃∇²ν̃, vorticity and the GPU wall distance in the source.
  ν̃∞ = 3ν∞ (`rans.nut_inf_ratio`). Restart files and output fields `nut`, `mut` include it.
- **Segregated implicit step for ν̃** after the mean flow: scalar line solves (same zebra
  colouring), upwind convection, frozen-coefficient diffusion, and the positive part of the full
  d(D − P)/dν̃ by a float64 finite difference. The simplified 2c_w1f_wν̃/d² misses the f_w(r(ν̃))
  term (more than half near walls) and the iteration oscillated at high CFL.
- **Convergence findings** (each was a stall on the TMR plate; tests and README record them):
  - The far-field Riemann BC switched its entropy/tangential reference state at u_n = 0, which is
    exactly the top boundary of a flat plate. In `solver.mode: rans` the switch is blended
    smoothly (tanh over 0.05 a), for the mean flow and ν̃. This, not the |u·n| kink, caused the
    Roe-operator stalls recorded in R1.
  - Operator dissipation must match the residual's: the Roe operator now floors the acoustic
    waves at 0.2a (`rans.jacobian_entropy_fix`) and the entropy/shear waves at 0.05a
    (`..._linear`); a 0.2a floor on all waves over-damps the shear waves near walls and converges
    very slowly at high Re. `rans.jacobian: auto` picks Roe for a Roe residual.
  - Second-order residuals respond more strongly than the first-order operator in some modes;
    exact linear solves then overshoot. `rans.implicit_dissipation: 1.25` (default) fixes it.
  - Fine grids need more linear sweeps: adaptive, until max|δQ_new − δQ_old| ≤ 0.02 max|δQ|
    (`rans.sweep_tolerance`, max norms so the count is partition-independent), 4–32 sweeps
    (raised to 128 in R3, see the 2DB note there).
- **Verification** ([verification/README.md](../verification/README.md)):
  - Steady MMS with SA (`verification/sa_mms.py`): mean flow order 2.1–2.5, ν̃ 0.96.
  - Laminar plate vs Blasius: 1.3 % on the 137×97 grid.
  - TMR 2DZP SA (`verification/sa_flatplate.py`): converged to 1e-10 on all four grids
    (503/219/183/167 iterations); C_f(0.97) 2.7846e-3 on 35×25 vs CFL3D 2.7957e-3 and FUN3D
    2.6674e-3; second-order grid convergence to ~2.723e-3, 0.65 % above the TMR fine-grid value.
    The TMR inflow/outflow BCs are open for R3.

### R3: TMR verification

Done first (from R2):
- **TMR open boundaries.** `inflow_total` (Carlson, NASA/TM-2011-217181): p0, T0 and flow direction
  given (`params: p_total, T_total, direction`; default: free-stream totals), the outgoing Riemann
  invariant from the interior. Back pressure is `outflow` (`params.p_ratio`, default 1). SA: ν̃∞ at
  `inflow_total`. Their ghosts are linearized in the implicit operator (the far field stays
  frozen). TMR values: 2DZP and 2DB p0/p_ref = 1.02828, T0/T_ref = 1.008; 2DCJ (M_ref = 0.5) inner
  jet 1.1862 / 1.05, outer stream 1.046 / 1.0; all p/p_ref = 1 at the outflow.
- **Wall data** (`post/surface.py`): p_w, τ_w, C_p, C_f, forces on no-slip walls, with a two-cell
  (second-order) wall-normal derivative.
- **2DZP result:** within 0.03 % of CFL3D/FUN3D for C_f(0.97) on the 545×385 grid, 0.04 % for C_D
  (table in verification/README.md). The 0.65 % gap came from the simplified inflow, not from the
  wall-shear evaluation (< 0.1 %).
- Fine grids converge more slowly with the total-pressure inflow (2DZP 273×193: 361 iterations vs 167);
  the extra iterations come from a 10⁻⁶–10⁻⁷ phase, not from the inflow linearization. For R4.
- **2DB convergence** (353×161 needed 1457 iterations, 177×81 only 251): the residual that
  remains sits in the outer cells under the top symmetry plane above the bump, where the cells are
  10–100× thinner in x than in z (dx/dz = 0.008–0.1) while the lines run in z. The x coupling then
  rests on the Gauss–Seidel sweeps, and the adaptive sweep test (change between sweeps < 2 %)
  stops at ~30 sweeps while that mode is still unconverged: a clean 0.9917-per-iteration tail.
  Raising the cap `rans.sweeps` from 32 to 128 (new default): 397 iterations, 207 s instead of
  720 s, same C_f to 6 digits; 2DZP unchanged or faster (273×193: 341 iterations, 125 s, vs 361,
  145 s). A tighter `sweep_tolerance` (0.005) cuts iterations further (2DB 259, 2DZP 250) at the same
  wall time on CPU. The real fix for cells thin across the lines is R4 (Krylov on top of the line
  solves, or lines in both directions).
- **Limiter.** All TMR runs use `numerics.limiter: none` (unlimited κ-MUSCL, `numerics.muscl_kappa`
  = 1/3, as CFL3D). The van Albada limiter (default, kept for transonic cases) is active almost
  everywhere with its free-stream-relative regularization and clips smooth peaks: NACA 0012 II.6
  pressure drag +59 % (spurious entropy at the leading-edge suction peak); coarse-grid C_f on the
  bump and plate also improve without it.
- **2DB result** (705×321): C_f(0.75) within 0.1 % of CFL3D/FUN3D on the same grid; C_f(0.632)
  and C_f(0.868) converge ~0.45 % / ~0.55 % below the TMR fine-grid values, with and without the
  limiter. Open; candidates are SA terms that only act with a pressure gradient (S̃ limiting, f_t2)
  and the C_f definition on the curved wall.
- **2DCJ result** (`verification/sa_jet.py`, 81 920 cells): centreline u within 0.0002 a_ref of
  CFL3D on the same grid; plate C_D converges to ~5.71e-3, between CFL3D and FUN3D (which differ by
  1.8 %). Two `inflow_total` streams per block (`boundaries[].block`), the zero-thickness plate and
  the BVH wall distance near its trailing edge work as intended.
- **NACA 0012, α = 10°** (`verification/sa_naca0012.py`, family II, no point vortex): C_L within
  0.003 % and C_D within 0.4 % of CFL3D on the same grid (II.4, 229k cells); viscous drag 0.5–2 % below.
  The C-grid wake cut is a 1-to-1 self-interface; α enters as `flow.beta` because the TMR grids have
  z normal to the chord. Still to do: α = 0° and 15°, the point-vortex far field.

These three NASA TMR verification cases are the turbulence-model verification set. Each is
compared with the CFL3D/FUN3D SA results on the same grid family, using the grid-convergence plots
against h = 1/√N.

- **2DZP, zero-pressure-gradient flat plate**
  ([TMR page](https://tmbwg.github.io/turbmodels/flatplate.html), `cases/tmr/2DZP/`)
  - M = 0.2, Re = 5×10⁶ per unit length. Plate 0 ≤ x ≤ 2 behind a symmetry run-in.
  - Compare C_f at x = 0.97 (`cf_convergence.dat`) and plate drag C_D (`drag_convergence.dat`).
  - Also C_f(x) and the u⁺–y⁺ profile on the finest grid.
- **2DCJ, coflowing jet** (formerly "2D planar shear";
  [TMR page](https://tmbwg.github.io/turbmodels/shear.html), `cases/tmr/2DCJ/`)
  - A free jet from between two thin plates (one wall at y = 0.5, −10 < x < 0, centerline
    symmetry). Inner stream at M ≈ 0.5, outer stream at M ≈ 0.25, Re = 5×10⁴ per unit length.
  - It is a 3-block grid, so it also tests the multiblock interfaces. The free shear layer tests
    SA away from walls. The farfield ν̃ is set to at least 3ν_∞.
  - Wall distance must be computed to the true wall. This tests the BVH wall distance near the
    plate trailing edge.
  - Compare plate C_D and u at x = 2.71623, 29.2468 and 95.501 (`convergence.dat`), and u along
    y = 0 (`uvel_y_0.dat`).
- **2DB, bump-in-channel**
  ([TMR page](https://tmbwg.github.io/turbmodels/bump.html), `cases/tmr/2DB/`)
  - M = 0.2, Re = 3×10⁶ per unit length. Curved wall with a pressure gradient.
  - Compare C_f at x = 0.75 (`cf_convergence_sa.dat`), plus Cp and C_f along the bump.
- Next, outside the TMR verification set: the NACA 0012 at α = 0°, 10° and 15°.

### R4: acceleration

- FGMRES with the line Gauss–Seidel preconditioner. The outer residual is FP64; the Krylov
  vectors are FP32 with a small restart length, to fit 24 GB.
- Then a geometric, linear (correction-scheme) multigrid as the preconditioner (decision below).

**Decision: geometric linear multigrid, not AMG; FAS deferred** (revisited after the first
increment below).
- *Why multigrid at all.* With relax, the iteration count roughly doubles each time the grid is
  refined by 2 in each direction:

  | Case | Cells | Iterations |
  |---|---|---|
  | 2DZP | 13k → 52k → 209k | 246 → 339 → 622 |
  | 2DB | 14k → 56k → 225k | 245 → 386 → 649 |
  | 2DCJ | 20k → 82k | 264 → 413 |
  | NACA 0012 | II.5 → II.4 | 420 → 803 |

  JFNK grows as well (2DZP 79 → 89 → 126).
- *Cause.* The line solves remove the wall-normal stiffness. Smooth error along the other
  directions then moves only by pseudo-time convection and Gauss–Seidel coupling, which costs
  O(N^(1/d)) iterations. The 2DB duct mode, the 2DB top-plane tail and the GMRES(10) stagnation
  are the same weakness. On DPW grids (10× or more the TMR cell counts, 3D) that means thousands
  of iterations. Only a coarse-grid correction fixes this scaling. Lines in a second direction
  would help the local 2DB anisotropy, but not the growth with grid size.
- *Why geometric.* All grids coarsen by 2 cleanly after patch splitting. Minimum power-of-two
  levels of the split blocks:

  | Case | Levels |
  |---|---|
  | 2DZP | 1 (35×25) to 4 (273×193) |
  | 2DB | 3 to 5 |
  | 2DCJ | 3 to 6 |
  | NACA 0012 | 3 (II.7) to 7 (II.3) |
  | CRM L1 (22 blocks, e.g. 16×32×48) | 4 |

  These grids were built for CFL3D/OVERFLOW multigrid. One-cell-thick axes are not coarsened
  (semi-coarsening). A coarse level is just another structured multiblock grid (every other
  node), so the whole pipeline is reused: geometric connectivity, padded nodes, BCs, FP64 metrics,
  halos, and the `ImplicitSolver` assembly, line solves and ghost linearizations.
- *Why not AMG.*
  - It needs an assembled matrix. JFNK has none, and the line solver stores only the line
    blocks. A full first-order 7-point 5×5 FP32 Jacobian is ~700 B/cell, the whole R5 budget.
  - Its setup is repeated whenever the Jacobian changes.
  - Coupled block AMG on single-process multi-GPU Warp means an external library (AMGX) or a
    large new component.
  - Algebraic aggregation breaks bitwise partition independence. Geometric coarsening keeps it
    if the coarse partition is derived from the fine one.
- *Why linear rather than FAS.*
  - It plugs into the existing solvers: as the preconditioner of FGMRES/JFNK (flexible, so cycle
    variations are allowed), and in place of `relax()` in defect correction.
  - It is linear, so the R9 adjoint can transpose it (restriction ↔ prolongation, transposed line
    solves). FAS on the nonlinear residual has no clean transpose.
  - It needs no coarse-grid SA residual, the usual fragility of FAS RANS codes, and no
    second-order residual or wall distance per level.
  - FAS stays an option for start-up robustness only, if measurements call for it.

**Done (first increment, [numerics/krylov.py](../src/wmles_wrap/numerics/krylov.py)):**
`rans.linear_solver: fgmres` (default `relax` = the R1–R3 defect correction).
- Right-preconditioned flexible GMRES, one cycle of `krylov_restart` (10) vectors, stop at a
  relative drop `krylov_tolerance` (0.1). Preconditioner: `krylov_sweeps` (4; 0 = adaptive) line
  sweeps from zero on the approximate operator. Krylov vectors in the solve precision.
- `krylov_matvec: jfnk` (default): J z = V/Δτ z − (R(Q + εz) − R(Q))/ε with the full FP64
  residual; ε sets the largest relative change of a variable to `fd_epsilon` (1e-7). With SA the
  unknowns are **coupled (Q, ν̃)**: the perturbation includes ν̃, the product includes R_ν̃, and the
  preconditioner is block diagonal (mean-flow and SA line solves). `operator`: the product with the
  approximate operator (`k_apply`), which only accelerates the inner solve; SA stays segregated.
- Inner product weighted by (V/Δτ · ref)⁻², so a residual counts as the pseudo-time update it
  causes. Sums run along whole lines on the device (float64) and over lines on the host in
  parent-block order: every dot product, and the whole iteration, is **bitwise independent of the
  partitioning** (tested for both products, and for coupled SA).
- Stagnation guard: a cycle that reduces the linear residual by less than `krylov_stall` (0.99)
  takes the plain preconditioner step (one defect-correction step) instead.
- Tests ([tests/test_krylov.py](../tests/test_krylov.py)): FGMRES reaches 1e-9 on the operator
  system (true residual); the Jacobian-free product matches central differences of the residual to
  1e-6; partition independence; coupled SA on 2DZP 35×25.

**Findings:**
- Segregated SA cannot follow Newton-size mean-flow steps: mean-flow-only JFNK stalled on 2DZP at a
  2e-3 drop (ν̃ at 4e-3). Coupled, it converges.
- Outer iterations (relax → JFNK, same converged C_f/C_D to 6 digits): laminar plate (test grid)
  60 → 13; 2DZP SA 816 / 3 264 / 13 056 cells 526 / 245 / 246 → 79 / 89 / 126 (4 sweeps).
  On laminar 2DZP at Re = 5e6 relax reaches only 8.8e-7 in 600 iterations; JFNK converges in 142.
- **GMRES(10) stagnation on 2DB:** on 89×41 the linear drop is exactly 1.00 from a 4.5e-7 outer drop
  on (zero correction). Not a bug: 30 vectors converge in 78 iterations, 16 sweeps in 76, 20
  vectors in 90. The line preconditioner hardly couples cells across the lines (x along the top
  symmetry plane, the duct mode between the total-pressure inflow and the back pressure), the same
  weakness the R3 2DB notes found for relax. Hence the stagnation guard.
- **CPU wall time is not better yet.** Each Krylov vector costs one residual + SA residual and the
  preconditioner sweeps; JFNK needs ~8 vectors per outer iteration at CFL 10⁴. 2DZP 13 056 cells:
  26 s vs 19 s (relax); 2DB 177×81: 104–134 s vs 27 s (relax). FGMRES on the operator is break-even
  (2DZP 13 056: 19 s vs 19 s; 2DB 177×81: 37 s vs 27 s), and on 2DB 353×161 much worse: 1060
  iterations, 669 s vs 397, 207 s (4 fixed sweeps × 10 vectors is less inner work than relax's
  adaptive ≤ 128 sweeps, which this grid needs). JFNK on 353×161 not measured yet. Profile (2DZP 13 056, JFNK): 47 %
  preconditioner sweeps, 36 % residual evaluations, 8 % dot products and vector updates.

**CRM L1 start-up (wall flux; [cases/crm/DPW5_l1.yaml](../cases/crm/DPW5_l1.yaml),
[verification/crm_l1.py](../verification/crm_l1.py)).**
- *Symptom.* The impulsive start (M 0.85, SA, CFL 5) diverged at iteration 4. The same happened
  laminar, at M 0.5 and inviscid, while a uniform free stream with far field everywhere was
  preserved to round-off (metrics and all 78 interfaces correct).
- *Cause.* Wall/slip faces took the central average of the first cell and its mirror ghost. For
  a no-slip mirror that carries a momentum flux ρu(u·n) through the wall (slip: ρ(u·n)² n), which
  is zero only when u·n = 0 in the first cell. At the blunt trailing edge (root and tip) the start
  gives first cells moving away from the wall at ~0.5 a. The term pushes them further away: the
  base cells expanded to vacuum (u → 2.4 U∞), and the operator's wall-cell blocks turned
  indefinite (an eigenvalue of −1.4 V/Δτ on a line), so the line solves diverged.
- *Fix.* Wall/slip faces carry (0, p_w S, 0), with p_w from the reflecting-wall Riemann problem of
  the first cell: p + ρa u·n in compression, isentropic in expansion, C¹ at u·n = 0. `k_assemble`
  linearizes it exactly (`wall_jac`). No indefinite diagonal blocks remain anywhere on L1.
- *Safety net.* A non-finite linear correction is redone at a tenth of the CFL, which then caps
  the ramp and doubles back.
- *TMR.* Rerun on all grids: the finest-grid values are unchanged to the printed digits;
  coarse-grid changes are ≤ 0.1 % and shrink with refinement (verification/README.md).
- *Remaining start-up limit.* At CFL ≈ 1500 the forming shock (upper wing surface) makes the
  near-Newton step overshoot. With `cfl_max` 200: 300 iterations, no retries, a 1.6e-5 drop,
  then a limiter plateau. C_L 0.569, C_D 0.0345 at α = 2.5° (unconverged, coarsest grid, no C_L
  driver). Good enough to develop M2–M5 on; deep convergence is R5.

**GPU preparation (before M4).** The implicit solver has only run on the CPU build.
- *Done: no full-field host copies in the solver loop*
  ([numerics/reductions.py](../src/wmles_wrap/numerics/reductions.py)). The adaptive sweep test, the
  mean-flow and SA residual norms and the Krylov ν̃ scale copied whole fields to the host every sweep
  or iteration. Maxima are now reduced on the device; sums run along lines on the device and over
  lines on the host in parent-block order, so the residual norms are also bitwise
  partition-independent now. A test checks that an iteration reads back at most m + 1 values per
  line. 2DZP iteration counts, C_f and C_D are unchanged.
- *Done: [verification/gpu_check.py](../verification/gpu_check.py)*, run on one GPU: converged 2DZP
  against the CPU; repeatability and 1 vs 4 partitions bit for bit (the CPU build runs kernels
  serially and cannot show data races); timings of each piece of an outer iteration and of the
  multigrid levels; line sweeps with FP64 vs FP32 inputs; device memory per cell.
- *Memory, measured on the CPU* (allocated arrays, one 393k-cell block, SA): FP64 residual 1205
  B/cell with relax, 1945 with JFNK (m = 10), 2087 with JFNK and the multigrid levels; FP32 residual
  908 / 1591 / 1713. This is up to 3× the ~700 B/cell assumed in R5.
- *First GPU run: g5, A10G, Warp 1.19* ([results/gpu_check_cuda0.json](../verification/results/gpu_check_cuda0.json);
  timings on a 128³ box, 2.1 M cells, SA, FP64 residual / FP32 solve, lines of 128 cells).
  - *Correct.* 2DZP levels 3, 2, 1 converge on the device. With relax the C_f and C_D are those of the
    CPU to 1e-12, with the same iteration counts. With FGMRES they agree to 1e-9 to 4e-8 (±3
    iterations, i.e. at the convergence tolerance).
  - *Races.* None: relax, FGMRES and the coarse operators are bitwise repeatable and identical for
    1 and 4 partitions on the device.
  - *Outer iteration.* relax (4 sweeps) takes 247 ms (118 ns/cell); FGMRES takes 300 ms at 1 Krylov
    vector. Pieces (ms): mean-flow residual 32, SA residual 19, mean-flow assembly 28, SA assembly 25,
    mean-flow sweep 11.6, **SA sweep 24.9**, JFNK product 48, Krylov preconditioner 147, 11 dot
    products 5.2. Four SA sweeps (100 ms) are 40 % of a relax iteration and 2/3 of the
    preconditioner. Cause: `sa.k_line` re-evaluates the off-line `face_coefs` from FP64 W, ν̃ and
    xc in the residual precision on every sweep, while the mean-flow `k_line` converts its inputs
    to FP32 first (`to_s5`). FP64 runs at 1/64 rate on the A10G, which shows in the residual: FP64
    32 ms vs FP32 3.3 ms.
  - *Decided: no FP32 copies of W and metrics for the mean-flow sweeps.* A sweep with FP64 inputs
    takes 1.06× as long as one with FP32 inputs, which is not worth the memory.
  - *Multigrid depth: no cap needed for time.* Sweep time per level (ms): L0 11.8, L1 3.0, L2 1.7,
    L3 0.93. Per cell, the coarse levels are poor (5.6 / 12 / 51 / 228 ns): with one thread per line,
    below L1 a sweep costs ∝ line length, not cell count. The time per sweep still halves on every
    level, so the coarsest level should be as deep as possible: 20 sweeps on L3 cost 19 ms, about
    1.6 fine sweeps. Estimate for a V(2,2) with 4 levels: about 50 ms on L0 plus about 40 ms on
    L1–L3. Restricting the state and assembling all coarse levels costs 4.8 ms (17 % of the fine
    assembly).
  - *Memory on the device:* 1826 B/cell with JFNK and 1947 with JFNK plus multigrid (the Krylov
    workspace is 719 of these). That is about 12 M cells per A10G and 24 M per L40S.
  - *Small 2D cases do not fit a GPU.* On 2DZP L1 (52 k cells; 136 lines per colour, one thread per
    line) the A10G is only 1.7× faster than the CPU build (0.65 s per iteration). Measure M5 by
    iteration count on the CPU, and time it on the GPU only with 3D grids.

**Next:**
- **Done: SA sweep in the solve precision.** `sa.k_line` now converts W, ν̃ and S to the solve
  precision and calls `face_coefs_s` (the centroid difference x_j − x_i is still taken in FP64,
  then converted: near-wall spacings of 1e-7 would lose all digits in FP32). No memory added.
  2DZP levels 3 and 2 (CPU): relax has the same iteration counts (244, 246) and C_f, C_D to 6
  digits; FGMRES has 91 and 124 iterations (was 90 and 126). A10G (`gpu_check.py --skip correct`,
  still race-free and partition-independent): SA sweep 24.9 → 2.7 ms, a relax iteration
  247 → 158 ms, an FGMRES iteration 300 → 211 ms, the Krylov preconditioner 147 → 57 ms.
  - A relax iteration now splits about evenly: FP64 residuals 51 ms (mean flow 32, SA 19),
    assemblies 53 ms (mean flow 28, SA 25), line sweeps 56 ms (mean flow 4 × 11.4, SA 4 × 2.7).
    Per Krylov vector, the JFNK product (48 ms, FP64 residual) is now close to the preconditioner
    (57 ms).
- **Done: SA assembly face coefficients in the solve precision.** The 25 ms SA assembly cost as
  much as the 5×5 mean-flow assembly. `sa.k_assemble` now calls `face_coefs_s` as `k_line` does:
  the blocks are stored in FP32 anyway, and the diagonal still sums them in FP64 together with the
  time term, the boundary factors and the source derivative. The source derivative stays in FP64:
  it is a one-sided difference with h = 1e-6 relative. 2DZP levels 3 and 2 (CPU): relax 245 and
  246 iterations (was 244, 246); FGMRES 91 and 128 (was 91, 124); C_f and C_D unchanged to 6
  digits. A10G (still race-free and partition-independent): SA assembly 25.1 → 11.8 ms, a relax
  iteration 158 → 145 ms, an FGMRES iteration 211 → 198 ms.
  - Together with the sweep: relax 247 → 145 ms (1.7×), FGMRES 300 → 198 ms (1.5×). A relax
    iteration is now FP64 residuals 51 ms (36 %), assemblies 40 ms (mean flow 28, SA 12) and line
    sweeps 56 ms (mean flow 45, SA 11). SA is a quarter of the iteration (residual 19, assembly
    12, sweeps 11).
  - What is left is mostly not precision. The FP64 residual is the defect-correction design. The
    mean-flow assembly and sweeps take only 1.1× as long with FP64 inputs as with FP32 inputs:
    they are 5×5 block work.
- Run `gpu_check.py` on a g6e (L40S).
- **Geometric linear multigrid preconditioner** (the decision above). It gives the coupling across
  the lines that both relax and FGMRES lack on 2DB.
  - **M1. Coarse grids (done, [grid/coarsen.py](../src/wmles_wrap/grid/coarsen.py)).**
    - `rans.multigrid: {levels, min_cells}`. A coarse level keeps every other node of each split
      parent block along the axes it halves.
    - An axis is halved when its cell count is even and the half keeps
      max(`min_cells`, ghost layers) cells. One-cell-thick axes are never halved. The decision
      depends only on the count, so blocks that share a face halve its tangential axes alike,
      and the coarse interfaces are found geometrically like the fine ones.
    - This is per-block semi-coarsening, not a global level count. Coarsening stops when a level
      would remove less than a third of the cells.
    - `Solver(cfg, coarse_of=finer)` builds a level through setup steps 2–7 from the coarsened
      grid, with no turbulence model. `Solver.coarse_levels()` builds the hierarchy on first use.
    - With `levels > 0` the `split_blocks` cuts are multiples of the accumulated factor
      (`align`). The unaligned split is unchanged. Coarse sub-blocks are then the fine ones with
      halved ranges, on the same devices, and they keep the fine line axes, so lines stay whole.
    - Verified ([tests/test_multigrid.py](../tests/test_multigrid.py)):
      - The first coarse level of 2DZP 69×49 equals the 35×25 TMR file bit for bit (nodes,
        interfaces, labels, volumes), and its 25 implicit iterations reproduce those of a solver
        read from that file.
      - Coarse-level residuals of a non-uniform state are bitwise equal for 1 and 4 partitions.
      - CRM L1 (22 blocks after patch splitting, general 1-to-1 orientations): 638 976 / 79 872 /
        9 984 / 1 248 / 288 cells. All 78 interfaces match on every level, volumes are positive,
        and level 1 is within 0.3 % of the fine volume.
  - **M2. Transfers (done, [numerics/multigrid.py](../src/wmles_wrap/numerics/multigrid.py),
    `Transfer(fine, coarse)`).**
    - `restrict` sums the child values in a fixed order (R is volume-integrated); `prolong_add`
      adds the parent value to every child (piecewise-constant injection, the transpose of the
      restriction). Both act on the interiors of padded vec5 arrays in the solve precision; the
      caller exchanges ghosts. Bi/trilinear prolongation is not implemented.
    - `restrict_state` volume-weights U and μ_t with the fine volumes (positivity is kept), then
      the coarse integrator fills U → W and the BC and halo ghosts.
    - Coarse levels have no turbulence model, so their μ_t ghosts follow what the fine operator
      sees: 0 beyond walls, the first cell beyond other physical boundaries, the donor cell across
      interfaces.
    - Verified ([tests/test_multigrid.py](../tests/test_multigrid.py)): restriction against block
      sums, totals and ⟨r, P e⟩ = ⟨Pᵀ r, e⟩ (two curvilinear blocks, periodic, full and
      semi-coarsening); volume-weighted state and ghosts; the operator assembled on every coarse
      level and a restricted FP32 vector are bitwise equal for 1 and 4 partitions.
  - **M3. Coarse operators (done, `Multigrid` in
    [numerics/multigrid.py](../src/wmles_wrap/numerics/multigrid.py)).**
    - `Multigrid(fine_implicit_solver)` holds one `ImplicitSolver` per level and the transfers.
      `assemble(cfl)` restricts the state level by level and rediscretizes each level with the
      existing `k_assemble` (`ImplicitSolver.assemble_operator`) at the same CFL; V/Δτ comes from
      the coarse spectral radius. Rediscretizing gets the viscous scaling right, which plain
      agglomeration under-scales. The coarse right-hand sides are left for the cycle.
    - Not yet called by `iterate()`: M4 adds the option that uses it, once per outer iteration
      (and again with each CFL back-off).
    - Coarse levels have no Krylov workspace, and the integrator allocates its residual and
      time-step arrays on them only if a residual is evaluated (43 B per fine cell saved on L1,
      FP64).
    - Verified: with a fine state constant over the coarse cells, the coarse operator of 2DZP 69×49
      equals that of a solver on the 35×25 file; line relaxation solves every level's operator for
      the restricted residual on an SA plate (3 levels) and on CRM L1 (4 levels, CFL 5 and 200, to
      the FP32 floor in 160 sweeps), so no indefinite coarse blocks appeared. Coarse assembly costs
      ~20 % of the fine assembly on L1 (CPU).
    - For M4: at high CFL a few sweeps do not reduce the linear residual (plate, CFL 1000, coarsest
      level: 1.5 × |rhs| after 10 sweeps, 0.19 after 40), so the sweep counts and the coarsest
      level need tuning.
    - Memory: the coarse levels take 237 B per fine cell on CRM L1 (FP64 residual; 201 B FP32), not
      the 60–80 B assumed in R5. L1's blocks are small, so ghost layers dominate the padded coarse
      arrays; with large blocks it tends to ~100 B (1/7 of ~680 B per cell, of which the line
      solver's D, L, U and Thomas G are 400 B). Unpadded line blocks are the obvious saving.
  - **M4. Cycle (done, `Multigrid.cycle` in
    [numerics/multigrid.py](../src/wmles_wrap/numerics/multigrid.py)).**
    - `rans.multigrid.pre_sweeps` (ν₁, 2) fine line sweeps, then the linear residual rhs − A dq
      (`k_linres`, which shares `apply_at` with `k_apply`, written into the lines' Thomas
      scratch `Y`, so no storage is added), restricted to the next level's rhs. The coarse
      correction starts from zero and is recursive (once for `cycle: V`, twice for `W`); it is
      prolonged and added, with a halo exchange, then `post_sweeps` (ν₂, 2) sweeps. The coarsest
      level takes `coarse_sweeps` (20). Fixed sweep counts and sub-block-local transfers make it a
      fixed linear operator, bitwise partition-independent (tested for V and W, 1 vs 4 partitions).
    - Options: `rans.linear_solver: multigrid` (`rans.multigrid.cycles` cycles from zero in place
      of `relax()`; SA stays segregated with its line solves) and `rans.preconditioner: multigrid`
      with `fgmres` (one cycle per Krylov vector for the mean flow, ν̃ line sweeps: block diagonal).
      Both need `multigrid.levels` ≥ 1. `ImplicitSolver.assemble` reassembles the coarse operators
      with every fine assembly, so also at each CFL back-off.
    - **Coarse pseudo-time term = Galerkin.** The coarse V/dτ is the sum of the children's
      (P^T (V/dτ) P of a mass term), not the coarse cell's own, which is about half of it (faces
      4×, volume 8×). With the coarse cell's own value the coarse correction overshoots smooth
      errors by up to 2× where V/dτ dominates, and the cycle stagnates: two-block box, CFL 10, 6.6e-3
      after 4 V(2,2) cycles; with the sum, 1.2e-5. The fluxes stay rediscretized.
    - Two-block box (10 240 / 1280 / 160 / 40 cells), linear residual after 4 V(2,2) cycles: CFL 10
      1.2e-5, CFL 1e3 8.0e-3, CFL 1e5 1.0e-2, about 3× per cycle at high CFL. Line relaxation alone
      stalls at high CFL (0.37 after 8 sweeps, 0.53 after 16 at CFL 1e3).
    - On the laminar box, defect correction converges slowly whatever the linear solver: relax and the
      multigrid solver both reach ~5e-4 in 300 iterations. FGMRES with the line preconditioner
      reaches 2e-4 in 400; with the multigrid preconditioner it converges to 1e-6 in 252 iterations.
      The cycle couples the cells across the lines.
    - **2DZP SA (CPU), iterations at levels 3 / 2 / 1 (3264 / 13 056 / 52 224 cells), 5 levels
      requested:**

      | Linear solver | L3 | L2 | L1 | L1 time |
      |---|---|---|---|---|
      | relax (adaptive, ≤ 128 sweeps) | 244 | 246 | 339 | 370 s |
      | multigrid, 1 V(2,2) per iteration | 249 | 244 | 263 | 54 s |
      | FGMRES + lines | 90 | 126 | 213 | 624 s |
      | FGMRES + multigrid | 75 | 99 | 148 | 152 s |

      All give the same C_f and C_D. The multigrid solver's count is nearly grid-independent (1.08×
      from L2 to L1) and it is the fastest on L1 (6.9× relax). FGMRES + multigrid grows 1.3× and 1.5×
      per refinement (lines: 1.4×, 1.7×).
    - CRM L1 (22 blocks, 638 976 / 79 872 / 9984 / 1248 cells, `cfl_max` 200, CPU): the multigrid
      solver reaches a 2.7e-5 drop in 60 iterations (177 s) with no CFL retries; relax took 300
      iterations to 1.6e-5 (R4, "CRM L1 start-up"). C_L 0.568, C_D 0.0349 at iteration 60.
    - `gpu_check.py` now also times a cycle and the outer iterations with the multigrid solver and
      with FGMRES + multigrid, and checks the multigrid solver for races.
  - **M5. Measurements.**
    - Iterations and CPU time vs grid level on 2DZP, 2DB and NACA 0012, for relax, JFNK + lines
      and JFNK + MG.
    - Target: close to grid-independent iteration counts (≤ ~1.3× per refinement), and no GMRES(10)
      stagnation on 2DB 89×41.
    - Then GPU timing, where the coarse levels are small and the depth may need a cap.
  - **Tests.**
    - Transfer conservation and the adjointness ⟨r, P e⟩ = ⟨Pᵀ r, e⟩.
    - A coarsened 2DZP 69×49 equals the 35×25 file.
    - Bitwise partition independence of the V-cycle and of a JFNK + MG run.
    - The same converged C_f/C_D as relax.
- **Done: line sweeps factored once and run concurrently over sub-blocks** (CRM L2 profile).
  - *Profile* (A10G, CRM L2, 2.156 M cells, `DPW5_l1.yaml` settings: relax, zebra, adaptive
    sweeps; 100 iterations in 231.5 s). Mean-flow `k_line` 54.3 % of the GPU time (56 584 calls,
    2.2 ms each), SA `k_line` 35.0 % (88 044 calls, 0.92 ms each): about 13 mean-flow and 20 SA
    sweeps per iteration over 22 sub-blocks and 2 colours. nvidia-smi showed SM ~100 % (a kernel
    is running, not occupancy), memory ~10 %, ~100 W.
  - *Cause: latency, not arithmetic.* One launch is one sub-block and one colour: a few hundred
    lines (L1: 256–1024 lines of 48 cells per sub-block), i.e. threads, against ~123 k resident
    threads on the A10G. Each thread walks its line serially, and every cell paid a 5×5 block
    inverse and the matrix-free off-line products; the scalar SA sweep took almost half the time
    of the 5×5 one. In a zebra launch, every other thread of a warp returned at once.
  - *Changes:*
    - `k_factor` (mean flow and SA) does the forward elimination once per assembled system and
      stores the inverted pivots `Dinv` (SA: the pivots `Pv`) and G. `k_line` only substitutes.
      `relax` factors when `factored` is False; `assemble_operator` and the multigrid
      `galerkin_dts` (which rewrites the coarse D) reset it.
    - SA: `k_assemble` stores the six off-line coefficients of each cell (`C`, computed there
      already), so the SA `k_line` no longer evaluates `face_coefs_s`.
    - Zebra launches cover only the lines of the colour (t2 = 2 h + parity), so warps are full.
    - The sub-blocks of one GPU run concurrently on CUDA streams
      ([parallel/streams.py](../src/wmles_wrap/parallel/streams.py), `rans.line_streams`, default
      8; 1 = one after the other). The streams wait for the device's current stream, and it waits
      for them before the halo exchange.
  - *Results unchanged.* On CPU, every run of the TMR 2DZP plate with SA (1 and 3 partitions,
    25 iterations: zebra, line-Jacobi, FGMRES on the operator, multigrid solver) is bitwise
    identical to before. JFNK differs by ~1e-8 (U, ν̃) after 25 iterations: between Krylov
    products the state stays perturbed (relative ~`fd_epsilon`), and the old SA sweep recomputed
    its off-line coefficients from that state. Now they come from the assembly, so the SA
    preconditioner is a fixed operator. Tests: a line-Jacobi sweep from zero, and the first zebra
    colour, solve their tridiagonal systems exactly (mean flow and SA, 1 and 3 partitions; a broken
    colour mapping fails it). `gpu_check.py` also compares 4 sub-blocks on streams with sequential
    launches bit for bit, and times the factorizations.
  - *Memory:* +128 B/cell in FP32 (`Dinv` 100, SA `C` 24, `Pv` 4).
  - *A10G rerun* ([results/gpu_check_cuda0.json](../verification/results/gpu_check_cuda0.json),
    [results/profile.out](../verification/results/profile.out)). Still race-free: relax, FGMRES and
    the multigrid solver are bitwise repeatable, identical for 1 and 4 partitions, and identical on
    streams and in sequence.
    - 128³ box (ms, before → after): mean-flow sweep 11.4 → 6.5, SA sweep 2.7 → 1.1, plus the
      factorizations once per assembly (4.7 mean flow, 0.2 SA). Relax iteration 145 → 121, FGMRES
      198 → 174, Krylov preconditioner 57 → 28, multigrid L0 sweep 11.4 → 5.9. The V(2,2) cycle
      with 20 coarse sweeps takes 54 ms, and an outer iteration takes 158 ms with the multigrid
      solver and 212 ms with FGMRES + multigrid. Device memory with JFNK is 1966 B/cell (+140), and
      2105 with JFNK + multigrid.
    - CRM L2, 100 iterations: the call counts are unchanged (56 584 mean-flow and 88 044 SA
      `k_line` calls), so the iteration path is the same. SA `k_line` went from 0.92 to 0.23 ms per
      launch, but the mean-flow `k_line` only went from 2.2 to 2.0 ms and is now 72 % of the summed
      kernel time (161 s, was ~229 s). **100 iterations now take 55.0 s (was 231.5 s): 4.2×.**
      Most of that gain is concurrency: the summed kernel time is 2.9× the wall time, so on
      average about three sub-block kernels run at once.
    - *Reading:* one zebra launch takes about the same time on every sub-block (1.7–2.6 ms, while
      the assembly varies 3×), and on the box an 8192-line colour of 128 cells takes ~3.2 ms. So a
      launch is the serial latency of one line, ~25 µs per cell, and does not depend on the number
      of lines. Removing the block inverse from the sweep (now in `k_factor`) barely changed this
      latency, so the cost per cell was the four matrix-free off-line products (`visc_K` +
      `off_vec`), which the line's thread evaluated one after the other.
    - Other costs per iteration: 7.9 k kernel launches, two thirds of them halo `copy_direct`
      (~2.6 µs each on the GPU; one launch per donor–receiver pair). Their host cost will matter
      once the sweeps are short. Wall distance takes 4.4 s once at setup (`k_select`, up to 0.48 s
      per block).
- **Done: off-line right-hand side out of the serial line solve** (instead of storing the off-line
  blocks, which would have cost 4 × 100 B/cell in FP32). The off-line products only read `dq_in`,
  not the line's own solution. `k_offrhs` computes Y = rhs − Σ off-line products with one thread
  per cell of the colour, coalesced along k. `k_line` then only substitutes (Lo, Dinv, G), and Y
  holds its forward result as before. The two kernels form one chain on the sub-block's stream
  (`launch_concurrent` takes lists). No memory is added, and the results are bitwise identical:
  same operations in the same order (CPU: 2DZP plate, zebra 1 and 3 partitions, line-Jacobi,
  FGMRES on the operator, multigrid solver, and Couette with the line axis j).
  - *A10G rerun* ([results/gpu_check_cuda0.json](../verification/results/gpu_check_cuda0.json),
    `--skip correct`; 128³ box). Still race-free and partition-independent; pieces this change does
    not touch moved by about 1 % or less.

    | ms | before | after | gain |
    |---|---|---|---|
    | mean-flow sweep, L0 | 6.47 | 5.61 | 1.15× |
    | sweep, L1 / L2 / L3 | 2.71 / 1.46 / 0.64 | 1.20 / 0.55 / 0.36 | 2.3 / 2.7 / 1.8× |
    | V(2,2) cycle, 20 coarse sweeps | 54.1 | 34.0 | 1.59× |
    | outer iteration, relax / FGMRES | 121.0 / 174.1 | 118.5 / 171.7 | 1.02 / 1.01× |
    | outer iteration, multigrid / FGMRES + multigrid | 157.7 / 211.9 | 137.1 / 191.3 | 1.15 / 1.11× |

    - The expected ~2× holds on the coarse levels only. Before, one colour took 20–23 µs per cell of
      line length on every level (serial latency). Now it takes 9–11 µs on L1–L3, while L0 (1 M cells
      per colour) is limited by the cell throughput. Estimated traffic is ~740 B/cell per sweep, about
      half of the L0 sweep time at 600 GB/s, so at most ~2× is left there.
    - A relax iteration (4 sweeps) is now residuals and norms 53 ms, assemblies and factorizations
      44 ms, sweeps 27 ms (timed apart; they add up to 5 % more than the iteration). These
      iterations start from the free stream at low CFL, so they are a lower bound for production.
    - **The mean-flow assembly is the next target.** It takes 27.8 ms, and 25.3 ms with FP32 inputs,
      against 3.3 ms for the whole FP32 mean-flow residual: the cost is not FP64. Candidates: the
      |A_Roe| blocks, built column by column for 8 blocks per cell, and the size of the unrolled
      kernel (the boundary branches are repeated for the 6 faces). `gpu_check.py` now times the
      assembly with Rusanov dissipation too, to tell them apart.
    - A multigrid iteration costs 1.16× a relax iteration with 4 sweeps, so on the box it is cheaper
      once relax needs more than ~7 mean-flow sweeps (CRM L2 takes ~13).
    - Memory was 1974 B/cell with JFNK and 2113 with multigrid (+8): the SA-RC field `fr1` was
      allocated in full without RC. Fixed after this run (bitwise identical results).
  - *To do:* the L2 profile on the A10G (wall time of the 100 iterations, against 55.0 s before this
    change; [results/profile.out](../verification/results/profile.out) predates it). L2 has a few
    hundred lines per launch, like the coarse levels of the box, so ~2× on its mean-flow `k_line` is
    plausible. If the halo launches then dominate, fuse each device's `copy_direct` pairs into one
    launch. Also rerun `gpu_check.py` for the new timings (`k_offrhs` and `k_line` apart on every
    level, Rusanov assembly), and once its `correct` section, skipped since the sweep changes.
- Switch from relax to JFNK at a residual drop (relax is cheap and robust early; JFNK pays off
  in the final phase) and an ε/forcing-term (Eisenstat–Walker) study.
- Krylov memory at m = 10 is 21 FP32 vec5 arrays (420 B/cell, 504 coupled): over the R5 budget of
  ~700 B/cell, so production needs m ≈ 5 or FP16 storage.

### R5: production steady RANS on the transonic NASA CRM

- **First configuration: DPW-5 wing-body.**
  - Conditions: M = 0.85, Re = 5×10⁶ based on c_ref = 7.005 m (275.8 in), T = 310.93 K (100 °F).
  - Target C_L = 0.50.
  - Grids: the DPW-5 common multiblock structured family (tiny to ultra-fine, about 0.6 M to
    about 150 M cells).
- **Second configuration: DPW-6 wing-body** with the measured aeroelastic wing shape at each α.
  The flight shape comes from the R8 step-1 tool, from the supplied DPW-6 grids, or from the R8
  static aeroelastic coupling (DPW-8/AEPW-4).
  - α sweep up to buffet onset.
  - This is the bridge to R6/R7 and to the Phase 4 buffet work in [plan.md](plan.md).
- **Reference data:**
  - SA results from CFL3D, FUN3D and OVERFLOW in the DPW-5/6 summary papers.
  - NASA NTF and Ames 11-ft experiments.
- **Comparisons:**
  - C_L, C_D and C_M.
  - Grid convergence of C_D (in counts) against 1/N^(2/3).
  - Cp at the wing stations.
  - Size of the side-of-body separation.
- **Features the CRM needs beyond R0–R4:**
  - Partial-face interfaces, handled by the block splitting in R0.
  - Degenerate (collapsed) faces and edges at the wing tip and at the fuselage nose and tail. This
    needs zero-area-face guards in the metrics, gradients and line solver.
  - A symmetry-plane BC: the existing `slip` BC with mirror ghosts, checked on this geometry.
  - Done (found on L1 in R4): the impermeable-wall flux on wall/slip faces and the CFL back-off
    after a non-finite linear correction (R4, "CRM L1 start-up"). L1 has no zero-area faces; its
    worst cells are the warped ones at the blunt trailing edge (root and tip).
  - Deep convergence: the van Albada limiter plateaus near a 1e-5 drop at the shock (limiter
    freezing or a smoother limiter), and the transonic CFL ramp (`cfl_max` 200 on L1).
  - A C_L driver that adjusts α to reach the target C_L.
  - Done: stopping on forces and moments (`rans.force_convergence`, `post/convergence.py`). Each
    criterion is a force-monitor column, a tolerance and a window in iterations; it holds when the
    half-range (max − min)/2 over the window is ≤ the tolerance (optionally relative to the mean
    |value|), Flow360's definition. The run stops when all criteria hold at the same sample or on
    the residual drop. NACA 0012 II.7: 156 instead of 356 iterations for C_L 1e-5 / C_D 1e-6; the
    3DSSD runs stop on C_D near a 3e-6 residual drop.
  - Done: the SA variants DPW uses, `rans.turbulence: sa-rc | sa-qcr2000 | sa-rc-qcr2000` (TMR
    definitions). RC: f_r1 multiplies the production, c_b1 (f_r1 − f_t2) S̃ ν̃, with the steady
    DS_ij/Dt = u·∇S_ij from Green-Gauss on the cell gradients (no difference across physical
    boundaries), a cell field refreshed by every SA residual evaluation (so JFNK differences it);
    negative-SA branch unchanged. QCR2000 (C_cr1 = 0.3): in the turbulent stress of the mean-flow
    viscous flux, energy work term included; not in the approximate implicit operator. Validation
    (verification/README.md): NACA 0012 SA-RC at α = 0/10/15° on family II.4 (C_D within 0.4 % of
    CFL3D, SA → SA-RC changes match CFL3D's); 3DSSD SA-QCR2000 on 241×41×41 (centreline u within
    1 %, C_D within 0.2 % of FUN3D on 481×81×81; corner vortices and diagonal profile as FUN3D and
    the experiment). Open: the 481 duct on the GPU; C_f near the duct-wall centre.
  - The Roe implicit operator (`jacobian: auto` with `roe_muscl`) diverges in the M = 3.9 duct
    start-up even at CFL 2; `jacobian: rusanov` is robust there. To be understood before supersonic
    or strongly transonic production runs.
  - Force and moment breakdown by component (wing, fuselage).
- **Memory:** the estimate below (about 700 B/cell, about 30 M cells per A10G and 60 M per L40S) is
  too low: the R4 code measures ~1950 B/cell on the A10G (~2100 on the CPU) with JFNK and
  multigrid (R4, "GPU preparation"), about 12 M cells per A10G and 24 M per L40S, unless it is
  reduced first.
  - FP64 Q, R, W and gradients: about 260 B.
  - FP32 L/D/U line blocks: 300 B.
  - δQ, RHS, metrics and SA: about 150 B.
  - Multigrid coarse levels (R4): in 3D about +1/7 of the line blocks (with the Thomas G), U, W,
    metrics and δQ/RHS, roughly 100 B with large blocks; more with small blocks (237 B on CRM L1,
    see R4 M3).
  - One L40S holds the DPW fine grid; 8×L40S hold the extra-fine and ultra-fine grids.
- **Grids:** downloaded by the user from the DPW site into `cases/crm/` (git-ignored).

### R6: dual-time stepping (URANS)

`solver.mode: urans` with a physical step `run.dt` (required) and a `rans.dual_time` block. The time
loop is the LES one (`Solver.advance`), so statistics, `forces.dat`, output and restart are shared.

**Formulation (done, `ImplicitSolver.step`)**
- Each step solves R*(Q) = R(Q, tⁿ⁺¹) − V [c₀ (Q − Qⁿ) − c₁ (Qⁿ − Qⁿ⁻¹)] = 0 from Q = Qⁿ, with
  c₀ = (1+2ω)/((1+ω)Δt), c₁ = ω²/((1+ω)Δt), ω = Δt/Δt_prev (BDF2 with variable steps: 3/2 and 1/2 at
  ω = 1); BDF1 for the first step. The same for ν̃. The increment form avoids the cancellation in
  3Qⁿ⁺¹ − 4Qⁿ + Qⁿ⁻¹.
- The residual kernels subtract the time derivative, so norms, right-hand sides and JFNK differences
  contain it, and the residual stays a pure function (adjoint rule 1). The operators store
  V/Δτ + c₀V as the mass term, so the Krylov weights and the multigrid Galerkin sum need no special case.
- The physical term is fully implicit. The limit of Δτ relative to Δt planned here is not needed; it
  belongs to schemes that treat that term explicitly.
- Memory: Qⁿ reuses the RK3 array, which the implicit modes allocate and did not use; Qⁿ⁻¹, ν̃ⁿ and ν̃ⁿ⁻¹
  add 56 B/cell.
- Restart files carry Qⁿ⁻¹, ν̃ⁿ⁻¹ and the last Δt (resumed runs are bitwise equal, also with another
  partitioning). A steady RANS restart has none: the run starts at step 0, t = 0 with BDF1.
- `les` and `rans` runs are bitwise unchanged.

**Subiterations**
- A step ends when both residuals have dropped by `tolerance` (1e-3) after at least 3 subiterations, or
  are below `absolute_tolerance` (1e-8, above the ~2e-10 round-off floor of FP64), or at
  `max_subiterations` (20). `run()` warns when steps end at the limit; `subiterations.dat` has every step.
- **The pseudo-time CFL must be large** (`dual_time.cfl_start` 1e4, used instead of `rans.cfl_start`).
  Δt is itself a local CFL of ~1e5 in y⁺ ≈ 1 cells, so with a CFL of 100 the pseudo-time term dominates the
  diagonal and the subiterations stall: NACA 0012 II.7, SA, Δt = 0.05 during the start-up from the free
  stream: not converged in 30 subiterations at CFL 100, 5 at 1e4 (FGMRES(10)).
- **FGMRES is the solver to use.** The line relaxation converges on the laminar cylinder (6.7
  subiterations against 3.0, 0.32 against 0.23 s/step on 128×80), but does not reach 1e-3 in 30
  subiterations at any CFL on that SA case.
- On the transonic NACA 0012 (M = 0.775, II.6, Δt = 0.05 c/U) GMRES(10) reduces the linear residual only to
  ~0.65 of its value per cycle and needs 35 subiterations; GMRES(20) 13 (7.2 s/step, the cheapest) and the
  multigrid preconditioner with m = 20 12 (9.5 s/step). C_L agrees to 6 digits between all of them.
  On these small 2D grids multigrid does not pay off; to be repeated in 3D on the GPU.

**Verification** (verification/README.md)
- Temporal order on the isentropic vortex against SSP-RK3 on the same grid: 0.97 (BDF1), 2.00 (BDF2).
- Unsteady SA MMS: second order in Δt for all variables, ν̃ included.
- Cylinder at Re = 100, 256×160: St 0.1632 (about 0.164 extrapolated in grid and Δt), C_D 1.356, C_L amplitude 0.328.
- 2DZP and NACA 0012 II.7 with large steps from the free stream reach the steady RANS forces to 1e-8.

**Open**
- URANS-SA OAT15A buffet onset and frequency (links to Phase 4): set up on the ONERA "Rizzi" grids, levels
  1-3 (15 872, 34 816, 63 488 cells; `cases/oat15a/case.yaml`, `verification/oat15a.py`).
  - Steady RANS-SA: C_D at α = 1.36° 0.01642, 0.01489, 0.01415 on levels 1–3; the residual drops by ~1e-9 up
    to 2.5° on every grid (3.0° on levels 1 and 3) and stalls above, which is no proof of buffet (local time
    steps).
  - URANS: Δt = 0.05 c/U takes 4 subiterations on level 1 (2.5 s/step on one CPU core). Levels 2 and 3 take 20 to
    60 h per case on the Mac, so the runs go to the GPU node (`verification/oat15a_gpu.sh`; its `check`
    compares a URANS step on the GPU and on the CPU first). Small 2D cases use a GPU poorly (R4), so the time per step
    decides whether it pays off.
- The exploratory NACA 0012 run (`verification/naca0012_buffet.py`, II.6, M = 0.775, Re = 1e7, Δt = 0.05) does
  not buffet at α = 4, 5 or 6°: the C_L range per 5 c/U falls from 4e-4–7e-3 to below 1e-5 by t ≈ 40, where the
  runs were stopped. The grid has no refinement at the shock, so this says nothing about the onset.
- SA-RC uses the steady DS/Dt = u·∇S (logged as a warning); ∂S/∂t would need two more stored tensors.
- An initial guess extrapolated in time, adaptive Δt, point probes, and time averages on resolved walls
  (`wall{b}_{face}` in `stats.npz` exists for wall-modeled faces only).
- GPU timing and a CPU/GPU comparison of a physical step (`gpu_check.py`).

### R7: DDES

- SA-DDES (Spalart et al. 2006), with an IDDES option (Shur et al. 2008).
- Length scale: d̃ = d − f_d·max(0, d − C_DES·Δ), with the shielding function f_d.
- Δ options:
  - Δ_max.
  - The shear-layer-adapted Δ_SLA (Shur et al. 2015), which shortens the grey area.
- Numerics in LES regions:
  - Reuse the existing KEEP-PE flux with sensor-weighted Roe dissipation.
  - A hybrid blending (Travin et al. 2004) raises the upwind weight in RANS and irrotational
    regions.
- Runs with R6 dual-time. The implicit inner solve lets the physical Δt be set by the LES region,
  not by the acoustic CFL of the y⁺ ≈ 1 cells.
- Verify:
  - C_DES calibration on decaying isotropic turbulence (reuse `verification/isotropic.py`).
  - NASA TMR 2D wall-mounted hump: separation, reattachment, Cp, Cf.
  - OAT15A buffet with DDES: experimental frequency and pressure RMS, and comparison with the WMLES
    results from Phase 4.

### R8: mesh deformation and static aeroelastic coupling

The DPW-8/AEPW-4 static-deformation cases (CRM wing-body, M = 0.85, Re = 5×10⁶ and 19.8×10⁶,
C_L sweeps; Case 2a at C_L = 0.5) compare the computed wing bending and twist with the NTF and ETW
measurements. The ITA/Embraer contribution (Verri et al., DPW-8/AEPW-4 2026) coupled SU2 (RANS-SA-QCR)
with a NASTRAN solid FEM: about 16 mm tip bending and −1.1° tip twist at C_L = 0.5 on the 2.7 % model.
Here the structure is the DPW-8 equivalent beam (`cases/crm/equivalent_beam.bdf`), validated
against NASTRAN SOL 101/103.

**Common building blocks (done)**
- Beam axis and transfer ([structure/transfer.py](../src/wmles_wrap/structure/transfer.py)):
  - Stations are streamwise planes normal to `deform.span_axis`, like the RBE2 LE/TE points of the
    DPW beam.
  - A point in segment (i, i+1) moves with the beam line: axial part linear, transverse part cubic
    Hermite with slopes θ×t. Its section rotation is the linear torsion plus t × du/ds, and the
    rigid arm adds θ × (p − x_b).
  - The operator H is linear and reproduces rigid motions. So the loads Hᵀ F conserve force and
    moment, and the transfer is energy-consistent (tested).
  - A C¹ ramp takes the wall displacement to zero at `deform.junction` (wing–fuselage
    intersection) over `ramp` × semispan; the fuselage walls stay fixed (`deform.blocks`).
- Volume ([grid/deform.py](../src/wmles_wrap/grid/deform.py)):
  - Linear IDW of the translation (Luke, Collins & Blades 2012: A_i[(L/r)^3 + (0.2L/r)^5]), one
    FP64 Warp kernel per block over all nodes.
  - Sources: the moving wall nodes, the fixed walls and the far field (subsampled, zero).
  - Boundary nodes take exact values; slip-face nodes slide in their plane. Coincident nodes of
    different blocks move identically, so interfaces stay point-matched.
  - Always X = X_jig + IDW(δ).
  - IDW reproduces translations exactly, but not rotations away from the boundary. Rotation
    interpolation (Luke et al.) is only needed for large twist.
  - Cost on CRM L1 (13.5 k moving nodes, 16.9 k sources, 0.68 M nodes): 160 s on the CPU per
    deformation. On a GPU it should take well under a second.
- `Solver.update_grid(blocks)` replaces the parent node coordinates and recomputes everything that
  depends on them:
  - padded nodes (the interface index maps are kept) and metrics;
  - the wall distance;
  - the integrator's cached centroids and volumes;
  - the multigrid levels.
  It is bitwise the same as a Solver built on the new grid: residual, coarse metrics and one
  multigrid implicit iteration (tested). `Solver.set_incidence` changes `flow.alpha`/`beta` on all
  levels.

**Step 1: flight mesh from the jig mesh (done)**
- `deform.tables` gives bending w(η), streamwise twist θ(η) (nose-up positive) and an optional
  in-plane deflection v(η), with η = s / `semispan`. Cubic splines give the nodal 6-DOF values:
  translation w along `up_axis`, rotation θ about the span axis plus the bending slope about the
  chord axis, so sections stay normal to the bent axis. These go through the same transfer and IDW.
- The axis is `deform.axis.points` or the beam grids of `deform.axis.bdf`.
- It is applied at setup. `python -m wmles_wrap deform case.yaml out.{p3d,cgns}` writes the grid in
  the grid-file layout:
  - Plot3D;
  - or, for CGNS/HDF5, a copy of the input with the coordinates replaced, so the BCs and interfaces
    are kept.
- Still to do: compare with the DPW-6 deformed geometries.

**Step 1b: static aeroelastic coupling (done; CRM validation next)**
- Beam solver ([structure/](../src/wmles_wrap/structure/), numpy/scipy, float64, host):
  - NASTRAN bulk data reader: small-, large- and free-field, continuations and the `1.-3` number
    shorthand. Cards: GRID, CBEAM (orientation vector or G0, offsets WA/WB), PBEAM (constant
    section), MAT1, CONM2, RBE2, SPC/SPC1, FORCE/MOMENT, PARAM WTMASS and EIGRL. Unknown cards are
    an error.
  - 12×12 frame element with NASTRAN CBEAM conventions (x from offset end A to B, plane 1 = (x, v),
    I1 bends in plane 1) and rigid offsets.
  - `aeroelastic.shear`: `none` is Euler–Bernoulli; `bdf` adds the shear parameter
    φ = 12EI/(kAG L²) with the PBEAM default k = 1, as NASTRAN does with the deck as-is.
  - CONM2 6×6 masses with offsets and the NASTRAN sign convention for the inertia products, scaled
    by WTMASS.
  - RBE2 by DOF elimination; SPC and AUTOSPC of stiffness-free DOFs.
  - Static solve (Cholesky, factorized once). Modal solve with massless DOFs allowed: M x = μ K x,
    mass-normalized, frequencies in Hz.
  - Grid point weight generator (MO about the origin, weight units).
- CRM beam (unit tip load, LOAD = 1): the reactions balance the load exactly.
  - First frequencies 41.17, 127.9, 256.5, 341.0, 418.9 Hz (Euler–Bernoulli).
  - Total weight 27.695 lbf (model).
  - Shear flexibility changes the tip deflection by about 1e-4 relative.
- `python -m wmles_wrap beam file.bdf [--modes N] [--shear none|bdf]` prints displacements, SPC
  forces, frequencies and MO. `verification/beam_nastran.py` compares them with the NASTRAN f06
  files: displacements of all grids, SPC forces, frequencies, MAC and MO.
- NASTRAN SOL 101/103 verification of the CRM beam (deck as-is, i.e. PBEAM default K1 = K2 = 1.0):
  - With `--shear bdf` everything matches NASTRAN:
    - SOL 101 (all grids): max |Δu| / max |u| is 7.8e-8 for translations and 1.1e-7 for rotations.
    - SOL 103: the worst relative difference over the first 10 frequencies and the MO matrix is
      1.6e-7.
  - With `--shear none` (Euler–Bernoulli) against the same run, the differences are the shear
    effect: 0.01 % in the static case, < 0.2 % for modes 1–5 and 7–10, and 1.19 % for mode 6
    (474.1 Hz). Mode 6 is the first fore-aft (T1) bending mode; I2 ≈ 70 I1, so its shear parameter
    φ is much larger than in the vertical bending modes. Our own EB/shear ratios reproduce these
    differences (1.0e-4 static, 1.189e-2 for mode 6).
- Units:
  - The beam is `deform.axis.scale` × the grid-file geometry. For the CRM it is the NTF 2.7 % model
    in inches: tip y 31.3158 / 0.027 = 1159.85 = the L1 tip.
  - Model loads = 2 q_inf (k)² F*, with k = scale / grid_scale and q_inf (`aeroelastic.q_inf`, in
    structure force/length²) the test dynamic pressure.
  - Displacements scale by 1/k.
- Loop ([aeroelastic.py](../src/wmles_wrap/aeroelastic.py), `run` when an `aeroelastic:` block is
  given):
  1. `inner_iterations` RANS iterations (`initial_iterations` in the first, rigid cycle).
  2. Wall loads outboard of the junction on the deformed geometry, then H^T.
  3. Beam solve.
  4. Aitken relaxation (`omega` as start; or fixed).
  5. Deform the grid and `update_grid`.
  6. C_L driver (optional): a secant update of the incidence (`flow.beta` with `lift_axis: z`,
     else `alpha`), starting from `cl_slope` and limited to `max_angle_step` per cycle.
  7. Stop when max|Δu| / max|u| < `tolerance` and |C_L − target| < `cl_tolerance`, then converge
     the flow on the final shape (`rans.max_iterations`).
- Output:
  - `aeroelastic.dat` per cycle: incidence, C_L, C_D, C_M, tip bending and twist, ω, Δu and the
    lift of the beam load vector.
  - Each cycle logs that beam lift next to C_L q_inf S_ref in structure units, so a wrong unit of
    `q_inf` shows in the first cycle. A beam deflection above 10 % of the semispan gives a
    warning. The first L1 run had q_inf = 1384 (psf read as psi): 144 times the load, with 5.4 in
    tip bending and −10° tip twist.
  - `deflection.dat` per station: η, bending and twist of the axis node, and of the LE/TE points
    with the streamwise twist atan((w_LE − w_TE)/chord), as measured.
  - `beam_displacements.dat`.
  - Restarts store the beam displacement and the incidence.
- CRM case [cases/crm/case_l1_aero.yaml](../cases/crm/case_l1_aero.yaml):
  - Wing walls are blocks 8–19 (CGNS zones 2, 3); the fuselage walls (blocks 0–7, 20–21) reach
    y = 122 in and stay fixed.
  - Junction at y = 120.5 in, just outboard of the wing–fuselage intersection (y = 118.7…120.3).
  - With the beam displacement scaled to a 16 mm model tip bending, L1 keeps positive volumes.
- Still to do:
  - q_inf of each NTF/ETW test point. Case 2a: 1384 psf = 9.611 psi (the beam is in in and lbf),
    which should give about 19 mm tip bending and −1° tip twist (beam with quarter-chord loads).
  - Case 2a on L1, then the C_L sweeps on the GPU node, against the NTF/ETW bending and twist and
    the SU2–NASTRAN curves.

**Moving grids, motion modes and the linearized frequency domain (LFD)**

Goal: generalized aerodynamic forces (GAFs) of structural modes about a converged (static aeroelastic)
state for a p-k flutter analysis, as FUN3D's LFD (training session 11, 2023; NTRS 20200002901).

- M0, done: `rans-r6` (dual time stepping) merged.
- M1, done: moving grids ([grid/motion.py](../src/wmles_wrap/grid/motion.py)), `roe_muscl` in FP64 only.
  - ALE form on cells that follow the nodes: d(VQ)/dt = −Σ(F·S − v_g·S Q). v_g·S is the BDF
    combination c0 ΔVⁿ⁺¹ − c1 ΔVⁿ of the exact swept volumes of the bilinear faces (Simpson in time),
    and the cell volume changes are sums of the same numbers, so a uniform flow stays uniform to
    round-off on any moving grid, for BDF1 and BDF2 with variable steps.
  - Wall flux (0, p_w S, p_w v_g·S), wall and slip ghosts and the far-field switches from the velocity
    relative to the face; SA convection with u·S − v_g·S (advective form: no volume-change term).
  - The implicit operator ignores v_g; the JFNK product sees it.
  - SA-RC is rejected (no unsteady term in its DS/Dt).
- M2, done: `modes:` (plunge, pitch, beam modes; [structure/modes.py](../src/wmles_wrap/structure/modes.py))
  and the forced harmonic motion `motion:` (URANS), with the generalized forces of every step in
  `motion.dat`.
- M3, done: LFD solver ([numerics/lfd.py](../src/wmles_wrap/numerics/lfd.py)).
  - With X = X₀ + x̂ eˢᵗ, Q = Q₀ + q̂ eˢᵗ: [sV − ∂R/∂Q] q̂ = ∂R/∂X x̂ + s (∂R/∂Ẋ x̂ − Q₀ V̂), ν̃ coupled
    (advective form: no V̂ term). s is any complex number.
  - ∂R/∂Q products: two real Jacobian-free products (forward differences; `difference: central` at twice
    the cost). The right-hand side comes once per mode from central differences over `update_grid(X₀ ± h x̂)`
    (metrics, boundary conditions, wall distance) and over ± grid velocity; state and grid are restored
    bitwise.
  - Right-preconditioned restarted complex GMRES. The preconditioner is the real line or multigrid solver
    with a fixed number of sweeps on V/Δτ + |s|V − J̃, applied to the real and imaginary parts. It is a
    fixed linear operator, so only one set of vectors is stored: 4.8 kB per cell with `lfd.restart` 100.
  - The residual must be differentiable: use `numerics.entropy_fix_linear` 0.05 for LFD cases. Without it
    the kink of |u_n| in the Roe flux makes the right-hand side converge only at first order in the
    step (and SA keeps its upwind switch).
- M4, done: driver ([harmonic.py](../src/wmles_wrap/harmonic.py)), run after the steady or static
  aeroelastic solution or about a restart file (`lfd.steady: false`). `gafs.dat` in the FUN3D row layout
  is extended after every solve and resumed; `lfd.npz`; real and imaginary C_p on the walls. Verification
  on the NACA 0012: [verification/README.md](../verification/README.md).
- M5, done: p-k flutter ([structure/flutter.py](../src/wmles_wrap/structure/flutter.py), `flutter:`
  block, `python -m wmles_wrap flutter case.yaml`).
  - (p²M + pC + K − q G(k)) ξ = 0, G = 2 l³ c_i c_j GAF in structure units, cubic spline in k through the
    computed frequencies and their mirror images.
  - U and M are fixed and q is swept. Modes are followed from q = 0 with the mode-shape correlation and an
    adaptive step; two modes never share a root; the flutter point is bisected. Divergence from
    det(K − q Re G(0)) = 0.
  - The static shape is that of the linearization state. The outer loop (repeat the static solution at
    the flutter q) is manual.
- M6, CRM L1 beam modes: [cases/crm/case_l1_lfd.yaml](../cases/crm/case_l1_lfd.yaml) (5 modes × 8
  frequencies about the Case 2a shape), `verification/lfd_flutter.py` and the resumable GPU-node script
  `verification/lfd_flutter_gpu.sh`. Production run open. Its steady state stalls near a residual drop of
  1e-5 (open R5 item), and the GAFs carry that error.
- M7, open (the BSCW grid is still missing): BSCW, AePW-2 Case 2
  ([cases/bscw/case_lfd.yaml](../cases/bscw/case_lfd.yaml); experiment 168.8 psf, FUN3D/SFE 152.95 psf) and
  NACA 64A010, AGARD CT6 ([cases/naca64a010/case_ct6.yaml](../cases/naca64a010/case_ct6.yaml),
  `verification/ct6.py`). Both scripts run end to end on a TMR NACA 0012 grid. For CT6 the grid (4-block C-mesh,
  121k cells) and the R-702 table 2.10 data (`agard_ct6_steady.dat`, `agard_ct6_unsteady.dat`) are in place and
  the case has run: C_L 5.352 − 2.134i per radian; C_p follows the data away from the shock, while the linear shock
  peaks are 3.5 to 5.5 times the measured ones (finite amplitude; [verification/README.md](../verification/README.md)).
  - Transonic steady start: the shock forms with `cfl_max` 200 and a *loose* linear solver (40 vectors, 4 sweeps; 60
    and 8 never settled), on a grid with every other line. The CFL of 5000 then converges the wake.
  - The slow part is the wake cut: cells 2e-6 c thick on both sides of a block interface, whose line solves are only
    coupled through the halo exchange. Lines joined across such an interface should remove it, for the steady
    solver and for the LFD preconditioner. Open.
  - Open: forced-motion URANS at 1.01°, mean angle 0°.

**Step 2: general surface → volume operator for R9**
- The same IDW, as a Warp function of the surface displacement.
- Its transpose comes from `wp.Tape` or is written explicitly, and is checked with a dot-product
  test. The beam (K, H) is linear with explicit transposes, so an aerostructural adjoint needs no
  new structural code.
- Later, an FFD or Hicks–Henne surface parametrization feeds it.

### R9: discrete adjoint and shape gradients (target)

**Assessment**
- Building gradient-based optimization now would be too ambitious.
- Making it a design target is realistic and cheap, *if* the rules below hold from R0 onward.
- Retrofitting them later would mean rewriting the residual.

**Method: discrete adjoint, not a taped solve.** The adjoint of the steady state uses the same
fixed-point structure as the primal, in mixed precision:

  ψ ← ψ − P⁻ᵀ (∂R/∂Qᵀ ψ − ∂J/∂Qᵀ),   then   dJ/dX = ∂J/∂X − ψᵀ ∂R/∂X

- The vector–Jacobian products ∂R/∂Qᵀψ and ∂R/∂Xᵀψ come from Warp's built-in reverse mode
  (`wp.Tape` over the residual kernels only, for one residual evaluation). They are computed in FP64.
- P⁻ᵀ is the transposed FP32 line solver, applied to the same approximate Jacobian.
- The adjoint therefore converges at the primal rate and needs no hand-derived Jacobian.

**Design rules from R0, enforced by tests**
1. **The residual is a pure function R(Q, X).**
   - The pipeline Q → W → ghosts → gradients → fluxes → R writes only to fresh arrays.
   - No kernel overwrites an array that an earlier kernel in the same residual has read.
   - Updates to the state stay outside the residual, as `k_rk` does today.
   - A test checks this with Warp's `verify_autograd_array_access`.
2. **Metrics are a differentiable Warp function of the node coordinates.**
   - No host-side numpy steps between X and R.
   - Mesh deformation (surface → volume) is R8. It is linear (inverse-distance weighting), so it
     can be transposed.
3. **Wall distance:** the BVH only selects the closest face. The FP64 point-to-triangle kernel is
   differentiable, so frozen-face d(X) has a gradient.
4. **No data-dependent iteration inside the residual.**
   - The equilibrium wall-model fixed point is LES-only.
   - RANS uses only smooth or piecewise expressions (min, max and abs are allowed).
   - Use smooth variants where it matters, such as the entropy fix and the sensor.
5. **No atomics in the forward residual.** This already holds (deterministic face differencing).
   Warp's adjoint of the gather kernels scatters with atomic adds, which is accepted.
6. **Building blocks must be transposable.**
   - Halo maps are explicit index lists, so their transpose is a scatter-add from ghost back to
     donor (add `HaloExchange.exchange_adjoint`).
   - BC ghost kernels get their vector–Jacobian product from the tape.
   - The block-tridiagonal solver supports the transpose (solve with Dᵀ and swap Lᵀ/Uᵀ).
   - The R4 multigrid preconditioner is linear (restriction = sum over children, prolongation =
     injection, its transpose), so the transposed V-cycle preconditions the adjoint the same way.
7. **Objectives are kernels.** C_L, C_D and C_M are already integrated on the device
   (`k_wall_sample`) and stay as differentiable kernels.
8. **Warp backward setting.**
   - `wp.config.enable_backward = False` is currently set globally in
     [parallel/devices.py](../src/wmles_wrap/parallel/devices.py).
   - It becomes a per-module setting: backward code is generated only for the residual module, and
     only when the adjoint is requested, so primal compile times are unchanged.
9. **Test harness from R1:**
   - A dot-product test ⟨v, J u⟩ = ⟨Jᵀv, u⟩ on small grids in FP64.
   - A comparison of tape vector–Jacobian products with central finite differences.

**Scope of R9 (after R5 and R8)**
- The adjoint solver.
- dC_D/dX_surface checked against finite differences on the NACA 0012 and on the CRM wing.
- Later: FFD or Hicks–Henne parametrization and coupling to an optimizer (SciPy SLSQP).
- Adjoint memory is about 2–3× the residual working set, because the tape stores the residual
  intermediates. That roughly halves the maximum grid size per GPU.

### R10: chimera grids

- Overlapping structured component grids (wing, fuselage, horizontal tail) replace a single
  point-matched multiblock grid, so the tail and other components can be meshed independently.
- Hole cutting against the component surfaces reuses the `wp.Mesh` BVH from the wall-distance
  section. It is followed by a fringe/donor search and trilinear interpolation of the fringe cells.
- Fringe interpolation fits the halo structure. It uses explicit donor-stencil lists that are
  exchanged like the halo maps, so it stays transposable for the adjoint and works across devices.
- Implicit solver: fringe cells are frozen (Dirichlet) in the line solves, and lines stop at
  blanked cells.
- Wall distance and forces must handle overlapping surfaces. A zipper grid or weighted surface
  integration keeps overlapped walls from being counted twice.
- Verify:
  - Overset vs point-matched results on the same 2D case (e.g. the NACA 0012 with an overset
    background grid).
  - Then the CRM wing-body-tail (DPW-4 WBT0 configuration).

**First test case.** The NASA Ames OVERFLOW grid system for the DPW-8 CRM jig wing-body, level L1
(`cases/crm/ames_jigwb/`; its file formats are in that directory's README). It has 67 near-body
grids (7.84 M cells, 62 points normal to the wall, outer boundary 60–100 in from the wall). The
off-body Cartesian grids are generated by OVERFLOW at run time (`$GBRICK` DS = 8.14 in, DFAR =
120000 in), so they are not in the files. `XINTOUT` lists fringe points and holes but no donors.
So all connectivity is computed here, cell-centered (OVERFLOW is node-based), and the off-body
grids are generated here too.

**Design**
- Cells are field (1), hole (0) or receiver (−1). A grid is a group of blocks joined by
  interfaces; donors always come from another grid.
- Holes:
  - cut by components (wall faces + owned blocks) with the generalized winding number, closed
    by symmetry mirrors; 2D extrusions are stretched along the span;
  - optionally enlarged by `hole_offset` (OVERFLOW's XDELTA);
  - or imported: the hole columns of an OVERFLOW `grid.in` (IBLANK 0), used for the CRM
    near-body grids, whose wing and fuselage surfaces are not closed separately.
- Overlap minimization (implicit hole cutting): a cell with a smaller donor than itself
  (`size_ratio`) is an optional receiver.
- Receivers are the non-field cells and overset-face ghosts within L1 index distance 2 of a
  field cell, which is exactly the residual stencil. A fixed-point iteration returns optional
  receivers to the field until every receiver has a stencil of field cells. Orphans take the
  nearest field cell, with a warning.
- Each receiver interpolates trilinearly (weights in float64, stored in the run precision) in a
  dual hex of 8 donor cell centroids, found with a k-d tree, a stencil walk and Newton. All
  significant stencil cells are field cells, or BC or interface ghosts of field cells.
- The interpolation is a ghost-filling stage after halo stages 1, 2, built like the halo pairs.
  A receiver is listed in every sub-block that holds a copy of it, so no exchange follows.
- Receivers and holes are never updated (identity rows in the line operator), and they are left
  out of norms and sums.

**Stages**

| Stage | Content | Status |
|---|---|---|
| O0 | Format of the Ames files, `io/overflow.py` (run.0.inp → BC patches `ibtyp<n>`, MIXSUR, XINTOUT, X-rays), `grid.overflow` | done |
| O1 | `grid/overset.py`: component hole cutting (generalized winding number, symmetry mirrored), imported OVERFLOW hole columns, overlap minimization, L1 fringe iteration, donor search (k-d tree + stencil walk + Newton in a Warp kernel), near-wall projection, orphan report | done |
| O2 | Solver integration: `overset` BC, `overset:` config, `OversetExchanger` (W, ν̃; μ_t follows), masks in the explicit update, line assembly, FGMRES, norms; iblank output; tests: free stream, linear exactness, idempotent ghosts, partition and staged-path independence, frozen receivers | done |
| O3 | Verification: MMS order with an overlapping rotated patch (`mms_order.py --overset`), TMR NACA 0012 inner C-grid + Cartesian background vs point-matched (`overset_naca0012.py`) | done |
| O4 | OVERFLOW-style off-body bricks (`grid/offbody.py`, `overset.offbody`): lattice-aligned bricks per level, cell size doubling per level, merged into boxes along the planes where the occupancy changes (full shared faces, 1-to-1 interfaces); interface detection with a centroid k-d tree | done |
| O5 | Overlapping walls in forces and surface output: face weights from MIXSUR subsets/priorities, or finer face wins; wetted-area check | next |
| O6 | CRM jig wing-body L1 on the GPU node; hole/fringe comparison with XINTOUT; forces vs the point-matched L1 and DPW-8 OVERFLOW | |

O1 on the 67 Ames near-body grids (CPU, no off-body grids yet): 7.84 M cells, 1.45 M imported hole
cells. With the near-wall projection (`wall_gap` 1 in) it takes 205 s (134 s of donor search), and
the fringe iteration converges in 23 passes.
- 172 k orphans are ghosts beyond the outer faces, waiting for the off-body bricks (O4).
- 11 k orphans are near the wall (3.9 k interior, 7.5 k lateral ghosts), against 58 k interior ones
  without the projection. Almost all have a donor wall within the gap and angle, but none has a
  geometric candidate. Their projected points fall outside the other grids, or the stencils touch
  imported hole columns or receiver ghosts at grid edges. OVERFLOW reports 3 orphans for this
  system. To diagnose in O6, against the XINTOUT fringes.

O2 check (not a test): laminar cylinder (diameter 1) at Re 40, M 0.1. An O-grid to r = 2 (40 cells)
in a 120² Cartesian background to |x|, |y| = 15, against a point-matched O-grid to r = 15 (80 cells);
both have 64 cells around and radial stretching 1.08:
C_D 1.602 vs 1.598. Both residuals stall near 1e-5 (point-matched: 2e-4) with Roe-MUSCL and
JFNK at this low Mach, limited or not, so the stall is not from the overset coupling.

O3 results (verification/README.md, R10):
- MMS, explicit Navier–Stokes, background box + finer patch rotated about z and x: L2 order 1.96–2.12
  (n = 16 → 32), as the point-matched MMS; L∞ 1.30–2.26 (point-matched 1.54–2.34).
- NACA 0012 SA, α = 10°, family II.7/6/5 inner C-grid (0.5 c, wake to 1.5 c) in a Cartesian
  background to 500 c: residual drop below 5e-12 on every level, no orphans. Overset − matched
  C_L −0.0158, −0.0051, +0.0003 and C_D +2.2e-4, +3.6e-4, +0.5e-4 (pressure drag), below the
  level-to-level change at every level; on II.5 0.03 % in C_L and 0.4 % in C_D.

O4 results (verification/README.md, R10):
- NACA 0012 with 16-cell off-body bricks instead of the stretched background: forces within 0.0007
  (C_L) and 0.7 % (C_D) of the background at every level, II.5 within 0.0006 / 0.1 % of the
  point-matched grid; machine zero, no orphans, but about 2.2 times the iterations (9 overset level
  boundaries, each lagged one iteration; FGMRES with the default settings did not help). To revisit
  if it matters on the CRM: implicit coupling of the level boundaries.
- CRM L1 with bricks from `$GBRICK` (16-cell bricks: 2.79 M off-body cells; 32-cell: 7.9 M): the
  172 k orphans beyond the near-body outer faces are gone; 8 426 near-wall orphans remain (O6).
  Without the cut-region donor rule they were hidden by coarse off-body donors up to 444 in away
  (docs/verification/findings.rst).

Later: overset on multigrid coarse levels, donor search on deforming or moving grids (R8, LFD),
the transposed interpolation (R9), and a GPU donor search if the host search is too slow.

## Test grids

The NASA Turbulence Modeling Resource (TMR) and DPW grids are downloaded by the user. The TMR grids
are formatted Plot3D, 3D with two planes in i (one cell thick), plus a neutral map file (`.nmf`)
with the BCs. The same families are also there as structured CGNS (`*.cgns`), which serve as the
test input for the R0 CGNS reader. Grid files (`*.p3dfmt`, `*.cgns`) are git-ignored. The `.nmf` files and the SA reference data
(`*.dat`) are committed.

| Case | Directory | Grid sizes (downloaded) | Reference data |
|---|---|---|---|
| 2DZP flat plate | `cases/tmr/2DZP/` | 35×25, 69×49, 137×97, 273×193 (545×385 not downloaded) | C_f at x = 0.97, C_D |
| 2DCJ coflowing jet | `cases/tmr/2DCJ/` | 3 blocks, 4 levels: 9×17 ×2 + 33×33 up to 65×129 ×2 + 257×257 (finest 129×257 ×2 + 513×513 not downloaded) | Plate C_D, u at three x-stations, u(x) at y = 0 |
| 2DB bump-in-channel | `cases/tmr/2DB/` | 89×41, 177×81, 353×161 (705×321, 1409×641 not downloaded) | C_f at x = 0.75; Cp, C_f on the bump |
| NACA 0012 | `cases/tmr/naca0012/` | 113×33, 225×65, 449×129, 897×257 (1793×513 optional) | C_L, C_D, Cp at α = 0°, 10°, 15° |
| CRM wing-body | `cases/crm/` | DPW-5 common structured family: L1 (0.64M cells, 5 zones, CGNS and Plot3D; `DPW5_l1.yaml`, fixed α, used to develop the R4 multigrid); DPW-7 L1 `L1.T.LoQ.A300.MB5` (5.11M cells, 5 zones, CGNS, point-matched; `DPW7_l1.yaml`, DPW-5 flow settings so far; its i-reversed donor ranges are written in ascending order and reordered by the reader) | DPW-5/6 SA results, NTF/Ames data |

Also useful:
- The TMR SA MMS (R2).
- The TMR 2D wall-mounted hump grids and experimental data (R7).
