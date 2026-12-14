Findings that shaped the code
=============================

Most design decisions in the solver come from a test or a comparison that failed. Each entry gives the symptom, the cause, what changed and the evidence
that it helped.

Discretization
--------------

.. _finding-sensor:

The shock sensor made smooth flow first-order
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: Manufactured solutions with Roe dissipation converged at order 1.0 instead of 2.
:Cause: The Ducros sensor compares dilatation with vorticity. In smooth irrotational flow it is O(1), so dissipation was active everywhere.
:Change: The default sensor multiplies it by a pressure and density second difference and acts in compression only
   (:ref:`theory-sensor`; :commit:`c215c1c`).
:Evidence: Order 1.89–2.14; the inviscid Taylor–Green vortex changes by less than 1e-6 in kinetic energy; shocks stay captured.

Constants inside kernels lost half their digits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: Float64 kernels did not reach float64 accuracy.
:Cause: Warp evaluates ``2.0 / 3.0`` inside a kernel in float32, whatever the target type.
:Change: Fractional constants are defined in the kernel factory (:doc:`/developer/kernels`; :commit:`c1e232e`).
:Evidence: SGS kernels agree to 1e-12, wall models to 1e-10.

Single-precision metrics were wrong by more than 100 %
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: Cells with a 1e-6 first spacing, 30 units from the origin, had volumes of zero and errors up to 138 %.
:Cause: Differences of float32 coordinates: the spacing is below the resolution of the coordinate.
:Change: Metrics are differenced in float64 and stored in the run precision (:src:`grid/metrics.py`; :commit:`7813999`).
:Evidence: Error 4e-8.

.. _finding-wallflux:

Momentum leaked through walls
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: The transonic CRM diverged at iteration 4 of an impulsive start, at the blunt trailing edge.
:Cause: The wall flux was the central average of mirrored states. It is only a pressure flux when the first cell has no wall-normal velocity;
   otherwise it convects momentum through the wall and accelerates cells that move away from it.
:Change: Walls carry the pressure of the reflecting-wall Riemann problem and nothing else (:ref:`theory-wallflux`). In addition, a linear solve with a
   non-finite result is repeated at a tenth of the CFL (:commit:`7e24c0a`).
:Evidence: 300 iterations without a retry. The flat plate, bump and airfoil results on the finest grids did not change in any printed digit.

The limiter added 59 % pressure drag
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: NACA 0012 at 10°, 14 336 cells: pressure drag 0.0141 against 0.0089 for CFL3D.
:Cause: The van Albada limiter clips the suction peak at the leading edge and produces spurious entropy.
:Change: Option :cfg:`numerics.limiter` ``none`` with the unlimited κ = 1/3 scheme, used for all subsonic verification cases
   (:commit:`1453353`). The limiter stays the default for transonic flow.
:Evidence: Pressure drag within 2 % of CFL3D on that grid and 0.3 % on the finest.

.. _finding-inflow:

A simplified inflow shifted the skin friction by 0.65 %
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: The flat plate converged with second order, but to a value 0.65 % above the reference codes.
:Cause: The inflow fixed density and velocity. The boundary-layer displacement raises the inflow pressure by 2e-4, which a total-pressure inflow turns into a
   0.34 % lower edge velocity.
:Change: Total-condition inflow and back-pressure outflow as specified by the TMR (:doc:`/theory/boundary_conditions`; :commit:`00bbcde`).
:Evidence: Within 0.01 % of CFL3D and FUN3D. The order of the wall-shear evaluation, the first suspect, changes less than 0.1 %.

Wall distance was wrong near ridges
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: Distances up to 857 % off close to a convex edge.
:Cause: Warp's bounding-volume hierarchy stores float32 points. Rounding can select a neighbour of the closest triangle, whose plane is far away.
:Change: All triangles within the rounding uncertainty are checked again in float64 (:src:`grid/wall_distance.py`; :commit:`0584b13`).
:Evidence: 7e-9 in the same test; 1e-12 against analytic distances.

Wall modeling
-------------

.. _finding-exchange:

The exchange height matters more than the model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: The friction velocity of the Re\ :sub:`τ` = 5200 channel was 2–4 % low, and a finer streamwise grid made it worse.
:Cause: The first LES cells underestimate the velocity (log-layer mismatch). A model fed from them returns a low stress.
:Change: The exchange point is an input by cell or height, and a GPU sweep over cells 1 to 5 maps its effect (:commit:`efd1323`).
:Evidence: Errors −15.9, −8.0, −3.9, −1.4 and −0.04 %. The default is still cell 3; changing it is an open decision.

Float32 is sufficient for wall-modeled LES
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: The production GPUs run float64 at 1/64 of their float32 speed, so the choice decides what is affordable.
:Cause: –
:Change: Production LES uses float32 with float64 metrics and accumulators.
:Evidence: −2.2 % on the GPU in float32 against −1.9 % on the CPU in float64 for the same case, within the statistical uncertainty.

Implicit solver
---------------

The viscous operator has to act on temperature
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: Couette flow with heating stalled. In a second attempt the total mass grew from 1.0 to 1.045 and then to 12.9.
:Cause: A scalar viscous coefficient on :math:`\rho E` misses the dependence of temperature on density. Dissipation in the operator on wall faces, which the
   residual does not have, creates mass.
:Change: Thin-layer viscous blocks in :math:`(\rho,\vc u,T)`, linearized wall ghosts, no operator dissipation at walls (:commit:`d7c4d0e`).
:Evidence: Residual drop of 1e-12 in fewer than 60 iterations.

.. _finding-farfield:

A boundary condition kept the steady solver from converging
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: The Roe operator limit-cycled near a residual drop of 1e-7 on flat plates. The kink of :math:`|u_n|` in the Roe flux was blamed first.
:Cause: The far field switched between inflow and outflow at :math:`u_n = 0`, which is the state of the whole top boundary of a flat plate.
:Change: In the implicit modes both states are blended smoothly (:eq:`ffblend`), for the mean flow and :math:`\nut` (:commit:`efdb607`).
:Evidence: Convergence to 1e-10 on all plate grids with the Roe operator.

.. _finding-saderiv:

A simplified source derivative made SA oscillate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: Oscillations of :math:`\nut` at high CFL.
:Cause: The usual approximation :math:`2c_{w1}f_w\nut/d^2` omits the change of :math:`f_w`, more than half of the derivative near walls.
:Change: The positive part of the full derivative, from a float64 finite difference (:commit:`efdb607`).
:Evidence: All plate grids converge at CFL 1e4.

The operator must be more dissipative than the residual
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: Solving the linear system more accurately made the outer iteration worse.
:Cause: A second-order residual responds more strongly in some modes than its first-order operator, so exact solutions overshoot.
:Change: Operator dissipation × 1.25, with separate floors for acoustic (0.2 a) and shear waves (0.05 a) (:commit:`efdb607`).
:Evidence: Monotone convergence. One common floor of 0.2 a over-damped the shear waves and was very slow at high Reynolds number.

A cap on the line sweeps cost a factor of four in iterations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: The bump on 353×161 nodes needed 1457 iterations, the next coarser grid 251.
:Cause: Cells far from the wall are thin *across* the lines. The sweep count hit its limit of 32 before that coupling had converged.
:Change: Limit of 128 with an adaptive stop (:commit:`2e4bc70`).
:Evidence: 397 iterations, 207 s instead of 720 s, the same skin friction to six digits.

Newton–Krylov needs the turbulence variable inside
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: Matrix-free Newton–Krylov stalled at a drop of 2e-3 with the SA equation solved separately.
:Cause: The separate SA step cannot follow mean-flow corrections of Newton size.
:Change: One Krylov vector for :math:`(\vc Q,\nut)`; a guard against stagnation of the restarted iteration (:commit:`18d181a`).
:Evidence: Flat plate 526/245/246 → 79/89/126 iterations on three grids, same result.

.. _finding-mgmass:

Coarse grids need the sum of the fine pseudo-time terms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: The multigrid cycle stagnated at low CFL.
:Cause: The pseudo-time term computed on the coarse cell is about half of the sum over its children, so the coarse correction overshoots by up to two.
:Change: The coarse term is the sum, its Galerkin operator. The fluxes are still rediscretized (:commit:`972122d`).
:Evidence: Linear residual after four cycles 1.2e-5 instead of 6.6e-3. On the 273×193 plate the solver takes 54 s instead of 370 s with relaxation.

The Roe operator fails at Mach 3.9
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: The supersonic duct diverges within about 20 iterations, at CFL 2 and also in laminar flow.
:Cause: Not known.
:Change: None in the solver. The case uses :cfg:`rans.jacobian` ``rusanov`` (:commit:`692b8aa`).
:Evidence: Converges to the drag criterion in 480 iterations.

GPU performance
---------------

The profile contradicted the assumption
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: 100 iterations on the CRM grid with 2.2 million cells took 231.5 s. In the first GPU run the scalar SA sweep cost twice
   as much as the 5×5 mean-flow sweep.
:Cause: Two separate ones. The SA sweep recomputed float64 coefficients in every sweep. And each launch covered a few hundred lines, so the time was the
   latency of one serial line, not arithmetic.
:Change: Coefficients in float32 (:commit:`8cf229d`, :commit:`f2273c6`); factorization once per assembly and concurrent sub-blocks on CUDA streams
   (:commit:`c7a749b`); neighbour products in their own kernel with one thread per cell (:commit:`53fdace`).
:Evidence: 55.0 s after the first two steps, with bitwise identical results. The last step made the multigrid cycle another 1.6× faster.

Host copies are invisible on the CPU
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: None: until then the implicit solver had only run on the CPU.
:Cause: ``.numpy()`` is free on the CPU and a full transfer on a GPU.
:Change: Norms and maxima are reduced on the device (:src:`numerics/reductions.py`; :commit:`fb4be3e`), and a test fails on any full-field copy
   during an iteration.
:Evidence: :src:`tests/test_reductions.py`.

.. _finding-transonic-start:

A better linear solution kept the shock from settling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: The steady NACA 64A010 at Mach 0.796 (AGARD CT6) never settled from the free stream with the Krylov settings of the case, 60 vectors and 8 sweeps. At a low
   CFL the wake stayed unconverged for thousands of iterations.
:Cause: While the shock forms, accurate linear solutions overshoot. The wake needs the opposite: very thin cells along a block interface hold nearly all of the residual and
   converge only at a high CFL.
:Change: ``ct6.py`` starts on every other grid line with CFL 200 and a loose linear solver (40 vectors, 4 sweeps), then continues at CFL 5000 and injects the
   result into the full grid (:commit:`780797f`). The :ref:`RANS chapter <user-transonic-start>` describes the procedure.
:Evidence: Lift and moment on the full grid are constant to 1e-6 after 200 iterations. The wake interface itself is still an :doc:`open item <open_items>`.

Unsteady flow and aeroelasticity
--------------------------------

.. _finding-dualcfl:

Subiterations need a large pseudo-time step
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: 30 subiterations did not converge a URANS step that should need five.
:Cause: In wall cells with y⁺ ≈ 1 the physical step is itself a local CFL of about 1e5. A usual starting CFL of 100 makes the pseudo-time term dominate.
:Change: :cfg:`rans.dual_time.cfl_start` = 1e4, separate from the steady setting (:commit:`cc7f4fe`).
:Evidence: 5 subiterations with FGMRES on the NACA 0012.

A unit error multiplied the loads by 144
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: The first coupled CRM run bent the model's tip by 5.4 in and twisted it by −10°.
:Cause: The dynamic pressure was given in lbf/ft² with a beam model in inches.
:Change: The case was corrected; the solver now logs the beam lift next to :math:`C_Lq_\infty S` and warns above 10 % deflection (:commit:`a0c3492`).
:Evidence: :src:`tests/test_aeroelastic.py`.

Shear flexibility explains the difference from NASTRAN
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: One of ten frequencies differed by 1.19 %, the others by less.
:Cause: NASTRAN assumes shear factors of 1 for this element when the deck gives none. The model was Euler–Bernoulli.
:Change: Option :cfg:`aeroelastic.shear` ``bdf`` (:commit:`d76e974`).
:Evidence: Frequencies agree to 1.6e-7, displacements to 1.1e-7.

Linearization needs a differentiable flux
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: The right-hand side of the linearized equations converged only at first order in the finite-difference step.
:Cause: :math:`|u_n|` in the Roe flux has a kink at zero, and many faces along a wall are close to it.
:Change: LFD cases use :cfg:`numerics.entropy_fix_linear` 0.05 (:commit:`2a8b6b5`).
:Evidence: LFD agrees with steady differences to 3e-5 and with small-amplitude URANS to 5e-4 in lift.

A linear solution does not predict the peak at a moving shock
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: On AGARD CT6 the LFD pressure harmonic follows the experiment away from the shock, but its shock peaks are 3.5 to 5.5 times the data.
:Cause: Probably the amplitude of the experiment. At 1.01° the solution implies a shock motion of ±0.07 to 0.09 c, against a peak width of 0.013 c.
:Change: None in the solver. The comparison reports the regions separately (:commit:`780797f`).
:Evidence: The steady shock profile, moved by that distance, has a first harmonic of 6 (upper side) and 13 (lower side) per radian; measured are 12 to 13, linear 45 and 68.
   This is an estimate. A forced-motion URANS at 1.01° is still open.

Overset grids
-------------

Near-wall receivers took donors deep in the boundary layer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: On the 67 Ames CRM near-body grids, about half of the receivers in the first 15 cell layers had no donor (58 500 interior orphans).
   Where donors were found, the donor point could lie 150 first-cell heights from the donor's wall.
:Cause: Two grids that share a wall discretize it with different facets, about :math:`h^2\kappa/8` apart (0.03 in on the fuselage against a
   first cell of 5e-4 in). The ghost nodes beyond an overset face are point mirrors, so on a curved wall the ghost "wall" also rises by
   about :math:`(2h)^2\kappa/2` at the second ghost layer.
:Change: Near-wall projection in the donor search (``wall_gap``, ``wall_blend``, ``wall_angle``): a point keeps its distance from the
   wall, measured to its own wall extended over the ghost nodes and placed along the donor wall's normal (:doc:`/theory/overset`).
:Evidence: Two overlapping O-grid sectors keep the wall distance within 1 % (``test_near_wall_projection``). On the CRM, interior
   orphans fall from 58 500 to 3 900, of which 1 490 are in the outermost layer and wait for the off-body grids.

Newton diverged in thin cells on a curved wall
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: Projected points 5e-5 above the donor wall were not found, although they lay inside the donor grid.
:Cause: Near a convex facet corner, a dual cell 1e-4 thick is bent by 4e-3 over its width. The point lies about 15 layers up, and Newton
   does not converge in the starting cell, which ended the search.
:Change: The stencil walk also steps on an unconverged Newton, in the direction of the clipped local coordinates, by up to 3 cells.
:Evidence: No orphans remain in the sector test.

Stretching a 2D wall for the winding number broke float32
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: Points up to 0.05 outside a cylinder were classified as inside.
:Cause: An extruded wall is open at its span ends, so the test stretches it along the span. With a stretch of 1e4 the in-plane detail is
   1e-5 of the vector lengths, and Warp's float32 solid angles cancel.
:Change: A stretch to 100 times the in-plane size. The ends then change the winding number by less than 1e-4.
:Evidence: ``test_inside_surface_mirror_and_extrusion``.

Coarse off-body cells straddling the hole offset hid near-wall orphans
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Symptom: With off-body bricks around the Ames CRM near-body grids, cut by the aircraft with a 33 in offset, the classification reported no
   orphans at all. But 7 400 near-body receivers in the first 10 cell layers, most of them ghosts beyond lateral faces at 0.01 in from the
   wall, interpolated from off-body cells whose stencil base lay 38 to 444 in from the wall.
:Cause: The cut tests cell centroids. An off-body cell of a coarse level (16 to 260 in) can keep its centroid outside the offset while its
   dual cell reaches the wall, and the fringe iteration returned such cells to the field as donors for receivers that had no other donor.
:Change: A block cut by a component never donates to a point inside the component's cut region (body and offset), whatever its stencil
   corners (:doc:`/theory/overset`).
:Evidence: ``test_no_donors_inside_the_cut_region`` (a half cylinder in a background coarser than the body: 22 receivers interpolated
   inside the cut before, 22 orphans after). On the CRM no near-wall receiver takes an off-body donor any more, and the 8 400 near-wall
   orphans are reported as such, for O6.
