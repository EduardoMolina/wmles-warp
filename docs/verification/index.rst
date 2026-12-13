Verification and validation
===========================

*Verification* asks whether the equations are solved correctly: order of accuracy, conservation, exact solutions, agreement between
independent implementations. *Validation* asks whether the equations describe the flow: comparison with DNS, experiments and established codes.

.. toctree::
   :maxdepth: 2

   highlights
   findings
   open_items
   results
   tests
   scripts

Where things stand
------------------

.. list-table::
   :widths: 30 46 24
   :header-rows: 1

   * - Component
     - Strongest evidence
     - Status
   * - Navier–Stokes discretization
     - Second order with manufactured solutions on reoriented curvilinear blocks; free stream kept to 1e-14
     - Verified
   * - Parallel decomposition
     - Bitwise identical for any number of partitions, including staged exchange and restart
     - Verified on CPU and one GPU; multi-GPU scaling not measured
   * - SGS models
     - Kernels equal the reference; Taylor–Green vortex approaches the DNS up to 64³
     - Verified; 128³ run open
   * - Wall models
     - Kernel equals the reference to 1e-10; channel at Re\ :sub:`τ` = 5200 within 1.5 % with exchange at 0.1 δ
     - Validated for attached equilibrium flow only
   * - RANS with SA
     - TMR flat plate within 0.01 % of CFL3D and FUN3D; NACA 0012 lift within 0.003 % of CFL3D on the same grid
     - Verified; small open offsets on the bump
   * - SA-RC, SA-QCR2000
     - Same effect as CFL3D on the NACA 0012; corner vortices of the supersonic duct
     - Validated on one case each
   * - Dual time stepping
     - Second order against RK3, also with SA; Re = 100 cylinder
     - Verified
   * - Moving grids, LFD
     - Uniform flow kept on moving grids; LFD equals small-amplitude URANS to 5e-4
     - Verified in 2D
   * - Beam, transfer, mesh deformation
     - NASTRAN displacements and frequencies to 2e-7 and better
     - Verified by parts; coupled CRM case open
   * - Flutter
     - Closed-form and Theodorsen sections
     - Verified; no validation yet

How it is done
--------------

#. Kernels are compared with numpy references or exact identities in :doc:`tests <tests>` that run in seconds.
#. Orders of accuracy and exact solutions are checked by :doc:`scripts <scripts>`.
#. Published cases follow on sequences of grids, against other codes *on the same grid* where possible. This separates discretization
   differences from grid errors.
#. Whatever goes wrong is traced to its cause, fixed and turned into a test. The :doc:`findings <findings>` record these cases.
