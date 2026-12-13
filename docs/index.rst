wmles_wrap
==========

A compressible finite-volume solver for wall-modeled LES, steady and unsteady RANS, and aeroelastic analysis on
structured multiblock grids. It is written in Python and NVIDIA Warp, and one process drives all GPUs of a node.

.. list-table::
   :widths: 24 76
   :header-rows: 1

   * - Manual
     - Contents
   * - :doc:`User manual <user/index>`
     - Install, run a first case, prepare grids and case files, read the output. Complete reference of the case file
       and the command line.
   * - :doc:`Theory manual <theory/index>`
     - Equations, numerical schemes, turbulence and wall models, implicit solver, aeroelasticity, with links to the code.
   * - :doc:`Developer guide <developer/index>`
     - Architecture, conventions, Warp pitfalls, how to extend the solver, testing rules, roadmap.
   * - :doc:`Verification and validation <verification/index>`
     - What has been checked, with results, what the checks changed in the code, and what is still open.

What it can do
--------------

.. list-table::
   :widths: 26 46 28
   :header-rows: 1

   * - Capability
     - Methods
     - State
   * - Wall-modeled and wall-resolved LES
     - KEEP-PE central flux with a shock sensor, SSP-RK3, Vreman/WALE/Smagorinsky, equilibrium and algebraic wall models
     - Verified; channel at Re\ :sub:`τ` = 5200 validated; airfoil run pending
   * - Steady RANS
     - Roe-MUSCL, negative SA with RC and QCR2000 options, implicit line relaxation, Newton–Krylov, multigrid
     - Verified on the NASA TMR cases
   * - Unsteady RANS
     - BDF2 dual time stepping, moving grids
     - Verified; transonic buffet runs open
   * - Static aeroelasticity
     - NASTRAN beam, load and displacement transfer, mesh deformation, lift driver
     - Verified by parts; CRM coupled case open
   * - Forced motion, LFD and flutter
     - Linearized frequency domain solver, generalized forces, p-k method
     - Verified on the NACA 0012; compared with experiment (AGARD CT6); CRM and BSCW flutter open
   * - DDES, adjoint, chimera grids
     - –
     - Planned (:doc:`roadmap <developer/roadmap_rans>`)

These manuals are generated from the repository: the references, catalogues, result tables and charts are read from the source
tree at every build (:doc:`how it works <developer/documentation>`).

.. toctree::
   :hidden:
   :maxdepth: 2

   user/index
   theory/index
   developer/index
   verification/index
