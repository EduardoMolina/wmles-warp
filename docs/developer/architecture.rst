Architecture
============

A run goes through one object, :src:`solver.py:Solver`. Its constructor builds the grid, the decomposition and the state.
``Solver.run`` then follows :cfg:`solver.mode`.

.. list-table::
   :widths: 24 76
   :header-rows: 1

   * - Package
     - Role
   * - ``io``, ``grid``, ``parallel``
     - From grid file to decomposed blocks with metrics and halo maps
   * - ``numerics``
     - Warp kernels, residual, explicit and implicit solvers, turbulence, LFD
   * - ``wallmodel``, ``verify``
     - Reference implementations in numpy, manufactured and exact solutions
   * - ``structure``, ``aeroelastic.py``, ``harmonic.py``
     - Beam, transfer, motion modes, coupling loop, generalized forces, flutter
   * - ``post``
     - Surface quantities, forces, stopping criteria

The :doc:`module map <modules>` lists every file.

Setup pipeline
--------------

#. Read the grid (:src:`solver.py:load_grid`), cut blocks at patch boundaries (:src:`grid/patches.py:split_at_patches`),
   extrude and scale it, and flip left-handed blocks.
#. Find the connections between the **parent blocks** (:src:`grid/connectivity.py`).
#. Build padded node arrays of the parent blocks: donor coordinates at interfaces, mirror images at physical boundaries.
#. Split the parent blocks into **sub-blocks** and assign them to devices (:src:`grid/partition.py:split_blocks`,
   :src:`grid/partition.py:assign_devices`).
#. Take each sub-block's padded nodes as a window of the parent's. Its ghost geometry is therefore identical to the undivided
   grid.
#. Compute metrics on the device (:src:`grid/metrics.py`).
#. Build the halo maps from the parent connections.

The partitioner never matches partial faces, because connectivity exists before the split. This is also why results do not depend on
the partitioning.

Residual evaluation
-------------------

:src:`numerics/integrator.py:rhs` is shared by all modes:

.. code-block:: text

   U → W (primitives)
     → halo stage 0 → boundary conditions → halo stages 1, 2
     → Green–Gauss gradients, shock sensor
     → μ_t: SGS kernel (LES) or turbulence model (RANS: its ghosts, then μ_t)
     → wall models (LES, first stage)
     → face fluxes along i, j, k
     → residual = difference of face fluxes + sources − physical time term (URANS)

Time integration
----------------

.. list-table::
   :widths: 14 86

   * - ``les``
     - ``Solver.advance`` loops over :src:`numerics/integrator.py:step` (SSP-RK3), mass-flux control and statistics
   * - ``rans``
     - ``Solver.run_steady`` iterates :src:`numerics/implicit.py:ImplicitSolver.iterate`. With ``aeroelastic``,
       :src:`aeroelastic.py:StaticAeroelastic.run` calls it in a loop; with ``lfd``, :src:`harmonic.py:LfdAnalysis` follows
   * - ``urans``
     - ``Solver.advance`` loops over :src:`numerics/implicit.py:ImplicitSolver.step`

Changing the grid during a run
------------------------------

:src:`solver.py:Solver.update_grid` replaces the node coordinates and recomputes all geometry: padded nodes with the existing
interface maps, metrics, wall distance, integrator caches and multigrid levels. The result must be bitwise equal to a new
``Solver`` on that grid, which a test checks. If you cache something that depends on the geometry, refresh it there.
``Solver.set_incidence`` does the same for the free stream.

Configuration
-------------

:src:`config.py` converts the YAML file into nested dataclasses. Unknown keys are errors, types are checked, and ``_validate`` holds
the rules that involve several keys. The comments next to the fields are the source of the :doc:`reference </user/reference_config>`.
