Steady RANS
===========

.. code-block:: yaml

   solver: {mode: rans}
   sgs: {model: none}
   wall_model: {type: none}
   numerics: {precision: float64, flux: roe_muscl, limiter: van_albada}
   rans:
     turbulence: sa
     max_iterations: 2000
     tolerance: 1.0e-8

``sgs`` and ``wall_model`` must be switched off explicitly, because their defaults are meant for LES. Keep
``numerics.precision: float64``: only the residual uses it, and the linear solver runs in float32.

Turbulence model
----------------

.. list-table::
   :widths: 24 76

   * - ``none``
     - Laminar flow
   * - ``sa``
     - Negative Spalart–Allmaras. Default choice
   * - ``sa-rc``
     - With rotation and curvature correction: vortices, curved channels. Not available on moving grids
   * - ``sa-qcr2000``
     - With the quadratic constitutive relation: corner flows, wing–body junctions
   * - ``sa-rc-qcr2000``
     - Both corrections

Limiter
-------

Use ``van_albada`` for transonic flow. For subsonic flow use ``none``: the limiter clips smooth pressure peaks and raised the
pressure drag of a NACA 0012 at 10° by 59 % on a coarse grid.

Choosing the linear solver
--------------------------

.. list-table::
   :widths: 34 66
   :header-rows: 1

   * - Setting
     - When
   * - ``linear_solver: relax`` (default)
     - Robust start-up, small and medium grids
   * - ``linear_solver: multigrid``
     - Fine grids. On the 273×193 flat plate it takes 54 s instead of 370 s. Needs ``multigrid.levels``
   * - ``linear_solver: fgmres``
     - Deep convergence, stiff cases and URANS. Fewest iterations, more memory
   * - ``fgmres`` with ``preconditioner: multigrid``
     - Deep convergence on fine grids

.. code-block:: yaml

   solver: {mode: rans}
   sgs: {model: none}
   wall_model: {type: none}
   numerics: {flux: roe_muscl}
   rans:
     turbulence: sa
     linear_solver: fgmres
     preconditioner: multigrid
     multigrid: {levels: 5}

Set :cfg:`parallel.keep_lines` when a block is split over several partitions, so that the implicit lines stay whole.

When to stop
------------

The run ends when the residual has dropped by :cfg:`rans.tolerance`. With a limiter the residual often stalls although the
forces have converged. Then stop on the forces:

.. code-block:: yaml

   solver: {mode: rans}
   sgs: {model: none}
   wall_model: {type: none}
   flow: {ref_area: 1.0}
   rans:
     force_convergence:
       criteria:
         - {field: CL, tolerance: 1.0e-4, window: 200}
         - {field: CD, tolerance: 1.0e-6, window: 200}

All criteria must hold at once. ``window`` should cover several oscillations of the forces.

.. _user-transonic-start:

Starting a transonic case
-------------------------

The shock has to form before a high CFL pays off. If a transonic run neither diverges nor settles, do it in two steps:

#. Run 100–200 iterations with a low CFL limit and a *loose* linear solver. A more accurate one can overshoot while the shock moves.
#. Continue from :cfg:`run.restart_file` with a high CFL, which converges the wake.

.. code-block:: yaml

   solver: {mode: rans}
   sgs: {model: none}
   wall_model: {type: none}
   numerics: {flux: roe_muscl, limiter: van_albada}
   rans:
     turbulence: sa
     linear_solver: fgmres
     max_iterations: 150
     cfl_start: 5.0         # step 2: 1000
     cfl_max: 200.0         # step 2: 5000
     krylov_restart: 40     # step 2: 60
     krylov_sweeps: 4       # step 2: 8

These values are from the NACA 64A010 at Mach 0.796 (:src:`verification/ct6.py`). The script does both steps on every other grid line and copies the result to
the full grid, which is cheaper still.

If the run diverges
-------------------

#. Lower :cfg:`rans.cfl_max` to 100–200 (the CRM uses 200), then :cfg:`rans.cfl_start`.
#. For supersonic starts, set :cfg:`rans.jacobian` ``rusanov``. The Roe operator diverges on the Mach 3.9 duct.
#. Check the grid with ``info`` and the boundary conditions in the first output.

More in :doc:`troubleshooting`; the algorithm is described in :doc:`/theory/implicit_solver`.
