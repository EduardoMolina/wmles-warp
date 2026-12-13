Troubleshooting
===============

Setup errors
------------

.. list-table::
   :widths: 42 58
   :header-rows: 1

   * - Message or symptom
     - Cause and remedy
   * - ``unknown key(s) [...]; allowed: [...]``
     - Misspelt or misplaced key. The message lists the valid ones
   * - ``expected number, got '1e7'``
     - YAML read the value as text. Write ``1.0e+7``
   * - ``faces without boundary condition or interface: ...``
     - Either an entry is missing in ``boundaries``, or an interface was not found because the nodes do not match
   * - An imported interface has no geometric match
     - The two sides of the interface in the grid file differ. Check the export of the grid
   * - ``... needs sgs.model: none``
     - The implicit modes require ``sgs: {model: none}`` and ``wall_model: {type: none}``
   * - Device not available
     - ``parallel.devices`` names a GPU that Warp does not see

The run diverges
----------------

LES
  Check the minimum volume and the first output. Lower :cfg:`numerics.cfl` to 0.5. An impulsive start near walls produces strong
  transients in the first steps; they should decay.

RANS
  Lower :cfg:`rans.cfl_max`, use ``jacobian: rusanov`` for supersonic starts. The log reports each retry after a non-finite linear
  solution; three failed retries stop the run.

URANS
  Start from a converged steady solution and reduce :cfg:`run.dt`.

The residual stops falling
--------------------------

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Observation
     - Likely reason
   * - Stall after 4–6 orders with ``van_albada``
     - Limiter noise. Stop on the forces (:doc:`rans`)
   * - Sweeps always at their maximum
     - The linear system is hard to solve: use multigrid or FGMRES
   * - FGMRES reports ``stalled``
     - Raise :cfg:`rans.krylov_restart`, or use the multigrid preconditioner
   * - Transonic run never settles
     - The shock is still moving. Start in two steps (:ref:`user-transonic-start`)
   * - Residual remains only in the first cells along a wake cut
     - Thin cells on both sides of a block interface converge slowly. Raise :cfg:`rans.cfl_max` once the shock is in place
   * - Residual oscillates, forces too
     - The flow may be unsteady. Try URANS

Results look wrong
------------------

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Observation
     - Check
   * - C\ :sub:`L`, C\ :sub:`D` are ``nan``
     - :cfg:`flow.ref_area` is not set
   * - Lift appears as side force
     - :cfg:`flow.lift_axis` and the choice of ``alpha`` or ``beta``
   * - Pressure drag too high in subsonic flow
     - Limiter: use ``limiter: none``
   * - Friction velocity too low in WMLES
     - Exchange point too close to the wall (:doc:`les`)
   * - Huge wing deflection
     - Units of :cfg:`aeroelastic.q_inf`
   * - Skin friction offset on a flat plate
     - Inflow type: use ``inflow_total``

The first run is slow
---------------------

Warp compiles the kernels at their first use and caches them. Later runs start at once unless kernels or precision change.
