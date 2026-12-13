Boundary conditions
===================

Every block face that is not an interface needs a boundary condition. Entries select faces by name, by patch label of the
grid file, or both, and optionally by block. If several entries match, the last one wins.

.. code-block:: yaml

   boundaries:
     - {faces: [imin, imax, jmin, jmax, kmin, kmax], type: farfield}
     - {faces: [jmin], block: [1, 2], type: wall, thermal: isothermal, T_wall: 1.0}
     - {patches: [symmetry_y_strong], type: slip}

.. list-table::
   :widths: 18 52 30
   :header-rows: 1

   * - Type
     - Use
     - Parameters
   * - ``wall``
     - No-slip wall resolved by the grid
     - ``thermal``, ``T_wall``, ``params.u_wall`` (velocity vector)
   * - ``wall_modeled``
     - Wall with a wall model (LES). With ``wall_model.type: none`` it is a no-slip wall
     - ``thermal``, ``T_wall``
   * - ``slip``
     - Symmetry plane or inviscid wall
     - –
   * - ``farfield``
     - Free stream through Riemann invariants; inflow and outflow
     - –
   * - ``inflow_total``
     - Subsonic inflow with total conditions, for internal flows and boundary layers
     - ``params.p_total``, ``T_total`` (relative to the free-stream static values), ``direction``; default: free-stream totals
   * - ``inflow``
     - Free-stream density and velocity; whole state if supersonic
     - –
   * - ``outflow``
     - Back pressure; extrapolation if supersonic
     - ``params.p_ratio`` (relative to the free stream, default 1)
   * - ``extrapolate``
     - Supersonic outflow
     - –
   * - ``overset``
     - Values interpolated from another grid (:doc:`overset`)
     - –

A total-condition inflow with a back pressure at the outlet:

.. code-block:: yaml

   boundaries:
     - {patches: [subsonic_inflow_pt], type: inflow_total, params: {p_total: 1.02828, T_total: 1.008}}
     - {patches: [back_pressure], type: outflow, params: {p_ratio: 1.0}}

The formulas are in the :doc:`theory manual </theory/boundary_conditions>`.
