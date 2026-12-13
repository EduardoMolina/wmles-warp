Conventions
===========

Indices
-------

* Cell ``c`` lies between nodes ``c`` and ``c+1``; ``nc = nn − 1``.
* Device arrays have ``ng`` ghost layers on every side: **padded = logical + ng**.
* Face arrays follow the low side: face ``p`` separates cells ``p−1`` and ``p``, with its normal towards increasing index.
* Block faces are numbered 0–5 = ``imin, imax, jmin, jmax, kmin, kmax``, so axis = ``f // 2`` and side = ``f % 2``.

Source: :src:`grid/block.py:SubBlock`.

State and signs
---------------

.. list-table::
   :widths: 26 74

   * - ``U``
     - Conservative ``vec5`` :math:`[\rho,\rho u,\rho v,\rho w,\rho E]`, padded
   * - ``W``
     - Primitive ``vec5`` :math:`[\rho,u,v,w,p]`, padded with valid ghosts after ``fill_ghosts``
   * - ``R``
     - :math:`V\,\dd\vc U/\dd t`, interior cells only. Positive means the state grows
   * - ``GU[i, j]``
     - :math:`\partial u_i/\partial x_j`, valid on the padded range minus one layer
   * - Wall heat flux ``q``
     - :math:`k\,\partial T/\partial n` with :math:`\vc n` into the fluid: positive heats the wall
   * - Forces
     - Force of the fluid on the body, in :math:`\rho_\infty U_\infty^2L^2`

Connections
-----------

A connection maps logical node indices of the receiver to the donor, ``idx_d = M @ (idx_r − A0) + B0``, with ``M`` a signed permutation.
Cells map through ``c + 1/2``. Periodic connections also carry the translation.

.. _dev-halo:

Halo exchange
-------------

Every ghost cell is copied from the sub-block whose *interior* contains its donor cell. A ghost whose donor is itself a ghost in ``g``
directions belongs to exchange stage ``g``:

* Stage 0 runs before the boundary conditions.
* Stages 1 and 2 run after them, because they copy edge and corner values that the boundary conditions have just filled.

Index lists are merged per pair of sub-blocks. Pairs on one device use a gather/scatter kernel. Pairs on different devices pack, copy
and unpack. ``force_staged=True`` runs the second path on a single device, so tests cover it without a GPU.
Source: :src:`parallel/halo.py:HaloExchanger`.

Partition independence
----------------------

Results must not depend on the decomposition, bit for bit. This makes parallel bugs visible as a difference of one bit instead of a
plausible result. The rules that keep it true:

#. Never sum over cells in device order. Use :src:`numerics/reductions.py:SumSquares` or the line-wise dot products of
   :src:`numerics/krylov.py`, which add lines on the host in parent-block order.
#. Maxima are safe (:src:`numerics/reductions.py:max_abs`).
#. Round numbers that control the iteration, as the CFL is, if they come from a sum.
#. Apply boundary conditions in a fixed axis order.
#. Write residuals by differencing stored fluxes, not by atomic additions.

Constant-mass-flux forcing is the known exception: it needs a global sum over blocks that can be cut anywhere.

Precision
---------

Differences of coordinates, statistics, forces and norms are float64 in every configuration. Never store coordinates in float32 and
difference them afterwards.
