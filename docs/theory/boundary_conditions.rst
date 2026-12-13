Boundary conditions
===================

Boundary conditions fill the ghost cells of the primitive state; the interior scheme then needs no special cases
except at walls. :math:`\vc n` is the outward normal, subscript :math:`i` the interior cell and :math:`g` the ghost
cell. On a moving grid, normal velocities are relative to the face. Source: :src:`numerics/kernels.py:k_bc`.

Walls and symmetry
------------------

.. list-table::
   :widths: 22 78
   :header-rows: 1

   * - Type
     - Ghost state
   * - ``wall``
     - :math:`\vc u_g = 2\vc u_w - \vc u_i`, :math:`p_g = p_i`, and :math:`T_g = T_i` (adiabatic) or
       :math:`T_g = \max(2T_w - T_i,\ 0.1\,T_w)` (isothermal)
   * - ``slip``
     - :math:`\vc u_g = \vc u_i - 2(\vc u_i\cdot\vc n)\vc n`, :math:`\rho` and :math:`p` mirrored
   * - ``wall_modeled``
     - as ``slip``; the viscous flux comes from the :doc:`wall model <wall_models>`

With ``roe_muscl`` the inviscid flux on these faces is the impermeable-wall flux of :ref:`theory-wallflux`.

Far field
---------

``farfield`` uses the Riemann invariants normal to the boundary. The outgoing one comes from the interior and the
incoming one from the free stream:

.. math::
   :label: riemann

   R^\pm = u_n \pm \frac{2a}{\gamma-1},\qquad u_{n,b} = \half(R^+ + R^-),\qquad a_b = \frac{\gamma-1}{4}(R^+ - R^-).

In supersonic flow both come from the same side. Entropy and tangential velocity come from upstream: the
free stream for inflow (:math:`u_{n,b} < 0`), the interior for outflow. In the implicit modes the two sides are blended,

.. math::
   :label: ffblend

   \phi_b = w\,\phi_i + (1-w)\,\phi_\infty,\qquad w = \half\Big[1 + \tanh\frac{u_{n,b}}{0.05\,a_b}\Big],

because an abrupt switch at :math:`u_n = 0`, as on a far field parallel to the flow, keeps a steady iteration
from converging (:ref:`finding-farfield`).

Inflow and outflow
------------------

``inflow_total``
  Subsonic inflow with total pressure :math:`p_0`, total temperature :math:`T_0` and flow direction
  :math:`\vc d` given :cite:p:`carlson2011`. With the outgoing invariant :math:`R^+` from the interior and
  :math:`c = \vc d\cdot\vc n < 0`, the boundary sound speed solves

  .. math::
     :label: inflowtotal

     a_b^2 + \tfrac{\gamma-1}{2}q^2 = \gamma R\,T_0,\qquad q\,c = R^+ - \frac{2a_b}{\gamma-1},

  a quadratic whose larger root is taken. The speed :math:`q` is limited to sonic, and the pressure follows from
  the isentropic relation :math:`p_b = p_0 (T_b/T_0)^{\gamma/(\gamma-1)}`.

``outflow``
  Imposes the back pressure :math:`p_b` and extrapolates density and velocity; a supersonic outflow extrapolates
  everything.

``inflow``
  Imposes the free-stream density and velocity and extrapolates the pressure; a supersonic inflow imposes the whole
  free stream. Use ``inflow_total`` for boundary-layer cases (:ref:`finding-inflow`).

``extrapolate``
  Copies the first cell (supersonic outflow).

``dirichlet``
  Exact states from a Python function, for verification only.

Turbulence variable
-------------------

:math:`\nut = 0` at walls (ghost :math:`-\nut_i`), mirrored at slip faces, :math:`\nut_\infty = 3\nu_\infty`
(:cfg:`rans.nut_inf_ratio`) where the flow enters and extrapolated where it leaves, with a smooth blend in
:math:`u_n/a` of the same width as :eq:`ffblend`.
