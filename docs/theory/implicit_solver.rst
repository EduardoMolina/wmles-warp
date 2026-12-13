Implicit solver
===============

Steady RANS and each step of URANS solve :math:`\vc R(\vc Q) = 0` with an implicit pseudo-time iteration. The method
is a mixed-precision defect correction: the residual, in float64 by default, defines the answer, and an
approximate operator, in float32, defines only the path to it.

.. math::
   :label: pseudo

   \Big(\frac{V}{\Delta\tau}\vc I - \pd{\vc R}{\vc Q}\Big)\,\delta\vc Q = \vc R(\vc Q),\qquad
   \vc Q\leftarrow\vc Q + \alpha\,\delta\vc Q .

Pseudo-time step and update
---------------------------

:math:`V/\Delta\tau = \Lambda/\mathrm{CFL}` is local to the cell, with :math:`\Lambda` from :eq:`cfl`. The CFL number
grows as the residual norm falls (switched evolution relaxation, :cite:t:`mulder1985`):

.. math::
   :label: ser

   \mathrm{CFL} = \min\Big[\mathrm{CFL}_{max},\ \mathrm{CFL}_{start}\,\max\Big(1, \Big(\frac{\|\vc R_0\|}{\|\vc R\|}\Big)^{s}\Big)\Big]

with :cfg:`rans.cfl_start`, :cfg:`rans.cfl_max` and :math:`s` = :cfg:`rans.ser_exponent`. The value is rounded to four digits,
so that round-off in the norm cannot change the iteration.

Two safeguards protect the state. The factor :math:`\alpha\le1` limits the relative change of density and pressure
in a cell to :cfg:`rans.relax_limit`. A linear solve that returns a non-finite number is discarded and repeated at a
tenth of the CFL, at most three times.

Approximate operator
--------------------

The operator is the first-order discretization: exact Euler flux Jacobians :math:`\vc A`, first-order dissipation
:math:`\vc E_f` and a thin-layer viscous term. For cell :math:`i` and neighbour :math:`j` across face :math:`f`,

.. math::
   :label: blocks

   \vc O_f &= \half\vc A(\vc Q_j,\vc S) - \vc E_f - \vc K_f\pd{\vc V}{\vc U}\Big|_j \\
   \vc D_i &= \frac{V}{\Delta\tau}\vc I + \sum_f\Big(\vc E_f + \vc K_f\pd{\vc V}{\vc U}\Big|_i\Big)
      + \text{(wall, slip and open-boundary terms)},

where :math:`\vc V = (\rho,\vc u,T)`. The central terms of the cell itself cancel because :math:`\sum_f\vc S_f = 0`.

* :math:`\vc E_f = \frac{\epsilon_i}{2}|\tilde{\vc A}|` (Roe) or :math:`\frac{\epsilon_i}{2}(|u_n|+a)|\vc S|\,\vc I` (Rusanov),
  selected by :cfg:`rans.jacobian`. :math:`\epsilon_i` = :cfg:`rans.implicit_dissipation` is larger than 1 because a
  second-order residual responds more strongly than its first-order operator. The Roe eigenvalues have floors
  (:cfg:`rans.jacobian_entropy_fix`, :cfg:`rans.jacobian_entropy_fix_linear`).
* The viscous block acts on :math:`(\rho,\vc u,T)`, not on :math:`\rho E`, since heat conduction couples the energy equation to
  density and momentum through :math:`T`.
* Walls, slip faces, ``outflow`` and ``inflow_total`` are linearized. The far field is explicit.

.. _theory-lines:

Line relaxation
---------------

Boundary-layer cells couple strongly along the wall-normal direction, so the linear system is relaxed along whole grid
lines. Each line is a block-tridiagonal system with 5×5 blocks, factored once per iteration and solved by forward and
backward substitution; the other neighbours enter the right-hand side. With :cfg:`rans.smoother` ``zebra``, lines
are coloured red and black and each colour uses the latest values of the other. Sweeps stop when

.. math::
   :label: sweepstop

   \max|\delta\vc Q^{m} - \delta\vc Q^{m-1}| \le \texttt{sweep\_tolerance}\cdot\max|\delta\vc Q^{m}| ,

between :cfg:`rans.min_sweeps` and :cfg:`rans.sweeps`.

The SA equation uses the same lines with scalar blocks. Its diagonal contains the positive part of the exact
derivative :math:`\partial(D-P)/\partial\nut`, evaluated by finite differences (:ref:`finding-saderiv`).

Source: :src:`numerics/implicit.py:ImplicitSolver`, :src:`grid/partition.py:line_axes`.

.. _theory-krylov:

Newton–Krylov
-------------

:cfg:`rans.linear_solver` ``fgmres`` replaces the relaxation by flexible GMRES :cite:p:`saad1993` with right
preconditioning. The matrix-vector product differentiates the full second-order residual
:math:`\vc F = \vc R` :cite:p:`knoll2004`:

.. math::
   :label: jfnk

   \vc J\vc z = \frac{V}{\Delta\tau}\vc z - \frac{\vc F(\vc X + \varepsilon\vc z) - \vc F(\vc X)}{\varepsilon},\qquad
   \varepsilon = \frac{\texttt{fd\_epsilon}}{\max_{i,c}|z_{ic}|/X_{ref,c}} .

* The unknown is :math:`\vc X = (\vc Q, \nut)`, coupled.
* The preconditioner is a few line sweeps (:cfg:`rans.krylov_sweeps`) or one multigrid cycle.
* Vectors are measured by the pseudo-time update they would cause:
  :math:`\langle\vc x,\vc y\rangle = \sum_{i,c} x_{ic}y_{ic}\,/\,(V_i/\Delta\tau_i\,X_{ref,c})^2`.
* The solve stops at the relative drop :cfg:`rans.krylov_tolerance` or after :cfg:`rans.krylov_restart` vectors. If it
  has reduced the residual by less than 1 % (:cfg:`rans.krylov_stall`), the plain preconditioner step is used.

As the CFL grows the iteration becomes an inexact Newton method. Source: :src:`numerics/krylov.py:FGMRES`.

.. _theory-multigrid:

Linear multigrid
----------------

A geometric multigrid cycle solves the linear system (``linear_solver: multigrid``) or preconditions FGMRES
(``preconditioner: multigrid``). Coarse grids keep every other node, block by block, along the axes with
enough cells.

* **Restriction** of the residual is the sum over the children, since :math:`\vc R` is integrated over the volume.
* **Prolongation** is injection of the parent value, the exact transpose of the restriction.
* **Coarse operators** are assembled on the coarse grid from volume-averaged :math:`\vc U` and :math:`\mu_t`, which
  gives the viscous term its correct scaling with cell size.
* **Pseudo-time term**: the coarse value is the sum of the children's :math:`V/\Delta\tau`, its Galerkin operator. The
  coarse cell's own value is about half of that, and the correction then overshoots by up to a factor of two
  (:ref:`finding-mgmass`).

Source: :src:`numerics/multigrid.py:Multigrid`, :src:`grid/coarsen.py`.

Stopping criteria
-----------------

The steady iteration stops when the residual norm has dropped by :cfg:`rans.tolerance`, or when every criterion in
:cfg:`rans.force_convergence` holds at once. A criterion on a force or moment :math:`\phi` with window :math:`N` is

.. math::
   :label: forcestop

   \half\Big(\max_{n-N..n}\phi - \min_{n-N..n}\phi\Big) \le \texttt{tolerance}.

Source: :src:`post/convergence.py`.
