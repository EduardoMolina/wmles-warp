Dual time stepping and moving grids
===================================

Dual time stepping
------------------

With :cfg:`solver.mode` ``urans``, each physical step solves

.. math::
   :label: dualtime

   \vc R^*(\vc Q) = \vc R(\vc Q) - V\big[c_0(\vc Q - \vc Q^n) - c_1(\vc Q^n - \vc Q^{n-1})\big] = 0

with the :doc:`implicit solver <implicit_solver>`. For BDF2 with variable steps and
:math:`\omega = \Delta t/\Delta t_{prev}`,

.. math::
   :label: bdf2

   c_0 = \frac{1+2\omega}{(1+\omega)\Delta t},\qquad c_1 = \frac{\omega^2}{(1+\omega)\Delta t};

the first step and :cfg:`rans.dual_time.scheme` ``bdf1`` use :math:`c_0 = 1/\Delta t`, :math:`c_1 = 0`. The physical time term
belongs to the residual itself, so norms, right-hand sides and matrix-free products contain it. The implicit
operator gains :math:`c_0V` on its diagonal.

Subiterations stop when the unsteady residual has dropped by :cfg:`rans.dual_time.tolerance`, falls below
:cfg:`rans.dual_time.absolute_tolerance`, or after :cfg:`rans.dual_time.max_subiterations`. The pseudo-time CFL of every step starts
at :cfg:`rans.dual_time.cfl_start`, a large number: in a resolved boundary layer the physical step is
itself a local CFL of about 1e5, and a small pseudo-time step would dominate the diagonal and stop the convergence
(:ref:`finding-dualcfl`).

Source: :src:`numerics/implicit.py:bdf_coefficients`, :src:`numerics/implicit.py:ImplicitSolver.step`.

.. _theory-ale:

Moving grids
------------

On cells that follow the grid nodes the equations take the arbitrary Lagrangian–Eulerian form

.. math::
   :label: ale

   \frac{\dd(V\vc U)}{\dd t} = -\sum_f\big(\vc F\cdot\vc S - (\vc v_g\cdot\vc S)\,\vc U\big)_f + \dots

A uniform flow stays uniform only if the face velocities are consistent with the volume changes
:cite:p:`thomas1979`. The volume swept by a face whose nodes move linearly from :math:`\vc x_0` to :math:`\vc x_1` is
computed exactly by Simpson's rule, because the integrand is quadratic in time:

.. math::
   :label: swept

   \delta V_f = \int_0^1\!\!\int_f \delta\vc x\cdot\dd\vc S\,\dd t
      = \tfrac{1}{6}\big[g(\vc x_0) + 4g\big(\tfrac{\vc x_0+\vc x_1}{2}\big) + g(\vc x_1)\big],
   \qquad \delta\vc x = \vc x_1 - \vc x_0 ,

where :math:`g` is the flux of :math:`\delta\vc x` through the bilinear face. The grid velocity then combines swept volumes with
the same coefficients as the state,

.. math::
   :label: gridvel

   (\vc v_g\cdot\vc S)_f = c_0\,\delta V_f^{n+1} - c_1\,\delta V_f^{n},

and the volume changes in the time derivative are sums of the same numbers. This satisfies the discrete GCL to
round-off for BDF1 and BDF2. The Roe flux uses the eigenvalues relative to the face,
:math:`u_n - v_{g,n}` and :math:`u_n - v_{g,n} \pm a`.

Moving grids need ``flux: roe_muscl`` and float64 residuals. Source: :src:`grid/motion.py:swept_volumes`,
:src:`grid/motion.py:MovingGrid`.

.. _theory-modes:

Motion modes
------------

A mode is a displacement field of all grid nodes per unit generalized coordinate:
:math:`\vc X(t) = \vc X_0 + \hat{\vc x}\,q(t)`. Wall nodes follow a plunge translation, a pitch rotation or a natural mode
of the beam, and the volume follows by :ref:`inverse-distance weighting <theory-idw>`. ``motion:`` prescribes
:math:`q(t) = \hat q\sin\omega t` with the reduced frequency :math:`k = \omega L_k/U_\infty`
(:cfg:`motion.k_length` = 0.5 for the usual semichord). Source: :src:`structure/modes.py`.
