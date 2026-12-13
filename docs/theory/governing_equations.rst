Governing equations
===================

The solver advances the compressible Navier–Stokes equations for a calorically perfect gas, filtered (LES) or
Reynolds-averaged (RANS), with an eddy viscosity as the only turbulence closure:

.. math::
   :label: ns

   \pd{\rho}{t} + \nabla\cdot(\rho\vc u) &= 0 \\
   \pd{\rho\vc u}{t} + \nabla\cdot(\rho\vc u\otimes\vc u + p\vc I) &= \nabla\cdot\vc\tau + \rho\vc f \\
   \pd{\rho E}{t} + \nabla\cdot\big[(\rho E + p)\vc u\big] &= \nabla\cdot(\vc\tau\cdot\vc u + k\nabla T) + \rho\vc f\cdot\vc u

with :math:`E = c_v T + \half|\vc u|^2` and

.. math::
   :label: stress

   \vc\tau = (\mu+\mu_t)\Big(\nabla\vc u + \nabla\vc u^T - \tfrac{2}{3}(\nabla\cdot\vc u)\vc I\Big),
   \qquad k = c_p\left(\frac{\mu}{Pr} + \frac{\mu_t}{Pr_t}\right).

The eddy viscosity comes from a :ref:`subgrid model <theory-sgs>` in LES or from
:doc:`Spalart–Allmaras <spalart_allmaras>` in RANS. The turbulent kinetic energy is neglected in the normal
stresses and in the total energy. SA-QCR2000 adds a quadratic term to :math:`\vc\tau`
(:ref:`theory-qcr`).

.. _theory-nondim:

Nondimensional form
-------------------

The references are density :math:`\rho_r`, velocity :math:`U_r = M a_r`, temperature :math:`T_r` and length
:math:`L_r`:

.. math::

   \rho^* = \frac{\rho}{\rho_r},\quad \vc u^* = \frac{\vc u}{U_r},\quad T^* = \frac{T}{T_r},\quad
   p^* = \frac{p}{\rho_r U_r^2},\quad t^* = \frac{t\,U_r}{L_r}.

Dropping the stars, equations :eq:`ns` keep their form with

.. math::
   :label: nondim

   p = \rho R T,\qquad R = \frac{1}{\gamma M^2},\qquad c_v = \frac{R}{\gamma-1},\qquad c_p = \gamma c_v,
   \qquad \mu = \frac{1}{Re}\,\frac{\mu(T)}{\mu(T_r)}.

The free stream is therefore :math:`\rho = |\vc u| = T = 1`, :math:`p_\infty = 1/(\gamma M^2)` and the dynamic
pressure is :math:`q_\infty = \half`. With the angle of attack :math:`\alpha` (:cfg:`flow.alpha`) and
:math:`\beta` (:cfg:`flow.beta`),

.. math::

   \vc u_\infty = (\cos\alpha\cos\beta,\ \sin\alpha\cos\beta,\ \sin\beta).

Grids with z up therefore set the angle of attack through :cfg:`flow.beta`, with :cfg:`flow.lift_axis` ``z``.

Viscosity laws
--------------

:cfg:`gas.viscosity` selects :math:`\mu(T)/\mu(T_r)`:

.. list-table::
   :widths: 25 75

   * - ``sutherland``
     - :math:`T^{3/2}\,(1+S)/(T+S)`, with :math:`S` = :cfg:`gas.sutherland_s` / :cfg:`flow.temperature`
   * - ``power``
     - :math:`T^{n}`, with :math:`n` = :cfg:`gas.power_exponent`
   * - ``constant``
     - 1

Source: :src:`config.py:CaseConfig`, :src:`physics/gas.py:GasModel`.
