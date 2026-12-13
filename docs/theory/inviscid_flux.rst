Inviscid fluxes
===============

Two schemes are available (:cfg:`numerics.flux`): a kinetic-energy-preserving central flux with sensor-controlled
dissipation for LES, and an upwind Roe flux with MUSCL reconstruction for RANS and URANS.

.. _theory-keep:

KEEP-PE central flux (LES)
--------------------------

``keep_pe`` is the split form of :cite:t:`shima2021`, which preserves kinetic energy and pressure equilibrium
discretely. With the face averages :math:`\bar\rho, \bar{\vc u}, \bar p` and the mass flux
:math:`C = \bar\rho\,\bar{\vc u}\cdot\vc S`,

.. math::
   :label: keep

   F_\rho &= C \\
   \vc F_{\rho u} &= C\,\bar{\vc u} + \bar p\,\vc S \\
   F_{\rho E} &= C\,\half\,\vc u_L\cdot\vc u_R + \frac{\bar p\,\bar{\vc u}\cdot\vc S}{\gamma-1}
        + \half\big(p_L\,\vc u_R\cdot\vc S + p_R\,\vc u_L\cdot\vc S\big).

It is second-order accurate and adds no numerical dissipation. Source: :src:`numerics/kernels.py:keep_pe_flux`.

.. _theory-sensor:

Shock sensor
~~~~~~~~~~~~

Shocks need dissipation, which is added face by face with a weight
:math:`\varphi = \max(\theta_L, \theta_R)`:

.. math::
   :label: sensorflux

   \vc F = \vc F_{KEEP} - \half\,\varphi\,\vc D(\vc U_L, \vc U_R).

The default sensor ``ducros_pressure`` multiplies a Ducros sensor :cite:p:`ducros1999` by a second-difference
sensor in the manner of :cite:t:`jameson1981`, and is zero in expansion:

.. math::
   :label: sensor

   \theta &= \frac{(\nabla\cdot\vc u)^2 + \varepsilon}{(\nabla\cdot\vc u)^2 + |\nabla\times\vc u|^2 + \varepsilon}
             \ \min(1,\ g\,\psi)\quad\text{if } \nabla\cdot\vc u \le \sqrt\varepsilon,\ \text{else } 0 \\
   \psi &= \max_{d\in\{i,j,k\}}\ \max_{q\in\{p,\rho\}}\ \frac{|q_{d+} - 2q + q_{d-}|}{q_{d+} + 2q + q_{d-}}

with :math:`g` = :cfg:`numerics.sensor_pressure_gain` and :math:`\varepsilon` = :cfg:`numerics.sensor_eps`.
The second difference is :math:`O(h^2)` in smooth flow and :math:`O(1)` at a shock, so the scheme keeps second
order. The plain Ducros sensor (``sensor: ducros``) is :math:`O(1)` in smooth irrotational flow and reduces
the scheme to first order there (:ref:`finding-sensor`).

Dissipation
~~~~~~~~~~~

:cfg:`numerics.dissipation` selects :math:`\vc D`:

* ``rusanov``: :math:`\max_{L,R}(|u_n| + a)\,|\vc S|\,(\vc U_R - \vc U_L)`.
* ``roe``: :math:`|\tilde{\vc A}|\,(\vc U_R - \vc U_L)\,|\vc S|` with Roe averages :cite:p:`roe1981,toro2009`. The
  acoustic eigenvalues have the entropy fix of :cite:t:`harten1983`,

  .. math::
     :label: harten

     |\lambda| \leftarrow \frac{\lambda^2 + \delta^2}{2\delta}\quad\text{for } |\lambda| < \delta,
     \qquad \delta = \epsilon\,\tilde a,

  with :math:`\epsilon` = :cfg:`numerics.entropy_fix`.

Wall and slip faces receive no dissipation in this scheme.

.. _theory-roemuscl:

Roe flux with MUSCL reconstruction (RANS)
-----------------------------------------

``roe_muscl`` is

.. math::
   :label: roemuscl

   \vc F = \half\big[\vc F_c(\vc W_L^f) + \vc F_c(\vc W_R^f)\big]
           - \half\,|\tilde{\vc A}|\,(\vc U_R^f - \vc U_L^f)\,|\vc S|

with primitive variables reconstructed from two cells on each side. For the left state, with the backward
difference :math:`\delta^- = \vc W_i - \vc W_{i-1}` and the forward difference :math:`\delta^+ = \vc W_{i+1} - \vc W_i`:

* :cfg:`numerics.limiter` ``none``, the unlimited κ-scheme:

  .. math::
     :label: kappa

     \vc W_L^f = \vc W_i + \tfrac{1}{4}\big[(1-\kappa)\,\delta^- + (1+\kappa)\,\delta^+\big],

  where :math:`\kappa` is :cfg:`numerics.muscl_kappa` (default 1/3, as in CFL3D);
* ``van_albada``, the smooth limited slope of :cite:t:`vanalbada1982`:

  .. math::
     :label: albada

     \vc W_L^f = \vc W_i + \half\,\frac{\delta^-\big((\delta^+)^2 + e\big) + \delta^+\big((\delta^-)^2 + e\big)}
         {(\delta^-)^2 + (\delta^+)^2 + 2e},

  with :math:`e = (\epsilon W_{ref})^2` and :math:`\epsilon` = :cfg:`numerics.muscl_eps`.

If a reconstructed density or pressure is not positive, the face falls back to the two cell values. The limiter
clips smooth extrema, such as a leading-edge suction peak, so the turbulence-model verification cases use ``none``;
transonic cases need the limiter.

:cfg:`numerics.entropy_fix_linear` extends the fix :eq:`harten` to the entropy and shear waves. It removes the
non-differentiable point of :math:`|u_n|` at :math:`u_n = 0`, which the :doc:`linearized solver <lfd_flutter>` needs.

Source: :src:`numerics/kernels.py:muscl`, :src:`numerics/kernels.py:roe_dissipation`.

.. _theory-wallflux:

Impermeable-wall flux
~~~~~~~~~~~~~~~~~~~~~

In this scheme wall and slip faces carry only pressure, :math:`\vc F = (0,\ p_w\vc S,\ p_w\vc v_g\cdot\vc S)`, where
:math:`\vc v_g` is the velocity of the face on a moving grid. The wall pressure solves the Riemann problem of a
reflecting wall with the state of the first cell; :math:`u_n` is its velocity into the wall relative to the face:

.. math::
   :label: pwall

   p_w = \begin{cases}
      p + \rho a\,u_n & u_n \ge 0 \quad\text{(acoustic compression)}\\[2pt]
      p\,\Big(1 + \dfrac{\gamma-1}{2}\dfrac{u_n}{a}\Big)^{2\gamma/(\gamma-1)} & u_n < 0 \quad\text{(isentropic expansion)}
   \end{cases}

Both branches have the same slope at :math:`u_n = 0`. A central average of mirrored states would
convect momentum through the wall whenever the first cell has a wall-normal velocity (:ref:`finding-wallflux`).
Source: :src:`numerics/kernels.py:wall_pressure`.

Explicit time integration (LES)
-------------------------------

LES runs use the three-stage, third-order strong-stability-preserving Runge–Kutta scheme
:cite:p:`gottlieb2001`:

.. math::
   :label: ssprk3

   \vc U^{(1)} &= \vc U^n + \Delta t\,\vc L(\vc U^n) \\
   \vc U^{(2)} &= \tfrac{3}{4}\vc U^n + \tfrac{1}{4}\big[\vc U^{(1)} + \Delta t\,\vc L(\vc U^{(1)})\big] \\
   \vc U^{n+1} &= \tfrac{1}{3}\vc U^n + \tfrac{2}{3}\big[\vc U^{(2)} + \Delta t\,\vc L(\vc U^{(2)})\big]

with :math:`\vc L = \vc R/V`. Without a fixed :cfg:`run.dt`, the step is the minimum over all cells of

.. math::
   :label: cfl

   \Delta t = \mathrm{CFL}\,\frac{V}{\Lambda},\qquad
   \Lambda = \sum_{d}\big(|\vc u\cdot\vc S_d| + a|\vc S_d|\big)
       + 2\nu_{e}\max\!\Big(\tfrac{4}{3}, \tfrac{\gamma}{Pr}\Big)\sum_d\frac{|\vc S_d|^2}{V},

with :math:`\vc S_d` the mean area vector of the cell along direction :math:`d` and :math:`\nu_e` the effective
kinematic viscosity. Source: :src:`numerics/kernels.py:k_dt`, :src:`numerics/integrator.py:SSPRK3`.

.. _theory-massflux:

Constant mass flux
~~~~~~~~~~~~~~~~~~

Periodic channels are driven by :cfg:`forcing.type` ``constant_mass_flux``. After each step, a uniform momentum increment
restores the bulk momentum to :cfg:`forcing.target` and leaves the internal energy unchanged. The equivalent
force per unit volume is recorded. In a statistically steady channel of half-height :math:`h` it balances the wall
shear, :math:`f h = \tau_w`, which gives a second, independent measure of :math:`u_\tau`.
Source: :src:`numerics/integrator.py:apply_mass_flux_control`.
