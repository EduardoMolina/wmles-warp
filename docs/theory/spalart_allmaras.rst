Spalart–Allmaras turbulence model
=================================

RANS and URANS use the negative Spalart–Allmaras model :cite:p:`spalart1992,allmaras2012` (SA-neg without trip
term), with two optional corrections. The working variable :math:`\nut` obeys

.. math::
   :label: sa

   \frac{\mathrm{D}\nut}{\mathrm{D}t} = P - D + \frac{1}{\sigma}\Big[\nabla\cdot\big((\nu + \nut f_n)\nabla\nut\big)
      + c_{b2}|\nabla\nut|^2\Big],\qquad
   \mu_t = \begin{cases}\rho\nut f_{v1} & \nut > 0\\ 0 & \nut \le 0\end{cases}

Source terms
------------

For :math:`\nut \ge 0`, with :math:`\chi = \nut/\nu`, vorticity magnitude :math:`\Omega` and wall distance :math:`d`:

.. math::
   :label: sasource

   P &= c_{b1}(1 - f_{t2})\tilde S\nut,\qquad
   D = \Big(c_{w1}f_w - \frac{c_{b1}}{\kappa^2}f_{t2}\Big)\Big(\frac{\nut}{d}\Big)^2,\qquad f_n = 1 \\
   f_{v1} &= \frac{\chi^3}{\chi^3 + c_{v1}^3},\qquad f_{v2} = 1 - \frac{\chi}{1+\chi f_{v1}},\qquad
   f_{t2} = c_{t3}e^{-c_{t4}\chi^2} \\
   f_w &= g\Big(\frac{1 + c_{w3}^6}{g^6 + c_{w3}^6}\Big)^{1/6},\qquad g = r + c_{w2}(r^6 - r),\qquad
   r = \min\Big(\frac{\nut}{\tilde S\kappa^2d^2},\ 10\Big)

The modified vorticity is kept positive as in :cite:t:`allmaras2012`. With
:math:`\bar S = \nut f_{v2}/(\kappa^2d^2)`,

.. math::
   :label: stilde

   \tilde S = \begin{cases}
      \Omega + \bar S & \bar S \ge -c_{v2}\Omega \\[2pt]
      \Omega + \dfrac{\Omega\,(c_{v2}^2\Omega + c_{v3}\bar S)}{(c_{v3} - 2c_{v2})\Omega - \bar S} & \text{otherwise.}
   \end{cases}

For :math:`\nut < 0`:

.. math::
   :label: saneg

   P = c_{b1}(1 - c_{t3})\Omega\nut,\qquad D = -c_{w1}\Big(\frac{\nut}{d}\Big)^2,\qquad
   f_n = \frac{c_{n1} + \chi^3}{c_{n1} - \chi^3}.

The constants below are read from the source when the manual is built; ``CR1``–``CR3`` belong to the rotation
correction.

.. live-constants:: numerics/sa.py

Discretization
--------------

Convection is first-order upwind in advective form, as in the TMR verification codes, and diffusion uses the
two-point normal derivative. With :math:`\nut_f` the face average:

.. math::
   :label: sadisc

   V\frac{\dd\nut_i}{\dd t} = &-\sum_f \min(u_f,0)\,(\nut_j - \nut_i) + V(P - D) \\
     &+ \frac{1}{\sigma}\sum_f\big[\nu_f + (\nut f_n)_f + c_{b2}(\nut_f - \nut_i)\big](\nut_j - \nut_i)
       \frac{\vc S\cdot\vc d}{|\vc d|^2}.

Here :math:`u_f` is the outward volume flux through the face. The identity
:math:`c_{b2}|\nabla\nut|^2 = c_{b2}[\nabla\cdot(\nut\nabla\nut) - \nut\nabla^2\nut]` gives the
:math:`c_{b2}(\nut_f - \nut_i)` term. First-order convection makes :math:`\nut` first-order accurate and keeps the
mean flow second-order, which manufactured solutions confirm (:doc:`/verification/results`).

Source: :src:`numerics/sa.py:sa_kernels`; :src:`numerics/sa.py:sa_source_numpy` is the reference for the source term.

Rotation and curvature (SA-RC)
------------------------------

``sa-rc`` multiplies the production by the rotation function of :cite:t:`shur2000`:
:math:`P = c_{b1}(f_{r1} - f_{t2})\tilde S\nut` with

.. math::
   :label: rc

   &f_{r1} = (1+c_{r1})\frac{2r^*}{1+r^*}\big[1 - c_{r3}\tan^{-1}(c_{r2}\tilde r)\big] - c_{r1} \\
   &r^* = \frac{S}{\Omega},\qquad
   \tilde r = \frac{2\Omega_{ik}S_{jk}}{D^4}\frac{\mathrm{D}S_{ij}}{\mathrm{D}t},\qquad
   D^2 = \half(S^2 + \Omega^2).

:math:`\mathrm{D}S_{ij}/\mathrm{D}t = \vc u\cdot\nabla S_{ij}` is the steady part only, so SA-RC is rejected together with
moving grids. Source: :src:`numerics/sa.py:sa_rotation_numpy`.

.. _theory-qcr:

Quadratic constitutive relation (QCR2000)
-----------------------------------------

``sa-qcr2000`` :cite:p:`spalart2000` adds to the turbulent stress :math:`\vc\tau_t` of :eq:`stress`

.. math::
   :label: qcr

   \vc\tau_t \leftarrow \vc\tau_t - C_{cr1}(\vc O\vc\tau_t - \vc\tau_t\vc O),\qquad
   \vc O = \frac{\nabla\vc u - \nabla\vc u^T}{\sqrt{g_{mn}g_{mn}}},\qquad C_{cr1} = 0.3,

in the momentum and energy fluxes. It produces the normal-stress anisotropy that drives corner vortices, which a
linear eddy-viscosity model cannot represent. ``sa-rc-qcr2000`` combines both corrections.
