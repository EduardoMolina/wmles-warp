Wall models
===========

On a ``wall_modeled`` face the grid does not resolve the inner layer. The model receives the wall-parallel
velocity :math:`U`, temperature :math:`T_e` and pressure :math:`p` at an exchange point at height :math:`h`, and
returns the wall shear stress :math:`\tau_w` and heat flux :math:`q_w`. They replace the viscous flux
:eq:`viscflux` on the face:

.. math::
   :label: wmflux

   \vc F_v = \pm\big(0,\ \tau_w\,\hat{\vc t}\,|\vc S|,\ q_w|\vc S|\big),\qquad
   q_w = k\,\pd{T}{n}\Big|_w,

where :math:`\hat{\vc t}` is the direction of the wall-parallel velocity, :math:`\vc n` points into the fluid, and
the sign follows the orientation of the face. The inviscid flux sees an impermeable slip wall.

The exchange point is the centroid of cell :cfg:`wall_model.exchange.cell_index` (1 is the wall cell) or, with
:cfg:`wall_model.exchange.distance`, of the first cell whose centroid is at least that far from the wall. Its height controls the error of the wall shear stress more than any other
setting (:ref:`finding-exchange`).

.. _theory-eqwm:

Equilibrium model
-----------------

``equilibrium_ode`` solves the thin-boundary-layer equations without convection, pressure gradient and time
derivative :cite:p:`kawai2012,bocquet2012`:

.. math::
   :label: eqwm

   &\frac{\dd}{\dd y}\Big[(\mu+\mu_t)\frac{\dd u}{\dd y}\Big] = 0 \\
   &\frac{\dd}{\dd y}\Big[(\mu+\mu_t)\,u\,\frac{\dd u}{\dd y} + k_e\frac{\dd T}{\dd y}\Big] = 0,\qquad
   k_e = c_p\Big(\frac{\mu}{Pr} + \frac{\mu_t}{Pr_t}\Big)

with a mixing-length eddy viscosity and van Driest damping in semi-local units

.. math::
   :label: mixlength

   \mu_t = \kappa\rho y\sqrt{\frac{\tau_w}{\rho}}\,\Big[1 - e^{-y^*/A^+}\Big]^2,\qquad
   y^* = \frac{y\sqrt{\rho\tau_w}}{\mu},\qquad \kappa = 0.41,\ A^+ = 17 .

Boundary conditions are :math:`u(0) = 0`, :math:`u(h) = U`, :math:`T(h) = T_e`, and either :math:`T(0) = T_w` or
:math:`\dd T/\dd y(0) = 0`; the pressure is constant across the layer. Both equations integrate once, which leaves
only quadratures:

.. math::
   :label: eqwmint

   \tau_w = \frac{U}{\displaystyle\int_0^h \frac{\dd y}{\mu+\mu_t}},\qquad
   q_w = \frac{T_e - T_w + \displaystyle\int_0^h \frac{\tau_w u}{k_e}\,\dd y}{\displaystyle\int_0^h\frac{\dd y}{k_e}}.

For an adiabatic wall :math:`q_w = 0`. The integrals use the trapezoidal rule on :cfg:`wall_model.n_points` points with geometric stretching
:cfg:`wall_model.stretching`. Since :math:`\mu_t` depends on :math:`\tau_w` and :math:`T`, the solution is a fixed-point
iteration without damping: :cfg:`wall_model.iterations` iterations from the algebraic model at the start of a run,
:cfg:`wall_model.iterations_warm` from the previous :math:`\tau_w` afterwards. One GPU thread handles one wall face.

Algebraic model
---------------

``algebraic`` solves Reichardt's law :cite:p:`reichardt1951` for :math:`u_\tau` with Newton's method, with
properties at the wall:

.. math::
   :label: reichardt

   \frac{U}{u_\tau} = \frac{\ln(1 + 0.4\,y^+)}{0.4} + 7.8\Big(1 - e^{-y^+/11} - \frac{y^+}{11}e^{-y^+/3}\Big),
   \qquad y^+ = \frac{h u_\tau}{\nu_w},

and takes the heat flux of an isothermal wall from the Crocco–Busemann relation with recovery factor
:math:`r = Pr^{1/3}`:

.. math::
   :label: crocco

   q_w = \frac{c_p}{Pr}\,\frac{\tau_w}{U}\,(T_{aw} - T_w),\qquad T_{aw} = T_e + r\,\frac{U^2}{2c_p} .

When the models are evaluated
-----------------------------

By default once per time step, in the first Runge–Kutta stage (:cfg:`wall_model.update` ``step``). The stored
:math:`\tau_w` and :math:`q_w` are part of the restart file, so a resumed run continues warm-started.

Source: the kernels :src:`numerics/kernels.py:wm_equilibrium` and :src:`numerics/kernels.py:wm_algebraic`, and the
numpy reference :src:`wallmodel/reference.py:equilibrium_model` that tests require them to match to 1e-10.
