Linearized frequency domain and flutter
=======================================

Linearized equations
--------------------

Small harmonic motions about a steady state need no time stepping. With :math:`\vc X = \vc X_0 + \hat{\vc x}e^{st}` and
:math:`\vc Q = \vc Q_0 + \hat{\vc q}e^{st}`, linearizing the moving-grid equations :eq:`ale` gives one complex linear
system per mode and frequency:

.. math::
   :label: lfd

   \Big[sV - \pd{\vc R}{\vc Q}\Big]\hat{\vc q}
      = \pd{\vc R}{\vc X}\hat{\vc x} + s\Big(\pd{\vc R}{\dot{\vc X}}\hat{\vc x} - \vc Q_0\pd{V}{\vc X}\hat{\vc x}\Big),
   \qquad s = i\omega .

:math:`\nut` is part of :math:`\hat{\vc q}`. Nothing in :eq:`lfd` is derived by hand:

* :math:`\partial\vc R/\partial\vc Q` acts through finite differences of the full residual, one for the real and one for the
  imaginary part.
* The two right-hand-side vectors are central differences of the residual on displaced grids
  (:cfg:`lfd.grid_epsilon`) and with prescribed node velocities. They do not depend on the frequency, so each mode
  needs them once.

New residual terms are therefore included automatically, provided that they are differentiable. This is why these cases
set :cfg:`numerics.entropy_fix_linear` to 0.05.

The system is solved by restarted complex GMRES. The preconditioner is the real operator

.. math::
   :label: lfdprec

   \vc M = \frac{V}{\Delta\tau} + |s|V - \tilde{\vc J},

applied to the real and the imaginary part separately. For :math:`\vc A` with a positive real spectrum and
:math:`B = |s|V`, the eigenvalues of :math:`(\vc A + B)^{-1}(\vc A + iB)` are :math:`(1+im)/(1+m)` with :math:`m\ge0`, bounded
for every frequency.

With :math:`s` replaced by the symbol of BDF2,

.. math::
   :label: symbol

   s_{\Delta t} = \frac{3 - 4e^{-i\omega\Delta t} + e^{-2i\omega\Delta t}}{2\Delta t},

the solution equals that of small-amplitude dual time stepping *including its time error*, which makes a direct
check between the two solvers possible.

Source: :src:`numerics/lfd.py:LfdSolver`.

Generalized aerodynamic forces
------------------------------

For mode shapes :math:`\vc\phi_i` on the wall and the force amplitude :math:`\hat{\vc f}_j` caused by mode :math:`j`,

.. math::
   :label: gaf

   \mathrm{GAF}_{ij}(k) = \sum_{\text{wall faces}}\vc\phi_i\cdot\hat{\vc f}_j,\qquad k = \frac{\omega L_k}{U_\infty}.

Source: :src:`harmonic.py:LfdAnalysis`.

Flutter (p-k method)
--------------------

For generalized coordinates :math:`\vc\xi e^{pt}`, :math:`p = \sigma + i\omega`, in structural units,

.. math::
   :label: pk

   \big(p^2\vc M + p\,\vc C + \vc K - q_\infty\vc G(k)\big)\vc\xi = 0,\qquad
   G_{ij} = 2l^3c_ic_j\,\mathrm{GAF}_{ij},

where :math:`c = 1/l` for a coordinate that is a length (plunge) and 1 otherwise. :math:`\vc G` is interpolated in :math:`k` by a
cubic spline through the computed frequencies and their mirror images, since :math:`\vc G(-k) = \overline{\vc G(k)}`.

Speed and Mach number are fixed and the dynamic pressure varies. Every mode is followed from its structural root at
:math:`q_\infty = 0` by the correlation of its shape between steps, and the step is halved where a mode changes quickly.
Flutter is the dynamic pressure where :math:`\sigma` crosses zero upwards, refined by bisection. Divergence is
the smallest :math:`q_\infty > 0` with :math:`\det(\vc K - q_\infty\,\mathrm{Re}\,\vc G(0)) = 0`. The p-k method is exact at the
flutter point only, where the motion is undamped.

Source: :src:`structure/flutter.py`.
