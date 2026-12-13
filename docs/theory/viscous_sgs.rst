Viscous flux and subgrid models
===============================

Viscous flux
------------

The face gradient is the average of the two cell gradients :eq:`greengauss`, with its component along the line
between the centroids replaced by the direct difference:

.. math::
   :label: facegrad

   (\nabla\phi)_f = \overline{\nabla\phi}
      + \Big[(\phi_R - \phi_L) - \overline{\nabla\phi}\cdot\vc d\Big]\frac{\vc d}{|\vc d|^2},
   \qquad \vc d = \vc x_R - \vc x_L .

The correction couples the two cells directly and prevents odd–even decoupling. The viscous flux through the face is

.. math::
   :label: viscflux

   \vc F_v = \big(0,\ \ \vc\tau\vc S,\ \ \bar{\vc u}\cdot\vc\tau\vc S + k\,\nabla T\cdot\vc S\big),

with :math:`\mu` at the averaged temperature. :math:`\mu_t = 0` on wall and slip faces, where ghost values are
mirror images with no physical meaning of their own. Source: :src:`numerics/kernels.py:k_flux`.

.. _theory-sgs:

Subgrid-scale models
--------------------

The models give :math:`\mu_t = \rho\nu_t` with the filter width :math:`\Delta = V^{1/3}` and
:math:`g_{ij} = \partial u_i/\partial x_j`, :math:`S_{ij} = \half(g_{ij} + g_{ji})`. :cfg:`sgs.model` selects one and
:cfg:`sgs.c` overrides its constant.

``vreman`` :cite:p:`vreman2004`, default constant :math:`c = 0.07`:

.. math::
   :label: vreman

   &\nu_t = c\,\sqrt{\frac{B_\beta}{g_{ij}g_{ij}}},\qquad
   \beta_{ij} = \Delta^2 g_{im}g_{jm} \\
   &B_\beta = \beta_{11}\beta_{22} - \beta_{12}^2 + \beta_{11}\beta_{33} - \beta_{13}^2 + \beta_{22}\beta_{33} - \beta_{23}^2 .

``wale`` :cite:p:`nicoud1999`, :math:`C_w = 0.5`, with :math:`S^d_{ij}` the traceless symmetric part of
:math:`g_{ik}g_{kj}`:

.. math::
   :label: wale

   \nu_t = (C_w\Delta)^2\,\frac{(S^d_{ij}S^d_{ij})^{3/2}}{(S_{ij}S_{ij})^{5/2} + (S^d_{ij}S^d_{ij})^{5/4}} .

``smagorinsky`` :cite:p:`smagorinsky1963`, :math:`C_s = 0.17`:

.. math::
   :label: smagorinsky

   \nu_t = (C_s\Delta)^2\sqrt{2S_{ij}S_{ij}} .

Vreman and WALE vanish in pure shear, so they need no wall damping; Smagorinsky does not.
Source: :src:`numerics/kernels.py:k_sgs`.
