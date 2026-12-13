Finite-volume discretization
============================

The grid is a set of structured hexahedral blocks. Integrating :eq:`ns` over a cell gives the semi-discrete form

.. math::
   :label: fv

   V\,\frac{\dd\vc U}{\dd t} = \vc R(\vc U) = -\sum_{f}\big(\vc F_c - \vc F_v\big)_f + V\vc Q,

with one flux per face, so mass, momentum and energy are conserved to round-off. The residual is the difference of
stored face fluxes in a fixed order (no atomic additions), which makes it reproducible bit for bit.

Metrics
-------

For a face with corner nodes :math:`a, b, c, d` (in order around the face) and a cell with faces :math:`f`,

.. math::
   :label: metrics

   \vc S = \half(\vc x_c - \vc x_a)\times(\vc x_d - \vc x_b),\qquad
   V = \tfrac{1}{3}\sum_f \vc S_f\cdot\vc x_f,\qquad
   \vc x_{cell} = \tfrac{1}{8}\sum_{n=1}^{8}\vc x_n .

The diagonal formula makes :math:`\sum_f \vc S_f = 0` hold identically for every closed cell, the geometric
conservation law (GCL) on a static grid: a uniform flow has zero residual on any grid.

Differences of nearly equal coordinates lose all digits in single precision (a cell of size 1e-6 located 30 units
from the origin had a volume error of 138 %), so metrics are always differenced in float64 and only the result
is stored in the run precision. Source: :src:`grid/metrics.py`.

Gradients
---------

Cell gradients use the Green–Gauss theorem with averaged face values,

.. math::
   :label: greengauss

   \nabla\phi = \frac{1}{V}\sum_f \half(\phi_i + \phi_{j(f)})\,\vc S_f ,

for velocity and temperature. They feed the viscous flux, the shock sensor, the SGS models and the SA source term.
Source: :src:`numerics/kernels.py:k_gradients`.

Block connectivity
------------------

Two block faces are connected when their nodes coincide, possibly after a periodic translation. The
connection is stored as a signed permutation matrix :math:`\vc M` with offsets, as in CGNS:

.. math::
   :label: transform

   \vc i_{donor} = \vc M(\vc i_{recv} - \vc A_0) + \vc B_0 .

The map extends past the face, so it also gives the donor of each ghost node. Cells map
through their half-integer node position :math:`\vc i + \half`. Ghost cells at edges and corners, whose donor is
itself a ghost cell, are filled in later exchange stages (:ref:`dev-halo`).
Source: :src:`grid/connectivity.py`.

Wall distance
-------------

:math:`d` is the distance from a cell centroid to the triangulated wall surface. A float32 bounding-volume
hierarchy proposes a triangle. Because rounding can select a neighbour of the true closest triangle near a ridge,
all triangles in a box of half-size :math:`d + 4\delta` (:math:`\delta` bounds the float32 rounding) are
checked again in float64, and the final distance comes from a float64 point-to-triangle formula.
Source: :src:`grid/wall_distance.py`.

Precision
---------

All kernels exist in float32 and float64 (:cfg:`numerics.precision`). Statistics, forces, norms and dot products are
accumulated in float64 in both cases. The implicit solver evaluates its residual in :cfg:`numerics.precision` and
solves its linear systems in :cfg:`rans.solve_precision`; only the convergence path depends on the latter.
