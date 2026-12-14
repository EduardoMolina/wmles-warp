Overset grids
=============

Overset (chimera) grids overlap instead of meeting at interfaces. Each grid is solved on its own, and the cells
near the edge of its useful region take values interpolated from another grid. The connectivity is built on the
host from the parent blocks and their padded nodes (stage O1 of R10). Source: :src:`grid/overset.py`; the
interpolation and the masks in the solver (O2) are in :src:`parallel/overset.py`.

Cell types
----------

The solver is cell-centered, so cells, not nodes, are blanked. Every padded cell of a parent block is

* a *field* cell (iblank 1), updated by the solver;
* a *receiver* (iblank −1), which takes the interpolated value of 8 cells of another grid;
* a *hole* (iblank 0), which no field cell reads.

A *grid* is a group of parent blocks joined by 1-to-1 interfaces (the pieces of a block split at its patches,
abutting off-body bricks of one level). A cell never takes donors from its own grid.

Ghost cells beyond an overset face, and beyond no physical boundary, are *receiver ghosts*. Every other padded
cell carries the value of one interior cell, its *source*:

* the cell itself;
* the mirror cell across a physical face (the BC kernels fill it);
* the donor cell across an interface (the halo exchange fills it).

Edge ghosts beyond both an overset face and a physical face have no source: the BC kernels fill them from receiver
ghosts after the interpolation. Interface ghosts whose source is a receiver are receivers themselves, with the
same donor, so the interpolation can run after the halo exchange without another exchange.

Hole cutting
------------

A *component* is a body: a set of wall faces and the blocks that belong to it. Its surface is the wall faces
triangulated with the normals into the fluid, closed by reflection in the symmetry planes. A cell centroid
:math:`\vc x` is inside when the generalized winding number

.. math::
   :label: winding

   w(\vc x) = \frac{1}{4\pi}\sum_t \Omega_t(\vc x) \ge \tfrac12

of :cite:t:`jacobson2013`, the sum of the solid angles :math:`\Omega_t` of the triangles, evaluated with Warp's
BVH. Overlapping surface patches, which overset surface grids always have, change :math:`w` by about ±½ near the
overlap. A point inside then has :math:`w \ge 1` and a point outside :math:`w \le 0`, so the threshold still
separates them. A 2D wall extruded in span is open at its ends. For the test it is stretched along the extrusion
axis to 100 times its in-plane size, which makes the ends negligible.

A component cuts the interior cells of every block it does not own. The cut can be enlarged by
``hole_offset``, which also cuts the cells closer than that distance outside the surface, as OVERFLOW's XDELTA
does. Without an offset, the fringe of the hole lies inside the body, where no grid has donors.

The cut also restricts the donors. A block that a component cuts never donates to a point inside the component's
cut region (the body and the offset), even through a dual cell whose corner centroids all lie outside it. Without
this rule a coarse cell that straddles the offset, such as an off-body cell hundreds of first-cell heights across,
would donate to wall-adjacent cells that have no other donor, and hide them as orphans.

Hole masks can also be imported. An OVERFLOW ``grid.in`` marks whole hole columns with IBLANK 0, and a cell is a
hole when one of its 8 nodes is (:src:`grid/overset.py:holes_from_iblank`).

Donor search and interpolation
------------------------------

A donor stencil is a *dual cell*: the hexahedron whose corners are the centroids of the 8 padded cells
:math:`\text{base} + \{0, 1\}^3`. Inside it, the trilinear map

.. math::
   :label: trilinear

   \vc x(\vc\xi) = \sum_{c=0}^{7} w_c(\vc\xi)\,\vc x_c,\qquad
   w_c(\vc\xi) = \prod_{a=1}^{3} \begin{cases}\xi_a & \text{corner } c \text{ at } +1 \text{ along } a\\
   1 - \xi_a & \text{otherwise}\end{cases}

is inverted by Newton's method in float64, and a receiver value is :math:`\phi_r = \sum_c w_c\,\phi_c`. Because
:math:`\sum_c w_c = 1` and :math:`\sum_c w_c\vc x_c = \vc x_r`, the interpolation reproduces linear fields
exactly. Weights below ``weight_tol`` are dropped and the rest renormalized. A receiver in a block one cell
thick in span therefore uses only one layer of the donor.

The search starts at the nearest centroid (a k-d tree per block) and walks from dual cell to dual cell, in the
direction of the local coordinates that fall outside [0, 1], by up to 3 cells per step. The walk also steps when
Newton has not converged. Near a curved wall, a dual cell 1e-4 thick can be bent by 40 times its thickness, and
the point then lies many layers away. A point farther from its nearest centroid than the dual-cell edges around
that centroid cannot be in the block, and is skipped. The walk and Newton run in a Warp kernel, one thread per
point, at about 1 µs per point on the CPU.

A candidate donor is kept when every stencil cell with a significant weight has a source that is not a hole. Its
size is the weighted mean volume :math:`\sum_c w_c V_c` of the stencil cells.

Near-wall projection
--------------------

Two grids that share a wall discretize it with different facets. The gap between them is about
:math:`h^2\kappa/8` for surface spacing :math:`h` and curvature :math:`\kappa`: about 0.03 in on the CRM
fuselage, against a first cell height of 5e-4 in. The ghost nodes beyond an overset face are point mirrors, so
they continue the grid lines straight. On a curved wall the ghost "wall" therefore rises by about
:math:`(2h)^2\kappa/2` at the second ghost layer. A near-wall receiver then lies outside the donor grid,
below its wall, or far out in its boundary layer.

Before the search in grid B, a point :math:`\vc q` of grid A, at distance :math:`d_A` from A's wall (closest
point :math:`\vc p_A`), moves to

.. math::
   :label: projection

   \vc q' = \vc q + \varphi\,(\vc p_B + d_A\,\vc n_B - \vc q),\qquad
   \varphi = \max\Big(0,\ 1 - \Big(\frac{d_A}{d_\text{blend}}\Big)^2\Big),

where :math:`\vc p_B` is the closest point of B's wall and :math:`\vc n_B` its normal. Near the wall,
:math:`\vc q'` lies as far from B's wall as :math:`\vc q` lies from A's. This applies when
:math:`|\vc p_B - \vc p_A|` is below ``wall_gap`` and the normals are within ``wall_angle``, which keeps a
fuselage point from moving onto the wing at the junction. The walls are extended over the ghost nodes, so the
receiver ghosts project onto the continuation of their own wall rather than onto its edge. The closest points use
the float32 BVH to choose the triangle and float64 for the point on it, as the wall distance does.

Overlap minimization and the fringe
-----------------------------------

Where grids overlap, the finer one should be solved and the coarser one interpolated: implicit hole cutting,
after :cite:t:`lee2003`. An interior cell is an *optional receiver* when its smallest candidate donor is smaller
than ``size_ratio`` times its own volume.

A field cell reads the cells within L1 index distance 2 (:math:`|\Delta i| + |\Delta j| + |\Delta k| \le 2`):

* MUSCL reads :math:`i \pm 2` along each axis;
* the face gradients add the face neighbours of the two cells of a face.

The receivers are therefore the non-field cells, and the receiver ghosts, within L1 distance ``fringe`` (2) of a
field cell. The distance is measured on the padded arrays, so it crosses interfaces. The other non-field cells
are holes.

Each receiver takes the smallest candidate whose significant stencil cells are all field cells. An optional
receiver also needs a donor smaller than itself. The fixed point is found by iteration:

* an optional receiver without a valid donor returns to the field;
* a mandatory receiver (hole fringe, receiver ghost) without one returns to the field the optional receivers of
  its best candidate stencil.

The set of optional receivers only shrinks, so the iteration ends. Mandatory receivers left without a donor are
*orphans*. They take the nearest field cell of another grid, with a warning.

Off-body bricks
---------------

Far from the bodies the grid can be generated: levels of uniform Cartesian bricks, after OVERFLOW's
off-body grids (:src:`grid/offbody.py`). Level :math:`n` has the spacing :math:`h_n = h_1\,2^{n-1}` and every
brick has ``brick`` cells per edge, so a brick of level :math:`n+1` covers exactly :math:`2 \times 2 \times 2` bricks
of level :math:`n`. All levels share one lattice, anchored at the origin and at the symmetry plane.

* Level 1 holds the bricks that contain a node of the grid file, or lie within ``buffer`` cells of one.
* Level :math:`n+1` holds the bricks that contain a brick of level :math:`n`, or lie within ``buffer`` cells (of
  level :math:`n+1`) of one, so the region about doubles per level.
* Every level is clipped to the far-field box, the bounding box of the grid file enlarged by ``far``, which starts
  at the symmetry plane. The levels stop when one fills the box.

The bricks of a level are merged into boxes along the lattice planes where the occupancy of the level changes
anywhere (a tensor-product cut). Every box is then uniformly occupied, and two boxes share a full face or none, so
they are joined by the ordinary 1-to-1 interfaces. A level that is itself a box of bricks becomes one block, and
the implicit lines cross it. The boundary faces of a box are far field on the box boundary, slip on the symmetry
plane (and at the span ends of a 2D case), and overset elsewhere.

No hole cutting between levels is needed. A coarse cell inside a finer level has smaller donors there, so the
overlap minimization makes it an optional receiver, and the fringe iteration turns all but its fringe into holes.
The bodies cut the bricks like any block that is not theirs.

Solver integration
------------------

The interpolation is a stage of the ghost filling (:src:`numerics/integrator.py`):

1. halo stage 0, the boundary conditions, halo stages 1 and 2, as without overset grids;
2. the receivers take :math:`\phi_r = \sum_c w_c\,\phi_c` of the primitive variables (and of
   :math:`\tilde\nu` with SA);
3. the boundary conditions and halo stages 1 and 2 run again, so the BC ghosts mirrored from interior receivers,
   the edge ghosts beyond an overset and a physical face, and their halo copies take the interpolated values;
4. the conservative state of the interior receivers follows their interpolated primitives.

The donor lists are mapped to the sub-blocks as the halo maps are. A receiver is listed in every sub-block whose
padded range holds it, so no exchange follows the interpolation. Its stencil is read from a sub-block whose padded
range holds all 8 cells, preferably one whose interior holds the base cell. All significant stencil cells are field
cells or exact copies of them at that point, and the 8 products are summed in a fixed order, so the result does not
depend on the partitioning. Across devices the donor side interpolates into a buffer, which is copied and scattered
on the receiver side, as the halo exchange does.

Receivers and holes are never updated:

* the residual is zeroed there, so the explicit update leaves them unchanged and the residual norms count field
  cells only;
* in the line operator, the off-diagonal blocks of their rows, and those that couple a field cell to them along a
  line, are zeroed. With a zero right-hand side the line solve gives them a zero correction, and the lines of the
  field cells end there. The corrections are also zeroed after each sweep, which removes the off-line terms;
* in FGMRES the receiver and hole entries of every Krylov vector are zeroed after the matrix-vector product. The
  Jacobian-free product differences the full residual, so it includes the dependence of the receivers on their
  donors.

SA's :math:`\tilde\nu` follows the same steps. The eddy viscosity is computed from the interpolated
:math:`\tilde\nu` and the primitive variables.
