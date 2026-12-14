Overset grids
=============

Overset (chimera) grids overlap instead of meeting at interfaces. A body grid can then be meshed on its own and
placed in a background grid. The solver computes the connectivity at setup: the hole cutting, the receivers and
their donors. The method is in the :doc:`theory manual </theory/overset>`. Overset grids are part of R10, which is
still in progress: forces on overlapping walls (O5) are not done yet.

Setting up a case
-----------------

Give the faces whose values come from another grid the boundary type ``overset``. A *grid* is a group of blocks
joined by interfaces, and a cell never takes donors from its own grid. Each body that cuts holes in the other grids
is a *component*: its blocks, whose wall faces form its surface.

A cylinder O-grid (blocks 0 and 1, wall at ``jmin``) in a Cartesian background (block 2), one cell in span:

.. code-block:: yaml

   boundaries:
     - {faces: [jmin], block: 0, type: wall}
     - {faces: [jmin], block: 1, type: wall}
     - {faces: [jmax], block: 0, type: overset}
     - {faces: [jmax], block: 1, type: overset}
     - {faces: [imin, imax, jmin, jmax], block: 2, type: farfield}
   periodic:
     - {translation: [0, 0, 0.05]}
   overset:
     components:
       - {name: cylinder, blocks: [0, 1]}

The block indices count the blocks after the splitting at patch boundaries (``info`` lists them).

Options of :cfg:`overset`:

* ``hole_offset`` also cuts the cells closer than this to a body. It is needed with ``size_ratio: 0``, since the
  fringe of a cut at the wall itself lies inside the body, where no grid has donors.
* ``size_ratio`` (overlap minimization): a cell becomes a receiver when a donor is smaller than this times its own
  volume, so where grids overlap the finer one is solved. ``0`` turns it off.
* ``mirror`` closes bodies cut by a symmetry plane, for example ``[{axis: y, value: 0}]`` for a half model.
* ``import_holes`` takes hole cells from the IBLANK of a Plot3D grid file, for example an OVERFLOW ``grid.in``.
* ``wall_gap``, ``wall_blend`` and ``wall_angle`` enable the near-wall projection between grids that share a wall
  (wing and fuselage collar grids, for example). Without it, receivers near such a wall take donors deep in the
  other grid's boundary layer.

Lengths are in grid-file units, before :cfg:`grid.scale`.

Off-body grids
--------------

Instead of a background block in the grid file, :cfg:`overset.offbody` generates Cartesian off-body grids around
the grid file's blocks, as OVERFLOW does with ``$GBRICK``: levels of cubic bricks whose cell size doubles per level,
out to the far field. For the NASA Ames DPW-8 grid system (``run.0.inp``: ``DS``, ``DFAR``, ``I_YMIN``):

.. code-block:: yaml

   overset:
     components:
       - {name: aircraft, blocks: [0, 1, 2]}
     offbody: {spacing: 8.14387, far: 120000, symmetry: {axis: y, value: 0}}

* ``spacing`` is the cell size of the finest level, ``far`` the distance from the grid file's bounding box to the
  far field.
* ``brick`` is the number of cells per brick edge (default 16). The bricks of a level are merged into larger blocks
  where they form boxes.
* ``buffer`` is the number of cells each level extends beyond the finer one (default 4).
* ``symmetry`` is a symmetry plane: the bricks start at it, with slip faces there. Near-body grids may cross it.
* ``span`` makes the bricks 2D, one cell across the span of the grid file's blocks, with slip faces at the ends.

The brick faces get the boundary types ``overset``, ``farfield`` and ``slip`` through the patch labels
``offbody_overset``, ``offbody_farfield`` and ``offbody_slip``. The bricks are appended after the grid file's
blocks, so the block indices of the file are unchanged. The setup log lists the blocks and cells per level.

Setup log and output
--------------------

The setup log gives the number of field cells, receivers (and receiver ghosts beyond overset faces), holes and
orphans. An *orphan* is a receiver without a valid donor. It takes the value of the nearest field cell of another
grid, with a warning: a few are tolerable, but many mean the grids overlap too little.

Every volume output has an ``iblank`` cell field: 1 field, 0 hole, −1 receiver. Holes keep their initial state, and
receivers show their interpolated values.

Limits
------

* The explicit (LES) and implicit (RANS, URANS, with SA) solvers support overset grids. Multigrid levels, mesh
  deformation, aeroelastic coupling, forced motion and LFD do not yet (the connectivity is static); the case file
  is rejected.
* Forces and surface output add up all wall faces. On overlapping walls they are counted twice (O5 will weight
  them).
* The wall distance is the distance to the nearest wall face of any grid.

Examples
--------

``verification/overset_naca0012.py`` builds an overset NACA 0012: the inner part of a TMR C-grid, cut into three
blocks (lower wake, airfoil, upper wake) whose outer faces and wake ends are overset, in a stretched Cartesian
background. On the finest level run (family II.5) its forces are within 0.03 % (C_L) and 0.4 % (C_D) of the
point-matched grid. ``verification/mms_order.py --overset`` measures the order of accuracy across overset
boundaries (second order in L2). Results: ``verification/README.md``.
