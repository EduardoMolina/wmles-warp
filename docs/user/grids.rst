Grids
=====

The solver reads structured multiblock grids with matching nodes at block interfaces.

Formats
-------

Plot3D (:cfg:`grid.format` ``plot3d``)
  Formatted, Fortran unformatted or raw binary files; either byte order, single or double precision, one or several blocks,
  2D or 3D. The variant is detected automatically. An optional NASA neutral map file (:cfg:`grid.nmf`) provides boundary patches.

OVERFLOW grid systems (``plot3d`` with :cfg:`grid.overflow`)
  An OVERFLOW ``grid.in`` is a multi-grid Plot3D file with IBLANK (read, IBLANK discarded). The ``$BCINP`` ranges of the
  ``run.0.inp`` named in :cfg:`grid.overflow` become boundary patches labelled ``ibtyp<n>``, for example ``ibtyp5``
  (viscous adiabatic wall) and ``ibtyp1``. The overset connectivity itself (R10, in progress) is computed by the solver;
  ``cases/crm/ames_jigwb/README.md`` describes the files of the NASA Ames DPW-8 grid system.

CGNS (``cgns``)
  Structured CGNS files in HDF5 or ADF storage, with their boundary patches and one-to-one interfaces.

.. code-block:: yaml

   grid:
     file: flatplate_clust2_3levelsdown_69x49.p3dfmt
     nmf: flatplate_clust2_3levelsdown_69x49.nmf

.. code-block:: yaml

   grid:
     file: L1/grid.in
     overflow: L1/run.0.inp
   boundaries:
     - {patches: [ibtyp5], type: wall}
     - {patches: [ibtyp1], type: slip}

How blocks are connected
------------------------

Interfaces are found from the geometry: two block faces are connected when their nodes coincide, in any
orientation. This needs no connectivity file. Faces of a block may carry several patches; the blocks are then cut at
the patch boundaries, so the block numbers in the log can differ from those in the file. ``info`` prints the mapping.

Two coincident faces that both have a boundary patch are *not* connected: they are the two sides of a zero-thickness wall.

Periodic directions are also geometric. Faces that match after one of the given translations are connected:

.. code-block:: yaml

   periodic:
     - {faces: [kmin, kmax], translation: [0.0, 0.0, 4.8]}

2D grids
--------

:cfg:`grid.extrude` sweeps a 2D Plot3D grid in z:

.. code-block:: yaml

   grid:
     file: channel_ar1_1dwm_129x33.p3d
     extrude: {nk: 49, length: 4.8}

``python -m wmles_wrap extrude`` writes the extruded grid to a file instead. For 2D RANS, use one cell in the span with ``slip`` on
its two faces.

Requirements
------------

* Positive cell volumes. Left-handed blocks are flipped automatically, and their ``kmin`` and ``kmax`` labels swap.
* At least :cfg:`numerics.ghost_layers` (2) cells in each direction next to an interface. One-cell-thick blocks are allowed with
  ``slip`` faces.
* LES with a wall model: first cells with y⁺ of order 50–500, and three to five cells below the exchange point.
* RANS: y⁺ < 1 in the first cell.
* Multigrid: cell counts with several factors of two in each block.

The minimum cell volume and the geometric conservation error printed by ``info`` should be positive and near 1e-16.
