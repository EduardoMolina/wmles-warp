Output files and restart
========================

Everything is written to :cfg:`output.dir`. Open the ``.pvd`` files in ParaView for the time series.

Fields
------

.. list-table::
   :widths: 28 72
   :header-rows: 1

   * - File
     - Contents
   * - ``flow_*.vtm``, ``flow.pvd``
     - Volume cell fields :cfg:`output.fields`, every :cfg:`run.output_every` steps, plus the cell ``volume`` and, with
       :doc:`overset grids <overset>`, ``iblank``
   * - ``surface_*.vtm``, ``surface.pvd``
     - Wall fields :cfg:`output.surface_fields`: ``yplus``, ``cf`` (vector), ``cp``, ``ch`` (isothermal walls), ``p``, ``T``, ``q``
   * - ``stats_*.vtm``
     - LES averages: means and second moments
   * - ``lfd_surface_<mode>_*.vtm``
     - Real and imaginary surface pressure amplitude of an LFD solution

Histories
---------

Text files with a header line that names the columns.

.. list-table::
   :widths: 28 72
   :header-rows: 1

   * - File
     - Contents
   * - ``forces.dat``
     - Force and moment of all walls and the coefficients, every :cfg:`run.log_every` steps
   * - ``convergence.dat``
     - Steady RANS: CFL, residual norms, linear iterations
   * - ``subiterations.dat``
     - URANS: one row per physical step
   * - ``motion.dat``
     - Forced motion: generalized coordinate and forces
   * - ``aeroelastic.dat``, ``deflection.dat``, ``beam_displacements.dat``
     - Static coupling: cycles, final spanwise shape, beam displacements
   * - ``gafs.dat``, ``flutter.dat``
     - Generalized forces; damping and frequency against dynamic pressure

Force coefficients need :cfg:`flow.ref_area`; without it those columns are ``nan``. Forces are nondimensional, in
:math:`\rho_\infty U_\infty^2L^2`.

NumPy files
-----------

``stats.npz``
  Per block the averaged fields, centroids and forcing history, plus time-averaged pressure, shear stress and heat flux on wall-modeled
  faces with their centroids and area vectors.

``lfd.npz``
  Everything the flutter analysis needs.

.. code-block:: python

   import numpy as np

   d = np.load("out/stats.npz")
   fields = [str(f) for f in d["fields"]]
   u = d["block0000"][..., fields.index("u")]     # (ni, nj, nk)
   y = d["xc0000"][0, :, 0, 1]
   profile = u.mean(axis=(0, 2))

Restart
-------

``restart_<step>.npz`` is written every :cfg:`run.restart_every` steps and ``restart_final.npz`` at the end. Continue with

.. code-block:: yaml

   run: {steps: 400000, restart_file: out/restart_final.npz}

``steps`` is the total count, not the number of additional steps. The file stores the state per original grid block, so
the number of GPUs or partitions may change between runs. It also holds the wall-model state, the running averages, the turbulence variable,
the previous time level of URANS and the aeroelastic state. :cfg:`run.restart_keep` limits how many periodic files are kept.
