The case file
=============

A case is one YAML file. Paths in it are relative to the file, and results go to the folder :cfg:`output.dir` next to it. A
minimal external-flow case:

.. code-block:: yaml

   grid: {file: wing.cgns, format: cgns}

   flow:
     mach: 0.3
     reynolds: 1.0e+6        # per reference length
     temperature: 288.0      # K, for Sutherland's law
     alpha: 2.0
     ref_length: 1.0         # grid units per nondimensional length
     ref_area: 1.0           # in units of ref_length^2; needed for C_L, C_D

   boundaries:
     - {patches: [BCWall], type: wall}
     - {patches: [BCFarfield], type: farfield}

   run: {steps: 1000, log_every: 100}

Checks
------

The file is validated before anything runs. An unknown key, a value outside its choices or an inconsistent combination is an error that
names the key. ``python -m wmles_wrap info case.yaml`` runs all checks, including those that need the grid.

.. warning::

   YAML reads ``1e7`` and ``1.0e7`` as text. Write floats with a decimal point and a signed exponent: ``1.0e+7``.

.. _user-units:

Units
-----

The solver is nondimensional (:ref:`theory-nondim`). Lengths are in :cfg:`flow.ref_length`, velocities in the
free-stream speed, density and temperature in their free-stream values, pressure in :math:`\rho_\infty U_\infty^2` and time in
:math:`L/U_\infty`. Therefore

* :cfg:`flow.reynolds` is based on :cfg:`flow.ref_length`. If the grid is in metres and ``ref_length`` is the chord, it is
  the chord Reynolds number.
* Grid coordinates are divided by :cfg:`flow.ref_length` (or multiplied by :cfg:`grid.scale`).
* :cfg:`flow.ref_area`, :cfg:`flow.moment_center` and :cfg:`flow.moment_length` are nondimensional.
* :cfg:`run.dt` and :cfg:`run.t_end` are in convective units.

Three exceptions use physical units: :cfg:`flow.temperature` is in kelvin; deformation inputs are in grid-file units; and
the ``aeroelastic`` and ``flutter`` blocks are in the units of the structural model.

Angle of attack
---------------

With y up, use :cfg:`flow.alpha` and the default :cfg:`flow.lift_axis` ``y``. With z up (the NASA CRM and many wing grids), use
:cfg:`flow.beta` as the angle of attack and ``lift_axis: z``.

Solver mode
-----------

.. list-table::
   :widths: 14 40 46
   :header-rows: 1

   * - ``solver.mode``
     - Use
     - Main settings
   * - ``les`` (default)
     - Explicit LES and WMLES: :doc:`les`
     - ``sgs``, ``wall_model``, ``numerics``
   * - ``rans``
     - Steady RANS or laminar flow: :doc:`rans`. Static aeroelastic and LFD runs start from it: :doc:`aeroelastic`
     - ``rans``, ``numerics.flux: roe_muscl``
   * - ``urans``
     - Time-accurate implicit: :doc:`urans`
     - ``rans.dual_time``, ``run.dt``

Every key is described in the :doc:`configuration reference <reference_config>`.
