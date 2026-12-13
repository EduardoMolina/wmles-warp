Unsteady RANS and forced motion
===============================

.. code-block:: yaml

   solver: {mode: urans}
   sgs: {model: none}
   wall_model: {type: none}
   numerics: {flux: roe_muscl}
   rans:
     turbulence: sa
     linear_solver: fgmres
     dual_time: {tolerance: 1.0e-3, max_subiterations: 20}
   run: {dt: 0.02, t_end: 50.0, log_every: 10, output_every: 100, restart_every: 500}

Use ``linear_solver: fgmres``. Line relaxation does not converge the SA subiterations.

Time step
---------

Resolve the highest frequency of interest with 50 to 100 steps per period. The Re = 100 cylinder shedding changes its Strouhal
number by 0.3 % between 60 and 120 steps per period. Check ``subiterations.dat``: if steps end at the maximum number
of subiterations (the log warns at the end of the run), reduce :cfg:`run.dt` or raise :cfg:`rans.krylov_restart`.

Start from a steady solution
----------------------------

A RANS restart file is a valid start for URANS and begins at time 0:

.. code-block:: yaml

   solver: {mode: urans}
   sgs: {model: none}
   wall_model: {type: none}
   numerics: {flux: roe_muscl}
   rans: {turbulence: sa, linear_solver: fgmres}
   run: {dt: 0.02, t_end: 50.0, restart_file: out_steady/restart_final.npz}

.. _user-motion:

Forced harmonic motion
----------------------

``motion`` oscillates one of the ``modes``. This is a pitch oscillation of 1° amplitude about the quarter chord at a reduced
frequency of 0.2 with 64 steps per period:

.. code-block:: yaml

   solver: {mode: urans}
   sgs: {model: none}
   wall_model: {type: none}
   flow: {ref_length: 1.0, ref_area: 1.0, moment_center: [0.25, 0.0, 0.0]}
   numerics: {flux: roe_muscl, entropy_fix_linear: 0.05}
   rans: {turbulence: sa, linear_solver: fgmres}
   modes:
     - {type: pitch, center: [0.25, 0.0, 0.0]}
   motion: {mode: pitch, amplitude: 0.01745, reduced_frequency: 0.2}
   run: {dt: 0.245437, t_end: 94.248}     # period = 2 pi / (k / 0.5) = 15.708

``motion.dat`` holds the generalized coordinate and forces at every step. Moving grids need ``flux: roe_muscl`` and
``precision: float64``. For small amplitudes the :ref:`linearized solver <user-lfd>` gives the same answer much faster.
