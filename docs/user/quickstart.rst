Quick start
===========

Two small cases that run on a laptop CPU in seconds. Both commands assume the repository root as working directory and
``PYTHONPATH=src`` (:doc:`install`).

LES: turbulent channel
----------------------

The grid of this case is generated, so nothing has to be downloaded:

.. code-block:: bash

   python cases/channel_retau180/make_grid.py

Copy ``cases/channel_retau180/case.yaml`` to ``quick.yaml`` in the same folder and shorten the run:

.. code-block:: yaml

   run: {steps: 200, log_every: 50, output_every: 100, stats_start: 100, stats_every: 5}

First look at the setup without running it. ``info`` reads the grid, finds the block connections and prints cells,
partitions, boundary conditions and grid quality:

.. code-block:: bash

   python -m wmles_wrap info cases/channel_retau180/quick.yaml

Then run:

.. code-block:: bash

   python -m wmles_wrap run cases/channel_retau180/quick.yaml

.. code-block:: text

   INFO step  200  t 1.547903e-01  dt 7.721e-04  res(rho,rhoE) 5.033e-01 3.162e+01  1.13 Mcell-steps/s
        forcing 1.7765e-02  F 7.4452e-01 4.5834e-01 1.9527e-06
   finished at step 200, t = 0.15479; output in cases/channel_retau180/out

Each log line shows the time and time step, the density and energy residuals, the speed, the force per unit volume
that keeps the mass flux constant, and the force on the walls. Open ``out/flow.pvd`` in ParaView.

200 steps only show that everything works. Converged statistics of this channel need about 3×10⁵ steps on a GPU.

.. _quick-rans:

RANS: flat plate
----------------

This is the NASA Turbulence Modeling Resource flat plate with the Spalart–Allmaras model. Download
``flatplate_clust2_3levelsdown_69x49.p3dfmt`` from the `TMR site <https://turbmodels.larc.nasa.gov>`_ (case 2DZP) into
``cases/tmr/2DZP/``; the matching boundary file is in the repository. Then

.. code-block:: bash

   python -m wmles_wrap run cases/tmr/2DZP/case_sa.yaml

.. code-block:: text

   INFO iter  200  cfl     1e+04  res 2.566319e-06  drop 7.991e-10  nut drop 2.001e-10  sweeps 10
        F 2.8799e-03 0.0000e+00 -2.7077e-03  (3.0 s)
   INFO steady solver converged after 245 iterations (residual drop 9.819e-11)

The drag of the plate is the first force component, 2.8799e-3; CFL3D gives C\ :sub:`D` = 2.8844e-3 on the same grid. The
comparison with both reference codes on all grids is one command:

.. code-block:: bash

   python verification/sa_flatplate.py

Next steps
----------

* :doc:`case_file` explains the structure of a case.
* :doc:`reference_cases` lists the cases in the repository to start from.
