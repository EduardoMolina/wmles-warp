Running on GPUs
===============

One process drives all devices; there is no MPI. By default all visible GPUs are used, with one partition each:

.. code-block:: yaml

   parallel: {devices: auto, partitions: auto}

Choose devices explicitly with a list, or restrict them with ``CUDA_VISIBLE_DEVICES``:

.. code-block:: yaml

   parallel: {devices: ["cuda:0", "cuda:1"], partitions: 4}

More partitions than devices is allowed. On a CPU it exercises the same decomposition and exchange code as a multi-GPU run.

What depends on the partitioning
--------------------------------

Results are bitwise identical for any number of partitions, for LES without mass-flux control and for the
implicit solvers when lines are kept whole. Runs with ``constant_mass_flux`` depend on the partitioning at round-off level, because
the global momentum sum depends on its order.

Precision and memory
--------------------

.. list-table::
   :widths: 30 70

   * - LES
     - ``precision: float32``, about 400 bytes per cell (36.7 M cells in 15 GB)
   * - RANS, URANS
     - ``precision: float64`` for the residual and the default ``rans.solve_precision: float32``; with SA about 1.2 kB per
       cell with line relaxation and 2 kB with FGMRES (10 vectors)
   * - More FGMRES vectors
     - 24 bytes per cell and array, with two arrays per vector (:cfg:`rans.krylov_restart`)
   * - LFD
     - about 4.8 kB per cell with ``restart: 100``

For RANS set :cfg:`parallel.keep_lines`. :cfg:`rans.line_streams` runs the lines of several sub-blocks concurrently on one GPU and does
not change the result.

Job scripts
-----------

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Script
     - Purpose
   * - ``bash verification/channel_sweep.sh``
     - Channel sweep, one case per GPU (``DRY=1`` only generates the cases)
   * - ``bash verification/oat15a_gpu.sh check|run|status|stop``
     - OAT15A buffet runs, one per GPU, resumable
   * - ``bash verification/lfd_flutter_gpu.sh check|run|status|stop``
     - Generalized forces and flutter, resumable
   * - ``python verification/benchmark.py --n 256 --devices 1,2,4,8 --precision float32``
     - Throughput and scaling

Measured speeds on one A10G: about 70 million cell-steps per second for LES on the 129×33×49 channel grid.
