Testing
=======

.. code-block:: bash

   python -m pytest -q -p no:warnings                                  # everything
   python -m pytest -q tests/test_grid.py::test_unit_cube_metrics      # one test
   python docs/serve.py --tests                                        # everything, recorded in these manuals

Tests run on the CPU in float64 in a few minutes. All of them are listed in the :doc:`test catalogue </verification/tests>`.

What kind of test to write
--------------------------

.. list-table::
   :widths: 30 42 28
   :header-rows: 1

   * - Kind
     - When
     - Example
   * - Kernel against a numpy reference
     - Closed-form models
     - :src:`tests/test_wallmodel.py`
   * - Exact identity
     - Conservation, free stream, transposes, Galilean invariance
     - :src:`tests/test_motion.py`
   * - Finite-difference Jacobian
     - Anything in the implicit operator
     - :src:`tests/test_wall_flux.py`
   * - Bitwise equality
     - Partitions, restart, grid updates
     - :src:`tests/test_numerics.py:test_partition_independence_bitwise`
   * - Order of accuracy
     - New discretization terms
     - :src:`tests/test_unsteady.py:test_sa_manufactured_solution_temporal_order`
   * - Coarse regression
     - Published cases
     - :src:`tests/test_tmr.py`

Rules
-----

* **Exact beats approximate.** Prefer a test with a round-off tolerance to one with a few percent.
* **Test bitwise equality with** ``np.array_equal``, for 1 and several partitions. :src:`tests/helpers.py:_two_block_case` gives a curvilinear, reoriented
  two-block grid that exercises the index transforms.
* **Test a fix by the failure it repairs.** Every entry of the :doc:`findings </verification/findings>` has a test or a verification result.
* **CPU tests cannot show everything.** Data races and transfer costs only appear on a GPU. Run ``verification/gpu_check.py`` after changes to
  kernels, streams or reductions.
* Tests that need git-ignored grids skip themselves when the grids are missing. Check the number of skipped tests.

Tests and verification
----------------------

A *test* runs in seconds and guards against regressions. A *verification script* runs for minutes to hours and compares with exact or published results.
When a script finds a problem, reduce it to a test.

Commits
-------

Commit messages start with the stage (``R4: ...``) and say what was measured. The tables in ``verification/README.md`` and the status in the
:doc:`roadmaps <roadmap_rans>` change in the same commit as the code.
