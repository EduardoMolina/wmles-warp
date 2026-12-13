Extending the solver
====================

Every change needs three things: the code, a test that would fail without it, and its documentation. Most of the documentation follows from the
code (:doc:`documentation`).

A configuration key
-------------------

#. Add the field with a default to its dataclass in :src:`config.py`, with a comment that says what it does, its unit and its limits. That
   comment is the reference entry.
#. Check it in ``_validate``. Use ``choice(...)`` for enumerations: the allowed values then appear in the reference.
#. If it reaches a kernel, add it to the ``Params`` struct in :src:`numerics/kernels.py:make_kernels` and fill it in
   :src:`numerics/integrator.py:_make_params`.

A boundary condition
--------------------

#. Add a ``BC_*`` code and its ghost state to :src:`numerics/kernels.py:k_bc`, and the name to
   :src:`numerics/integrator.py:bc_code` and to ``bc_types`` in :src:`config.py:_validate`.
#. Give the ghost value of :math:`\nut` in :src:`numerics/sa.py:sa_kernels`.
#. Linearize it in :src:`numerics/implicit.py:implicit_kernels`, or accept an explicit ghost. Frozen ghosts on inflow and outflow
   made the boundary blocks wrong by 85 %, against 6 % with the linearization.
#. If the grid moves, use velocities relative to the face.
#. Test the condition itself, then the operator against a finite-difference Jacobian. :src:`tests/test_open_bcs.py` is the pattern.

An inviscid flux or a sensor
----------------------------

Add a ``wp.func`` next to :src:`numerics/kernels.py:keep_pe_flux` and a branch in ``k_flux``. Required checks: free-stream preservation on the curvilinear
two-block grid, order of accuracy with ``verification/mms_order.py``, and the shock tubes.

A subgrid or wall model
-----------------------

Write the numpy reference first, then the kernel, and require agreement: 1e-12 for SGS models (:src:`tests/test_sgs.py`), 1e-10 for wall models
(:src:`tests/test_wallmodel.py`). Change both together. A wall model also needs an a-priori test against DNS data and the global momentum balance in the
solver.

A term in the turbulence model
------------------------------

Change ``source_value`` in :src:`numerics/sa.py:sa_kernels` and :src:`numerics/sa.py:sa_source_numpy` together; the manufactured solution uses the
second. The implicit diagonal follows by itself, since it differentiates the source numerically. Rerun ``verification/sa_mms.py``.

A motion mode
-------------

Add a type to :src:`structure/modes.py:build_modes` that returns wall displacements per unit coordinate. Volume deformation, forced motion, generalized
forces and flutter then work without changes. State in :src:`structure/flutter.py` whether the coordinate is a length.

A verification case
-------------------

Put a script in ``verification/`` with a docstring that gives its purpose and command. Write results to ``verification/results/`` and a short table to
``verification/README.md``. Both appear in these manuals at the next build. Add a coarse version as a test if it runs in seconds.
