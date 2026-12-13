Implicit solver internals
=========================

The algorithms are in :doc:`/theory/implicit_solver`. This page describes how the objects fit together.

.. list-table::
   :widths: 34 66
   :header-rows: 1

   * - Object
     - Responsibility
   * - :src:`numerics/implicit.py:ImplicitSolver`
     - Outer iteration, CFL, assembly, line relaxation, update, dual time step
   * - :src:`numerics/sa.py:SAModel`
     - :math:`\nut` field, its residual, operator, sweeps and μ_t
   * - :src:`numerics/krylov.py:FGMRES`
     - Krylov solve around both, with ``relax`` as preconditioner
   * - :src:`numerics/multigrid.py:Multigrid`
     - Coarse ``Solver`` objects, transfers and the cycle
   * - :src:`numerics/lfd.py:LfdSolver`
     - Complex GMRES with the same products and preconditioner

One outer iteration
-------------------

``iterate`` = ``evaluate`` + ``correct``:

#. ``evaluate``: residual, norms, CFL reference.
#. ``assemble(cfl)``: diagonal and off-diagonal blocks on every level.
#. Linear solve: ``relax``, a multigrid cycle or FGMRES.
#. Check for non-finite corrections; on failure return to step 2 with a tenth of the CFL.
#. ``update``: add the limited correction, then solve the SA equation unless FGMRES has done so.

Rules
-----

* **Factorization.** ``factor`` runs once per assembly and ``relax`` only substitutes. Set ``factored = False`` whenever the blocks change.
* **Residual sign and contents.** Anything that evaluates the residual gets the physical time derivative with it. ``lines[*].dts`` already contains
  :math:`V/\Delta\tau + c_0V`; the matrix-free product subtracts :math:`c_0V` again, since the differenced residual has it too.
* **State after a Krylov solve.** The conservative state is restored exactly. Primitives, gradients and μ_t are those of the last perturbed
  evaluation, so recompute them before use.
* **Fixed linear preconditioner for LFD.** Its GMRES is not flexible: it needs a fixed number of sweeps.
* **Differentiable residual.** Matrix-free products and LFD differentiate whatever the residual contains, so new terms are included
  automatically and must be smooth where the flow is.
* **Lines.** ``parallel.keep_lines`` and :src:`grid/partition.py:line_axes` keep lines whole. Dot products rely on it for reproducibility.

Coarse levels
-------------

``Solver.coarse_levels`` builds real ``Solver`` objects from every other node of the parent blocks. With multigrid requested, partition cuts are
aligned so that each coarse sub-block is the half of a fine one on the same device, and transfers never communicate. Coarse
levels have no turbulence model; they receive μ_t by restriction and allocate residual arrays only when asked.

Adjoint readiness
-----------------

A discrete adjoint is a later goal. New residual code has to follow the design rules in the
:doc:`RANS roadmap <roadmap_rans>` (stage R9): the residual is a pure function of state and node coordinates, metrics are device functions of the
coordinates, no data-dependent iteration, no overwritten inputs, and transposable transfers.
