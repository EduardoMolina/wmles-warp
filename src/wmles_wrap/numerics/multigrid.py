"""Transfers and coarse operators of the geometric linear multigrid preconditioner
(docs/plan_rans.md, R4 M2 and M3).

Between a level and the next coarser one (``Solver.coarse_levels``; grid/coarsen.py) every coarse
cell is the union of the f0 x f1 x f2 fine cells (f = 1 or 2 per axis, per parent block) of the same
sub-block, on the same device, so no transfer crosses a sub-block or a device.

- **Restriction** of a linear residual: the sum over the children, in a fixed order. The residual is
  volume-integrated (R = V dQ/dt), so the sum is the residual of the agglomerated cell.
- **Prolongation** of a correction: piecewise-constant injection of the parent's value. It is the
  transpose of the restriction, <r, P e> = <P^T r, e> with P^T the sum (adjoint design rule 6).
- **State** of the coarse operator: U and mu_t volume-weighted with the fine volumes (a convex
  combination, so density and pressure stay positive, and the sum of V U over the children is kept),
  then the coarse integrator fills U -> W and the BC and halo ghosts. Coarse levels have no
  turbulence model: their mu_t ghosts are 0 beyond walls, the first cell beyond other physical
  boundaries, and the donor cell across interfaces.

**Coarse operators** (``Multigrid.assemble``): every level is rediscretized, i.e. the first-order
operator of ``numerics/implicit.py`` is assembled on the coarse grid from the restricted state, with
the coarse metrics. Rediscretization gets the viscous scaling with the cell size right, which
agglomerating the fine blocks would not. The pseudo-time term is the exception: a mass term, whose
Galerkin coarse operator P^T (V/dtau) P is the sum of the children's V/dtau. The coarse cell's own
V/dtau (from its spectral radius at the same CFL) is about half of that (faces 4x, volume 8x), so
the coarse correction would overshoot smooth errors by up to 2x where V/dtau dominates (low CFL)
and the cycle stagnates (two-block box, CFL 10: 6.6e-3 after 4 V-cycles); it is replaced by the sum.
With dual time the mass term also holds c0 V (``dts`` = V/dtau + c0 V), summed the same way.

The vectors (residuals, corrections) are padded vec5 arrays per sub-block in the solve precision, as
the implicit solver's ``rhs`` and ``dq``; only their interior cells are read and written, and the
caller exchanges ghosts.
"""

# NOTE: no "from __future__ import annotations": Warp must resolve closure types in kernel signatures.

import warp as wp

from ..precision import MixedPrecision, get_mixed, kernel_factory
from .kernels import BC_WALL_ADIABATIC, BC_WALL_ISOTHERMAL


@kernel_factory
def transfer_kernels(mp: MixedPrecision):
    rs, rv5 = mp.residual.scalar, mp.residual.vec5
    v5 = mp.solve.vec5

    @wp.func
    def cell(axis: int, n: int, t1: int, t2: int):
        if axis == 0:
            return wp.vec3i(n, t1, t2)
        if axis == 1:
            return wp.vec3i(t1, n, t2)
        return wp.vec3i(t1, t2, n)

    @wp.kernel(module="unique")
    def k_restrict(x: wp.array3d(dtype=v5), ng: int, f: wp.vec3i, xc: wp.array3d(dtype=v5)):
        """xc = sum of x over the children of each coarse cell (launched over the coarse interior)."""
        i, j, k = wp.tid()
        acc = v5()
        for a in range(f[0]):
            for b in range(f[1]):
                for c in range(f[2]):
                    acc = acc + x[ng + f[0] * i + a, ng + f[1] * j + b, ng + f[2] * k + c]
        xc[ng + i, ng + j, ng + k] = acc

    @wp.kernel(module="unique")
    def k_prolong_add(ec: wp.array3d(dtype=v5), ng: int, f: wp.vec3i, e: wp.array3d(dtype=v5)):
        """e += value of the parent cell in ec (launched over the fine interior)."""
        i, j, k = wp.tid()
        e[ng + i, ng + j, ng + k] = e[ng + i, ng + j, ng + k] + ec[ng + i // f[0], ng + j // f[1], ng + k // f[2]]

    @wp.kernel(module="unique")
    def k_restrict_state(U: wp.array3d(dtype=rv5), mut: wp.array3d(dtype=rs), vol: wp.array3d(dtype=rs), ng: int,
                         f: wp.vec3i, Uc: wp.array3d(dtype=rv5), mutc: wp.array3d(dtype=rs)):
        """Volume-weighted U and mu_t of each coarse cell's children (launched over the coarse interior)."""
        i, j, k = wp.tid()
        V = rs(0.0)
        acc = rv5()
        m = rs(0.0)
        for a in range(f[0]):
            for b in range(f[1]):
                for c in range(f[2]):
                    fi = wp.vec3i(ng + f[0] * i + a, ng + f[1] * j + b, ng + f[2] * k + c)
                    v = vol[fi[0], fi[1], fi[2]]
                    V = V + v
                    acc = acc + v * U[fi[0], fi[1], fi[2]]
                    m = m + v * mut[fi[0], fi[1], fi[2]]
        Uc[ng + i, ng + j, ng + k] = acc / V
        mutc[ng + i, ng + j, ng + k] = m / V

    @wp.kernel(module="unique")
    def k_mut_ghost(mut: wp.array3d(dtype=rs), axis: int, side: int, ng: int, nc: int, wall: int):
        """mu_t ghosts of a physical boundary face: 0 beyond a wall, else the first cell."""
        t1, t2 = wp.tid()
        first = ng
        if side == 1:
            first = ng + nc - 1
        ci = cell(axis, first, t1, t2)
        val = rs(0.0)
        if wall == 0:
            val = mut[ci[0], ci[1], ci[2]]
        for m in range(1, ng + 1):
            g = ng - m
            if side == 1:
                g = ng + nc - 1 + m
            gi = cell(axis, g, t1, t2)
            mut[gi[0], gi[1], gi[2]] = val

    s, m55 = mp.solve.scalar, mp.solve.mat55

    @wp.kernel(module="unique")
    def k_galerkin_dts(dts: wp.array3d(dtype=s), ng: int, f: wp.vec3i, D: wp.array3d(dtype=m55),
                       dtsc: wp.array3d(dtype=s)):
        """Coarse V/dtau := sum of the children's (the Galerkin P^T (V/dtau) P of the mass term),
        replacing the coarse cell's own value in its diagonal block (launched over the coarse interior)."""
        i, j, k = wp.tid()
        acc = s(0.0)
        for a in range(f[0]):
            for b in range(f[1]):
                for c in range(f[2]):
                    acc = acc + dts[ng + f[0] * i + a, ng + f[1] * j + b, ng + f[2] * k + c]
        ci, cj, ck = ng + i, ng + j, ng + k
        d = acc - dtsc[ci, cj, ck]
        Dc = D[ci, cj, ck]
        for q in range(5):
            Dc[q, q] = Dc[q, q] + d
        D[ci, cj, ck] = Dc
        dtsc[ci, cj, ck] = acc

    return k_restrict, k_prolong_add, k_restrict_state, k_mut_ghost, k_galerkin_dts


class Transfer:
    """Restriction and prolongation between the solver levels ``fine`` and ``coarse``."""

    def __init__(self, fine, coarse):
        if coarse.level != fine.level + 1:
            raise ValueError(f"level {coarse.level} is not the next coarser level of level {fine.level}")
        self.fine, self.coarse = fine, coarse
        self.mp = get_mixed(fine.prec.name, fine.cfg.rans.solve_precision)
        (self.k_restrict, self.k_prolong_add, self.k_restrict_state, self.k_mut_ghost,
         self.k_galerkin_dts) = transfer_kernels(self.mp)
        self.factor = {sb.id: wp.vec3i(*fine.mg_plan[0][sb.parent]) for sb in fine.subs}

    def restrict(self, x: dict, xc: dict) -> None:
        """xc = P^T x: per sub-block, the sum of the fine values over each coarse cell."""
        ng = self.fine.ng
        for sb in self.coarse.subs:
            wp.launch(self.k_restrict, dim=sb.nc, inputs=[x[sb.id], ng, self.factor[sb.id]], outputs=[xc[sb.id]],
                      device=sb.device)

    def prolong_add(self, ec: dict, e: dict) -> None:
        """e += P ec: every fine cell receives its parent's value."""
        ng = self.fine.ng
        for sb in self.fine.subs:
            wp.launch(self.k_prolong_add, dim=sb.nc, inputs=[ec[sb.id], ng, self.factor[sb.id]], outputs=[e[sb.id]],
                      device=sb.device)

    def restrict_state(self) -> None:
        """Coarse U, W and mu_t, with all ghosts, from the fine U and mu_t (the latter as left by the
        last ``Integrator.rhs`` on the finest level, or by the restriction from the level above)."""
        f, c, ng = self.fine, self.coarse, self.fine.ng
        I = c.integrator
        for sb in c.subs:
            wp.launch(self.k_restrict_state, dim=sb.nc,
                      inputs=[f.U[sb.id], f.integrator.data[sb.id].mut, f.metrics[sb.id].vol, ng, self.factor[sb.id]],
                      outputs=[c.U[sb.id], I.data[sb.id].mut], device=sb.device)
        I.exact_fn = f.integrator.exact_fn  # dirichlet ghosts (verification)
        I.update_primitives()
        I.t = f.integrator.t
        I.fill_ghosts(I.t)
        mut = {sid: d.mut for sid, d in I.data.items()}
        c.halo.exchange(mut, stages=(0,))
        for d in I.data.values():
            for b in d.bcs:
                wall = int(b.code in (BC_WALL_ADIABATIC, BC_WALL_ISOTHERMAL))
                wp.launch(self.k_mut_ghost, dim=b.dims, inputs=[d.mut, b.axis, b.side, ng, d.sub.nc[b.axis], wall],
                          device=d.sub.device)
        c.halo.exchange(mut, stages=(1, 2))

    def galerkin_dts(self, fine_op, coarse_op) -> None:
        """Coarse operator's V/dtau := the sum of the fine children's (after its assembly)."""
        ng = self.fine.ng
        for sb in self.coarse.subs:
            Lf, Lc = fine_op.lines[sb.id], coarse_op.lines[sb.id]
            wp.launch(self.k_galerkin_dts, dim=sb.nc, inputs=[Lf.dts, ng, self.factor[sb.id]],
                      outputs=[Lc.D, Lc.dts], device=sb.device)
        coarse_op.factored = False  # D changed: the line factorization is redone before the next sweep


class Multigrid:
    """The levels of the preconditioner below a fine ``ImplicitSolver``: one ``ImplicitSolver`` per
    level (``operators``, the fine one first) and the ``Transfer`` from each level to the next."""

    def __init__(self, fine):
        from .implicit import ImplicitSolver

        solvers = [fine.s, *fine.s.coarse_levels()]
        self.operators = [fine, *(ImplicitSolver(c, krylov=False) for c in solvers[1:])]
        self.transfers = [Transfer(a, b) for a, b in zip(solvers[:-1], solvers[1:])]
        self.cfg = fine.cfg.multigrid

    def assemble(self, cfl: float, c0: float | None = None) -> None:
        """Coarse states and operators at ``cfl`` from the fine U and the mu_t of the last
        ``Integrator.rhs``, finest first. The fine operator is the caller's (``assemble``); the
        coarse right-hand sides are set by the cycle. ``c0``: coefficient of V on the diagonal (default:
        the physical time derivative of the dual time stepping)."""
        c0 = self.operators[0].I.bdf[0] if c0 is None else c0
        for tr, fine, op in zip(self.transfers, self.operators[:-1], self.operators[1:]):
            tr.restrict_state()
            op.assemble_operator(cfl, c0)
            tr.galerkin_dts(fine, op)

    def residual(self, op) -> None:
        """Linear residual rhs - A dq of the operator ``op`` into its lines' ``Y`` arrays (the Thomas
        scratch of k_line, free between line sweeps: no extra storage)."""
        s, ng = op.s, op.s.ng
        for sid, d in op.I.data.items():
            L, m = op.lines[sid], s.metrics[sid]
            wp.launch(op.k_linres, dim=d.sub.nc,
                      inputs=[d.W, d.mut, m.Si, m.Sj, m.Sk, m.vol, ng, wp.vec3i(*d.sub.nc), L.la, L.fcode, op.I.params,
                              op.jc, L.D, L.Lo, L.Up, L.rhs, L.dq],
                      outputs=[L.Y], device=d.sub.device)

    def cycle(self, level: int = 0) -> int:
        """One V- or W-cycle (rans.multigrid.cycle) on the assembled system of ``operators[level]``
        (right-hand side ``lines[*].rhs``), improving the correction ``lines[*].dq`` in place:
        pre_sweeps line sweeps, the linear residual restricted to the next level, the coarse
        correction (from zero; once for V, twice for W) prolonged and added, post_sweeps sweeps; the
        coarsest level takes coarse_sweeps sweeps. Fixed sweep counts and sub-block-local transfers:
        a fixed linear operator, bitwise independent of the partitioning. ``dq`` must have current
        interface ghosts (zero is fine); it leaves with them. Returns the sweeps on ``level``."""
        c = self.cfg
        op = self.operators[level]
        if level == len(self.operators) - 1:
            return op.relax(sweeps=c.coarse_sweeps)
        n = op.relax(sweeps=c.pre_sweeps)
        coarse, tr = self.operators[level + 1], self.transfers[level]
        self.residual(op)
        tr.restrict({sid: L.Y for sid, L in op.lines.items()}, {sid: L.rhs for sid, L in coarse.lines.items()})
        for L in coarse.lines.values():
            L.dq.zero_()
            L.dq2.zero_()
        for _ in range(1 if c.cycle == "V" else 2):
            self.cycle(level + 1)
        tr.prolong_add({sid: L.dq for sid, L in coarse.lines.items()}, {sid: L.dq for sid, L in op.lines.items()})
        op.s.halo.exchange({sid: L.dq for sid, L in op.lines.items()}, stages=(0,))
        return n + op.relax(sweeps=c.post_sweeps)
