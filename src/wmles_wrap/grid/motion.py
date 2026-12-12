"""Moving grids (R8): swept face volumes, grid velocities and the moving-grid time stepping.

Arbitrary Lagrangian-Eulerian (ALE) form on cells that follow the grid nodes,

    d(V Q)/dt = -sum_f (F.S - v_g.S Q)_f + ...,

where v_g.S is the rate at which a face sweeps volume. The swept volume of a bilinear face whose
nodes move linearly from x0 to x1 is

    dV_f = int_0^1 int_f dx . dS dt = [g(x0) + 4 g((x0 + x1) / 2) + g(x1)] / 6,   dx = x1 - x0,

exact because S is quadratic in time. With x = c + a u + b v + e u v on (u, v) in [-1, 1]^2 and dx
written with the same basis (c', a', b', e'),

    g = 4 c'.(a x b) + 4/3 [a'.(a x e) + b'.(e x b)].

The cell volumes of grid/metrics.py are those of hexahedra with the same bilinear faces, so
V(x1) - V(x0) = sum of the outward dV_f to round-off. The solver uses the BDF combination of the swept
volumes, v_g.S = c0 dV_f^{n+1} - c1 dV_f^n ((c0, c1) as for the state, numerics/implicit.py), and the
volume changes of the two levels in the time derivative are sums of the same numbers: a uniform flow
stays uniform on any moving grid (discrete geometric conservation law) for BDF1 and BDF2.

With x0 = x1 = X the same kernel gives the linearized rate of a displacement field dx on the grid X,
which is what the linearized frequency domain solver needs (numerics/lfd.py).
"""

# NOTE: no "from __future__ import annotations": Warp must resolve closure types in kernel signatures.

from dataclasses import dataclass

import numpy as np
import warp as wp

from .connectivity import build_padded_nodes, parent_blocks_as_subs, slice_padded_nodes


@wp.func
def _flux_of_displacement(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d,
                          da: wp.vec3d, db: wp.vec3d, dc: wp.vec3d, dd: wp.vec3d):
    """int dx . dS over the bilinear face with corners a, b, c, d (S = 1/2 (c - a) x (d - b)) and the
    corner displacements da .. dd."""
    q = wp.float64(0.25)
    A = q * (b + c - a - d)
    B = q * (c + d - a - b)
    E = q * (a + c - b - d)
    C1 = q * (da + db + dc + dd)
    A1 = q * (db + dc - da - dd)
    B1 = q * (dc + dd - da - db)
    return (wp.float64(4.0) * wp.dot(C1, wp.cross(A, B))
            + wp.float64(4.0) / wp.float64(3.0) * (wp.dot(A1, wp.cross(A, E)) + wp.dot(B1, wp.cross(E, B))))


@wp.kernel
def k_swept(X0: wp.array3d(dtype=wp.vec3d), X1: wp.array3d(dtype=wp.vec3d), DX: wp.array3d(dtype=wp.vec3d),
            axis: int, ng: int, out: wp.array3d(dtype=wp.float64)):
    """Volume swept by the interior faces normal to ``axis`` in the direction of their area vector,
    for the node displacement DX while the nodes go from X0 to X1 (padded node arrays)."""
    i, j, k = wp.tid()
    p = wp.vec3i(i + ng, j + ng, k + ng)
    # corner offsets in the order of the area vectors of grid/metrics.py
    e1 = wp.vec3i(0, 1, 0)
    e2 = wp.vec3i(0, 0, 1)
    if axis == 1:
        e1 = wp.vec3i(0, 0, 1)
        e2 = wp.vec3i(1, 0, 0)
    elif axis == 2:
        e1 = wp.vec3i(1, 0, 0)
        e2 = wp.vec3i(0, 1, 0)
    n1 = p + e1
    n2 = p + e1 + e2
    n3 = p + e2
    a0 = X0[p[0], p[1], p[2]]
    b0 = X0[n1[0], n1[1], n1[2]]
    c0 = X0[n2[0], n2[1], n2[2]]
    d0 = X0[n3[0], n3[1], n3[2]]
    a1 = X1[p[0], p[1], p[2]]
    b1 = X1[n1[0], n1[1], n1[2]]
    c1 = X1[n2[0], n2[1], n2[2]]
    d1 = X1[n3[0], n3[1], n3[2]]
    da = DX[p[0], p[1], p[2]]
    db = DX[n1[0], n1[1], n1[2]]
    dc = DX[n2[0], n2[1], n2[2]]
    dd = DX[n3[0], n3[1], n3[2]]
    h = wp.float64(0.5)
    g0 = _flux_of_displacement(a0, b0, c0, d0, da, db, dc, dd)
    gm = _flux_of_displacement(h * (a0 + a1), h * (b0 + b1), h * (c0 + c1), h * (d0 + d1), da, db, dc, dd)
    g1 = _flux_of_displacement(a1, b1, c1, d1, da, db, dc, dd)
    out[i, j, k] = (g0 + wp.float64(4.0) * gm + g1) / wp.float64(6.0)


@wp.kernel
def k_volume_change(Vi: wp.array3d(dtype=wp.float64), Vj: wp.array3d(dtype=wp.float64),
                    Vk: wp.array3d(dtype=wp.float64), out: wp.array3d(dtype=wp.float64)):
    i, j, k = wp.tid()
    out[i, j, k] = Vi[i + 1, j, k] - Vi[i, j, k] + Vj[i, j + 1, k] - Vj[i, j, k] + Vk[i, j, k + 1] - Vk[i, j, k]


@wp.kernel
def k_combine(a: wp.array3d(dtype=wp.float64), b: wp.array3d(dtype=wp.float64), ca: wp.float64, cb: wp.float64,
              out: wp.array3d(dtype=wp.float64)):
    i, j, k = wp.tid()
    out[i, j, k] = ca * a[i, j, k] - cb * b[i, j, k]


def swept_volumes(x0: np.ndarray, x1: np.ndarray, dx: np.ndarray, ng: int, device) -> list[wp.array]:
    """Swept volume of every interior face per axis (float64, shape nc + e_axis) from padded node
    coordinates (see k_swept)."""
    X0 = wp.array(x0, dtype=wp.vec3d, device=device)
    X1 = X0 if x1 is x0 else wp.array(x1, dtype=wp.vec3d, device=device)
    DX = wp.array(np.ascontiguousarray(dx), dtype=wp.vec3d, device=device)
    nc = [n - 1 - 2 * ng for n in x0.shape[:3]]
    out = []
    for ax in range(3):
        a = wp.zeros(tuple(n + (i == ax) for i, n in enumerate(nc)), dtype=wp.float64, device=device)
        wp.launch(k_swept, dim=a.shape, inputs=[X0, X1, DX, ax, ng], outputs=[a], device=device)
        out.append(a)
    return out


def volume_change(sw: list[wp.array], device) -> wp.array:
    """Sum of the outward swept volumes per interior cell."""
    out = wp.zeros((sw[0].shape[0] - 1, sw[0].shape[1], sw[0].shape[2]), dtype=wp.float64, device=device)
    wp.launch(k_volume_change, dim=out.shape, inputs=sw, outputs=[out], device=device)
    return out


def face_mean(x: np.ndarray, axis: int, index: int) -> np.ndarray:
    """Mean of the four nodes of every face of the node layer ``index`` normal to ``axis``."""
    P = np.take(x, index, axis=axis)
    return 0.25 * (P[:-1, :-1] + P[1:, :-1] + P[:-1, 1:] + P[1:, 1:])


@dataclass
class SubMotion:
    """Grid motion of one sub-block, read by the residual kernels (numerics/integrator.py)."""

    vgs: list  # per axis: v_g.S of the interior faces (float64, along the area vectors)
    dv1: wp.array  # V^{n+1} - V^n per interior cell (zeros on a static grid)
    dv0: wp.array  # V^n - V^{n-1}
    wall: dict  # (axis, side) -> grid velocity of the boundary faces (padded tangential range, vec3d)


def sub_motion(solver, sb, vgs, dv1, dv0, v: np.ndarray) -> SubMotion:
    """``v``: padded node velocities of the sub-block."""
    ng = solver.ng
    wall = {}
    for f in sb.face_bc:
        ax, side = f // 2, f % 2
        wall[(ax, side)] = wp.array(face_mean(v, ax, ng if side == 0 else ng + sb.nc[ax]), dtype=wp.vec3d,
                                    device=sb.device)
    return SubMotion(vgs, dv1, dv0, wall)


def padded_nodes(solver, blocks: list[np.ndarray]) -> dict[int, np.ndarray]:
    """Padded node arrays per sub-block for other parent-block coordinates (same topology)."""
    parents = parent_blocks_as_subs(blocks)
    build_padded_nodes(parents, solver.interfaces, solver.ng)
    keep = [s.xp for s in solver.subs]
    slice_padded_nodes(solver.subs, parents, solver.ng)
    out = {s.id: s.xp for s in solver.subs}
    for s, x in zip(solver.subs, keep):
        s.xp = x
    return out


def velocity_motion(solver, velocity: list[np.ndarray]) -> None:
    """Give the current grid the node velocities ``velocity`` (per parent block) without moving it:
    the instantaneous ALE terms (swept-volume rates, wall velocities), no volume change. Used for
    the linearization about a static grid (LFD) and for steadily translating grids."""
    x1 = padded_nodes(solver, [x + v for x, v in zip(solver.parent_blocks, velocity)])
    motion = {}
    for s in solver.subs:
        v = x1[s.id] - s.xp
        zero = wp.zeros(s.nc, dtype=wp.float64, device=s.device)
        motion[s.id] = sub_motion(solver, s, swept_volumes(s.xp, s.xp, v, solver.ng, s.device), zero, zero, v)
    solver.integrator.motion = motion
    solver.node_velocity = velocity


class MovingGrid:
    """Prescribed grid motion X(t) in the dual time stepping (``Solver.motion``).

    ``positions(t)`` returns the parent blocks' node coordinates at time t, with the topology of the
    solver's grid (boundary and interface nodes may move; matched interfaces must stay matched).
    ``advance`` is called by ``ImplicitSolver.step`` with the BDF coefficients of the step.
    """

    def __init__(self, solver, positions, t_prev: float | None = None):
        """The solver's grid becomes X(solver.time). ``t_prev``: time of the previous level (restart
        of a BDF2 run), whose grid is rebuilt from ``positions``."""
        self.s = solver
        self.positions = positions
        self.t = solver.time
        self.t_prev = None
        solver.update_grid([np.array(x) for x in positions(solver.time)])
        self._sw0 = self._dx0 = None
        if t_prev is not None:
            self.t_prev = t_prev
            xm = padded_nodes(solver, positions(t_prev))
            self._dx0 = {s.id: s.xp - xm[s.id] for s in solver.subs}
            self._sw0 = {s.id: swept_volumes(xm[s.id], s.xp, self._dx0[s.id], solver.ng, s.device)
                         for s in solver.subs}
            self._dX0 = [x - y for x, y in zip(solver.parent_blocks, positions(t_prev))]
        solver.motion = self

    def advance(self, t: float, c0: float, c1: float) -> None:
        """Move the grid to X(t) and set the ALE terms of the step (BDF coefficients c0, c1)."""
        s = self.s
        xp0 = {b.id: b.xp for b in s.subs}
        X0 = list(s.parent_blocks)
        s.update_grid([np.array(x) for x in self.positions(t)])
        dX1 = [x - y for x, y in zip(s.parent_blocks, X0)]
        motion, sw1, dx1 = {}, {}, {}
        for b in s.subs:
            dev = b.device
            dx = b.xp - xp0[b.id]
            sw = swept_volumes(xp0[b.id], b.xp, dx, s.ng, dev)
            dv1 = volume_change(sw, dev)
            if c1 != 0.0:
                prev, dv0 = self._sw0[b.id], volume_change(self._sw0[b.id], dev)
                v = c0 * dx - c1 * self._dx0[b.id]
            else:  # BDF1: no level n - 1
                prev, dv0 = sw, wp.zeros_like(dv1)
                v = c0 * dx
            vgs = []
            for a, a0 in zip(sw, prev):
                o = wp.zeros_like(a)
                wp.launch(k_combine, dim=a.shape, inputs=[a, a0, wp.float64(c0), wp.float64(c1)], outputs=[o], device=dev)
                vgs.append(o)
            motion[b.id] = sub_motion(s, b, vgs, dv1, dv0, v)
            sw1[b.id], dx1[b.id] = sw, dx
        s.integrator.motion = motion
        s.node_velocity = [c0 * d - (c1 * d0 if c1 != 0.0 else 0.0)
                           for d, d0 in zip(dX1, self._dX0 if c1 != 0.0 else dX1)]
        self._sw0, self._dx0, self._dX0 = sw1, dx1, dX1
        self.t_prev, self.t = self.t, t
