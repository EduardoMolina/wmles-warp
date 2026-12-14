"""Overset (chimera) connectivity, built on the host (R10 stage O1).

The solver is cell-centered, so cells, not nodes, are blanked and interpolated. Every padded
cell of a parent block is a field cell (1), a hole (0) or a receiver (-1). Receivers take
the trilinear interpolation of 8 donor cell values of another grid, holes are never used.

Grids are the groups of parent blocks connected through 1-to-1 interfaces: blocks split at
patches, or abutting off-body bricks of one level, are one grid. A cell never takes donors
from its own grid.

``build_overset`` works on the parent blocks with their padded nodes (the ghosts mirrored at
physical and overset faces, copied across interfaces, as in ``connectivity.build_padded_nodes``):

1. Geometry: padded cell centroids (the mean of the 8 nodes, as in the solver) and volumes.
   Ghost cells beyond an overset face and beyond no physical face are *receiver ghosts*. Any
   other padded cell carries the value of one interior cell, its *source*: the cell itself,
   the mirror cell across a physical face (filled by the BC kernels) or the donor cell across
   an interface (halo). Edge ghosts beyond both an overset and a physical face have no
   source: the BC kernels fill them from receiver ghosts after the interpolation.
2. Holes: interior cells inside the closed wall surface of a component that does not own
   the block (generalized winding number, ``inside_surface``), and imported masks such as
   the hole columns of an OVERFLOW ``grid.in`` (``holes_from_iblank``).
3. Donor candidates: every interior cell and receiver ghost is located in the blocks of the
   other grids. A donor stencil is a dual cell, the hexahedron of 8 neighbouring padded
   centroids (base + {0,1}^3). The search starts at the nearest centroid (cKDTree) and walks
   from dual cell to dual cell; in each, Newton inverts the trilinear map (float64). The
   trilinear weights reproduce linear fields exactly. A candidate is kept when each stencil
   cell with a weight above ``weight_tol`` has a source that is not a hole.
   Near-wall projection (``wall_gap`` > 0): two grids that share a wall discretize it with
   different facets, apart by about h^2 kappa / 8, much more than the first cell height. A
   point of grid A near its wall is then outside grid B or below B's wall. Before the search
   in B, a point at distance d_A from A's wall (closest point p_A) moves to
   q + phi (p_B + d_A n_B - q), p_B the closest point of B's wall and n_B its normal: the
   same distance from B's wall. This applies when p_A and p_B are closer than ``wall_gap``
   with normals within ``wall_angle``; phi = 1 - (d_A / ``wall_blend``)^2 fades it out away
   from the wall (quadratic: the relative error of the wall distance near the wall, about
   d_A gap / blend^2, stays negligible).
   The walls extend over the padded (ghost) nodes, so the receiver ghosts beyond an overset
   face project onto the continuation of their wall, not onto its edge. That continuation is
   straight (the ghost nodes are point mirrors), so on a curved wall it rises by about
   (2 ds)^2 kappa / 2 at the second ghost layer and tilts by 2 ds kappa: ``wall_gap`` and
   ``wall_angle`` must allow for both. Without the projection, those ghosts would take
   donors that far out in the boundary layer.
4. Overlap minimization: an interior cell whose smallest candidate donor (the weighted mean
   of the stencil volumes) is smaller than ``size_ratio`` times its own volume is an
   optional receiver: it becomes a receiver near the field cells and a hole further away.
5. Fringe iteration: receivers are the non-field cells within ``fringe`` index steps
   (L1 distance |di| + |dj| + |dk|, across interfaces) of a field cell, plus the receiver
   ghosts in that range. The residual of a cell reads exactly the cells within L1 distance 2:
   MUSCL reads i +- 2 along each axis, and the face gradients add the face neighbours of the
   two cells of a face. Each receiver takes its smallest donor whose significant stencil cells are
   all field. An optional receiver without one returns to the field; a mandatory receiver
   (hole fringe, receiver ghost) without one returns the optional receivers of its best
   candidate stencil to the field. This repeats until nothing changes (the set of optional
   receivers only shrinks). Mandatory receivers left without a donor are orphans and take
   the nearest field cell of another grid.

Interface ghosts whose source is a receiver are receivers too, with the source's donor, so
the overset stage can run after the halo exchange without a second one. Physical-BC ghosts
of receivers are refilled by the BC kernels after the interpolation.
"""

# NOTE: no "from __future__ import annotations": Warp resolves kernel annotations at definition.

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import warp as wp
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from .block import SubBlock

log = logging.getLogger(__name__)

# stencil corner c = i + 2 j + 4 k of the dual cell base + (i, j, k)
OFFSETS = np.array([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)], dtype=np.int64)

FIELD, HOLE, RECEIVER = 1, 0, -1


@dataclass
class Component:
    """A body for hole cutting: its closed wall surface cuts the blocks of the other components."""

    name: str
    blocks: list[int]  # parent blocks that belong to the component (never cut by it)
    walls: list[tuple[int, int]]  # (parent block, face) of the wall faces that form its surface


@dataclass
class OversetOptions:
    fringe: int = 2  # receivers: non-field cells within this L1 index distance of a field cell (<= ghost layers)
    size_ratio: float = 1.0  # a cell becomes an optional receiver when a donor is smaller than this times its volume (0: off)
    hole_offset: float = 0.0  # also cut cells within this distance outside a component surface
    mirror: tuple[tuple[int, float], ...] = ()  # (axis, value) planes that close the surfaces (symmetry)
    wall_gap: float = 0.0  # near-wall projection between walls closer than this (0: off)
    wall_blend: float | None = None  # wall distance where the projection fades out (default 20 wall_gap)
    wall_angle: float = 60.0  # largest angle (degrees) between the normals of two walls taken as one surface
    weight_tol: float = 1.0e-9  # stencil weights below this are dropped (and the rest renormalized)
    xi_tol: float = 1.0e-6  # tolerance on the local coordinates of a donor point (0..1)
    max_walk: int = 24  # dual cells visited per point in the donor search
    chunk: int = 200_000  # points per vectorized search batch


@dataclass
class DonorList:
    """Receivers of one parent block interpolated from one donor parent block (padded indices)."""

    recv: int
    donor: int
    recv_idx: np.ndarray  # (N, 3) int32 padded cell index in recv
    base_idx: np.ndarray  # (N, 3) int32 padded index of the stencil base in donor
    weights: np.ndarray  # (N, 8) float64, corner c = i + 2 j + 4 k; sum 1


@dataclass
class OversetConnectivity:
    iblank: list[np.ndarray]  # per parent block, padded cell shape, int8: 1 field, 0 hole, -1 receiver
    donors: list[DonorList]
    orphans: list[tuple[int, np.ndarray]] = field(default_factory=list)  # (parent, (N, 3) padded idx)
    stats: dict = field(default_factory=dict)


# ---- geometry ------------------------------------------------------------------------------

def padded_centroids(xp: np.ndarray) -> np.ndarray:
    """Cell centroids (mean of the 8 nodes) of a padded node array (n0, n1, n2, 3)."""
    return 0.125 * sum(xp[i : xp.shape[0] - 1 + i, j : xp.shape[1] - 1 + j, k : xp.shape[2] - 1 + k]
                       for i, j, k in OFFSETS)


def padded_volumes(xp: np.ndarray) -> np.ndarray:
    """|d_i . (d_j x d_k)| with the mean edge vectors of each cell: a cell size measure, exact
    for parallelepipeds."""
    d = []
    for ax in range(3):
        e = 0.0
        for i, j, k in OFFSETS:
            if (i, j, k)[ax] == 0:
                hi = [i, j, k]
                hi[ax] = 1
                a = xp[i : xp.shape[0] - 1 + i, j : xp.shape[1] - 1 + j, k : xp.shape[2] - 1 + k]
                b = xp[hi[0] : xp.shape[0] - 1 + hi[0], hi[1] : xp.shape[1] - 1 + hi[1],
                       hi[2] : xp.shape[2] - 1 + hi[2]]
                e = e + 0.25 * (b - a)
        d.append(e)
    return np.abs(np.einsum("...d,...d->...", d[0], np.cross(d[1], d[2])))


def trilinear_weights(xi: np.ndarray, deriv: bool = False):
    """Weights (M, 8) of the stencil corners at local coordinates xi (M, 3), and with
    ``deriv`` their derivatives (M, 8, 3)."""
    f = np.where(OFFSETS[None, :, :] == 1, xi[:, None, :], 1.0 - xi[:, None, :])  # (M, 8, 3)
    w = f[:, :, 0] * f[:, :, 1] * f[:, :, 2]
    if not deriv:
        return w
    s = np.where(OFFSETS == 1, 1.0, -1.0)[None]  # d f / d xi
    dw = np.stack([s[..., 0] * f[:, :, 1] * f[:, :, 2],
                   f[:, :, 0] * s[..., 1] * f[:, :, 2],
                   f[:, :, 0] * f[:, :, 1] * s[..., 2]], axis=-1)
    return w, dw


def invert_trilinear(X8: np.ndarray, q: np.ndarray, iters: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Local coordinates xi (M, 3) with sum_c w_c(xi) X8[:, c] = q, by Newton from the centre.
    Returns xi and a convergence flag (|residual| <= 1e-9 of the cell size)."""
    M = len(q)
    xi = np.full((M, 3), 0.5)
    h = np.abs(X8 - X8[:, :1]).max(axis=(1, 2)) + 1e-300
    act = np.arange(M)
    for _ in range(iters):
        if act.size == 0:
            break
        w, dw = trilinear_weights(xi[act], deriv=True)
        X = X8[act]
        r = np.einsum("mc,mcd->md", w, X) - q[act]
        J = np.einsum("mca,mcd->mda", dw, X)  # J[m, :, a] = dX/dxi_a
        c0, c1, c2 = J[:, :, 0], J[:, :, 1], J[:, :, 2]
        x12, x20, x01 = np.cross(c1, c2), np.cross(c2, c0), np.cross(c0, c1)
        det = np.einsum("md,md->m", c0, x12)
        ok = np.abs(det) > 1e-30 * h[act] ** 3
        det = np.where(ok, det, 1.0)
        dxi = np.stack([np.einsum("md,md->m", r, x12), np.einsum("md,md->m", r, x20),
                        np.einsum("md,md->m", r, x01)], axis=-1) / det[:, None]
        dxi[~ok] = 0.0
        xi[act] = np.clip(xi[act] - dxi, -3.0, 4.0)
        done = ~ok | (np.abs(dxi).max(axis=1) < 1e-13)
        act = act[~done]
    w = trilinear_weights(xi)
    res = np.linalg.norm(np.einsum("mc,mcd->md", w, X8) - q, axis=1)
    return xi, res <= 1e-9 * h


_F64_ZERO, _F64_HALF, _F64_ONE = wp.float64(0.0), wp.float64(0.5), wp.float64(1.0)


@wp.func
def _trilinear_point(xc: wp.array3d(dtype=wp.vec3d), b: wp.vec3i, xi: wp.vec3d):
    """X(xi) and J = dX/dxi of the dual cell with base b (float64)."""
    X = wp.vec3d(_F64_ZERO, _F64_ZERO, _F64_ZERO)
    J = wp.mat33d(_F64_ZERO, _F64_ZERO, _F64_ZERO, _F64_ZERO, _F64_ZERO, _F64_ZERO, _F64_ZERO, _F64_ZERO, _F64_ZERO)
    for c in range(8):
        ci, cj, ck = c & 1, (c >> 1) & 1, (c >> 2) & 1
        fx, fy, fz = _F64_ONE - xi[0], _F64_ONE - xi[1], _F64_ONE - xi[2]
        sx, sy, sz = -_F64_ONE, -_F64_ONE, -_F64_ONE
        if ci == 1:
            fx = xi[0]
            sx = _F64_ONE
        if cj == 1:
            fy = xi[1]
            sy = _F64_ONE
        if ck == 1:
            fz = xi[2]
            sz = _F64_ONE
        p = xc[b[0] + ci, b[1] + cj, b[2] + ck]
        X = X + (fx * fy * fz) * p
        J = J + wp.outer(p, wp.vec3d(sx * fy * fz, fx * sy * fz, fx * fy * sz))
    return X, J


@wp.kernel
def _k_locate(xc: wp.array3d(dtype=wp.vec3d), pts: wp.array(dtype=wp.vec3d), start: wp.array(dtype=wp.vec3i),
              pmax: wp.vec3i, tol: wp.float64, max_walk: int,
              found: wp.array(dtype=wp.int32), base: wp.array(dtype=wp.vec3i), xis: wp.array(dtype=wp.vec3d)):
    """Stencil walk with Newton inversion of the trilinear map, one point per thread (as
    DonorBlock.locate_numpy)."""
    i = wp.tid()
    q = pts[i]
    b = start[i]
    lo = wp.float64(-3.0)
    hi = wp.float64(4.0)
    res_tol = wp.float64(1.0e-9)
    for walk in range(max_walk):
        h = _F64_ZERO
        p0 = xc[b[0], b[1], b[2]]
        for c in range(8):
            d = xc[b[0] + (c & 1), b[1] + ((c >> 1) & 1), b[2] + ((c >> 2) & 1)] - p0
            h = wp.max(h, wp.max(wp.abs(d[0]), wp.max(wp.abs(d[1]), wp.abs(d[2]))))
        xi = wp.vec3d(_F64_HALF, _F64_HALF, _F64_HALF)
        for it in range(30):
            X, J = _trilinear_point(xc, b, xi)
            det = wp.determinant(J)
            if wp.abs(det) <= wp.float64(1.0e-30) * h * h * h:
                break
            dxi = wp.inverse(J) * (X - q)
            xi = xi - dxi
            xi = wp.vec3d(wp.clamp(xi[0], lo, hi), wp.clamp(xi[1], lo, hi), wp.clamp(xi[2], lo, hi))
            if wp.max(wp.abs(dxi[0]), wp.max(wp.abs(dxi[1]), wp.abs(dxi[2]))) < wp.float64(1.0e-13):
                break
        X, J = _trilinear_point(xc, b, xi)
        conv = wp.length(X - q) <= res_tol * h
        # step towards the point; an unconverged Newton (strongly curved thin cells near a
        # wall) still gives the direction, with steps of up to 3 cells
        step = wp.vec3i(0, 0, 0)
        for a in range(3):
            if xi[a] < -tol:
                step[a] = wp.max(int(wp.floor(xi[a])), -3)
            elif xi[a] > _F64_ONE + tol:
                step[a] = wp.min(int(wp.floor(xi[a])), 3)
        if conv and step[0] == 0 and step[1] == 0 and step[2] == 0:
            found[i] = 1
            base[i] = b
            xis[i] = xi
            return
        nb = wp.vec3i(wp.clamp(b[0] + step[0], 0, pmax[0]), wp.clamp(b[1] + step[1], 0, pmax[1]),
                      wp.clamp(b[2] + step[2], 0, pmax[2]))
        if nb[0] == b[0] and nb[1] == b[1] and nb[2] == b[2]:
            return  # walked into the edge of the block (or an unconverged Newton inside it)
        b = nb


class DonorBlock:
    """Point location in the dual cells of one block's padded centroids."""

    def __init__(self, xc: np.ndarray):
        self.xc = xc
        self.P = np.array(xc.shape[:3])
        flat = xc.reshape(-1, 3)
        self.tree = cKDTree(flat)
        self.lo, self.hi = flat.min(axis=0), flat.max(axis=0)
        # reach of each centroid: a point in one of its 8 dual cells is closer than the sum of
        # the longest dual-cell edges along the three axes
        reach = np.zeros(xc.shape[:3])
        for ax in range(3):
            e = np.linalg.norm(np.diff(xc, axis=ax), axis=-1)
            pad = [(0, 0)] * 3
            pad[ax] = (1, 0)
            lo = np.pad(e, pad, mode="edge")
            pad[ax] = (0, 1)
            reach += np.maximum(lo, np.pad(e, pad, mode="edge"))
        self.reach = reach.ravel()
        self._xc_dev = None

    def in_box(self, q: np.ndarray, margin: float = 0.0) -> np.ndarray:
        pad = 1e-9 * (self.hi - self.lo) + margin
        return np.all((q >= self.lo - pad) & (q <= self.hi + pad), axis=1)

    def stencil(self, base: np.ndarray) -> np.ndarray:
        """Centroids (M, 8, 3) of the dual cells with padded base indices (M, 3)."""
        idx = base[:, None, :] + OFFSETS[None]
        return self.xc[idx[..., 0], idx[..., 1], idx[..., 2]]

    def _start(self, q: np.ndarray):
        """Points in reach of the block and the dual cell to start from (their nearest centroid)."""
        act = np.flatnonzero(self.in_box(q))
        if act.size == 0:
            return act, np.zeros((0, 3), dtype=np.int64)
        dist, nn = self.tree.query(q[act], workers=-1)
        near = dist <= 1.5 * self.reach[nn]
        act, nn = act[near], nn[near]
        return act, np.clip(np.stack(np.unravel_index(nn, tuple(self.P)), axis=-1), 0, self.P - 2)

    def locate(self, q: np.ndarray, xi_tol: float = 1e-6, max_walk: int = 24, device: str = "cpu"):
        """Dual cells containing the points q (M, 3): (found, base (M, 3), xi (M, 3)), with the
        Warp kernel ``_k_locate``."""
        M = len(q)
        found = np.zeros(M, dtype=bool)
        base = np.zeros((M, 3), dtype=np.int64)
        xi = np.zeros((M, 3))
        act, b0 = self._start(q)
        if act.size == 0:
            return found, base, xi
        if self._xc_dev is None:
            self._xc_dev = wp.array(self.xc, dtype=wp.vec3d, device=device)
        n = len(act)
        f = wp.zeros(n, dtype=wp.int32, device=device)
        bb = wp.zeros(n, dtype=wp.vec3i, device=device)
        xx = wp.zeros(n, dtype=wp.vec3d, device=device)
        pm = self.P - 2
        wp.launch(_k_locate, dim=n, device=device,
                  inputs=[self._xc_dev, wp.array(q[act], dtype=wp.vec3d, device=device),
                          wp.array(b0.astype(np.int32), dtype=wp.vec3i, device=device),
                          wp.vec3i(int(pm[0]), int(pm[1]), int(pm[2])), wp.float64(xi_tol), int(max_walk), f, bb, xx])
        ok = f.numpy() > 0
        found[act[ok]] = True
        base[act[ok]] = bb.numpy()[ok]
        xi[act[ok]] = xx.numpy()[ok]
        return found, base, xi

    def locate_numpy(self, q: np.ndarray, xi_tol: float = 1e-6, max_walk: int = 24):
        """Reference for ``locate`` in numpy (vectorized over the points)."""
        M = len(q)
        found = np.zeros(M, dtype=bool)
        base = np.zeros((M, 3), dtype=np.int64)
        xi = np.zeros((M, 3))
        act, b = self._start(q)
        for _ in range(max_walk):
            if act.size == 0:
                break
            x, conv = invert_trilinear(self.stencil(b), q[act])
            inside = conv & np.all((x >= -xi_tol) & (x <= 1.0 + xi_tol), axis=1)
            hit = act[inside]
            found[hit], base[hit], xi[hit] = True, b[inside], x[inside]
            fl = np.floor(x).astype(np.int64)
            step = np.where(x < -xi_tol, np.maximum(fl, -3), np.where(x > 1.0 + xi_tol, np.minimum(fl, 3), 0))
            nb = np.clip(b + step, 0, self.P - 2)
            moving = ~inside & np.any(nb != b, axis=1)
            act, b = act[moving], nb[moving]
        return found, base, xi


# ---- hole cutting ----------------------------------------------------------------------------

@dataclass
class Surface:
    verts: np.ndarray  # (nv, 3) float64
    tris: np.ndarray  # (nt, 3) int32, oriented out of the body (into the fluid)


def component_surface(parent_x: list[np.ndarray], walls: list[tuple[int, int]],
                      mirror: tuple[tuple[int, float], ...] = (), ng: int = 0) -> Surface:
    """Triangulated wall faces oriented into the fluid, closed by reflection in the ``mirror``
    planes (the reflected triangles are reversed). With ``ng`` > 0, ``parent_x`` are padded
    nodes and each face extends over the padded tangential range (its ghost nodes)."""
    verts, tris, nv = [], [], 0
    for b, f in walls:
        x = parent_x[b]
        ax, side = f // 2, f % 2
        k = ng if side == 0 else x.shape[ax] - 1 - ng
        F = np.take(x, k, axis=ax)
        inner = np.take(x, k + 1 if side == 0 else k - 1, axis=ax)
        n1, n2 = F.shape[:2]
        idx = np.arange(n1 * n2).reshape(n1, n2)
        a, bb, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
        t = np.concatenate([np.stack([a, bb, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
        V = F.reshape(-1, 3)
        n = np.cross(V[t[:, 1]] - V[t[:, 0]], V[t[:, 2]] - V[t[:, 0]])
        into = (inner.reshape(-1, 3) - V)[t].mean(axis=1)
        if np.sum(np.einsum("md,md->m", n, into)) < 0.0:
            t = t[:, ::-1]
        verts.append(V)
        tris.append(t + nv)
        nv += len(V)
    if not verts:
        return Surface(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32))
    V = np.concatenate(verts).astype(np.float64)
    T = np.concatenate(tris)
    e1, e2 = V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
    keep = np.linalg.norm(np.cross(e1, e2), axis=1) > 1e-12 * (np.sum(e1 * e1, 1) + np.sum(e2 * e2, 1))
    T = T[keep]
    for ax, val in mirror:
        Vm = V.copy()
        Vm[:, ax] = 2.0 * val - Vm[:, ax]
        T = np.concatenate([T, T[:, ::-1] + len(V)])
        V = np.concatenate([V, Vm])
    return Surface(V, T.astype(np.int32))


def extrusion_axis(surf: Surface) -> int | None:
    """The axis that every triangle is parallel to (a 2D wall extruded in span), else None."""
    V, T = surf.verts, surf.tris
    if len(T) == 0:
        return None
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    nn = np.linalg.norm(n, axis=1)
    for ax in range(3):
        if np.all(np.abs(n[:, ax]) <= 1e-9 * nn):
            return ax
    return None


@wp.kernel
def _k_inside(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), offset: float, out: wp.array(dtype=wp.int32)):
    i = wp.tid()
    p = pts[i]
    q = wp.mesh_query_point_sign_winding_number(mesh, p, 1.0e30, 2.0, 0.5)
    r = int(0)
    if q.result:
        if q.sign < 0.0:
            r = 1
        elif offset > 0.0:
            c = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
            if wp.length(c - p) < offset:
                r = 1
    out[i] = r


def inside_surface(points: np.ndarray, surf: Surface, offset: float = 0.0, device: str = "cpu") -> np.ndarray:
    """True for points inside the oriented surface (generalized winding number >= 1/2, Warp
    BVH), or within ``offset`` of it. An extruded 2D wall (open span ends) is stretched along
    its extrusion axis for the test, which makes the end openings negligible."""
    out = np.zeros(len(points), dtype=bool)
    if len(surf.tris) == 0 or len(points) == 0:
        return out
    V = surf.verts.copy()
    P = np.asarray(points, dtype=np.float64).copy()
    origin = 0.5 * (V.min(axis=0) + V.max(axis=0))
    V -= origin
    P -= origin
    ax = extrusion_axis(surf)
    if ax is not None:
        plane = [a for a in range(3) if a != ax]
        size = max(np.ptp(V[:, plane], axis=0).max(), 1e-300)
        span = max(np.ptp(V[:, ax]), 1e-300)
        mid = 0.5 * (V[:, ax].min() + V[:, ax].max())
        s = 100.0 * size / span  # ends < 1e-4 of a turn; float32 solid angles stay accurate
        V[:, ax] = (V[:, ax] - mid) * s
        P[:, ax] = (P[:, ax] - mid) * s
        P[:, ax] = np.clip(P[:, ax], -0.25 * s * span, 0.25 * s * span)  # points beyond the span ends
    lo, hi = V.min(axis=0) - offset, V.max(axis=0) + offset
    cand = np.flatnonzero(np.all((P >= lo) & (P <= hi), axis=1))
    if cand.size == 0:
        return out
    mesh = wp.Mesh(points=wp.array(V.astype(np.float32), dtype=wp.vec3, device=device),
                   indices=wp.array(surf.tris.ravel(), dtype=wp.int32, device=device),
                   support_winding_number=True)
    pts = wp.array(P[cand].astype(np.float32), dtype=wp.vec3, device=device)
    res = wp.zeros(len(cand), dtype=wp.int32, device=device)
    wp.launch(_k_inside, dim=len(cand), inputs=[mesh.id, pts, float(offset), res], device=device)
    out[cand] = res.numpy() > 0
    return out


@wp.func
def _closest_on_triangle(p: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    """Closest point of triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5), float64."""
    zero = wp.float64(0.0)
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    q = a
    if d1 <= zero and d2 <= zero:
        q = a
    elif d3 >= zero and d4 <= d3:
        q = b
    elif d6 >= zero and d5 <= d6:
        q = c
    elif vc <= zero and d1 >= zero and d3 <= zero:
        q = a + (d1 / (d1 - d3)) * ab
    elif vb <= zero and d2 >= zero and d6 <= zero:
        q = a + (d2 / (d2 - d6)) * ac
    elif va <= zero and d4 - d3 >= zero and d5 - d6 >= zero:
        q = b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b)
    else:
        den = wp.float64(1.0) / (va + vb + vc)
        q = a + (vb * den) * ab + (vc * den) * ac
    return q


@wp.kernel
def _k_closest(mesh: wp.uint64, verts: wp.array(dtype=wp.vec3d), tris: wp.array(dtype=wp.int32),
               pts: wp.array(dtype=wp.vec3d), origin: wp.vec3d,
               out: wp.array(dtype=wp.vec3d), face: wp.array(dtype=wp.int32)):
    """Float32 BVH picks the triangle, the closest point on it is float64 (as wall_distance.py)."""
    i = wp.tid()
    p = pts[i]
    d = p - origin
    q = wp.mesh_query_point_no_sign(mesh, wp.vec3(wp.float32(d[0]), wp.float32(d[1]), wp.float32(d[2])), 1.0e30)
    if q.result:
        t = q.face
        out[i] = _closest_on_triangle(p, verts[tris[3 * t]], verts[tris[3 * t + 1]], verts[tris[3 * t + 2]])
        face[i] = t
    else:
        out[i] = p
        face[i] = -1


class WallSurface:
    """Closest points on an oriented wall surface (float64 result)."""

    def __init__(self, surf: Surface, device: str = "cpu"):
        V, T = surf.verts, surf.tris
        self.device = device
        self.origin = 0.5 * (V.min(axis=0) + V.max(axis=0))
        n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        self.normals = n / np.linalg.norm(n, axis=1, keepdims=True)
        self.mesh = wp.Mesh(points=wp.array((V - self.origin).astype(np.float32), dtype=wp.vec3, device=device),
                            indices=wp.array(T.ravel(), dtype=wp.int32, device=device))
        self.verts = wp.array(V, dtype=wp.vec3d, device=device)
        self.tris = wp.array(T.ravel(), dtype=wp.int32, device=device)

    def closest(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Closest points (M, 3) and the unit normals (into the fluid) of their triangles."""
        if len(q) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3))
        out = wp.zeros(len(q), dtype=wp.vec3d, device=self.device)
        face = wp.zeros(len(q), dtype=wp.int32, device=self.device)
        o = self.origin
        wp.launch(_k_closest, dim=len(q), device=self.device,
                  inputs=[self.mesh.id, self.verts, self.tris, wp.array(q, dtype=wp.vec3d, device=self.device),
                          wp.vec3d(o[0], o[1], o[2]), out, face])
        return out.numpy(), self.normals[np.maximum(face.numpy(), 0)]


def holes_from_iblank(grid, iblank: list[np.ndarray | None]) -> list[np.ndarray | None]:
    """Hole cells of the split blocks from node IBLANKs of the file blocks (OVERFLOW
    ``grid.in``: 0 = hole node, < 0 = surface fringe node, 1 = field). A cell is a hole when
    one of its 8 nodes is a hole. ``grid`` is the SplitGrid (block origins and k flips)."""
    out = []
    for b, x in enumerate(grid.blocks):
        fb, lo = grid.origin[b]
        ib = iblank[fb] if 0 <= fb < len(iblank) else None  # fb -1: off-body brick
        if ib is None:
            out.append(None)
            continue
        n = x.shape[:3]
        w = ib[lo[0] : lo[0] + n[0], lo[1] : lo[1] + n[1], lo[2] : lo[2] + n[2]]
        if b in grid.flipped:
            w = w[:, :, ::-1]
        h = w == 0
        out.append(np.any([h[i : n[0] - 1 + i, j : n[1] - 1 + j, k : n[2] - 1 + k] for i, j, k in OFFSETS], axis=0))
    return out


# ---- connectivity ----------------------------------------------------------------------------

class _Layout:
    """Global numbering of the padded cells of all parent blocks."""

    def __init__(self, parents: list[SubBlock], ng: int):
        self.ng = ng
        self.nc = [np.array(p.nc) for p in parents]
        self.P = [tuple(int(n) + 2 * ng for n in p.nc) for p in parents]
        sizes = [int(np.prod(P)) for P in self.P]
        self.off = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        self.n = int(self.off[-1])
        self.block = np.repeat(np.arange(len(parents)), sizes)

    def ids(self, b: int, pidx: np.ndarray) -> np.ndarray:
        return self.off[b] + np.ravel_multi_index(tuple(np.moveaxis(pidx, -1, 0)), self.P[b])

    def pidx(self, gid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b = self.block[gid]
        out = np.zeros((len(gid), 3), dtype=np.int64)
        for bb in np.unique(b):
            m = b == bb
            out[m] = np.stack(np.unravel_index(gid[m] - self.off[bb], self.P[bb]), axis=-1)
        return b, out

    def view(self, a: np.ndarray, b: int) -> np.ndarray:
        return a[self.off[b] : self.off[b + 1]].reshape(self.P[b])


def _groups(nblocks: int, interfaces) -> np.ndarray:
    g = np.arange(nblocks)

    def root(a):
        while g[a] != a:
            g[a] = g[g[a]]
            a = g[a]
        return a

    for itf in interfaces:
        ra, rb = root(itf.recv), root(itf.donor)
        if ra != rb:
            g[max(ra, rb)] = min(ra, rb)
    return np.array([root(a) for a in range(nblocks)])


def _sources(L: _Layout, parents, interfaces, overset_faces):
    """Receiver ghosts, interior flags and the source of every padded cell (see module doc)."""
    ng = L.ng
    itf_at = {(i.recv, i.recv_face): i for i in interfaces}
    src = np.full(L.n, -2, dtype=np.int64)
    via_bc = np.zeros(L.n, dtype=bool)
    interior = np.zeros(L.n, dtype=bool)
    rg = np.zeros(L.n, dtype=bool)
    logical = []
    for b, p in enumerate(parents):
        P, nc = L.P[b], L.nc[b]
        lg = np.stack(np.meshgrid(*[np.arange(n) - ng for n in P], indexing="ij"), axis=-1)
        logical.append(lg)
        beyond = [(lg[..., f // 2] < 0) if f % 2 == 0 else (lg[..., f // 2] >= nc[f // 2]) for f in range(6)]
        ovs = np.zeros(P, dtype=bool)
        phys = np.zeros(P, dtype=bool)
        for f in range(6):
            if (b, f) in overset_faces:
                ovs |= beyond[f]
            elif (b, f) not in itf_at:
                phys |= beyond[f]
        inn = ~np.any(beyond, axis=0)
        ids = L.off[b] + np.arange(int(np.prod(P))).reshape(P)
        L.view(interior, b)[...] = inn
        L.view(rg, b)[...] = ovs & ~phys
        s = L.view(src, b)
        s[inn] = ids[inn]
        s[ovs & ~phys] = -1
    for _ in range(4):  # ghosts of ghosts (edges, corners) resolve in later passes
        changed = False
        for b in range(len(parents)):
            P, nc, lg = L.P[b], L.nc[b], logical[b]
            s, vb = L.view(src, b), L.view(via_bc, b)
            for f in range(6):
                ax, side = f // 2, f % 2
                slab = (lg[..., ax] < 0) if side == 0 else (lg[..., ax] >= nc[ax])
                todo = slab & (s == -2)
                if not todo.any():
                    continue
                r = np.argwhere(todo)
                if (b, f) in overset_faces:
                    continue
                itf = itf_at.get((b, f))
                if itf is None:  # physical face: mirror cell
                    m = r.copy()
                    m[:, ax] = (2 * ng - 1 - r[:, ax]) if side == 0 else (2 * (ng + nc[ax]) - 1 - r[:, ax])
                    val = s[m[:, 0], m[:, 1], m[:, 2]]
                    ok = val != -2
                    s[r[ok, 0], r[ok, 1], r[ok, 2]] = val[ok]
                    vb[r[ok, 0], r[ok, 1], r[ok, 2]] = True
                else:
                    d = itf.map_cells(r - ng) + ng
                    Pd = np.array(L.P[itf.donor])
                    inr = np.all((d >= 0) & (d < Pd), axis=1)
                    sd, vd = L.view(src, itf.donor), L.view(via_bc, itf.donor)
                    val = np.full(len(r), -2, dtype=np.int64)
                    val[inr] = sd[d[inr, 0], d[inr, 1], d[inr, 2]]
                    ok = val != -2
                    rr = r[ok]
                    s[rr[:, 0], rr[:, 1], rr[:, 2]] = val[ok]
                    vb[rr[:, 0], rr[:, 1], rr[:, 2]] = vd[d[ok, 0], d[ok, 1], d[ok, 2]]
                changed |= bool(ok.any())
        if not changed:
            break
    src[src == -2] = -1
    return interior, rg, src, via_bc


def _first_per_key(keys: np.ndarray, sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique keys among the selected entries (sorted by key, then preference) and the index of
    the first selected entry of each."""
    idx = np.flatnonzero(sel)
    k, first = np.unique(keys[idx], return_index=True)
    return k, idx[first]


class _Projection:
    """Near-wall projection of query points between grids that share a wall (module doc)."""

    def __init__(self, L, surfaces, ids, pA, nA, dA, phi, opt):
        self.L, self.surfaces, self.opt = L, surfaces, opt
        self.ids, self.pA, self.nA, self.dA, self.phi = ids, pA, nA, dA, phi  # sorted global ids near a wall
        self.n_shifted = 0

    def shifted(self, b: int, qids: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """Query points for donor block b (copies of pts, shifted near shared walls)."""
        surf = self.surfaces.get(b)
        if surf is None or len(self.ids) == 0:
            return pts
        pos = np.searchsorted(self.ids, qids)
        pos = np.minimum(pos, len(self.ids) - 1)
        near = self.ids[pos] == qids
        if not near.any():
            return pts
        k = pos[near]
        pB, nB = surf.closest(pts[near])
        d = pB - self.pA[k]
        same = (np.linalg.norm(d, axis=1) <= self.opt.wall_gap) & (np.einsum("md,md->m", nB, self.nA[k]) >= np.cos(np.radians(self.opt.wall_angle)))
        out = pts.copy()
        sel = np.flatnonzero(near)[same]
        ks = k[same]
        target = pB[same] + self.dA[ks, None] * nB[same]  # same distance from B's wall
        out[sel] += self.phi[ks, None] * (target - pts[sel])
        self.n_shifted += int(same.sum())
        return out


def _wall_projection(L, xps, walls, query, cent, opt) -> _Projection:
    blend = opt.wall_blend if opt.wall_blend is not None else 20.0 * opt.wall_gap
    surfaces, ids, pA, nA, dA, phi = {}, [], [], [], [], []
    for b in range(len(xps)):
        faces = sorted(f for bb, f in walls if bb == b)
        if not faces:
            continue
        surfaces[b] = WallSurface(component_surface(xps, [(b, f) for f in faces], ng=L.ng))
        q = L.off[b] + np.flatnonzero(query[L.off[b] : L.off[b + 1]])
        p, n = surfaces[b].closest(cent[q])
        d = np.linalg.norm(cent[q] - p, axis=1)
        keep = d < blend
        ids.append(q[keep])
        pA.append(p[keep])
        nA.append(n[keep])
        dA.append(d[keep])
        phi.append(1.0 - (d[keep] / blend) ** 2)
    if not ids:
        return _Projection(L, {}, np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0),
                           np.zeros(0), opt)
    return _Projection(L, surfaces, np.concatenate(ids), np.concatenate(pA), np.concatenate(nA),
                       np.concatenate(dA), np.concatenate(phi), opt)


def build_overset(parents: list[SubBlock], interfaces, overset_faces: set[tuple[int, int]], ng: int,
                  options: OversetOptions | None = None, components: list[Component] = (),
                  holes: list[np.ndarray | None] | None = None,
                  walls: set[tuple[int, int]] = frozenset()) -> OversetConnectivity:
    """Overset connectivity of parent blocks with padded nodes (see the module docstring).

    ``interfaces``: parent-level 1-to-1 connections; ``overset_faces``: (block, face) of the
    overset boundaries (every other unconnected face is a physical boundary); ``holes``:
    imported hole masks per parent block (logical cell shape) or None; ``walls``: (block, face)
    of the wall faces, for the near-wall projection."""
    opt = options or OversetOptions()
    if not 1 <= opt.fringe <= ng:
        raise ValueError(f"overset fringe {opt.fringe} must be between 1 and the ghost layers ({ng})")
    nb = len(parents)
    t0 = time.perf_counter()
    L = _Layout(parents, ng)
    group = _groups(nb, interfaces)
    interior, rg, src, via_bc = _sources(L, parents, interfaces, overset_faces)
    cent = np.concatenate([padded_centroids(p.xp).reshape(-1, 3) for p in parents])
    vol = np.concatenate([padded_volumes(p.xp).ravel() for p in parents])

    # 2. holes
    H0 = np.zeros(L.n, dtype=bool)
    for b in range(nb):
        if holes is not None and holes[b] is not None:
            v = L.view(H0, b)
            v[ng:-ng, ng:-ng, ng:-ng] = holes[b]
    xs = [p.x for p in parents]
    query = interior | rg
    # cut regions: a block cut by a component never donates inside it (body + hole_offset), even
    # through a dual cell whose corners lie outside (coarse cells straddling the offset)
    cut_region = []
    for comp in components:
        surf = component_surface(xs, comp.walls, opt.mirror)
        cut = np.isin(L.block, [b for b in range(nb) if b not in set(comp.blocks)]) & interior & ~H0
        idx = np.flatnonzero(cut)
        H0[idx[inside_surface(cent[idx], surf, opt.hole_offset)]] = True
        own = np.isin(L.block, list(comp.blocks)) & query
        region = np.zeros(L.n, dtype=bool)
        idx = np.flatnonzero(own)
        region[idx[inside_surface(cent[idx], surf, opt.hole_offset)]] = True
        cut_region.append((set(comp.blocks), region))
    n_cut = int(H0.sum())
    log.info("overset: %d padded cells, %d holes cut (%.1f s)", L.n, n_cut, time.perf_counter() - t0)

    # 3. donor candidates
    tol = opt.weight_tol
    cq, cs, cw, cz, cb, cbase = [], [], [], [], [], []
    proj = _wall_projection(L, [p.xp for p in parents], walls, query, cent, opt) if opt.wall_gap > 0 else None
    for b in range(nb):
        locator = DonorBlock(cent[L.off[b] : L.off[b + 1]].reshape(L.P[b] + (3,)))
        allowed = query & (group[L.block] != group[b])
        for owners, region in cut_region:
            if b not in owners:
                allowed &= ~region
        qids = np.flatnonzero(allowed)
        qids = qids[locator.in_box(cent[qids], margin=opt.wall_gap if proj is not None else 0.0)]
        pts = cent[qids]
        if proj is not None:  # near the wall (where it matters) a point moves by about wall_gap at most
            pts = proj.shifted(b, qids, pts)
            inb = locator.in_box(pts)
            qids, pts = qids[inb], pts[inb]
        for s0 in range(0, len(qids), opt.chunk):
            q = qids[s0 : s0 + opt.chunk]
            found, base, xi = locator.locate(pts[s0 : s0 + opt.chunk], opt.xi_tol, opt.max_walk)
            if not found.any():
                continue
            q, base, xi = q[found], base[found], xi[found]
            st = L.ids(b, base[:, None, :] + OFFSETS[None])  # (M, 8) global ids
            w = trilinear_weights(xi)
            ss = src[st]
            sig = np.abs(w) > tol
            ok = np.all(~sig | ((ss >= 0) & ~H0[np.maximum(ss, 0)]), axis=1)
            if not ok.any():
                continue
            q, st, w, ss, base = q[ok], st[ok], w[ok], ss[ok], base[ok]
            cq.append(q)
            cs.append(ss)
            cw.append(w)
            cz.append(np.einsum("mc,mc->m", np.abs(w), vol[st]))
            cb.append(np.full(len(q), b, dtype=np.int32))
            cbase.append(base)
    if cq:
        cq, cs, cw, cz = np.concatenate(cq), np.concatenate(cs), np.concatenate(cw), np.concatenate(cz)
        cb, cbase = np.concatenate(cb), np.concatenate(cbase)
    else:
        cq, cs, cw, cz = (np.zeros(0, np.int64), np.zeros((0, 8), np.int64), np.zeros((0, 8)), np.zeros(0))
        cb, cbase = np.zeros(0, np.int32), np.zeros((0, 3), np.int64)
    log.info("overset: %d donor candidates (%.1f s)", len(cq), time.perf_counter() - t0)
    order = np.lexsort((cz, cq))
    cq, cs, cw, cz, cb, cbase = cq[order], cs[order], cw[order], cz[order], cb[order], cbase[order]
    sig = np.abs(cw) > tol
    css = np.maximum(cs, 0)

    # 4. optional receivers (overlap minimization)
    M = np.zeros(L.n, dtype=bool)
    if opt.size_ratio > 0 and len(cq):
        k, first = _first_per_key(cq, np.ones(len(cq), dtype=bool))
        better = cz[first] < opt.size_ratio * vol[k]
        M[k[better & interior[k] & ~H0[k]]] = True
    smaller = cz < opt.size_ratio * vol[cq]

    # 5. fringe iteration
    r = np.arange(-opt.fringe, opt.fringe + 1)
    box = (np.abs(r)[:, None, None] + np.abs(r)[None, :, None] + np.abs(r)[None, None, :]) <= opt.fringe
    it = 0
    while True:
        it += 1
        F = interior & ~H0 & ~M
        Fp = np.zeros(L.n, dtype=bool)
        Fp[src >= 0] = F[src[src >= 0]]
        D = np.zeros(L.n, dtype=bool)
        for b in range(nb):
            L.view(D, b)[...] = binary_dilation(L.view(Fp, b), structure=box)
        R = D & ~Fp & (interior | rg)
        valid = np.all(~sig | ((cs >= 0) & F[css]), axis=1) & R[cq] & (smaller | ~M[cq])
        got, pick = _first_per_key(cq, valid)
        has = np.zeros(L.n, dtype=bool)
        has[got] = True
        missing = R & ~has
        revert = missing & M
        mand = missing & ~M
        n_rev = int(revert.sum())
        M[revert] = False
        rev_ok = np.all(~sig | ((cs >= 0) & (F | M)[css]), axis=1) & mand[cq]
        mq, mpick = _first_per_key(cq, rev_ok)
        if len(mpick):
            st = cs[mpick][sig[mpick]]
            st = st[M[st]]
            n_rev += len(np.unique(st))
            M[st] = False
        log.info("overset: fringe iteration %d: %d receivers, %d returned to the field (%.1f s)",
                 it, int(R.sum()), n_rev, time.perf_counter() - t0)
        if n_rev == 0:
            break
    orphan = mand  # mandatory receivers left without a donor

    # receivers at the padded level: interior cells and receiver ghosts with their own donors,
    # interface copies of receivers with their source's donor
    donor_of = np.full(L.n, -1, dtype=np.int64)
    donor_of[got] = pick
    copies = (src >= 0) & ~via_bc & ~interior
    copies[copies] = R[src[copies]]
    recv_src = np.concatenate([np.flatnonzero(R), src[copies]])
    rb, rp = L.pidx(np.concatenate([np.flatnonzero(R), np.flatnonzero(copies)]))
    cand = donor_of[recv_src]
    w_sig = np.where(sig, cw, 0.0)
    w_sig /= np.maximum(w_sig.sum(axis=1, keepdims=True), 1e-300)
    parts: dict[tuple[int, int], list] = {}
    m = cand >= 0
    for b, d in sorted(set(zip(rb[m].tolist(), cb[cand[m]].tolist()))):
        sel = m.copy()
        sel[m] = (rb[m] == b) & (cb[cand[m]] == d)
        parts.setdefault((b, d), []).append((rp[sel], cbase[cand[sel]], w_sig[cand[sel]]))

    # orphans: the nearest field cell of another grid
    orph_ids = np.flatnonzero(orphan)
    if len(orph_ids):
        log.warning("overset: %d orphan receivers take the nearest field cell of another grid", len(orph_ids))
        fid = np.flatnonzero(F)
        near = np.full(L.n, -1, dtype=np.int64)
        for g in np.unique(group[L.block[orph_ids]]):
            pool = fid[group[L.block[fid]] != g]
            sel = orph_ids[group[L.block[orph_ids]] == g]
            if len(pool):
                near[sel] = pool[cKDTree(cent[pool]).query(cent[sel])[1]]
        fb = near[recv_src[~m]]
        ok = fb >= 0
        if ok.any():
            db, dp = L.pidx(fb[ok])
            ob, op = rb[~m][ok], rp[~m][ok]
            w1 = np.zeros((len(op), 8))
            w1[:, 0] = 1.0
            for b, d in sorted(set(zip(ob.tolist(), db.tolist()))):
                sel = (ob == b) & (db == d)
                parts.setdefault((b, d), []).append((op[sel], dp[sel], w1[sel]))
    donors = [DonorList(recv=b, donor=d,
                        recv_idx=np.concatenate([x[0] for x in v]).astype(np.int32),
                        base_idx=np.concatenate([x[1] for x in v]).astype(np.int32),
                        weights=np.concatenate([x[2] for x in v]))
              for (b, d), v in sorted(parts.items())]

    ib = np.zeros(L.n, dtype=np.int8)
    ib[Fp] = FIELD
    Rp = R.copy()
    Rp[src >= 0] |= R[src[src >= 0]]
    ib[Rp] = RECEIVER
    iblank = [L.view(ib, b).copy() for b in range(nb)]
    orphans = []
    if len(orph_ids):
        ob, op = L.pidx(orph_ids)
        orphans = [(int(b), op[ob == b].astype(np.int32)) for b in np.unique(ob)]
    stats = {
        "cells": int(interior.sum()), "field": int((F & interior).sum()),
        "receivers": int((R & interior).sum()), "receiver_ghosts": int((R & rg).sum()),
        "holes": int((interior & ~F & ~R).sum()), "cut": n_cut, "candidates": int(len(cq)),
        "orphans": int(len(orph_ids)), "iterations": it,
        "orphans_with_candidates": int(np.isin(orph_ids, cq).sum()),
        "projected": proj.n_shifted if proj is not None else 0,
    }
    return OversetConnectivity(iblank=iblank, donors=donors, orphans=orphans, stats=stats)
