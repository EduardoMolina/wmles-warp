"""Off-body Cartesian bricks (R10 stage O4), after OVERFLOW's ``$GBRICK`` off-body grids.

The off-body region is filled with levels of uniform Cartesian bricks. Level n has the spacing
``h_n = spacing * 2^(n-1)``, and every brick has ``brick`` cells per edge, so a brick of level n+1
covers exactly 2 x 2 x 2 bricks of level n. All levels share one lattice, anchored at the origin
(and at the symmetry plane along its axis), so the bricks of a level abut node to node over full
faces and are joined by the ordinary 1-to-1 interfaces; the levels and the near-body grids are
joined by overset interpolation.

* Level 1: the bricks that hold a near-body grid node, or lie within ``buffer`` cells of one.
* Level n+1: the bricks that hold a level-n brick, or lie within ``buffer`` level-(n+1) cells of
  one, so the region grows by about a factor of 2 per level.
* Every level is clipped to the far-field box, the near-body bounding box enlarged by ``far``, and
  the last level is the whole box. Along a symmetry axis the box starts at the plane (near-body
  grids may cross it).

The bricks of a level are then merged into boxes along the planes where the level's occupancy
changes (a tensor-product cut), so the boxes share full faces; a level that is a box of bricks
becomes one block, and the implicit lines run across it.

A box face without a neighbour of its level is a ``farfield`` boundary on the far-field box, a
``slip`` boundary on the symmetry plane or at the span ends of a 2D case, and an ``overset``
boundary elsewhere. A 2D case (``span`` axis) has one cell across the span of the near-body grids.

The coarse cells inside a finer level are blanked by the overlap minimization of
``grid/overset.py`` (their finer donors are smaller), and the bricks inside a body by its hole cut.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

FACE_LABELS = {"overset": "offbody_overset", "farfield": "offbody_farfield", "slip": "offbody_slip"}


@dataclass
class OffBodyOptions:
    spacing: float  # level-1 cell size (OVERFLOW DS)
    far: float  # far-field distance from the near-body bounding box (OVERFLOW DFAR)
    brick: int = 16  # cells per brick edge
    buffer: int = 4  # cells of a level beyond the finer level (level 1: beyond the near-body nodes)
    symmetry: tuple[int, float] | None = None  # (axis, value): no bricks below the plane (OVERFLOW I_YMIN)
    span: int | None = None  # 2D: the axis with one cell across the near-body span
    max_levels: int = 40


@dataclass
class Brick:
    """A box of bricks of one level (see _boxes)."""

    level: int  # 1: finest
    index: tuple[int, int, int]  # lattice index of its first brick at its level (0 along a span axis)
    x: np.ndarray  # nodes (ni, nj, nk, 3), i, j, k along x, y, z
    faces: dict[int, str] = field(default_factory=dict)  # face -> overset | farfield | slip (others: interfaces)


def _ranges(lo: np.ndarray, hi: np.ndarray, size: float, origin: np.ndarray, axes) -> np.ndarray:
    """Unique lattice indices of the bricks of edge ``size`` that intersect the boxes [lo, hi]
    (N, 3), along ``axes`` (the others 0)."""
    a = np.floor((lo - origin) / size).astype(np.int64)
    b = np.floor((hi - origin) / size).astype(np.int64)
    span = (b - a).max(axis=0)
    out = []
    for d in itertools.product(*(range(int(span[ax]) + 1) if ax in axes else (0,) for ax in range(3))):
        idx = a + np.array(d)
        ok = np.all(idx <= b, axis=1)
        out.append(idx[ok])
    idx = np.unique(np.concatenate(out), axis=0)
    idx[:, [ax for ax in range(3) if ax not in axes]] = 0
    return np.unique(idx, axis=0)


def offbody_bricks(nodes: list[np.ndarray], opt: OffBodyOptions) -> list[Brick]:
    """Bricks of all levels around the near-body grid nodes (each (..., 3))."""
    pts = np.concatenate([np.asarray(x, dtype=np.float64).reshape(-1, 3) for x in nodes])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    axes = [a for a in range(3) if a != opt.span]
    origin = np.zeros(3)
    box_lo, box_hi = lo - opt.far, hi + opt.far
    if opt.symmetry is not None:
        sa, sv = opt.symmetry
        if sa == opt.span:
            raise ValueError("off-body: the symmetry axis cannot be the span axis")
        if hi[sa] <= sv:
            raise ValueError(f"off-body: no near-body node above the symmetry plane (axis {sa}, value {sv})")
        # near-body grids may cross the plane (caps, collars); the bricks start at it
        origin[sa] = sv
        box_lo[sa] = sv
    if opt.span is not None:
        box_lo[opt.span], box_hi[opt.span] = lo[opt.span], hi[opt.span]
    B = int(opt.brick)
    if B < 2 or opt.buffer < 1 or opt.spacing <= 0 or opt.far <= 0:
        raise ValueError("off-body: need spacing, far > 0, brick >= 2 and buffer >= 1")

    def clip(idx: np.ndarray, size: float) -> np.ndarray:
        """Bricks that intersect the far-field box (open on the low side of the symmetry plane)."""
        blo = origin + idx * size
        keep = np.ones(len(idx), dtype=bool)
        for a in axes:
            keep &= (blo[:, a] < box_hi[a]) & (blo[:, a] + size > box_lo[a])
        return idx[keep]

    def full_range(size: float) -> tuple[np.ndarray, np.ndarray]:
        """Index range [r0, r1) of the bricks that intersect the far-field box."""
        r0 = np.array([int(np.floor((box_lo[a] - origin[a]) / size)) if a != opt.span else 0 for a in range(3)])
        r1 = np.array([int(np.ceil((box_hi[a] - origin[a]) / size)) if a != opt.span else 1 for a in range(3)])
        return r0, r1

    def full(size: float) -> np.ndarray:
        r0, r1 = full_range(size)
        return np.stack(np.meshgrid(*(np.arange(a, b) for a, b in zip(r0, r1)), indexing="ij"), -1).reshape(-1, 3)

    def dilate_cover(blo: np.ndarray, bhi: np.ndarray, h: float) -> np.ndarray:
        m = opt.buffer * h
        dl, dh = blo.copy(), bhi.copy()
        dl[:, axes] -= m
        dh[:, axes] += m
        return clip(_ranges(dl, dh, B * h, origin, axes), B * h)

    levels = []
    h = float(opt.spacing)
    cur = dilate_cover(pts, pts, h)
    for n in range(1, opt.max_levels + 1):
        r0, r1 = full_range(B * h)
        last = len(cur) >= int(np.prod((r1 - r0).astype(float)))
        if last:
            cur = full(B * h)
        levels.append((h, cur))
        if last:
            break
        size = B * h
        blo = origin + cur * size
        bhi = blo + size
        h *= 2.0
        cur = dilate_cover(blo, bhi, h)
    else:
        raise ValueError(f"off-body: the far field is not reached in {opt.max_levels} levels")

    bricks = []
    for n, (h, idx) in enumerate(levels, start=1):
        size = B * h
        r0, r1 = full_range(size)
        for I0, I1 in _boxes(idx):
            lin = []
            for a in range(3):
                if a == opt.span:
                    lin.append(np.array([lo[a], hi[a]]))
                else:
                    lin.append(np.linspace(origin[a] + I0[a] * size, origin[a] + I1[a] * size, B * (I1[a] - I0[a]) + 1))
            x = np.stack(np.meshgrid(*lin, indexing="ij"), -1)
            faces = {}
            for f in range(6):
                a, side = f // 2, f % 2
                if a == opt.span:
                    faces[f] = "slip"
                    continue
                if _face_neighbour(idx, I0, I1, a, side):
                    continue  # the box beyond is of this level: interface (full face, see _boxes)
                nb = list(I0)
                nb[a] = I1[a] if side else I0[a] - 1
                if opt.symmetry is not None and a == opt.symmetry[0] and side == 0 and I0[a] == 0:
                    faces[f] = "slip"
                elif np.any(np.array(nb) < r0) or np.any(np.array(nb) >= r1):
                    faces[f] = "farfield"
                else:
                    faces[f] = "overset"
            bricks.append(Brick(n, tuple(int(v) for v in I0), np.ascontiguousarray(x), faces))
    return bricks


def _boxes(idx: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The bricks of one level merged into boxes [I0, I1) of a tensor-product cut: along each axis
    the cuts are the lattice planes where the occupancy changes anywhere, so every box is
    uniformly occupied and two neighbouring boxes share a full face."""
    lo = idx.min(axis=0)
    shape = idx.max(axis=0) - lo + 1
    occ = np.zeros(shape, dtype=bool)
    occ[tuple((idx - lo).T)] = True
    cuts = []
    for a in range(3):
        o = np.moveaxis(occ, a, 0)
        change = [p for p in range(1, shape[a]) if np.any(o[p] != o[p - 1])]
        cuts.append([0] + change + [int(shape[a])])
    out = []
    for i0, i1 in zip(cuts[0][:-1], cuts[0][1:]):
        for j0, j1 in zip(cuts[1][:-1], cuts[1][1:]):
            for k0, k1 in zip(cuts[2][:-1], cuts[2][1:]):
                if occ[i0, j0, k0]:
                    out.append((lo + np.array([i0, j0, k0]), lo + np.array([i1, j1, k1])))
    return out


def _face_neighbour(idx: np.ndarray, I0: np.ndarray, I1: np.ndarray, a: int, side: int) -> bool:
    """True if the brick beyond the face (any brick of the face; the cut makes them all alike)
    belongs to the level."""
    nb = np.array(I0)
    nb[a] = I1[a] if side else I0[a] - 1
    return bool(np.any(np.all(idx == nb, axis=1)))


def level_summary(bricks: list[Brick]) -> list[tuple[int, int, int]]:
    """(level, blocks, cells) per level."""
    out = []
    for n in sorted({b.level for b in bricks}):
        sel = [b for b in bricks if b.level == n]
        out.append((n, len(sel), sum(int(np.prod(np.array(b.x.shape[:3]) - 1)) for b in sel)))
    return out
