"""Geometric coarse grids for the multigrid preconditioner (docs/plan_rans.md, R4 M1).

A coarse level keeps every other node of each (patch-split) parent block along the axes that are
coarsened, so it is again a structured multiblock grid and goes through the normal setup
pipeline (connectivity, padded nodes, BCs, metrics, halos). Coarse cell (i, j, k) is the union of
the fine cells f*(i, j, k) + {0, f-1} (f = 1 or 2 per axis).

Which axes are coarsened depends only on the cell count along the axis: an axis is halved when
its count is even and the half keeps at least ``min_cells`` cells. Two blocks that share a face
have the same counts along the face's tangential axes, so their coarse faces match node for node
and the coarse interfaces are found geometrically like the fine ones. ``min_cells`` >= the ghost
layers keeps every coarse parent block at least as thick as the ghost slab that interface halos
map through. One-cell-thick axes (quasi-2D grids) are never coarsened.

Sub-blocks: a fine partition whose cuts are multiples of the accumulated factor of every level
(``alignment``) has coarse sub-blocks that are exactly the fine ones with halved index ranges, on
the same devices, so restriction and prolongation never cross sub-blocks.
"""

from __future__ import annotations

import numpy as np

from .block import SubBlock
from .patches import SplitGrid

Factors = list[tuple[int, int, int]]  # per parent block: coarsening factor (1 or 2) per axis


def coarsening_plan(blocks: list[np.ndarray], levels: int, min_cells: int = 2,
                    min_ratio: float = 1.5) -> list[Factors]:
    """Factors of up to ``levels`` successive coarsenings of the parent blocks (node arrays).
    Stops early when a level would reduce the total cell count by less than ``min_ratio``
    (only a few blocks or axes left to halve: the level would cost a full smoothing pass for
    little coarsening)."""
    nc = [[int(n) - 1 for n in x.shape[:3]] for x in blocks]
    plan: list[Factors] = []
    for _ in range(levels):
        fac = [tuple(2 if n % 2 == 0 and n // 2 >= min_cells else 1 for n in c) for c in nc]
        coarse = [[n // f for n, f in zip(c, fb)] for c, fb in zip(nc, fac)]
        if sum(np.prod(c) for c in nc) < min_ratio * sum(np.prod(c) for c in coarse):
            break
        plan.append(fac)
        nc = coarse
    return plan


def alignment(plan: list[Factors], nblocks: int) -> list[tuple[int, int, int]]:
    """Accumulated factor per parent block and axis: fine partition cuts must be multiples of it."""
    out = [np.ones(3, dtype=int) for _ in range(nblocks)]
    for fac in plan:
        for b, f in enumerate(fac):
            out[b] *= np.asarray(f)
    return [tuple(int(v) for v in a) for a in out]


def coarsen_blocks(blocks: list[np.ndarray], factors: Factors) -> list[np.ndarray]:
    out = []
    for x, (fi, fj, fk) in zip(blocks, factors):
        for a, f in enumerate((fi, fj, fk)):
            if (x.shape[a] - 1) % f:
                raise ValueError(f"block of {x.shape[:3]} nodes cannot be coarsened by {(fi, fj, fk)}")
        out.append(np.ascontiguousarray(x[::fi, ::fj, ::fk]))
    return out


def coarsen_grid(grid: SplitGrid, factors: Factors) -> SplitGrid:
    """The coarse SplitGrid: subsampled blocks, the same face labels and interface faces."""
    return SplitGrid(
        blocks=coarsen_blocks(grid.blocks, factors),
        labels=[dict(lab) for lab in grid.labels],
        interface_faces=set(grid.interface_faces),
        origin=[(fb, tuple(o // f for o, f in zip(off, fac))) for (fb, off), fac in zip(grid.origin, factors)],
    )


def coarsen_subs(subs: list[SubBlock], factors: Factors, blocks: list[np.ndarray]) -> list[SubBlock]:
    """Coarse sub-blocks: the fine ones (same id, parent and device) with index ranges divided by
    the parent's factors. ``blocks``: the coarse parent node arrays."""
    out = []
    for s in subs:
        f = factors[s.parent]
        if any(v % fa for v, fa in zip(s.lo + s.hi, f + f)):
            raise ValueError(f"sub-block {s.id} range {s.lo}..{s.hi} is not aligned to {f}")
        lo = tuple(v // fa for v, fa in zip(s.lo, f))
        hi = tuple(v // fa for v, fa in zip(s.hi, f))
        x = blocks[s.parent][lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1].copy()
        out.append(SubBlock(id=s.id, parent=s.parent, lo=lo, hi=hi, x=x, parent_nn=blocks[s.parent].shape[:3],
                            device=s.device))
    return out
