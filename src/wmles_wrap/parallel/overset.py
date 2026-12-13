"""Overset interpolation between sub-blocks, possibly on different devices (R10 stage O2).

``grid/overset.py`` gives, per parent block, the iblank of every padded cell (1 field, 0 hole,
-1 receiver) and the donor lists (receiver, stencil base, 8 trilinear weights). Here they are
mapped to the sub-blocks:

* a receiver is listed in every sub-block whose padded range holds it (interior or ghost), so
  no halo exchange has to follow the interpolation;
* its stencil is read from the donor sub-block whose padded range holds the 8 cells, the one
  whose interior holds the base cell when there is one. Every significant stencil cell is a
  field cell or a ghost of one (filled by the halo exchange and the BCs before the
  interpolation), so the value does not depend on the partitioning: the 8 products are summed
  in a fixed order.

The exchange follows ``parallel/halo.py``: one list per (donor, receiver) sub-block pair; on one
device a single kernel interpolates and scatters, across devices the donor packs the
interpolated values, ``wp.copy`` moves them and the receiver scatters them. Weights are float64
on the host and stored in the scalar type of each interpolated field.

``OversetExchanger`` also holds the masks that freeze receivers and holes: residuals and
corrections are zeroed there, and the line blocks that couple a field cell to a non-field cell
along a line are zeroed, so the line solves give a zero correction at non-field cells and the
lines stop there.
"""

# NOTE: no "from __future__ import annotations": Warp must resolve closure types in kernel signatures.

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import warp as wp

from ..grid.block import SubBlock
from ..grid.overset import FIELD, OversetConnectivity


@dataclass
class _Pair:
    donor: int
    recv: int
    donor_device: str
    recv_device: str
    n: int
    base: wp.array  # (n,) vec3i stencil base, donor padded index (donor device)
    recv_idx: wp.array  # (n,) vec3i receiver padded index (recv device)
    recv_idx_on_donor: "wp.array | None"  # same-device fast path
    weights_host: np.ndarray  # (n, 8) float64
    weights: dict = field(default_factory=dict)  # scalar type -> (n, 8) array on the donor device
    buffers: dict = field(default_factory=dict)  # dtype -> (donor_buf, recv_buf)


_KERNELS: dict = {}


def _scalar_type(dtype):
    """The scalar type of a Warp scalar, vector or matrix type."""
    return getattr(dtype, "_wp_scalar_type_", dtype)


def _interp_kernels(dtype):
    """(interp into a buffer, interp + scatter on one device, scatter) for a field type."""
    if dtype in _KERNELS:
        return _KERNELS[dtype]
    st = _scalar_type(dtype)

    @wp.func
    def interp_at(src: wp.array3d(dtype=dtype), b: wp.vec3i, w: wp.array2d(dtype=st), t: int):
        i, j, k = b[0], b[1], b[2]
        return (w[t, 0] * src[i, j, k] + w[t, 1] * src[i + 1, j, k] + w[t, 2] * src[i, j + 1, k]
                + w[t, 3] * src[i + 1, j + 1, k] + w[t, 4] * src[i, j, k + 1] + w[t, 5] * src[i + 1, j, k + 1]
                + w[t, 6] * src[i, j + 1, k + 1] + w[t, 7] * src[i + 1, j + 1, k + 1])

    @wp.kernel(module="unique")
    def interp(src: wp.array3d(dtype=dtype), base: wp.array(dtype=wp.vec3i), w: wp.array2d(dtype=st),
               buf: wp.array(dtype=dtype)):
        t = wp.tid()
        buf[t] = interp_at(src, base[t], w, t)

    @wp.kernel(module="unique")
    def interp_direct(src: wp.array3d(dtype=dtype), base: wp.array(dtype=wp.vec3i), w: wp.array2d(dtype=st),
                      ridx: wp.array(dtype=wp.vec3i), dst: wp.array3d(dtype=dtype)):
        t = wp.tid()
        r = ridx[t]
        dst[r[0], r[1], r[2]] = interp_at(src, base[t], w, t)

    @wp.kernel(module="unique")
    def scatter(buf: wp.array(dtype=dtype), ridx: wp.array(dtype=wp.vec3i), dst: wp.array3d(dtype=dtype)):
        t = wp.tid()
        r = ridx[t]
        dst[r[0], r[1], r[2]] = buf[t]

    _KERNELS[dtype] = (interp, interp_direct, scatter)
    return _KERNELS[dtype]


_MASKS: dict = {}


def _mask_kernels(dtype):
    """(zero non-field cells of an interior array, of the interior of a padded array, line rows)."""
    if dtype in _MASKS:
        return _MASKS[dtype]
    if wp.types.type_is_vector(dtype) or wp.types.type_is_matrix(dtype):
        @wp.func
        def zero(x: dtype):
            return dtype()
    else:
        @wp.func
        def zero(x: dtype):
            return dtype(0.0)

    @wp.kernel(module="unique")
    def k_interior(x: wp.array3d(dtype=dtype), ib: wp.array3d(dtype=wp.int32), ng: int):
        i, j, k = wp.tid()
        if ib[i + ng, j + ng, k + ng] != 1:
            x[i, j, k] = zero(x[i, j, k])

    @wp.kernel(module="unique")
    def k_padded(x: wp.array3d(dtype=dtype), ib: wp.array3d(dtype=wp.int32), ng: int):
        i, j, k = wp.tid()
        if ib[i + ng, j + ng, k + ng] != 1:
            x[i + ng, j + ng, k + ng] = zero(x[i + ng, j + ng, k + ng])

    @wp.kernel(module="unique")
    def k_rows(lo: wp.array3d(dtype=dtype), up: wp.array3d(dtype=dtype), ib: wp.array3d(dtype=wp.int32),
               la: int, ng: int):
        i, j, k = wp.tid()
        c = wp.vec3i(i + ng, j + ng, k + ng)
        m = wp.vec3i(c[0], c[1], c[2])
        p = wp.vec3i(c[0], c[1], c[2])
        m[la] = m[la] - 1
        p[la] = p[la] + 1
        own = ib[c[0], c[1], c[2]] == 1
        if (not own) or ib[m[0], m[1], m[2]] != 1:
            lo[c[0], c[1], c[2]] = zero(lo[c[0], c[1], c[2]])
        if (not own) or ib[p[0], p[1], p[2]] != 1:
            up[c[0], c[1], c[2]] = zero(up[c[0], c[1], c[2]])

    _MASKS[dtype] = (k_interior, k_padded, k_rows)
    return _MASKS[dtype]


def _window(sub: SubBlock, ng: int) -> tuple[np.ndarray, np.ndarray]:
    """Parent padded cell range [lo, hi) of a sub-block's padded cells."""
    lo = np.asarray(sub.lo)
    return lo, lo + np.asarray(sub.nc) + 2 * ng


def sub_donor_lists(conn: OversetConnectivity, subs: list[SubBlock], ng: int) -> dict:
    """(donor sub, recv sub) -> (base (N, 3), recv (N, 3), weights (N, 8)) in sub padded indices."""
    by_parent = defaultdict(list)
    for s in subs:
        by_parent[s.parent].append(s)
    out = defaultdict(list)
    for d in conn.donors:
        base = d.base_idx.astype(np.int64)
        # donor sub-block: the 2x2x2 stencil in its padded range; prefer the base in its interior
        best = np.full(len(base), -1)
        score = np.full(len(base), -1)
        for ti, t in enumerate(by_parent[d.donor]):
            lo, hi = _window(t, ng)
            holds = np.all((base >= lo) & (base + 1 < hi), axis=1)
            sc = np.sum((base >= lo + ng) & (base < hi - ng), axis=1)
            better = holds & (sc > score)
            best[better], score[better] = ti, sc[better]
        if np.any(best < 0):
            raise RuntimeError(f"overset: donor stencils of parent {d.donor} outside every sub-block")
        recv = d.recv_idx.astype(np.int64)
        for s in by_parent[d.recv]:
            lo_s, hi_s = _window(s, ng)
            inside = np.all((recv >= lo_s) & (recv < hi_s), axis=1)
            for ti in np.unique(best[inside]):
                t = by_parent[d.donor][ti]
                sel = inside & (best == ti)
                out[(t.id, s.id)].append((base[sel] - np.asarray(t.lo), recv[sel] - lo_s, d.weights[sel]))
    return {k: tuple(np.concatenate([p[i] for p in v]) for i in range(3)) for k, v in sorted(out.items())}


class OversetExchanger:
    def __init__(self, subs: list[SubBlock], conn: OversetConnectivity, ng: int, force_staged: bool = False):
        """``force_staged`` routes same-device pairs through the pack/copy/unpack path used between
        devices (tests the multi-GPU path on one device)."""
        self.ng = ng
        self.subs = {s.id: s for s in subs}
        self.conn = conn
        self.iblank: dict[int, wp.array] = {}
        self.iblank_host: dict[int, np.ndarray] = {}
        for s in subs:
            lo, hi = _window(s, ng)
            ib = conn.iblank[s.parent][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.int32)
            self.iblank_host[s.id] = ib
            self.iblank[s.id] = wp.array(ib, dtype=wp.int32, device=s.device)
        self.n_field = int(sum(int((ib[ng:-ng, ng:-ng, ng:-ng] == FIELD).sum())
                               for ib in (conn.iblank[p] for p in sorted({s.parent for s in subs}))))
        self.pairs: list[_Pair] = []
        for (d, r), (base, recv, w) in sub_donor_lists(conn, subs, ng).items():
            dd, rd = self.subs[d].device, self.subs[r].device
            self.pairs.append(_Pair(
                donor=d, recv=r, donor_device=dd, recv_device=rd, n=len(base),
                base=wp.array(base.astype(np.int32), dtype=wp.vec3i, device=dd),
                recv_idx=wp.array(recv.astype(np.int32), dtype=wp.vec3i, device=rd),
                recv_idx_on_donor=(wp.array(recv.astype(np.int32), dtype=wp.vec3i, device=dd)
                                   if dd == rd and not force_staged else None),
                weights_host=np.ascontiguousarray(w, dtype=np.float64)))

    def _weights(self, p: _Pair, st) -> wp.array:
        if st not in p.weights:
            p.weights[st] = wp.array(p.weights_host.astype(wp.dtype_to_numpy(st)), dtype=st,
                                     device=p.donor_device)
        return p.weights[st]

    def interpolate(self, arrays: dict[int, wp.array]) -> None:
        """Receivers of every padded array in ``arrays`` (sub id -> array) from their donors."""
        for p in self.pairs:
            src, dst = arrays[p.donor], arrays[p.recv]
            interp, direct, scatter = _interp_kernels(src.dtype)
            w = self._weights(p, _scalar_type(src.dtype))
            if p.recv_idx_on_donor is not None:
                wp.launch(direct, dim=p.n, inputs=[src, p.base, w, p.recv_idx_on_donor], outputs=[dst],
                          device=p.donor_device)
                continue
            bufs = p.buffers.get(src.dtype)
            if bufs is None:
                bufs = (wp.empty(p.n, dtype=src.dtype, device=p.donor_device),
                        wp.empty(p.n, dtype=src.dtype, device=p.recv_device))
                p.buffers[src.dtype] = bufs
            wp.launch(interp, dim=p.n, inputs=[src, p.base, w], outputs=[bufs[0]], device=p.donor_device)
            wp.synchronize_device(p.donor_device)
            wp.copy(bufs[1], bufs[0])
            wp.launch(scatter, dim=p.n, inputs=[bufs[1], p.recv_idx], outputs=[dst], device=p.recv_device)

    # ---- masks ---------------------------------------------------------------------------------
    def mask_interior(self, arrays: dict[int, wp.array]) -> None:
        """Zero the non-field cells of interior-indexed arrays (residuals)."""
        for sid, x in arrays.items():
            wp.launch(_mask_kernels(x.dtype)[0], dim=x.shape, inputs=[x, self.iblank[sid], self.ng],
                      device=self.subs[sid].device)

    def mask_padded(self, arrays: dict[int, wp.array]) -> None:
        """Zero the non-field interior cells of padded arrays (corrections, Krylov vectors)."""
        for sid, x in arrays.items():
            wp.launch(_mask_kernels(x.dtype)[1], dim=self.subs[sid].nc, inputs=[x, self.iblank[sid], self.ng],
                      device=self.subs[sid].device)

    def mask_rows(self, lower: dict[int, wp.array], upper: dict[int, wp.array], axes: dict[int, int]) -> None:
        """Zero the line blocks of non-field rows and the couplings of field rows to non-field
        neighbours along the line axis ``axes[sid]``."""
        for sid, lo in lower.items():
            wp.launch(_mask_kernels(lo.dtype)[2], dim=self.subs[sid].nc,
                      inputs=[lo, upper[sid], self.iblank[sid], int(axes[sid]), self.ng], device=self.subs[sid].device)
