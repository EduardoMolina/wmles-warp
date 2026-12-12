"""Global reductions of the solver loop, done on the device: copying whole fields to the host every
sweep or iteration would dominate a GPU run. Results do not depend on the partitioning:

- **Maxima** are order-independent: a per-column maximum, combined with an atomic maximum per device.
- **Sums** are not: each line is summed on the device in float64 (along the line axis, which the
  implicit solver's partitioner keeps whole) and the lines are summed on the host in parent-block
  order. Only one value per line crosses to the host. Where blocks may be cut along that axis (LES
  without ``parallel.keep_lines``), the sums depend on the partitioning at round-off.
"""

# NOTE: no "from __future__ import annotations": Warp must resolve closure types in kernel signatures.

import numpy as np
import warp as wp

from ..precision import Precision, kernel_factory


@kernel_factory
def reduction_kernels(prec: Precision):
    rs, v5 = prec.scalar, prec.vec5
    f64 = wp.float64
    d5 = wp.types.vector(5, f64)

    @wp.func
    def cell(axis: int, n: int, t1: int, t2: int):
        if axis == 0:
            return wp.vec3i(n, t1, t2)
        if axis == 1:
            return wp.vec3i(t1, n, t2)
        return wp.vec3i(t1, t2, n)

    @wp.kernel(module="unique")
    def k_maxdiff5(cur: wp.array3d(dtype=v5), prev: wp.array3d(dtype=v5), ng: int, n: int, out: wp.array(dtype=rs)):
        """out = max(out, (max|new - old|, max|new|)) over the interior."""
        i, j = wp.tid()
        num = rs(0.0)
        den = rs(0.0)
        for k in range(n):
            a = cur[i + ng, j + ng, k + ng]
            b = prev[i + ng, j + ng, k + ng]
            for q in range(5):
                num = wp.max(num, wp.abs(a[q] - b[q]))
                den = wp.max(den, wp.abs(a[q]))
        wp.atomic_max(out, 0, num)
        wp.atomic_max(out, 1, den)

    @wp.kernel(module="unique")
    def k_maxdiff1(cur: wp.array3d(dtype=rs), prev: wp.array3d(dtype=rs), ng: int, n: int, out: wp.array(dtype=rs)):
        i, j = wp.tid()
        num = rs(0.0)
        den = rs(0.0)
        for k in range(n):
            a = cur[i + ng, j + ng, k + ng]
            num = wp.max(num, wp.abs(a - prev[i + ng, j + ng, k + ng]))
            den = wp.max(den, wp.abs(a))
        wp.atomic_max(out, 0, num)
        wp.atomic_max(out, 1, den)

    @wp.kernel(module="unique")
    def k_maxabs1(x: wp.array3d(dtype=rs), ng: int, n: int, out: wp.array(dtype=rs)):
        i, j = wp.tid()
        m = rs(0.0)
        for k in range(n):
            m = wp.max(m, wp.abs(x[i + ng, j + ng, k + ng]))
        wp.atomic_max(out, 0, m)

    @wp.kernel(module="unique")
    def k_sumsq5(R: wp.array3d(dtype=v5), vol: wp.array3d(dtype=rs), ng: int, la: int, n: int,
                 out: wp.array2d(dtype=d5)):
        """out[line] = sum along the line of (R / vol)^2 (R in interior indexing, vol padded)."""
        t1, t2 = wp.tid()
        acc = d5()
        for c in range(n):
            idx = cell(la, c, t1, t2)
            r = R[idx[0], idx[1], idx[2]]
            V = f64(vol[idx[0] + ng, idx[1] + ng, idx[2] + ng])
            q = d5(f64(r[0]) / V, f64(r[1]) / V, f64(r[2]) / V, f64(r[3]) / V, f64(r[4]) / V)
            acc = acc + wp.cw_mul(q, q)
        out[t1, t2] = acc

    @wp.kernel(module="unique")
    def k_sumsq1(R: wp.array3d(dtype=rs), vol: wp.array3d(dtype=rs), ng: int, la: int, n: int,
                 out: wp.array2d(dtype=f64)):
        t1, t2 = wp.tid()
        acc = f64(0.0)
        for c in range(n):
            idx = cell(la, c, t1, t2)
            q = f64(R[idx[0], idx[1], idx[2]]) / f64(vol[idx[0] + ng, idx[1] + ng, idx[2] + ng])
            acc = acc + q * q
        out[t1, t2] = acc

    return k_maxdiff5, k_maxdiff1, k_maxabs1, k_sumsq5, k_sumsq1


def _interior_dims(a: wp.array, ng: int) -> tuple[tuple[int, int], int]:
    n0, n1, n2 = (n - 2 * ng for n in a.shape)
    return (n0, n1), n2


def max_diff(pairs, ng: int, prec: Precision) -> tuple[float, float]:
    """(max |new - old|, max |new|) over the interiors of all (new, old) pairs of padded arrays
    (vec5 or scalar, in ``prec``)."""
    k_maxdiff5, k_maxdiff1, _, _, _ = reduction_kernels(prec)
    out = {}
    for new, old in pairs:
        dev = str(new.device)
        if dev not in out:
            out[dev] = wp.zeros(2, dtype=prec.scalar, device=dev)
        dims, n = _interior_dims(new, ng)
        wp.launch(k_maxdiff5 if new.dtype == prec.vec5 else k_maxdiff1, dim=dims, inputs=[new, old, ng, n],
                  outputs=[out[dev]], device=dev)
    vals = [a.numpy() for a in out.values()]
    return max(float(v[0]) for v in vals), max(float(v[1]) for v in vals)


def max_abs(arrays, ng: int, prec: Precision) -> float:
    """max |x| over the interiors of padded scalar arrays in ``prec``."""
    k_maxabs1 = reduction_kernels(prec)[2]
    out = {}
    for x in arrays:
        dev = str(x.device)
        if dev not in out:
            out[dev] = wp.zeros(1, dtype=prec.scalar, device=dev)
        dims, n = _interior_dims(x, ng)
        wp.launch(k_maxabs1, dim=dims, inputs=[x, ng, n], outputs=[out[dev]], device=dev)
    return max(float(a.numpy()[0]) for a in out.values())


class SumSquares:
    """sum over all interior cells of (R / V)^2 for residuals R stored per sub-block in interior
    indexing, ``ncomp`` = 5 (vec5) or 1 (scalar), in the residual precision."""

    def __init__(self, solver, ncomp: int):
        self.s, self.ncomp = solver, ncomp
        kernels = reduction_kernels(solver.prec)
        self.kernel = kernels[3] if ncomp == 5 else kernels[4]
        dtype = wp.types.vector(5, wp.float64) if ncomp == 5 else wp.float64
        self.lines = {}  # sid -> (line axis, length, per-line sums, parent, slices in the parent buffer)
        self.parent: dict[int, np.ndarray] = {}
        for sb in solver.subs:
            la = solver.line_axes[sb.parent] if solver.line_axes is not None else 0
            o = [a for a in range(3) if a != la]
            dims = tuple(sb.nc[a] for a in o)
            out = wp.zeros(dims, dtype=dtype, device=sb.device)
            where = tuple(slice(sb.lo[a], sb.lo[a] + n) for a, n in zip(o, dims))
            self.lines[sb.id] = (la, sb.nc[la], out, sb.parent, where)
            if sb.parent not in self.parent:
                self.parent[sb.parent] = np.zeros(tuple(sb.parent_nn[a] - 1 for a in o) + (ncomp,))

    def __call__(self, R: dict) -> tuple[np.ndarray, int]:
        """(sums (ncomp,), number of cells)."""
        s = self.s
        for sb in s.subs:
            la, n, out, _, _ = self.lines[sb.id]
            wp.launch(self.kernel, dim=out.shape, inputs=[R[sb.id], s.metrics[sb.id].vol, s.ng, la, n], outputs=[out],
                      device=sb.device)
        for buf in self.parent.values():
            buf.fill(0.0)
        for _, _, out, parent, where in self.lines.values():
            a = out.numpy()
            self.parent[parent][where] += a.reshape(a.shape[:2] + (self.ncomp,))
        tot = np.zeros(self.ncomp)
        for p in sorted(self.parent):
            tot += self.parent[p].sum(axis=(0, 1))
        return tot, sum(sb.ncells for sb in s.subs)
