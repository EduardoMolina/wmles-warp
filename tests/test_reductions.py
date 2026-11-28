"""Device reductions of the solver loop (numerics/reductions.py): equal to numpy, the residual
norms bitwise independent of the partitioning, and no full-field copies to the host in an implicit
iteration."""

import numpy as np
import pytest
import warp as wp

from test_sa import _tmr_plate
from wmles_wrap.numerics.reductions import max_abs, max_diff
from wmles_wrap.precision import get_precision

PLATE_69 = "flatplate_clust2_3levelsdown_69x49"


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_maxima_match_numpy(precision):
    """Interiors only: the large values put in the ghost layers are ignored."""
    prec, ng = get_precision(precision), 2
    rng = np.random.default_rng(0)
    pairs, ref_num, ref_den = [], 0.0, 0.0
    for shape in ((7, 9, 11), (5, 6, 8)):
        for comp, dtype in (((5,), prec.vec5), ((), prec.scalar)):
            new, old = (rng.standard_normal(shape + comp).astype(prec.np_dtype) for _ in range(2))
            new[0] = old[:, :, -1] = 1e3
            pairs.append((wp.array(new, dtype=dtype, device="cpu"), wp.array(old, dtype=dtype, device="cpu")))
            a, b = new[ng:-ng, ng:-ng, ng:-ng], old[ng:-ng, ng:-ng, ng:-ng]
            ref_num = max(ref_num, float(np.abs(a - b).max()))
            ref_den = max(ref_den, float(np.abs(a).max()))
    assert max_diff(pairs, ng, prec) == (ref_num, ref_den)
    scalars = [new for new, _ in pairs if new.dtype == prec.scalar]
    assert max_abs(scalars, ng, prec) == max(float(np.abs(a.numpy()[ng:-ng, ng:-ng, ng:-ng]).max()) for a in scalars)


def _state(xc):
    W = np.zeros(xc.shape[:-1] + (5,))
    W[..., 0] = 1.0 + 0.05 * np.sin(3.0 * xc[..., 0]) * np.cos(40.0 * xc[..., 2])
    W[..., 1] = 1.0 + 0.1 * np.cos(2.0 * xc[..., 0] + 30.0 * xc[..., 2])
    W[..., 3] = 0.02 * np.sin(5.0 * xc[..., 0])
    W[..., 4] = 1.0 / (1.4 * 0.2**2) * (1.0 + 0.01 * np.cos(xc[..., 0]))
    return W


def test_residual_norms_match_numpy_and_partitioning(tmp_path):
    """Mean-flow and SA residual norms: the numpy values, and the same bits for 1 and 4 partitions."""
    runs = []
    for parts in (1, 4):
        s = _tmr_plate(tmp_path / f"p{parts}", PLATE_69, 5e6, "sa", partitions=parts)
        s.set_primitive_field(_state)
        s.integrator.rhs(0.0, 0)
        s.turbulence.residual()
        per, nut = s.integrator.residual_norms(), s.turbulence.residual_norm()
        tot, tot_nut, n = np.zeros(5), 0.0, 0
        for sid, d in s.integrator.data.items():
            v = s.interior(s.metrics[sid].vol.numpy())
            tot += ((d.R.numpy() / v[..., None]) ** 2).sum(axis=(0, 1, 2))
            tot_nut += float(((s.turbulence.R[sid].numpy() / v) ** 2).sum())
            n += v.size
        np.testing.assert_allclose(per, np.sqrt(tot / n), rtol=1e-13)
        assert nut == pytest.approx(np.sqrt(tot_nut / n) / s.turbulence.nut_inf, rel=1e-13)
        runs.append((per, nut))
    assert np.array_equal(runs[0][0], runs[1][0]) and runs[0][1] == runs[1][1]


@pytest.mark.parametrize("solver", ["relax", "fgmres"])
def test_implicit_iteration_copies_no_field_to_the_host(tmp_path, monkeypatch, solver):
    """Every array read back during SA iterations holds at most a few values per line (the Krylov
    dot products: m + 1 per line), far fewer than any field."""
    s = _tmr_plate(tmp_path, PLATE_69, 5e6, "sa", partitions=3, rans={"linear_solver": solver, "max_iterations": 2})
    s.run_steady()  # setup copies (wall distance, operators) happen here
    sizes = []
    numpy = wp.array.numpy

    def spy(a, *args, **kwargs):
        sizes.append(a.size)
        return numpy(a, *args, **kwargs)

    monkeypatch.setattr(wp.array, "numpy", spy)
    s.implicit.iterate()
    nlines = sum(L.dims[0] * L.dims[1] for L in s.implicit.lines.values())
    smallest_field = min(int(np.prod(sb.nc)) for sb in s.subs)
    limit = (s.cfg.rans.krylov_restart + 1) * max(L.dims[0] * L.dims[1] for L in s.implicit.lines.values())
    assert sizes and nlines < smallest_field
    assert max(sizes) <= max(limit, nlines), (max(sizes), limit, smallest_field)
