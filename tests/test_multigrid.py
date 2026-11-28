"""RANS stage R4, multigrid M1 and M2: geometric coarse levels (grid/coarsen.py, Solver.coarse_levels)
and the transfers between them (numerics/multigrid.py). Coarsening rules, aligned partition cuts, a
coarsened TMR plate grid equal to the next coarser TMR file (and solving identically), partition
independence of the coarse levels, the CRM L1, and conservation, adjointness and partition
independence of restriction and prolongation."""

from pathlib import Path

import numpy as np
import pytest
import warp as wp
import yaml

from helpers import _two_block_case
from test_sa import _tmr_plate
from wmles_wrap.config import ConfigError, config_from_dict
from wmles_wrap.grid.coarsen import alignment, coarsen_subs, coarsening_plan
from wmles_wrap.grid.partition import split_blocks
from wmles_wrap.numerics.implicit import ImplicitSolver
from wmles_wrap.numerics.multigrid import Transfer
from wmles_wrap.solver import Solver

ROOT = Path(__file__).resolve().parents[1]
PLATE_69 = "flatplate_clust2_3levelsdown_69x49"
PLATE_35 = "flatplate_clust2_4levelsdown_35x25"


def _nodes(*nc):
    """A node array with nc cells per axis (only the shape matters to the plan)."""
    return np.zeros(tuple(n + 1 for n in nc) + (3,))


def _parent_field(s, arrays):
    """Per parent block, the interior sub-block arrays {sid: (nc..., k)} assembled in place."""
    out = [np.zeros(tuple(n - 1 for n in x.shape[:3]) + (5,)) for x in s.parent_blocks]
    for sb in s.subs:
        lo, hi = sb.lo, sb.hi
        out[sb.parent][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = arrays[sb.id]
    return out


def test_coarsening_plan_rules():
    """Even counts are halved while the half keeps min_cells; thin axes never; stops when no
    longer worth a level. The 2DZP 69x49 split blocks (12 and 56 cells along x, 48 normal)."""
    blocks = [_nodes(1, 12, 48), _nodes(1, 56, 48)]
    plan = coarsening_plan(blocks, 6, min_cells=2)
    assert plan == [[(1, 2, 2), (1, 2, 2)], [(1, 2, 2), (1, 2, 2)], [(1, 1, 2), (1, 2, 2)], [(1, 1, 2), (1, 1, 2)]]
    assert alignment(plan, 2) == [(1, 4, 16), (1, 8, 16)]
    assert coarsening_plan(blocks, 2, min_cells=2) == plan[:2]
    assert coarsening_plan([_nodes(4, 6, 2)], 3, min_cells=3) == [[(1, 2, 1)]]
    # a level that halves only a small block is not worth it
    assert coarsening_plan([_nodes(63, 63, 3), _nodes(4, 4, 4)], 2, min_cells=2) == []
    with pytest.raises(ConfigError):
        config_from_dict({"grid": {"file": "x"}, "flow": {"mach": 0.2, "reynolds": 1.0, "temperature": 300.0},
                          "rans": {"multigrid": {"levels": -1}}})


def test_split_alignment_and_coarse_subs():
    """Aligned cuts fall on multiples of the accumulated factor, the unaligned split is unchanged,
    and coarse sub-blocks are the fine ones halved."""
    x = np.stack(np.meshgrid(np.arange(41.0), np.arange(25.0), np.arange(9.0), indexing="ij"), -1)
    plain = split_blocks([x], 6, min_cells=2)
    ones = split_blocks([x], 6, min_cells=2, align=[(1, 1, 1)])
    assert [(s.lo, s.hi) for s in plain] == [(s.lo, s.hi) for s in ones]
    al = [(4, 4, 2)]
    subs = split_blocks([x], 6, min_cells=2, align=al)
    assert len(subs) == 6
    for s in subs:
        assert all(v % a == 0 for v, a in zip(s.lo, al[0]))
        assert all(v % a == 0 or v == n - 1 for v, a, n in zip(s.hi, al[0], x.shape[:3]))
    assert sum(s.ncells for s in subs) == 40 * 24 * 8
    coarse = x[::2, ::2, ::2]
    cs = coarsen_subs(subs, [(2, 2, 2)], [coarse])
    for f, c in zip(subs, cs):
        assert c.id == f.id and c.device == f.device
        assert c.lo == tuple(v // 2 for v in f.lo) and c.nc == tuple(n // 2 for n in f.nc)
        assert np.array_equal(c.x, f.x[::2, ::2, ::2])


def test_coarsened_tmr_plate_is_the_coarser_tmr_grid(tmp_path):
    """The TMR family is nested: the first coarse level of 69x49 is the 35x25 file bit for bit
    (nodes, interfaces, metrics), and a coarse level is a complete solver: its implicit
    iterations reproduce those of a solver read from the 35x25 file."""
    fine = _tmr_plate(tmp_path / "f", PLATE_69, 1e5, "none", rans={"multigrid": {"levels": 3}, "max_iterations": 25})
    ref = _tmr_plate(tmp_path / "c", PLATE_35, 1e5, "none", rans={"max_iterations": 25})
    levels = fine.coarse_levels()
    assert [sum(s.ncells for s in lev.subs) for lev in (fine, *levels)] == [3264, 816, 204, 60]
    c = levels[0]
    assert c.level == 1 and c.turbulence is None and levels[-1].mg_plan == []
    for a, b in zip(c.parent_blocks, ref.parent_blocks):
        assert np.array_equal(a, b)
    key = lambda s: [(i.recv, i.recv_face, i.donor, i.donor_face) for i in s.interfaces]  # noqa: E731
    assert key(c) == key(ref)
    assert c.grid.labels == ref.grid.labels
    for s in ref.subs:
        assert np.array_equal(c.metrics[s.id].vol.numpy(), ref.metrics[s.id].vol.numpy())
    c.run_steady()
    ref.run_steady()
    hc = np.array([h[2] for h in c.implicit.history])
    hr = np.array([h[2] for h in ref.implicit.history])
    assert len(hc) == 25 and np.array_equal(hc, hr)


def test_coarse_levels_are_partition_independent(tmp_path):
    """Partition cuts aligned to the hierarchy: every coarse level of a 4-way split has whole
    lines and the same residual of a non-uniform state as the unsplit grid, bit for bit."""
    rans = {"multigrid": {"levels": 2}}
    runs = []
    for parts in (1, 4):
        s = _tmr_plate(tmp_path / f"p{parts}", PLATE_69, 1e5, "none", partitions=parts, rans=rans)
        res = []
        for lev in (s, *s.coarse_levels()):
            if parts > 1:
                assert len(lev.subs) == 4
                for sb in lev.subs:  # lines along the wall-normal axis (k) stay whole
                    assert sb.lo[2] == 0 and sb.hi[2] == sb.parent_nn[2] - 1

            def field(xc):
                W = np.zeros(xc.shape[:-1] + (5,))
                W[..., 0] = 1.0 + 0.05 * np.sin(3.0 * xc[..., 0]) * np.cos(40.0 * xc[..., 2])
                W[..., 1] = 1.0 + 0.1 * np.cos(2.0 * xc[..., 0] + 30.0 * xc[..., 2])
                W[..., 3] = 0.02 * np.sin(5.0 * xc[..., 0])
                W[..., 4] = 1.0 / (1.4 * 0.2**2) * (1.0 + 0.01 * np.cos(xc[..., 0]))
                return W

            lev.set_primitive_field(field)
            lev.integrator.rhs(0.0, 0)
            res.append(_parent_field(lev, {sid: d.R.numpy() for sid, d in lev.integrator.data.items()}))
        runs.append(res)
    for a, b in zip(*runs):
        for pa, pb in zip(a, b):
            assert np.array_equal(pa, pb)


def test_crm_wing_body_levels():
    """DPW-5 CRM L1 (22 blocks after patch splitting, general 1-to-1 orientations): every coarse
    level matches all 78 interfaces geometrically, has positive volumes and nearly the fine
    volume (coarse faces are chords of the fine surface)."""
    path = ROOT / "cases" / "crm"
    if not (path / "L1.T.rev01.cgns").exists():
        pytest.skip("CRM L1 grid not present")
    d = yaml.safe_load((path / "case_l1.yaml").read_text())
    d["rans"]["multigrid"] = {"levels": 6}
    d["rans"]["turbulence"] = "none"
    s = Solver(config_from_dict(d, case_dir=path))
    levels = [s, *s.coarse_levels()]
    assert [sum(b.ncells for b in lev.subs) for lev in levels] == [638976, 79872, 9984, 1248, 288]
    vols = []
    for lev in levels:
        assert len(lev.interfaces) == 78
        v = np.concatenate([lev.interior(lev.metrics[b.id].vol.numpy()).ravel() for b in lev.subs])
        assert (v > 0).all()
        vols.append(v.sum())
    assert abs(vols[1] / vols[0] - 1) < 0.005
    lev = levels[2]
    lev.integrator.rhs(0.0, 0)
    assert all(np.isfinite(d.R.numpy()).all() for d in lev.integrator.data.values())


# ---- M2: transfers -------------------------------------------------------------------------------


def _mg_box(tmp_path, partitions, solve="float32"):
    """Two curvilinear blocks (8 x 8 x 10 cells, one reoriented), walls and periodic interfaces;
    the second coarse level semi-coarsens."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    s = _two_block_case(tmp_path, partitions, extra={
        "sgs": {"model": "none"}, "wall_model": {"type": "none"}, "numerics": {"flux": "roe_muscl"},
        "solver": {"mode": "rans"}, "rans": {"solve_precision": solve, "multigrid": {"levels": 2}}})
    levels = [s, *s.coarse_levels()]
    assert [sum(b.ncells for b in lev.subs) for lev in levels] == [1280, 160, 40]
    return levels


def _assemble_parent(lev, arrays):
    """Per parent block, the interiors of padded sub-block arrays {sid: wp.array}."""
    out = [None] * len(lev.parent_blocks)
    for sb in lev.subs:
        a = lev.interior(arrays[sb.id].numpy())
        if out[sb.parent] is None:
            out[sb.parent] = np.zeros(tuple(n - 1 for n in sb.parent_nn) + a.shape[3:], a.dtype)
        lo, hi = sb.lo, sb.hi
        out[sb.parent][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = a
    return out


def _vectors(lev, parent, dtype):
    """Padded vec5 sub-block arrays from per-parent-block interiors (zero ghosts)."""
    g, out = lev.ng, {}
    for sb in lev.subs:
        a = np.zeros(sb.padded_shape_cells(g) + (5,))
        lo, hi = sb.lo, sb.hi
        a[g:-g, g:-g, g:-g] = parent[sb.parent][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        out[sb.id] = wp.array(a, dtype=dtype, device=sb.device)
    return out


def _random(lev, seed):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(tuple(n - 1 for n in x.shape[:3]) + (5,)) for x in lev.parent_blocks]


def _block_sum(a, f):
    """Sum of a (n0, n1, n2, ...) array over f0 x f1 x f2 groups of cells."""
    n = a.shape[:3]
    return a.reshape(n[0] // f[0], f[0], n[1] // f[1], f[1], n[2] // f[2], f[2], *a.shape[3:]).sum(axis=(1, 3, 5))


def test_transfers_are_conservative_and_adjoint(tmp_path):
    """Restriction is the sum over the children (so totals are kept), prolongation adds the parent
    value to every child, and the two are transposes: <r, P e> = <P^T r, e>."""
    levels = _mg_box(tmp_path, 3, solve="float64")
    assert {f for lev in levels[:-1] for f in lev.mg_plan[0]} - {(2, 2, 2)}  # a semi-coarsened level
    for fine, coarse in zip(levels[:-1], levels[1:]):
        tr = Transfer(fine, coarse)
        vec = tr.mp.solve.vec5
        r, e, e0 = _random(fine, 1), _random(coarse, 2), _random(fine, 3)
        rc = _vectors(coarse, [np.zeros_like(a) for a in e], vec)
        tr.restrict(_vectors(fine, r, vec), rc)
        Rr = _assemble_parent(coarse, rc)
        for a, b, f in zip(Rr, r, fine.mg_plan[0]):
            np.testing.assert_allclose(a, _block_sum(b, f), rtol=0, atol=1e-13)
        np.testing.assert_allclose(sum(a.sum(axis=(0, 1, 2)) for a in Rr), sum(a.sum(axis=(0, 1, 2)) for a in r),
                                   rtol=0, atol=1e-11)

        ef = _vectors(fine, e0, vec)
        tr.prolong_add(_vectors(coarse, e, vec), ef)
        Pe = [a - b for a, b in zip(_assemble_parent(fine, ef), e0)]
        for a, b, f in zip(Pe, e, fine.mg_plan[0]):
            expect = b.repeat(f[0], axis=0).repeat(f[1], axis=1).repeat(f[2], axis=2)
            np.testing.assert_allclose(a, expect, rtol=0, atol=1e-13)
        lhs = sum(np.vdot(a, b) for a, b in zip(r, Pe))
        rhs = sum(np.vdot(a, b) for a, b in zip(Rr, e))
        assert abs(lhs - rhs) <= 1e-12 * sum(np.abs(a * b).sum() for a, b in zip(Rr, e))


def _set_fine_state(s):
    """A non-uniform state (with positive mu_t) that only depends on the position."""

    def field(xc):
        x, y, z = xc[..., 0], xc[..., 1], xc[..., 2]
        W = np.zeros(xc.shape[:-1] + (5,))
        W[..., 0] = 1.0 + 0.1 * np.sin(np.pi * x) * np.cos(2 * np.pi * z) + 0.05 * y
        W[..., 1] = 1.0 + 0.2 * np.cos(np.pi * x + 3.0 * y)
        W[..., 2] = 0.1 * np.sin(2 * np.pi * z + y)
        W[..., 3] = 0.05 * np.cos(np.pi * x)
        W[..., 4] = 1.0 / (1.4 * 0.3**2) * (1.0 + 0.02 * np.sin(np.pi * x + 2.0 * y))
        return W

    s.set_primitive_field(field)
    for sb in s.subs:
        xc = s.metrics[sb.id].xc.numpy()
        mut = 1e-3 * (1.5 + np.sin(np.pi * xc[..., 0]) * np.cos(4.0 * xc[..., 1]))
        s.integrator.data[sb.id].mut.assign(mut)


def test_restricted_state_is_volume_weighted_with_ghosts(tmp_path):
    """Coarse U and mu_t are the volume-weighted children (V U summed over them is kept), on every
    level; mu_t ghosts are zero beyond walls and filled across interfaces."""
    levels = _mg_box(tmp_path, 3)
    _set_fine_state(levels[0])
    for fine, coarse in zip(levels[:-1], levels[1:]):
        Transfer(fine, coarse).restrict_state()
        V = _assemble_parent(fine, {i: m.vol for i, m in fine.metrics.items()})
        for get in (lambda s: s.U, lambda s: {i: d.mut for i, d in s.integrator.data.items()}):
            qf, qc = _assemble_parent(fine, get(fine)), _assemble_parent(coarse, get(coarse))
            for v, a, c, f in zip(V, qf, qc, fine.mg_plan[0]):
                v = v.reshape(v.shape + (1,) * (a.ndim - 3))
                np.testing.assert_allclose(c, _block_sum(v * a, f) / _block_sum(v, f), rtol=1e-13)
        g = coarse.ng
        for d in coarse.integrator.data.values():
            sb, mut, rho = d.sub, d.mut.numpy(), d.W.numpy()[..., 0]
            for face in range(6):
                ax, side = face // 2, face % 2
                idx = [slice(g, -g)] * 3
                idx[ax] = g - 1 if side == 0 else g + sb.nc[ax]  # first ghost layer
                wall = face in sb.face_bc and sb.face_bc[face].type == "wall"
                assert np.all(mut[tuple(idx)] == 0) if wall else np.all(mut[tuple(idx)] > 0)
                assert np.all(rho[tuple(idx)] > 0)


def test_coarse_operators_and_restriction_are_partition_independent(tmp_path):
    """After the state restriction, the operator assembled on every coarse level (it reads the W and
    mu_t ghosts) and a restricted float32 vector are bitwise the same for 1 and 4 partitions."""
    runs = []
    for parts in (1, 4):
        levels = _mg_box(tmp_path / f"p{parts}", parts)
        _set_fine_state(levels[0])
        out = []
        for fine, coarse in zip(levels[:-1], levels[1:]):
            tr = Transfer(fine, coarse)
            tr.restrict_state()
            imp = ImplicitSolver(coarse)
            imp.assemble(100.0)
            for name in ("D", "Lo", "Up", "dts"):
                arrays = _assemble_parent(coarse, {i: getattr(L, name) for i, L in imp.lines.items()})
                assert all(np.isfinite(a).all() for a in arrays)
                out += arrays
            vec = tr.mp.solve.vec5
            rc = _vectors(coarse, _random(coarse, 0), vec)
            tr.restrict(_vectors(fine, _random(fine, 4), vec), rc)
            out += _assemble_parent(coarse, rc)
        if parts > 1:
            assert len(levels[0].subs) == 4
        runs.append(out)
    assert len(runs[0]) == len(runs[1])
    for a, b in zip(*runs):
        assert np.array_equal(a, b)
