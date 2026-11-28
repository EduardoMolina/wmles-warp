"""RANS stage R4, multigrid M1: geometric coarse levels (grid/coarsen.py, Solver.coarse_levels).
Coarsening rules, aligned partition cuts, a coarsened TMR plate grid equal to the next coarser TMR
file (and solving identically), partition independence of the coarse levels, and the CRM L1."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from test_sa import _tmr_plate
from wmles_wrap.config import ConfigError, config_from_dict
from wmles_wrap.grid.coarsen import alignment, coarsen_subs, coarsening_plan
from wmles_wrap.grid.partition import split_blocks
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
