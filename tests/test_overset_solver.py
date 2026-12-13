"""Overset grids in the solver (R10 O2: parallel/overset.py and its hooks in the integrator, the
implicit solver, FGMRES and SA): free stream preserved across the overset boundaries, linear
fields interpolated exactly at the receivers, an idempotent ghost fill, holes and receivers
never updated (zero line corrections), results bitwise independent of the partitioning and of
the staged (multi-device) exchange path, iblank in the volume output, and config validation.
O3: second-order L2 convergence of a manufactured solution on a background with an overlapping
rotated patch (verification/mms_order.py --overset)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from wmles_wrap.config import ConfigError, config_from_dict
from wmles_wrap.grid.overset import FIELD, HOLE, RECEIVER
from wmles_wrap.io.plot3d import write_plot3d
from wmles_wrap.parallel.overset import OversetExchanger
from wmles_wrap.solver import Solver

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))

from mms_order import run_mms_overset  # noqa: E402

DZ = 0.05


def _ogrid(nt, nr, r0, r1, t0, t1, stretch=1.15):
    s = np.cumsum(np.r_[0.0, stretch ** np.arange(nr - 1)])
    r = r0 + (r1 - r0) * s / s[-1]
    T, R, Z = np.meshgrid(np.linspace(t0, t1, nt), r, [0.0, DZ], indexing="ij")
    return np.stack([R * np.cos(T), R * np.sin(T), Z], axis=-1)


def _cartesian(n, half):
    x = np.linspace(-half, half, n + 1)
    X, Y, Z = np.meshgrid(x, x, [0.0, DZ], indexing="ij")
    return np.stack([X, Y, Z], axis=-1)


def _patch(n=20, half=1.0, angle=0.5, amp=0.03):
    """Rotated, wavy square: a curvilinear block with all lateral faces overset."""
    g = _cartesian(n, half)
    x, y = g[..., 0], g[..., 1]
    x, y = x + amp * np.sin(np.pi * y), y + amp * np.sin(np.pi * x)
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * x - s * y + 0.1, s * x + c * y - 0.05, g[..., 2]], axis=-1)


def _case(tmp_path, body=True, partitions=1, mode="les", rans=None, numerics=None, overset=None):
    """body: cylinder (r = 0.5, two O-grid halves to r = 1.5, wall at jmin) in a Cartesian
    background; else a rotated wavy patch in the background. One cell in span (periodic)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    if body:
        blocks = [_ogrid(33, 25, 0.5, 1.5, 0.0, np.pi), _ogrid(33, 25, 0.5, 1.5, np.pi, 2 * np.pi), _cartesian(48, 3.0)]
        bcs = [{"faces": ["jmin"], "block": b, "type": "wall"} for b in (0, 1)]
        bcs += [{"faces": ["jmax"], "block": b, "type": "overset"} for b in (0, 1)]
        bcs += [{"faces": ["imin", "imax", "jmin", "jmax"], "block": 2, "type": "farfield"}]
        ovs = {"components": [{"name": "cylinder", "blocks": [0, 1]}]}
    else:
        blocks = [_cartesian(32, 3.0), _patch()]
        bcs = [{"faces": ["imin", "imax", "jmin", "jmax"], "block": 0, "type": "farfield"},
               {"faces": ["imin", "imax", "jmin", "jmax"], "block": 1, "type": "overset"}]
        ovs = {}
    write_plot3d(tmp_path / "g.p3d", [np.ascontiguousarray(b) for b in blocks])
    implicit = mode != "les"
    return Solver(config_from_dict({
        "grid": {"file": "g.p3d"}, "flow": {"mach": 0.3, "reynolds": 40.0, "temperature": 300.0, "alpha": 10.0},
        "sgs": {"model": "none"}, "wall_model": {"type": "none"},
        "numerics": numerics or ({"flux": "roe_muscl"} if implicit else {"dissipation": "roe"}),
        "solver": {"mode": mode},
        "rans": {"cfl_start": 5.0, "cfl_max": 1e3, "max_iterations": 10, **(rans or {})},
        "boundaries": bcs, "periodic": [{"translation": [0, 0, DZ]}],
        "overset": {**ovs, **(overset or {})},
        "run": {"log_every": 10**6}, "output": {"dir": str(tmp_path / "out")},
        "parallel": {"devices": ["cpu"], "partitions": partitions, "keep_lines": implicit}}, case_dir=tmp_path))


def _wavy(s):
    g = s.gas
    s.set_primitive_field(lambda xc: np.stack([
        1 + 0.05 * np.sin(xc[..., 0]) * np.cos(xc[..., 1]), 1 + 0.1 * np.cos(0.7 * xc[..., 1]),
        0.1 * np.sin(0.9 * xc[..., 0]), 0 * xc[..., 0],
        (1 + 0.03 * np.cos(xc[..., 0] + xc[..., 1])) / (g.gamma * 0.3**2)], -1))


def _ib(s, sb):
    return s.overset.iblank_host[sb.id][s.ng:-s.ng, s.ng:-s.ng, s.ng:-s.ng]


def test_free_stream_preserved(tmp_path):
    """Uniform flow through a curvilinear patch with overset faces on every side: explicit
    steps and implicit iterations keep it to round-off."""
    for mode, n in (("les", 2), ("rans", 1)):
        s = _case(tmp_path / mode, body=False, partitions=n, mode=mode)
        st = s.overset_connectivity.stats
        assert st["orphans"] == 0 and st["receivers"] > 0 and st["holes"] > 0
        U0 = [u.copy() for u in s.parent_states()]
        if mode == "les":
            s.advance(nsteps=5)
        else:
            s.run_steady(max_iterations=3, write=False)
        for a, b in zip(s.parent_states(), U0):
            assert np.abs(a - b).max() < 1e-12, mode


def test_linear_field_and_idempotent_ghosts(tmp_path):
    """Receivers of a linear field are exact (trilinear stencils of field cells), and a second
    ghost fill (halo, BCs, interpolation, BCs, halo) changes no bit."""
    s = _case(tmp_path, body=False, partitions=3)
    g = s.gas
    lin = lambda xc: np.stack([1 + 0.1 * xc[..., 0] - 0.05 * xc[..., 1], 0.5 + 0.2 * xc[..., 1],  # noqa: E731
                               0.1 * xc[..., 0], 0 * xc[..., 0], 1 / (g.gamma * 0.09) + 0.3 * xc[..., 0]], -1)
    s.set_primitive_field(lin)
    I, ng = s.integrator, s.ng
    I.rhs(0.0, 0)
    W1 = {sid: d.W.numpy().copy() for sid, d in I.data.items()}
    checked = 0
    for sb in s.subs:
        ib = s.overset.iblank_host[sb.id]
        exact = lin(s.metrics[sb.id].xc.numpy())
        rec = ib == RECEIVER  # interior receivers and the ghosts beyond overset faces
        if rec.any():
            assert np.abs(W1[sb.id][rec] - exact[rec]).max() < 1e-11
        checked += rec.sum()
    assert checked > 0
    I.fill_ghosts(0.0)
    for sid, d in I.data.items():
        assert np.array_equal(d.W.numpy(), W1[sid])
    # interior residuals are zero at receivers and holes
    for sb in s.subs:
        R = I.data[sb.id].R.numpy()
        assert np.all(R[_ib(s, sb) != FIELD] == 0) and np.abs(R[_ib(s, sb) == FIELD]).max() > 0


def test_explicit_partition_and_staged_independent(tmp_path):
    """Cylinder with holes, explicit steps: 1 or 3 sub-blocks, and the staged (multi-device)
    exchange path, give the same bits; holes keep their initial state."""
    states = []
    for n, staged in ((1, False), (3, False), (3, True)):
        s = _case(tmp_path / f"p{n}{staged}", partitions=n)
        if staged:
            s.overset = OversetExchanger(s.subs, s.overset_connectivity, s.ng, force_staged=True)
            assert all(p.recv_idx_on_donor is None for p in s.overset.pairs)
        _wavy(s)
        U0 = s.parent_states()
        s.advance(nsteps=3)
        states.append(s.parent_states())
        ib = s.overset_connectivity.iblank
        assert any((b == HOLE).any() for b in ib)
        for b, (a, a0) in enumerate(zip(states[-1], U0)):
            inner = ib[b][s.ng:-s.ng, s.ng:-s.ng, s.ng:-s.ng]
            np.testing.assert_allclose(a[inner == HOLE], a0[inner == HOLE], rtol=1e-14)
            assert np.abs(a[inner == FIELD] - a0[inner == FIELD]).max() > 1e-6
    for other in states[1:]:
        assert all(np.array_equal(a, b) for a, b in zip(states[0], other))


@pytest.mark.parametrize("rans", [
    {},
    {"turbulence": "sa", "linear_solver": "fgmres"},
])
def test_implicit_receivers_frozen_and_partition_independent(tmp_path, rans):
    """Implicit iterations (laminar line relaxation; SA with Jacobian-free FGMRES): the line
    corrections vanish at receivers and holes, holes never change, the residual drops, and the
    result does not depend on the partitioning."""
    states = []
    for n in (1, 2):
        s = _case(tmp_path / f"p{n}", partitions=n, mode="rans", rans={"max_iterations": 6, **rans})
        U0 = s.parent_states()
        s.run_steady(write=False)
        h = s.implicit.history
        assert np.isfinite(h[-1][2]) and h[-1][2] < h[0][2]
        for sb in s.subs:
            dq = s.implicit.lines[sb.id].dq.numpy()[s.ng:-s.ng, s.ng:-s.ng, s.ng:-s.ng]
            assert np.all(dq[_ib(s, sb) != FIELD] == 0)
            if s.turbulence is not None:
                dn = s.turbulence.dn[sb.id].numpy()[s.ng:-s.ng, s.ng:-s.ng, s.ng:-s.ng]
                assert np.all(dn[_ib(s, sb) != FIELD] == 0)
        ib = s.overset_connectivity.iblank
        for b, (a, a0) in enumerate(zip(s.parent_states(), U0)):
            inner = ib[b][s.ng:-s.ng, s.ng:-s.ng, s.ng:-s.ng]
            assert np.array_equal(a[inner == HOLE], a0[inner == HOLE])
        states.append(s.parent_states())
    assert all(np.array_equal(a, b) for a, b in zip(*states))


def test_output_iblank(tmp_path):
    import pyvista as pv

    s = _case(tmp_path, body=False)
    path = s.write_output()
    mb = pv.read(path)
    ib = np.concatenate([mb[k].cell_data["iblank"] for k in mb.keys()])
    assert set(np.unique(ib)) == {float(HOLE), float(RECEIVER), float(FIELD)}


def test_config_validation(tmp_path):
    write_plot3d(tmp_path / "g.p3d", [_cartesian(4, 1.0)])
    base = {"grid": {"file": "g.p3d"}, "flow": {"mach": 0.3, "reynolds": 40.0, "temperature": 300.0},
            "boundaries": [{"faces": ["imin", "imax", "jmin", "jmax"], "type": "farfield"}],
            "periodic": [{"translation": [0, 0, DZ]}]}
    with pytest.raises(ConfigError, match="no boundary has type overset"):
        config_from_dict({**base, "overset": {}}, case_dir=tmp_path)
    ovs = {**base, "boundaries": [{"faces": ["imin", "imax", "jmin"], "type": "farfield"},
                                  {"faces": ["jmax"], "type": "overset"}]}
    config_from_dict(ovs, case_dir=tmp_path)
    with pytest.raises(ConfigError, match="multigrid"):
        config_from_dict({**ovs, "solver": {"mode": "rans"}, "sgs": {"model": "none"},
                          "wall_model": {"type": "none"}, "rans": {"multigrid": {"levels": 1}}}, case_dir=tmp_path)
    with pytest.raises(ConfigError, match="fringe"):
        config_from_dict({**ovs, "overset": {"fringe": 3}}, case_dir=tmp_path)
    with pytest.raises(ConfigError, match="axis"):
        config_from_dict({**ovs, "overset": {"mirror": [{"axis": "w"}]}}, case_dir=tmp_path)


def test_mms_overset_second_order():
    """Navier-Stokes manufactured solution, explicit: the overset fringe keeps L2 second order."""
    e8, e16 = run_mms_overset(8), run_mms_overset(16)
    for v in e8:
        assert np.log2(e8[v][0] / e16[v][0]) > 1.85, v
