"""R8: moving grids (grid/motion.py): swept volumes, the discrete geometric conservation law, Galilean
invariance of the ALE residual, temporal order, partitioning and restart."""

import sys
from pathlib import Path

import numpy as np
import pytest

from helpers import LX, LZ, _perturbed_box, _two_block_case
from test_unsteady import _equal, _sa_plate
from wmles_wrap.config import config_from_dict
from wmles_wrap.grid.motion import MovingGrid, swept_volumes, velocity_motion, volume_change
from wmles_wrap.io.plot3d import write_plot3d
from wmles_wrap.numerics.kernels import vec5d
from wmles_wrap.solver import Solver

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))


def _noise(x, seed=0.0):
    """Pseudo-random vector in [-1, 1]^3 per node, the same at periodic images and interface copies."""
    key = np.stack([np.cos(2 * np.pi * x[..., 0] / LX), np.sin(2 * np.pi * x[..., 0] / LX), x[..., 1],
                    np.cos(2 * np.pi * x[..., 2] / LZ), np.sin(2 * np.pi * x[..., 2] / LZ)], -1)
    key = np.round(key, 9) + 0.0
    k = np.array([12.9898, 78.233, 37.719, 4.581, 9.153])
    v = [np.sin(key @ (k * (1 + 0.37 * c)) * 1e3 + seed + c) * 43758.5453 for c in range(3)]
    return 2.0 * np.stack([a - np.floor(np.round(a, 3)) for a in v], -1) % 2.0 - 1.0


def test_swept_volume_is_the_exact_volume_change(tmp_path):
    """Sum of the swept volumes of a cell = change of the metric volume for random node motion, and the
    flux of a constant displacement = d.S."""
    from wmles_wrap.grid.metrics import compute_metrics
    from wmles_wrap.precision import get_precision

    ng, p64 = 2, get_precision("float64")
    rng = np.random.default_rng(1)
    x0 = _perturbed_box(11, 10, 9)
    x1 = x0 + 0.03 * rng.uniform(-1, 1, x0.shape)
    sw = swept_volumes(x0, x1, x1 - x0, ng, "cpu")
    dv = volume_change(sw, "cpu").numpy()
    m0, m1 = (compute_metrics(x, p64, "cpu") for x in (x0, x1))
    f = (slice(ng, -ng),) * 3
    ref = (m1.vol.numpy() - m0.vol.numpy())[f]
    assert np.abs(ref).max() > 1e-5
    np.testing.assert_allclose(dv, ref, atol=1e-17 + 1e-14 * m0.vol.numpy().max())
    d = np.array([0.3, -0.2, 0.5])
    sw = swept_volumes(x1, x1, np.broadcast_to(d, x1.shape), ng, "cpu")
    for ax, S in enumerate((m1.Si, m1.Sj, m1.Sk)):
        g = tuple(slice(ng, -ng) for _ in range(3))
        np.testing.assert_allclose(sw[ax].numpy(), S.numpy()[g] @ d, atol=1e-15)


@pytest.mark.parametrize("scheme", ["bdf1", "bdf2"])
def test_uniform_flow_on_a_randomly_moving_grid(tmp_path, scheme):
    """Discrete GCL: the unsteady residual of a uniform flow vanishes to round-off on every new grid
    (two blocks with permuted axes, periodic, moving far field, viscous, variable time step)."""
    far = [{"faces": ["jmin", "jmax"], "type": "farfield", "block": 0},
           {"faces": ["imin", "imax"], "type": "farfield", "block": 1}]
    s = _two_block_case(tmp_path, 3, extra={
        "sgs": {"model": "none"}, "wall_model": {"type": "none"}, "numerics": {"flux": "roe_muscl"},
        "solver": {"mode": "urans"}, "rans": {"dual_time": {"scheme": scheme}}, "boundaries": far,
        "flow": {"alpha": 10.0, "beta": 5.0}, "run": {"dt": 0.05}})
    X0 = [x.copy() for x in s.parent_blocks]
    N = [(_noise(x), _noise(x, 3.0)) for x in X0]
    MovingGrid(s, lambda t: [x + 0.012 * (np.sin(9 * t) * a + np.sin(17 * t) * b) for x, (a, b) in zip(X0, N)])
    imp = s.implicit_solver()
    ref = s.parent_states()[0][0, 0, 0]
    for dt in (0.05, 0.05, 0.02, 0.07):
        imp.step(dt, s.time)
        s.time += dt
        assert imp.steps[-1][4] < 2e-12  # rms of R/V at the first evaluation on the new grid
        assert min(m.min_volume(s.ng) for m in s.metrics.values()) > 0
    dv = max(np.abs(m.dv1.numpy() / s.interior(s.metrics[i].vol.numpy())).max() for i, m in s.integrator.motion.items())
    assert dv > 0.05  # the cells do change
    for a in s.parent_states():
        np.testing.assert_allclose(a, np.broadcast_to(ref, a.shape), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("limiter,mach", [("van_albada", 0.6), ("none", 1.2)])  # 1.2: both far-field regimes
def test_galilean_invariance_of_the_moving_grid_residual(tmp_path, limiter, mach):
    """The residual of (u + v) on a grid translating with v is the Galilean transform of the residual of
    u on the static grid: mean flow, SA-QCR, wall, slip and far-field boundaries; the forces agree."""
    write_plot3d(tmp_path / "g.p3d", [_perturbed_box(13, 11, 9)])
    s = Solver(config_from_dict({
        "grid": {"file": "g.p3d"}, "flow": {"mach": mach, "reynolds": 1e4, "temperature": 300.0, "ref_area": 1.0},
        "sgs": {"model": "none"}, "wall_model": {"type": "none"}, "numerics": {"flux": "roe_muscl", "limiter": limiter},
        "solver": {"mode": "rans"}, "rans": {"turbulence": "sa-qcr2000"},
        "boundaries": [{"faces": ["jmin"], "type": "wall"}, {"faces": ["kmin"], "type": "wall", "thermal": "isothermal",
                                                               "T_wall": 1.05},
                       {"faces": ["kmax"], "type": "slip"}, {"faces": ["imin", "imax", "jmax"], "type": "farfield"}],
        "parallel": {"devices": ["cpu"], "partitions": 2}}, case_dir=tmp_path))
    I, T = s.integrator, s.turbulence
    v = np.array([0.4, -0.3, 0.25])
    winf = np.array([float(x) for x in I.params.w_inf])

    def field(xc, boost):
        n = _noise(np.round(xc, 6))
        W = np.zeros(xc.shape[:-1] + (5,))
        W[..., 0] = 1.0 + 0.05 * n[..., 0]
        W[..., 1:4] = np.array([0.8, 0.1, -0.1]) + 0.2 * n + boost
        W[..., 4] = s.gas.R * (1.0 + 0.05 * n[..., 1])
        return W

    for sb in s.subs:
        import warp as wp

        n = _noise(s.metrics[sb.id].xc.numpy())[..., 0]
        T.nut[sb.id] = wp.array(T.nut_inf * (3.0 + 4.0 * n), dtype=wp.float64)
    out = []
    for boost in (np.zeros(3), v):
        w = winf.copy()
        w[1:4] += boost
        I.params.w_inf = vec5d(*w)
        s.set_primitive_field(lambda xc: field(xc, boost))
        if boost.any():
            velocity_motion(s, [np.broadcast_to(v, x.shape).copy() for x in s.parent_blocks])
        I.rhs(0.0)
        T.residual()
        out.append(({i: d.R.numpy().copy() for i, d in I.data.items()}, {i: a.numpy().copy() for i, a in T.R.items()},
                    s.force_coefficients()[:3]))
    for i in I.data:
        a, b = out[0][0][i], out[1][0][i]
        rho, m, E = a[..., 0], a[..., 1:4], a[..., 4]
        ref = np.concatenate([rho[..., None], m + v * rho[..., None], (E + m @ v + 0.5 * (v @ v) * rho)[..., None]], -1)
        np.testing.assert_allclose(b, ref, atol=2e-12 * np.abs(ref).max())
        assert np.abs(b - a).max() > 1e-2 * np.abs(a).max()
        np.testing.assert_allclose(out[1][1][i], out[0][1][i], atol=2e-12 * np.abs(out[0][1][i]).max())
    np.testing.assert_allclose(out[1][2], out[0][2], rtol=1e-11)


def test_vortex_on_a_deforming_grid_temporal_order(tmp_path):
    """BDF2 stays second order (self-convergence) on a grid that deforms by a third of a cell."""
    from vortex import L, rms, vortex_solver

    def run(dt):
        s = vortex_solver(tmp_path / f"v{dt}", 16, "urans", dt, rans={
            "linear_solver": "fgmres", "dual_time": {"tolerance": 1e-8, "max_subiterations": 60}})
        X0 = [x.copy() for x in s.parent_blocks]
        k = 2 * np.pi / L

        def positions(t):
            out = []
            for x in X0:
                d = np.zeros_like(x)
                d[..., 0] = np.sin(k * x[..., 0]) * np.sin(k * x[..., 1])
                d[..., 1] = np.sin(2 * k * x[..., 0]) * np.cos(k * x[..., 1])
                out.append(x + 0.2 * np.sin(5.0 * t) * d)
            return out

        MovingGrid(s, positions)
        s.advance(t_end=0.4)
        return s.parent_states()[0]

    ref = run(0.003125)
    e = [rms(run(dt), ref) for dt in (0.05, 0.025)]
    assert 1.8 < np.log2(e[0] / e[1]) < 2.2, e


def _plunging(s, t_prev=None, amp=2e-3):
    X0 = [x.copy() for x in _plunging.x0]

    def positions(t):
        out = []
        for x in X0:
            y = x.copy()
            y[..., 2] += amp * np.sin(8.0 * t) * np.exp(-x[..., 2] / 0.2) * np.cos(x[..., 0])
            out.append(y)
        return out

    return MovingGrid(s, positions, t_prev)


def test_moving_sa_plate_partitions_and_restart_bitwise(tmp_path):
    rans = {"linear_solver": "fgmres", "krylov_restart": 8}
    a = _sa_plate(tmp_path, rans=rans)
    _plunging.x0 = [x.copy() for x in a.parent_blocks]
    _plunging(a)
    a.advance(nsteps=2)
    a.write_restart(tmp_path / "r.npz")
    assert a.implicit.steps[-1][6] < 1e-2  # the subiterations converge
    a.advance(nsteps=2)
    assert np.abs(a.parent_states()[1][..., 3]).max() > 5e-3  # the plate pushes the flow
    b = _sa_plate(tmp_path, partitions=4, rans=rans)
    assert len(b.subs) == 4
    _plunging(b)
    b.advance(nsteps=4)
    assert _equal(a, b)
    c = _sa_plate(tmp_path, partitions=2, rans=rans)
    c.read_restart(tmp_path / "r.npz")
    _plunging(c, float(c.restart_extra["motion_t_prev"]))
    c.advance(nsteps=2)
    assert _equal(a, c)
    np.testing.assert_array_equal(a.force_coefficients(), c.force_coefficients())


def test_grid_at_rest_is_the_static_run_bitwise(tmp_path):
    a, b = (_sa_plate(tmp_path) for _ in range(2))
    _plunging.x0 = [x.copy() for x in a.parent_blocks]
    _plunging(b, amp=0.0)
    for s in (a, b):
        s.advance(nsteps=3)
    assert b.integrator.motion is not None and _equal(a, b)
