"""R8: linearized frequency domain solver (numerics/lfd.py): dense reference solution, right-hand side,
small-amplitude dual time stepping, partitioning, restoration of the state."""

import numpy as np
import pytest

from helpers import _perturbed_box
from wmles_wrap.config import config_from_dict
from wmles_wrap.grid.motion import MovingGrid
from wmles_wrap.io.plot3d import write_plot3d
from wmles_wrap.numerics.lfd import LfdSolver, bdf2_symbol
from wmles_wrap.solver import Solver
from wmles_wrap.structure.modes import build_modes, generalized_forces


def _bump(dims=(8, 7, 5)):
    """A wall bump (the "wing") in a box: two blocks split along x, walls jmin, the rest far field."""
    g = _perturbed_box(*dims)
    g[..., 1] = g[..., 1] ** 1.5 + 0.06 * np.sin(np.pi * g[..., 0] / 2.0) ** 2 * (1 - g[..., 1])
    h = dims[0] // 2
    return [np.ascontiguousarray(g[:h + 1]), np.ascontiguousarray(g[h:])]


def _case(tmp_path, dims=(8, 7, 5), partitions=1, mode="rans", dt=None, lfd=None, rans=None, turbulence="sa"):
    tmp_path.mkdir(exist_ok=True)
    write_plot3d(tmp_path / "g.p3d", _bump(dims))
    return Solver(config_from_dict({
        "grid": {"file": "g.p3d"},
        "flow": {"mach": 0.5, "reynolds": 2e3, "temperature": 300.0, "ref_area": 1.0, "moment_center": [1.0, 0.0, 0.5]},
        "sgs": {"model": "none"}, "wall_model": {"type": "none"},
        # the Harten fix removes the kink of |u_n| at u_n = 0 (the symmetry plane of this box): without
        # it the residual has no derivative there
        "numerics": {"flux": "roe_muscl", "entropy_fix_linear": 0.1},
        "solver": {"mode": mode},
        "rans": {"turbulence": turbulence, "linear_solver": "fgmres", "krylov_restart": 30, "krylov_tolerance": 1e-3,
                 "solve_precision": "float64", "tolerance": 1e-12, "max_iterations": 60, "cfl_max": 1e6,
                 "dual_time": {"tolerance": 1e-9, "absolute_tolerance": 1e-15, "max_subiterations": 30}, **(rans or {})},
        "boundaries": [{"faces": ["imin", "imax", "jmax", "kmin", "kmax"], "type": "farfield"},
                       {"faces": ["jmin"], "type": "wall"}],
        "modes": [{"type": "plunge"}, {"type": "pitch"}],
        **({"lfd": {"reduced_frequencies": [0.0, 0.5], "tolerance": 1e-8, "cfl": 100.0, **(lfd or {})}}
           if mode == "rans" else {}),
        "run": {"log_every": 10**6, **({"dt": dt} if dt else {})}, "output": {"dir": str(tmp_path / "out")},
        "parallel": {"devices": ["cpu"], "partitions": partitions, "keep_lines": True}}, case_dir=tmp_path))


@pytest.fixture(scope="module")
def steady(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("steady")
    s = _case(tmp)
    assert s.run_steady(write=False)
    s.write_restart(tmp / "r.npz")
    return tmp / "r.npz"


def _load(s, steady):
    s.read_restart(steady)
    s.step = 0
    return s


def _vector(s):
    return np.concatenate([np.concatenate([a.reshape(-1, 5) for a in s.parent_states()]).ravel(),
                           np.concatenate([a.ravel() for a in s.turbulence.parent_nut()])])


def _residual_vector(s, x, n5):
    """(R, R_nut) at the state vector x (parent-block order, one sub-block per parent)."""
    U, nt, o5, o1 = [], [], 0, 0
    for b in s.parent_blocks:
        sh = tuple(n - 1 for n in b.shape[:3])
        n = int(np.prod(sh))
        U.append(x[o5:o5 + 5 * n].reshape(sh + (5,)))
        nt.append(x[n5 + o1:n5 + o1 + n].reshape(sh))
        o5, o1 = o5 + 5 * n, o1 + n
    s.load_parent_states(U)
    s.turbulence.load_parent_nut(nt)
    s.integrator.rhs(0.0)
    s.turbulence.residual()
    R = [s.integrator.data[b.id].R.numpy().ravel() for b in s.subs]
    Rn = [s.turbulence.R[b.id].numpy().ravel() for b in s.subs]
    return np.concatenate(R + Rn)


@pytest.mark.parametrize("difference", ["forward", "central"])
def test_solution_against_a_dense_solve(tmp_path, steady, difference):
    """(s V - J) q = b_X + s b_Xdot solved directly with a dense central-difference Jacobian."""
    s = _load(_case(tmp_path, lfd={"difference": difference}), steady)
    assert [b.parent for b in s.subs] == [0, 1]
    mode = build_modes(s, ["pitch"])[0]
    lfd = LfdSolver(s)
    rhs = lfd.linearize("pitch", mode.dx)
    x0 = _vector(s)
    n5 = 5 * sum(b.ncells for b in s.subs)
    scale = np.concatenate([np.tile([1, 1, 1, 1, 20.0], n5 // 5), np.full(n5 // 5, s.turbulence.nut_inf)])
    J = np.empty((len(x0), len(x0)))
    for c in range(len(x0)):
        h = 1e-6 * scale[c]
        e = np.zeros_like(x0)
        e[c] = h
        J[:, c] = (_residual_vector(s, x0 + e, n5) - _residual_vector(s, x0 - e, n5)) / (2 * h)
    _residual_vector(s, x0, n5)
    vol = [s.interior(s.metrics[b.id].vol.numpy()) for b in s.subs]
    V = np.concatenate([np.repeat(v.ravel(), 5) for v in vol] + [v.ravel() for v in vol])
    flat = lambda b: np.concatenate([b[q.id][0].numpy().ravel() for q in s.subs] + [b[q.id][1].numpy().ravel() for q in s.subs])
    bX, bV = flat(rhs.bX), flat(rhs.bV)
    for sv in (0.0, 1.3j, -0.2 + 4.0j):
        info = lfd.solve(rhs, sv)
        assert info.converged and info.drop <= 1e-8
        q = np.linalg.solve(sv * np.diag(V) - J, bX + sv * bV)
        Q, nt = lfd.solution()
        got = np.concatenate([a.ravel() for a in Q] + [a.ravel() for a in nt])
        for part in (slice(0, n5), slice(n5, None)):
            assert np.abs(got[part] - q[part]).max() < 2e-5 * np.abs(q[part]).max(), sv


def test_right_hand_side_converges_with_the_step(tmp_path, steady):
    """b_X (mean flow) by central differences is second order in the step. (The nu tilde part has the kink of the upwind switch min(u_f.S, 0) on the symmetry plane.)"""
    s = _load(_case(tmp_path), steady)
    mode = build_modes(s, ["plunge"])[0]
    lfd = LfdSolver(s)
    r = {h: lfd.linearize("plunge", mode.dx, epsilon=h) for h in (4e-3, 2e-3, 1e-4)}
    for sid in lfd.ws:
        e = [np.abs(r[h].bX[sid][0].numpy() - r[1e-4].bX[sid][0].numpy()).max() for h in (4e-3, 2e-3)]
        assert e[1] < 1e-3 * np.abs(r[1e-4].bX[sid][0].numpy()).max() and 3.8 < e[0] / e[1] < 4.2


def test_small_amplitude_dual_time_stepping(tmp_path, steady):
    """The periodic response of the moving-grid BDF2 solver at amplitude 1e-5 is the LFD solution at the
    BDF2 symbol (no time error): generalized forces of both modes."""
    s = _load(_case(tmp_path / "f"), steady)
    modes = build_modes(s)
    omega, n = 2.0, 16
    dt = 2 * np.pi / omega / n
    lfd = LfdSolver(s)
    F0 = generalized_forces(modes, {k: v[0] for k, v in _sample(s).items()})
    for m in modes:
        rhs = lfd.linearize(m.name, m.dx)
        info = lfd.solve(rhs, bdf2_symbol(omega, dt))
        assert info.converged
        gaf = generalized_forces(modes, {k: v[0] for k, v in lfd.surface_response(rhs).items()})
        u = _load(_case(tmp_path / f"u_{m.name}", mode="urans", dt=dt), steady)
        u.time = 0.0
        X0, amp = [x.copy() for x in u.parent_blocks], 1e-5
        MovingGrid(u, lambda t: [x + amp * np.sin(omega * t) * d for x, d in zip(X0, m.dx)])
        Q = []
        for _ in range(6 * n):  # the box is ~2 convective lengths long, the period is pi
            u.advance(nsteps=1)
            Q.append(generalized_forces(modes, {k: v[0] for k, v in _sample(u).items()}))
        Q = (np.array(Q[-n:]) - F0) / amp
        t = dt * np.arange(5 * n + 1, 6 * n + 1)
        resp = 2.0 / n * np.sum(Q * np.exp(-1j * omega * t)[:, None], axis=0) * 1j  # q = Im e^{i w t}
        np.testing.assert_allclose(resp, gaf, atol=2e-4 * np.abs(gaf).max())


def _sample(s):
    from wmles_wrap.numerics.lfd import surface_sample

    return surface_sample(s)


def test_steady_derivative(tmp_path, steady):
    """k = 0: the derivative of the converged steady forces with respect to the mode."""
    s = _load(_case(tmp_path), steady)
    modes = build_modes(s)
    lfd = LfdSolver(s)
    rhs = lfd.linearize("pitch", modes[1].dx, epsilon=1e-5)
    assert lfd.solve(rhs, 0.0).converged
    gaf = generalized_forces(modes, {k: v[0] for k, v in lfd.surface_response(rhs).items()})
    assert np.abs(gaf.imag).max() == 0.0
    X0, h, F = [x.copy() for x in s.parent_blocks], 1e-5, []
    for sign in (1, -1):
        s.update_grid([x + sign * h * d for x, d in zip(X0, modes[1].dx)])
        s.implicit = None
        s.run_steady(max_iterations=60, write=False)
        F.append(generalized_forces(modes, {k: v[0] for k, v in _sample(s).items()}))
    np.testing.assert_allclose(gaf.real, (F[0] - F[1]) / (2 * h), rtol=1e-5)


def test_partitions_bitwise_and_state_restored(tmp_path):
    out, dims = [], (17, 7, 9)
    s = _case(tmp_path / "s", dims)
    s.run_steady(max_iterations=15, write=False)
    s.write_restart(tmp_path / "r.npz")
    for n in (1, 8):
        s = _load(_case(tmp_path / f"p{n}", dims, partitions=n, rans={"solve_precision": "float32"},
                        lfd={"tolerance": 1e-6, "restart": 12}), tmp_path / "r.npz")
        assert len(s.subs) >= n
        before = [a.copy() for a in s.parent_states() + s.turbulence.parent_nut() + s.parent_blocks]
        modes = build_modes(s)
        lfd = LfdSolver(s)
        rhs = lfd.linearize("plunge", modes[0].dx)
        info = [lfd.solve(rhs, 1.0j), lfd.solve(rhs, 1.5j, initial=True)]
        assert all(i.converged for i in info) and len(info[0].history) > 2  # restarted
        gaf = generalized_forces(modes, {k: v[0] for k, v in lfd.surface_response(rhs).items()})
        out.append((info, gaf, *lfd.solution()))
        after = s.parent_states() + s.turbulence.parent_nut() + s.parent_blocks
        assert all(np.array_equal(a, b) for a, b in zip(before, after))
        assert s.integrator.motion is None and s.node_velocity is None
    a, b = out
    assert [i.history for i in a[0]] == [i.history for i in b[0]]
    np.testing.assert_array_equal(a[1], b[1])
    assert all(np.array_equal(x, y) for x, y in zip(a[2] + a[3], b[2] + b[3]))


def test_multigrid_preconditioner_gives_the_same_solution(tmp_path, steady):
    out = []
    for lfd_cfg, mg in (({}, {}), ({"preconditioner": "multigrid"}, {"multigrid": {"levels": 1, "min_cells": 2}})):
        s = _load(_case(tmp_path / str(len(out)), lfd=lfd_cfg, rans=mg), steady)
        lfd = LfdSolver(s)
        rhs = lfd.linearize("plunge", build_modes(s, ["plunge"])[0].dx)
        assert lfd.solve(rhs, 2.0j).converged
        out.append(lfd.solution()[0])
    for a, b in zip(*out):
        np.testing.assert_allclose(a, b, atol=1e-6 * np.abs(a).max())
