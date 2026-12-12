"""Impermeable-wall flux of the steady residual (numerics.flux: roe_muscl): wall and slip faces
carry (0, p_w S, 0), p_w from the reflecting-wall Riemann problem of the first cell (acoustic
compression, isentropic expansion). Checks the residual against the formula and the implicit
operator's linearization against finite differences."""

import numpy as np
import pytest
import warp as wp

from wmles_wrap.config import config_from_dict
from wmles_wrap.io.plot3d import write_plot3d
from wmles_wrap.numerics.implicit import ImplicitSolver
from wmles_wrap.solver import Solver

GAMMA = 1.4


def wall_pressure(W, un, g=GAMMA):
    """Reference: W = (rho, u, v, w, p), un = u.n with n out of the cell into the wall."""
    a = np.sqrt(g * W[4] / W[0])
    if un >= 0:
        return W[4] + W[0] * a * un
    X = max(1.0 + 0.5 * (g - 1.0) * un / a, 0.0)
    return W[4] * X ** (2.0 * g / (g - 1.0))


def _prim(U, g=GAMMA):
    rho = U[0]
    u = U[1:4] / rho
    return np.array([rho, *u, (g - 1.0) * (U[4] - 0.5 * rho * u @ u)])


def _box(tmp_path, n=4):
    tmp_path.mkdir(parents=True, exist_ok=True)
    x = np.linspace(0.0, 1.0, n + 1)
    write_plot3d(tmp_path / "b.p3d", [np.stack(np.meshgrid(x, 0.8 * x, 1.2 * x, indexing="ij"), -1)])
    return Solver(config_from_dict({
        "grid": {"file": "b.p3d"}, "flow": {"mach": 0.5, "reynolds": 1e4, "temperature": 300.0},
        "sgs": {"model": "none"}, "wall_model": {"type": "none"},
        "numerics": {"flux": "roe_muscl", "viscous": False, "precision": "float64"}, "solver": {"mode": "rans"},
        "rans": {"solve_precision": "float64"},
        "boundaries": [{"faces": ["imin", "imax", "jmin", "jmax", "kmin", "kmax"], "type": "slip"}],
        "run": {"log_every": 10**6}, "output": {"dir": str(tmp_path / "out")},
        "parallel": {"devices": ["cpu"], "partitions": 1}}, case_dir=tmp_path))


def test_wall_flux_in_the_residual(tmp_path):
    """Uniform oblique stream in a box with slip walls: the kmin and kmax face fluxes (along +S)
    are (0, p_w S, 0), no mass, no energy and no convected momentum, although the first cell
    moves towards kmin (compression) and away from kmax (expansion)."""
    s = _box(tmp_path)
    ng = s.ng
    W0 = np.array([1.1, 0.3, 0.2, -0.45, 1.0 / (GAMMA * 0.25)])
    s.set_primitive_field(lambda xc: np.broadcast_to(W0, xc.shape[:-1] + (5,)))
    s.integrator.rhs(0.0, 0)
    Fk = s.integrator.data[0].F[2].numpy()
    Sk = s.metrics[0].Sk.numpy()
    for fk, sign in ((0, -1.0), (4, 1.0)):
        S = Sk[ng + 1, ng + 2, ng + fk]
        un = sign * W0[1:4] @ S / np.linalg.norm(S)  # n out of the first cell
        assert (un > 0) == (fk == 0)
        ref = np.array([0.0, *(wall_pressure(W0, un) * S), 0.0])
        assert np.allclose(Fk[1, 2, fk], ref, rtol=1e-13, atol=1e-15), (Fk[1, 2, fk], ref)


@pytest.mark.parametrize("un", [0.6, 0.05, 0.0, -0.05, -0.7])
def test_wall_jacobian_against_finite_differences(tmp_path, un):
    """The implicit operator's wall term d(0, p_w S, 0)/dU (both branches and the C1 joint)."""
    s = _box(tmp_path)
    imp = ImplicitSolver(s)
    S = np.array([0.3, -0.2, 0.9]) * 0.7
    n = S / np.linalg.norm(S)
    t = np.cross(n, [1.0, 0.0, 0.0])
    W = np.array([0.9, *(un * n + 0.4 * t / np.linalg.norm(t)), 1.6])
    J = wp.zeros(1, dtype=imp.mp.solve.mat55, device="cpu")
    wp.launch(imp.k_wall_jac, dim=1, inputs=[wp.array([W], dtype=s.prec.vec5, device="cpu"),
                                             wp.array([S], dtype=s.prec.vec3, device="cpu"), s.integrator.params],
              outputs=[J], device="cpu")
    U = s.gas.conservative(W[0], W[1], W[2], W[3], W[4] / (W[0] * s.gas.R))

    def flux(U):
        Wp = _prim(U)
        return np.array([0.0, *(wall_pressure(Wp, Wp[1:4] @ n) * S), 0.0])

    fd = np.zeros((5, 5))
    for k in range(5):
        h = 1e-6 * max(1.0, abs(U[k]))
        e = np.zeros(5)
        e[k] = h
        fd[:, k] = (flux(U + e) - flux(U - e)) / (2 * h)
    assert np.allclose(J.numpy()[0], fd, rtol=1e-6, atol=1e-7 * np.abs(fd).max())
