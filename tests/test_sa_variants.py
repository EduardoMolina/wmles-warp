"""SA corrections (SA-RC, SA-QCR2000; numerics/sa.py, kernels.py k_flux) and the force-based
stopping criterion of the steady solver (post/convergence.py, rans.force_convergence)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from wmles_wrap.config import ConfigError, ForceConvergenceCfg, ForceCriterionCfg, config_from_dict
from wmles_wrap.io.plot3d import write_plot3d
from wmles_wrap.numerics.sa import CR1, sa_rotation_numpy
from wmles_wrap.post.convergence import ForceConvergence
from wmles_wrap.solver import Solver

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verification"))

N = 8  # cells per direction of the unit box
RNG = np.random.default_rng(7)
C0 = np.array([0.3, 0.05, -0.04])
A = 0.4 * RNG.standard_normal((3, 3))
B = 0.3 * RNG.standard_normal((3, 3, 3))
B = 0.5 * (B + B.transpose(0, 2, 1))  # B_ijk symmetric in j, k


def _velocity(x):
    """u_i = C0_i + A_ij x_j + B_ijk x_j x_k / 2 (quadratic: Green-Gauss on a uniform grid is exact)."""
    return C0 + x @ A.T + 0.5 * np.einsum("ijk,...j,...k->...i", B, x, x)


def _box_solver(tmp_path, turbulence, nut_ratio=None):
    n = np.linspace(0.0, 1.0, N + 1)
    tmp_path.mkdir(parents=True, exist_ok=True)
    write_plot3d(tmp_path / "box.p3d", [np.stack(np.meshgrid(n, n, n, indexing="ij"), axis=-1)])
    s = Solver(config_from_dict({
        "grid": {"file": "box.p3d"}, "flow": {"mach": 0.3, "reynolds": 1e4, "temperature": 300.0},
        "numerics": {"flux": "roe_muscl", "precision": "float64"}, "sgs": {"model": "none"},
        "wall_model": {"type": "none"}, "solver": {"mode": "rans"}, "rans": {"turbulence": turbulence},
        "boundaries": [{"faces": ["imin", "imax", "jmin", "jmax", "kmin", "kmax"], "type": "farfield"}],
        "run": {"log_every": 10**6}, "output": {"dir": str(tmp_path / "out")},
        "parallel": {"devices": ["cpu"], "partitions": 1}}, case_dir=tmp_path))
    gam, M = s.gas.gamma, s.cfg.flow.mach
    s.set_primitive_field(lambda x: np.concatenate(
        [np.ones(x.shape[:-1] + (1,)), _velocity(x), np.full(x.shape[:-1] + (1,), 1.0 / (gam * M * M))], axis=-1))
    if nut_ratio is not None:  # nu tilde = nut_ratio * x-dependent multiple of nu_inf
        nu = float(s.gas.mu(np.float64(1.0)))
        xc = [s._parent_centroids(b) for b in range(len(s.parent_blocks))]
        s.turbulence.load_parent_nut([nu * nut_ratio * (1.0 + x[..., 0] + 0.5 * x[..., 1]) for x in xc])
    s.integrator.rhs(0.0, 0)
    return s


def test_rotation_function_limits():
    """Straight shear (DS/Dt = 0, r* = 1): f_r1 = 1; solid-body rotation (S = 0): f_r1 = -c_r1."""
    shear = np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert sa_rotation_numpy(shear, np.zeros((3, 3))) == pytest.approx(1.0, abs=1e-15)
    assert sa_rotation_numpy(rot, np.zeros((3, 3))) == pytest.approx(-CR1, abs=1e-15)
    assert sa_rotation_numpy(np.zeros((3, 3)), np.zeros((3, 3))) == 1.0


def test_rotation_function_kernel(tmp_path):
    """k_rotation (Green-Gauss DS/Dt = u . grad S) equals the analytic f_r1 of a quadratic velocity
    field on a uniform grid, in the cells whose gradient stencils do not reach the boundary ghosts."""
    s = _box_solver(tmp_path, "sa-rc")
    s.turbulence.rotation()
    fr1 = next(iter(s.turbulence.fr1.values())).numpy()
    xc = s._parent_centroids(0)
    G = A + np.einsum("ijk,...k->...ij", B, xc)
    dS = 0.5 * (B + B.transpose(1, 0, 2))  # dS_ij/dx_k
    DS = np.einsum("...k,ijk->...ij", _velocity(xc), dS)
    ref = sa_rotation_numpy(G, DS)
    sl = (slice(2, N - 2),) * 3
    assert np.abs(fr1[sl] - ref[sl]).max() < 1e-11
    # the DS/Dt (arctan) term matters in this field
    assert np.abs(ref[sl] - sa_rotation_numpy(G, np.zeros_like(DS))[sl]).max() > 0.1
    plain = _box_solver(tmp_path / "plain", "sa")
    plain.turbulence.rotation  # noqa: B018 (method exists, never launched without -rc)
    assert np.all(next(iter(plain.turbulence.fr1.values())).numpy() == 1.0)


def test_qcr2000_face_flux(tmp_path):
    """F(sa-qcr2000) - F(sa) on interior faces = C_cr1 (O tau_t - tau_t O) S (momentum) and its work
    (energy), with the face gradient (exact for a linear field) and the face-averaged mu_t."""
    global B
    B0, B = B, np.zeros_like(B)  # linear velocity field: face gradients exact
    try:
        q = _box_solver(tmp_path / "q", "sa-qcr2000", nut_ratio=50.0)
        b = _box_solver(tmp_path / "b", "sa", nut_ratio=50.0)
    finally:
        B = B0
    assert q.integrator.params.qcr == pytest.approx(0.3) and b.integrator.params.qcr == 0.0
    dq, db = next(iter(q.integrator.data.values())), next(iter(b.integrator.data.values()))
    ng, m = q.ng, q.metrics[0]
    mut = dq.mut.numpy()
    xc = m.xc.numpy()
    Om = (A - A.T) / np.sqrt((A * A).sum())
    checked = 0
    for ax, Sarr in enumerate((m.Si, m.Sj, m.Sk)):
        dF = dq.F[ax].numpy() - db.F[ax].numpy()
        S = Sarr.numpy()
        for f in range(2, N - 1):  # faces between interior cells whose gradients are exact
            for t1 in range(2, N - 2):
                for t2 in range(2, N - 2):
                    idx = [t1, t2]
                    idx.insert(ax, f)
                    R = tuple(i + ng for i in idx)
                    L = list(R)
                    L[ax] -= 1
                    L = tuple(L)
                    mt = 0.5 * (mut[L] + mut[R])
                    tt = mt * (A + A.T) - 2.0 / 3.0 * mt * np.trace(A) * np.eye(3)
                    ds = 0.3 * (Om @ tt - tt @ Om) @ S[R]
                    uf = C0 + A @ (0.5 * (xc[L] + xc[R]))  # the linear field the solvers were built with
                    exp = np.array([0.0, *ds, ds @ uf])
                    assert np.abs(dF[tuple(idx)] - exp).max() < 1e-12 * max(1.0, np.abs(exp).max())
                    checked += 1
    assert checked > 0 and np.abs(ds).max() > 1e-6


# ---- force convergence -----------------------------------------------------------------------
def _fc(*criteria, every=1):
    return ForceConvergence(ForceConvergenceCfg(criteria=[ForceCriterionCfg(*c) for c in criteria], every=every))


def _row(cl, cd):
    r = np.zeros(12)
    r[3], r[4] = cl, cd
    return r


def test_force_convergence_window():
    """Half-range over the last `window` iterations (inclusive of the sample at n - window); all
    criteria must hold at the same iteration; brute force on a damped oscillation."""
    cl = lambda n: 1.0 + 0.1 * np.exp(-n / 40.0) * np.cos(n / 3.0)  # noqa: E731
    cd = lambda n: 0.02 + 0.01 * np.exp(-n / 15.0)  # noqa: E731
    tol_l, tol_d, w = 1e-4, 1e-7, 30
    fc = _fc(("CL", tol_l, w), ("CD", tol_d, w))
    stop = None
    for n in range(1, 2000):
        if fc.add(n, _row(cl(n), cd(n))):
            stop = n
            break
    ok = lambda f, tol, n: n - w >= 1 and 0.5 * np.ptp([f(i) for i in range(n - w, n + 1)]) <= tol  # noqa: E731
    expect = next(n for n in range(1, 2000) if ok(cl, tol_l, n) and ok(cd, tol_d, n))
    assert stop == expect
    assert fc.converged() and "CL" in fc.status() and "CD" in fc.status()


def test_force_convergence_sampling_and_relative():
    fc = _fc(("CD", 1e-3, 20, True), every=5)
    assert not fc.due(3) and fc.due(10)
    hits = []
    for n in range(5, 101, 5):
        hits.append(fc.add(n, _row(0.0, 0.05 * (1.0 + 2e-3 * (-1) ** (n // 5)))))  # +-0.2 %: half-range 2e-3 rel.
    assert not any(hits[:4])  # the first full window ends at iteration 25 (samples 5..25)
    assert not any(hits)  # relative half-range 2e-3 > 1e-3
    fc2 = _fc(("CD", 3e-3, 20, True), every=5)
    hits = [fc2.add(n, _row(0.0, 0.05 * (1.0 + 2e-3 * (-1) ** (n // 5)))) for n in range(5, 101, 5)]
    assert hits.index(True) == 4  # iteration 25


def test_force_convergence_config():
    base = {"grid": {"file": "g.p3d"}, "flow": {"mach": 0.2, "reynolds": 1e4, "temperature": 300.0, "ref_area": 1.0},
            "solver": {"mode": "rans"}, "sgs": {"model": "none"}, "wall_model": {"type": "none"}}
    cfg = config_from_dict({**base, "rans": {"force_convergence": {
        "every": 2, "criteria": [{"field": "CL", "tolerance": 1e-5, "window": 100},
                                 {"field": "CD", "tolerance": 1e-6, "window": 50, "relative": True}]}}})
    fc = cfg.rans.force_convergence
    assert fc.every == 2 and [c.field for c in fc.criteria] == ["CL", "CD"] and fc.criteria[1].relative
    with pytest.raises(ConfigError, match="field"):
        config_from_dict({**base, "rans": {"force_convergence": {"criteria": [{"field": "CQ"}]}}})
    with pytest.raises(ConfigError, match="tolerance > 0"):
        config_from_dict({**base, "rans": {"force_convergence": {"criteria": [{"field": "CL", "tolerance": 0.0}]}}})
    flow = {k: v for k, v in base["flow"].items() if k != "ref_area"}
    with pytest.raises(ConfigError, match="ref_area"):
        config_from_dict({**base, "flow": flow, "rans": {"force_convergence": {"criteria": [{"field": "CD"}]}}})
    config_from_dict({**base, "flow": flow, "rans": {"force_convergence": {"criteria": [{"field": "Fx"}]}}})
    for t in ("sa-rc", "sa-qcr2000", "sa-rc-qcr2000"):
        assert config_from_dict({**base, "rans": {"turbulence": t}}).rans.turbulence == t
    with pytest.raises(ConfigError, match="rans.turbulence"):
        config_from_dict({**base, "rans": {"turbulence": "sa-qcr2013"}})


def _need_naca():
    if not (ROOT / "cases" / "tmr" / "2DNACA0012" / "n0012familyII.7.p3dfmt").exists():
        pytest.skip("TMR grid files not present")


def test_force_convergence_naca0012_coarse():
    """NACA 0012 II.7 stops on C_L and C_D long before the residual tolerance; the forces are within
    the tolerance-scale of the fully converged regression values (tests/test_tmr.py), and forces.dat
    holds one row per sampled iteration."""
    _need_naca()
    import sa_naca0012

    fc = {"criteria": [{"field": "CL", "tolerance": 1e-5, "window": 40},
                       {"field": "CD", "tolerance": 1e-6, "window": 40}], "every": 2}
    s = sa_naca0012.solver(7, rans={"force_convergence": fc})
    assert s.run_steady() and s.implicit.stop_reason == "stop"
    assert 40 < s.step < 300  # the residual tolerance (1e-10) takes 356
    c = sa_naca0012.forces(s)
    assert c["CL"] == pytest.approx(1.054305, abs=2e-4)
    assert c["CD"] == pytest.approx(0.02439071, abs=2e-5)
    rows = np.loadtxt(s.out_dir / "forces.dat")
    assert rows[-1, 0] == s.step and np.all(np.diff(rows[:, 0]) > 0)
    assert set(range(2, s.step + 1, 2)) <= set(rows[:, 0].astype(int))
    w = rows[rows[:, 0] >= s.step - 40]
    assert 0.5 * np.ptp(w[:, 2 + 3]) <= 1e-5 and 0.5 * np.ptp(w[:, 2 + 4]) <= 1e-6


def test_sa_rc_qcr2000_naca0012_coarse():
    """SA-RC-QCR2000 on NACA 0012 II.7 converges like SA (tolerance 1e-10 in < 500 iterations);
    regression of C_L, C_D (SA: 1.054305, 0.02439071; RC raises C_L and lowers C_D as in the TMR
    validation results, verification/sa_naca0012.py)."""
    _need_naca()
    import sa_naca0012

    n, _, c, it, ok, _ = sa_naca0012.run(7, turbulence="sa-rc-qcr2000")
    assert ok and it < 500
    assert c["CL"] == pytest.approx(1.056534, rel=1e-5)
    assert c["CD"] == pytest.approx(0.02412462, rel=1e-5)
