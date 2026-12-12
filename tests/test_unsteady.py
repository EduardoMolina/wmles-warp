"""RANS stage R6: dual time stepping (solver.mode: urans, ImplicitSolver.step). BDF coefficients,
temporal order against SSP-RK3 and by self-convergence with SA, the physical time term in the
operators and the Jacobian-free product, partitioning, restart, and consistency with the steady solver."""

import sys
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from test_implicit import _plate
from test_sa import _tmr_plate
from wmles_wrap.config import ConfigError, config_from_dict
from wmles_wrap.numerics.implicit import ImplicitSolver, bdf_coefficients
from wmles_wrap.solver import Solver

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))

GRID = "flatplate_clust2_4levelsdown_35x25"
MG = {"multigrid": {"levels": 2}}
SOLVERS = {"relax": {}, "fgmres": {"linear_solver": "fgmres", "krylov_restart": 5},
           "multigrid": {"linear_solver": "multigrid", **MG}}


def _unsteady(s: Solver, tmp_path, dt, rans=None, partitions=None, **run) -> Solver:
    """A new solver with the case of ``s`` in urans mode."""
    import copy

    cfg = copy.deepcopy(s.cfg)
    cfg.solver.mode, cfg.run.dt = "urans", dt
    cfg.output.dir = str(tmp_path / "urans")
    if partitions is not None:
        cfg.parallel.partitions = partitions
    for k, v in run.items():
        setattr(cfg.run, k, v)
    for k, v in (rans or {}).items():
        setattr(cfg.rans.dual_time, k, v)
    return Solver(cfg)


def _sa_plate(tmp_path, partitions=1, dt=0.02, rans=None, dual=None, **run):
    return _unsteady(_tmr_plate(tmp_path, GRID, 5e6, "sa", rans=rans), tmp_path, dt, dual, partitions, **run)


def _equal(a: Solver, b: Solver) -> bool:
    ok = all(np.array_equal(x, y) for x, y in zip(a.parent_states(), b.parent_states()))
    if a.turbulence is not None:
        ok = ok and all(np.array_equal(x, y) for x, y in zip(a.turbulence.parent_nut(), b.turbulence.parent_nut()))
    return ok


def test_bdf_coefficients():
    """Exact for linear (BDF1) and quadratic (BDF2) functions of time with variable steps."""
    assert bdf_coefficients("bdf2", 0.1, 0.1) == pytest.approx((15.0, 5.0))
    assert bdf_coefficients("bdf2", 0.1, None) == bdf_coefficients("bdf1", 0.1, 0.3) == pytest.approx((10.0, 0.0))
    f, df = (lambda t: 3 * t * t - 2 * t + 1), (lambda t: 6 * t - 2)
    for dt, dtp in ((0.1, 0.1), (0.1, 0.3), (0.2, 0.05)):
        c0, c1 = bdf_coefficients("bdf2", dt, dtp)
        t = 0.7
        assert c0 * (f(t) - f(t - dt)) - c1 * (f(t - dt) - f(t - dt - dtp)) == pytest.approx(df(t))


def test_vortex_temporal_order():
    """Isentropic vortex against SSP-RK3 on the same grid (no space error in the difference)."""
    from vortex import reference, rms, run_dual

    ref = reference(16, 0.5, dt=0.005)
    for scheme, lo, hi in (("bdf1", 0.85, 1.1), ("bdf2", 1.85, 2.1)):
        e = [rms(run_dual(16, dt, 0.5, scheme)[0], ref) for dt in (0.05, 0.025)]
        assert lo < np.log2(e[0] / e[1]) < hi, (scheme, e)


def test_sa_manufactured_solution_temporal_order():
    """All variables, nut included, second order in dt (self-convergence on a fixed grid)."""
    from sa_mms import time_errors

    e = time_errors(6, (0.0125, 0.00625), 0.0015625, t_end=0.2)
    o = np.log2(e[0] / e[1])
    assert (o > 1.75).all() and (o < 2.3).all(), o


def test_time_term_in_residual_and_operators(tmp_path):
    """R* = R - V [c0 (Q - Qn) - c1 (Qn - Qm)] and an operator diagonal (and dts) larger by c0 V, for the
    mean flow and nut; the coarse multigrid mass term is the sum over the children."""
    s = _sa_plate(tmp_path, rans={**SOLVERS["multigrid"], "solve_precision": "float64"})
    imp = s.implicit_solver()
    for _ in range(2):  # distinct time levels
        imp.step(0.02, 0.0)
    I, T = s.integrator, s.turbulence
    I.shift_time_levels()
    T.shift_time_levels()
    for _ in range(2):
        imp.iterate()
    c0, c1 = 70.0, 20.0
    out = []
    for bdf in ((0.0, 0.0), (c0, c1)):
        I.bdf = bdf
        I.rhs(0.0, 0)
        T.residual()
        imp.assemble(50.0)
        T.assemble(50.0)
        out.append({i: [a.numpy().copy() for a in (I.data[i].R, T.R[i], imp.lines[i].D, imp.lines[i].dts, T.D[i])]
                    for i in I.data})
        coarse = {i: L.dts.numpy().copy() for i, L in imp.mg.operators[1].lines.items()}
    f = s.interior
    for i, d in I.data.items():
        V = f(s.metrics[i].vol.numpy())
        Q = [f(a.numpy()) for a in (s.U[i], d.U0, d.U1)]
        n = [f(a.numpy()) for a in (T.nut[i], T.nut_n[i], T.nut_m[i])]
        (R0, Rn0, D0, dts0, Dn0), (R1, Rn1, D1, dts1, Dn1) = out[0][i], out[1][i]
        dq = V[..., None] * (c0 * (Q[0] - Q[1]) - c1 * (Q[1] - Q[2]))
        dn = V * (c0 * (n[0] - n[1]) - c1 * (n[1] - n[2]))
        assert np.abs(dq).max() > 0 and np.abs(dn).max() > 0
        np.testing.assert_allclose(R0 - R1, dq, atol=1e-12 * max(np.abs(R0).max(), np.abs(dq).max()))
        np.testing.assert_allclose(Rn0 - Rn1, dn, atol=1e-12 * max(np.abs(Rn0).max(), np.abs(dn).max()))
        np.testing.assert_allclose(f(dts1 - dts0), c0 * V, atol=1e-13 * np.abs(dts1).max())
        np.testing.assert_allclose(f(D1 - D0), (c0 * V)[..., None, None] * np.eye(5), atol=1e-12 * np.abs(D1).max())
        np.testing.assert_allclose(f(Dn1 - Dn0), c0 * V, atol=1e-12 * np.abs(Dn1).max())
        fac = tuple(int(x) for x in imp.mg.transfers[0].factor[i])
        x = f(dts1)
        nc = [a // b for a, b in zip(x.shape, fac)]
        ref = x.reshape(nc[0], fac[0], nc[1], fac[1], nc[2], fac[2]).sum(axis=(1, 3, 5))
        np.testing.assert_allclose(f(coarse[i]), ref, rtol=1e-12)


def test_jfnk_product_with_the_time_term(tmp_path):
    """J z = V/dtau z - dR*/dQ z against a central difference of the unsteady residual R*, coupled SA."""
    s = _sa_plate(tmp_path, rans={**SOLVERS["fgmres"], "solve_precision": "float64"})
    imp = s.implicit_solver()
    imp.step(0.02, 0.0)
    imp.step(0.02, 0.02)
    I, T, kr, ng, cfl = s.integrator, s.turbulence, imp.krylov, s.ng, 50.0
    imp.evaluate()
    imp.assemble(cfl)
    T.assemble(cfl)
    kr.wnu = 1.0 / T.nut_inf
    for sid, w in kr.ws.items():
        wp.copy(w["U0"], s.U[sid])
        wp.copy(w["R0"], I.data[sid].R)
        wp.copy(w["n0"], T.nut[sid])
        wp.copy(w["Rt0"], T.R[sid])
        w["Z"].zero_()
        w["Zt"].zero_()
    sid = 0
    w, U0, n0 = kr.ws[sid], s.U[sid].numpy().copy(), T.nut[sid].numpy().copy()
    rng = np.random.default_rng(3)
    inner = (slice(ng, -ng),) * 3
    V = s.interior(s.metrics[sid].vol.numpy())
    dts = s.interior(imp.lines[sid].dts.numpy())
    assert (dts - I.bdf[0] * V > 0).all()  # V / dtau
    # the mean-flow row with a random dQ, the nut row with a random dnut: |curl u| in the SA source has
    # a kink at 0 (the free stream), where one-sided and central differences in u disagree
    for mean in (True, False):
        z, zt = np.zeros(U0.shape), np.zeros(n0.shape)
        if mean:
            z[inner] = rng.standard_normal(s.interior(U0).shape) * imp.ref
        else:
            zt[inner] = rng.standard_normal(s.interior(n0).shape) * T.nut_inf
        wp.copy(w["Z"][0], wp.array(z, dtype=imp.mp.solve.vec5, device="cpu"))
        wp.copy(w["Zt"][0], wp.array(zt, dtype=imp.mp.solve.scalar, device="cpu"))
        kr.matvec(0)
        h, R = 1e-7, []
        for sign in (1, -1):
            s.set_state(sid, U0 + sign * h * z)
            T.nut[sid] = wp.array(n0 + sign * h * zt, dtype=s.prec.scalar, device="cpu")
            I.rhs(imp.time, 0)
            T.residual()
            R.append((I.data[sid].R if mean else T.R[sid]).numpy().copy())
        got = s.interior(w["w" if mean else "wt"].numpy()).reshape(dts.shape + (-1,))
        zz = s.interior(z if mean else zt).reshape(got.shape)
        ref = (dts - I.bdf[0] * V)[..., None] * zz - ((R[0] - R[1]) / (2 * h)).reshape(got.shape)
        scale = dts[..., None] * (imp.ref if mean else T.nut_inf)
        assert np.linalg.norm((got - ref) / scale) <= 1e-6 * np.linalg.norm(ref / scale)


@pytest.mark.parametrize("name", list(SOLVERS))
def test_partition_independent(tmp_path, name):
    runs = []
    for n in (1, 3):
        s = _sa_plate(tmp_path / f"p{n}", partitions=n, rans=SOLVERS[name])
        s.advance(nsteps=3)
        runs.append(s)
    assert len(runs[1].subs) > len(runs[0].subs)
    assert [r[3:] for r in runs[0].implicit.steps] == [r[3:] for r in runs[1].implicit.steps]
    assert _equal(*runs)


def test_restart_continues_bitwise(tmp_path):
    """6 steps against 3 + restart (other partitioning) + 3: previous time level and dt restored."""
    a = _sa_plate(tmp_path / "a", partitions=1, dt=0.02)
    a.advance(nsteps=6)
    b = _sa_plate(tmp_path / "b", partitions=1, dt=0.02)
    b.advance(nsteps=3)
    b.write_restart(tmp_path / "r.npz")
    c = _sa_plate(tmp_path / "c", partitions=3, dt=0.02)
    c.read_restart(tmp_path / "r.npz")
    assert c.step == 3 and c.time == b.time
    c.advance(nsteps=3)
    assert c.step == 6 and c.time == a.time and _equal(a, c)


def test_run_from_a_steady_restart(tmp_path):
    """RANS -> URANS: a steady restart has no previous level, so the run starts at step 0, t = 0; the
    t_end step is clipped; histories are written, and trimmed when a run is resumed."""
    st = _tmr_plate(tmp_path / "s", GRID, 5e6, "sa", rans={"max_iterations": 40})
    st.run_steady()
    s = _sa_plate(tmp_path, dt=0.02, t_end=0.07, log_every=1, restart_every=2)
    s.read_restart(st.out_dir / "restart_final.npz")
    assert (s.step, s.time) == (0, 0.0) and _equal(s, st)
    s.run()
    rows = np.loadtxt(s.out_dir / "subiterations.dat")
    assert s.step == 4 and s.time == pytest.approx(0.07, abs=1e-15)
    np.testing.assert_allclose(rows[:, 1], [0.02, 0.04, 0.06, 0.07], atol=1e-12)
    np.testing.assert_allclose(rows[:, 2], [0.02, 0.02, 0.02, 0.01], atol=1e-12)
    assert (rows[:, 3] >= 3).all() and len(np.loadtxt(s.out_dir / "forces.dat")) == 4
    r = _sa_plate(tmp_path, dt=0.02, t_end=0.07, log_every=1)
    r.read_restart(s.out_dir / "restart_00000002.npz")
    r.run()
    assert _equal(r, s)
    np.testing.assert_array_equal(np.loadtxt(r.out_dir / "subiterations.dat")[:, 0], [1, 2, 3, 4])
    np.testing.assert_array_equal(np.loadtxt(r.out_dir / "forces.dat")[:, 0], [1, 2, 3, 4])


def test_subiterations_converge_and_unconverged_steps_are_reported(tmp_path, caplog):
    """SA plate from the free stream: FGMRES with the default dual_time settings converges every step;
    a run whose steps stop at max_subiterations says so."""
    fg = {"linear_solver": "fgmres"}
    s = _sa_plate(tmp_path / "a", rans=fg, steps=5)
    s.run()
    assert s.implicit.unconverged == 0 and "max_subiterations" not in caplog.text
    assert all(r[3] < 20 and r[6] <= 1e-3 and r[7] <= 1e-3 for r in s.implicit.steps)
    dual = {"min_subiterations": 1, "max_subiterations": 1, "tolerance": 1e-6}
    s = _sa_plate(tmp_path / "b", rans=fg, dual=dual, steps=2)
    s.run()
    assert s.implicit.unconverged == 2 and "2 of 2 steps ended at rans.dual_time.max_subiterations" in caplog.text


def test_large_steps_reach_the_steady_solution(tmp_path):
    """Laminar plate from the free stream: large physical steps end in the steady solution, where
    the steps stop at the absolute tolerance without a correction."""
    ref = _plate(tmp_path / "ref")
    assert ref.run_steady()
    s = _unsteady(_plate(tmp_path / "u"), tmp_path, 100.0, {"max_subiterations": 100, "absolute_tolerance": 1e-9})
    s.advance(nsteps=12)
    assert s.implicit.steps[-1][3] == 0
    for a, b in zip(ref.parent_states(), s.parent_states()):
        assert np.abs(a - b).max() < 1e-6 * np.abs(a).max()


def test_step_copies_no_field_to_the_host(tmp_path, monkeypatch):
    s = _sa_plate(tmp_path, partitions=3)
    s.advance(nsteps=1)  # setup copies (wall distance, operators) happen here
    sizes, numpy = [], wp.array.numpy
    monkeypatch.setattr(wp.array, "numpy", lambda a, *k, **kw: (sizes.append(a.size), numpy(a, *k, **kw))[1])
    s.advance(nsteps=1)
    assert sizes and max(sizes) <= max(L.dims[0] * L.dims[1] for L in s.implicit.lines.values())


def test_urans_config_validation():
    base = {"grid": {"file": "g.p3d"}, "flow": {"mach": 0.2, "reynolds": 1e4, "temperature": 300.0},
            "solver": {"mode": "urans"}, "sgs": {"model": "none"}, "wall_model": {"type": "none"}, "run": {"dt": 0.1}}
    assert config_from_dict({**base, "rans": {"turbulence": "sa"}}).implicit
    fc = {"force_convergence": {"criteria": [{"field": "Fx"}]}}
    for extra, msg in [({"run": {}}, "run.dt"), ({"rans": {"dual_time": {"scheme": "bdf3"}}}, "dual_time.scheme"),
                       ({"rans": {"dual_time": {"tolerance": 1.0}}}, "tolerance"), ({"rans": fc}, "force_convergence"),
                       ({"rans": {"dual_time": {"min_subiterations": 30}}}, "min_subiterations"),
                       ({"sgs": {"model": "vreman"}}, "urans needs sgs.model")]:
        with pytest.raises(ConfigError, match=msg):
            config_from_dict({**base, **extra})
