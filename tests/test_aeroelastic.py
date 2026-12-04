"""R8 wing deformation (step 1 tables), load transfer and the static aeroelastic loop
(aeroelastic.py), on the two-block box of test_deform.py with its y = 0 wall as the "wing"
(span along x, up along y, chord along z)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from test_deform import _box_blocks, _box_case
from wmles_wrap.aeroelastic import StaticAeroelastic, WingDeformation, file_blocks, write_grid
from wmles_wrap.post.surface import surface_data

ROOT = Path(__file__).resolve().parents[1]


def _bdf(path: Path, n=5, EI=2.0e3) -> str:
    lines = ["SOL 101", "CEND", "SPC = 1", "BEGIN BULK", "MAT1,1,1.0,1.0", f"PBEAM,1,1,1.0e5,{EI},{4 * EI},,{EI}"]
    for i in range(n):
        lines.append(f"GRID,{i + 1},,{2.0 * i / (n - 1)},0.0,0.5")
    for i in range(n - 1):
        lines.append(f"CBEAM,{i + 1},1,{i + 1},{i + 2},0.0,1.0,0.0")
    for i in range(1, n):  # leading (z = 0.1) and trailing (z = 0.9) edge points
        x = 2.0 * i / (n - 1)
        lines += [f"GRID,{100 + i + 1},,{x},0.0,0.1", f"GRID,{200 + i + 1},,{x},0.0,0.9",
                  f"RBE2,{1000 + i},{i + 1},123456,{100 + i + 1},{200 + i + 1}"]
    lines += ["SPC,1,1,123456", "ENDDATA"]
    path.write_text("\n".join(lines) + "\n")
    return path.name


def _deform(extra):
    return {"span_axis": "x", "up_axis": "y", "ramp": 0.05, **extra}


def test_prescribed_tables(tmp_path):
    eta = [0.0, 0.25, 0.5, 0.75, 1.0]
    w = [0.0, 0.001, 0.004, 0.009, 0.016]
    th = [0.0, -0.5, -1.0, -1.5, -2.0]
    tables = {"eta": eta, "w": w, "theta": th}
    s = _box_case(tmp_path, _box_blocks(), extra={
        "deform": _deform({"axis": {"points": [[0.0, 0.0, 0.5], [1.0, 0.0, 0.5], [2.0, 0.0, 0.5]]},
                           "tables": tables})})
    jig = _box_blocks()
    # tip nodes of the wall (x = 2, block 1): dy = w(1) - theta(1) (z - 0.5), nose-up = LE (small z) up
    x1, j1 = s.parent_blocks[1], jig[1]
    tip = np.abs(j1[..., 0] - 2.0) < 1e-12
    wall = np.zeros(j1.shape[:3], bool)
    wall[-1] = True  # block 1 imax is the y = 0 wall
    sel = tip & wall
    z = j1[sel][:, 2]
    dy = (x1 - j1)[sel][:, 1]
    assert np.allclose(dy, 0.016 - np.radians(-2.0) * (z - 0.5), rtol=1e-6, atol=1e-12)
    assert min(m.min_volume(s.ng) for m in s.metrics.values()) > 0
    # file layout round trip
    fb = file_blocks(s)
    assert all(np.allclose(a, b, rtol=0, atol=1e-15) for a, b in zip(fb, s.parent_blocks))
    write_grid(s, tmp_path / "flight.p3d")
    from wmles_wrap.io.plot3d import read_plot3d

    assert all(np.array_equal(a, b) for a, b in zip(read_plot3d(tmp_path / "flight.p3d"), fb))


def test_loads_conserve_wall_force(tmp_path):
    s = _box_case(tmp_path, _box_blocks(), extra={
        "deform": _deform({"axis": {"bdf": _bdf(tmp_path / "b.bdf")}, "junction": -1.0})})
    # a non-trivial flow state
    from test_deform import _set_state

    _set_state(s)
    s.integrator.rhs(0.0, 0)
    w = WingDeformation(s)
    q_inf = 3.0
    nodal = w.node_loads(q_inf)
    F = sum(wd.face_forces(s.gas.R).reshape(-1, 3).sum(0) for wd in surface_data(s).values())
    assert np.allclose(nodal[:, :3].sum(0), 2 * q_inf * w.k**2 * F, rtol=1e-12)
    M = sum(np.cross(wd.xf * w.k, wd.face_forces(s.gas.R)).reshape(-1, 3).sum(0) for wd in surface_data(s).values())
    Mn = np.cross(w.axis.nodes, nodal[:, :3]).sum(0) + nodal[:, 3:].sum(0)
    assert np.allclose(Mn, 2 * q_inf * w.k**2 * M, rtol=1e-10)


def test_aeroelastic_loop_and_cl_driver(tmp_path, monkeypatch, caplog):
    """The coupling loop with a mocked flow solve: C_L = 0.1 beta + 0.02 + 5 tip_w (the loads are
    the real wall loads). Converges to the target C_L and to the beam's fixed point."""
    s = _box_case(tmp_path, _box_blocks(), extra={
        "flow": {"ref_area": 1.0, "lift_axis": "z", "beta": 0.0},
        "deform": _deform({"axis": {"bdf": _bdf(tmp_path / "b.bdf")}}),
        "aeroelastic": {"q_inf": 50.0, "cl_target": 0.3, "coupling_iterations": 40, "inner_iterations": 1,
                        "tolerance": 1e-8, "cl_tolerance": 1e-6}})
    from test_deform import _set_state

    _set_state(s)
    ae = StaticAeroelastic(s)
    monkeypatch.setattr(s, "run_steady", lambda max_iterations=None, write=True: s.integrator.rhs(0.0, 0) or True)

    def coeffs():
        out = np.zeros(12)
        out[3] = 0.1 * s.cfg.flow.beta + 0.02 + 5.0 * ae._tip(ae.u)[0]
        return out

    monkeypatch.setattr(s, "force_coefficients", coeffs)
    assert ae.run()
    assert abs(coeffs()[3] - 0.3) < 1e-6
    f = ae.load_vector()
    assert np.abs(ae.beam.solve(f) - ae.u).max() <= 1e-6 * np.abs(ae.u).max()
    assert np.abs(ae.u).max() > 0
    # the grid is the jig deformed by the converged beam displacement
    expect = ae.wing.blocks(ae.wing.node_dofs(ae.u))
    assert all(np.array_equal(a, b) for a, b in zip(expect, s.parent_blocks))
    names, tab = ae.wing.station_table(ae.u)
    assert tab.shape == (5, 7) and np.isfinite(tab[1:]).all() and np.isnan(tab[0, 4:]).all()  # root: no LE/TE
    # deflections beyond 10 % of the semispan warn about the q_inf units
    assert "outside the linear range" not in caplog.text
    with caplog.at_level("WARNING", logger="wmles_wrap"):
        big = 0.2 * ae.wing.semispan / np.abs(ae.u.reshape(-1, 6)[:, :3]).max()
        ae.check_loads(f, ae.u * big, 0.3)
    assert "outside the linear range" in caplog.text
    hist = np.loadtxt(s.out_dir / "aeroelastic.dat")
    assert hist.shape[1] == 11
    # beam_lift column: the lift of the converged load vector
    lift_dir = s.force_axes()[1]
    assert np.isclose(hist[-1, 10], f.reshape(-1, 6)[:, :3].sum(0) @ lift_dir, rtol=1e-6)
    # restart: the state comes back with the deformed grid and the incidence
    s.write_restart(tmp_path / "r.npz")
    (tmp_path / "re").mkdir()
    s2 = _box_case(tmp_path / "re", _box_blocks(), extra={
        "flow": {"ref_area": 1.0, "lift_axis": "z", "beta": 0.0},
        "deform": _deform({"axis": {"bdf": _bdf(tmp_path / "re" / "b.bdf")}}),
        "aeroelastic": {"q_inf": 50.0}})
    s2.read_restart(tmp_path / "r.npz")
    ae2 = StaticAeroelastic(s2)
    assert np.array_equal(ae2.u, ae.u) and s2.cfg.flow.beta == s.cfg.flow.beta
    assert all(np.array_equal(a, b) for a, b in zip(s2.parent_blocks, s.parent_blocks))


def test_crm_l1_file_blocks_round_trip():
    """CRM L1: the split, scaled, flipped parent blocks map back to the CGNS zones."""
    path = ROOT / "cases" / "crm"
    if not (path / "L1.T.rev01.cgns").exists():
        pytest.skip("CRM L1 grid not present")
    from wmles_wrap.config import config_from_dict
    from wmles_wrap.io.cgns import read_cgns
    from wmles_wrap.solver import Solver

    d = yaml.safe_load((path / "case_l1.yaml").read_text())
    d["rans"]["turbulence"] = "none"
    s = Solver(config_from_dict(d, case_dir=path))
    ref, _, _ = read_cgns(path / "L1.T.rev01.cgns")
    out = file_blocks(s)
    assert len(out) == len(ref)
    for a, b in zip(out, ref):
        assert a.shape == b.shape and np.allclose(a, b, rtol=1e-14, atol=1e-10)
