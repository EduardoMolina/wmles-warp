"""Surface output (y+, C_f vector, C_p, Stanton number), force and moment monitor (lift axis,
moment reference point), forces.dat in steady runs and the default volume fields."""

import numpy as np
import pytest
import pyvista as pv

from wmles_wrap.config import ConfigError, config_from_dict, volume_fields
from wmles_wrap.io.plot3d import write_plot3d
from wmles_wrap.post.surface import modeled_wall_data, stanton, wall_data
from wmles_wrap.solver import Solver
from test_wall_stats import _channel

Z = np.concatenate([[0.0], 0.01 * np.cumsum(1.2 ** np.arange(8))])


def _plate(tmp_path, partitions=2, flow=None, mode="les", rans=None, output=None):
    """Flat wall at z = 0 (kmin, isothermal T_wall = 1), slip elsewhere; 3 x 1 x 8 cells."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    write_plot3d(tmp_path / "w.p3d", [np.stack(np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 0.1, 2), Z,
                                                           indexing="ij"), -1)])
    return Solver(config_from_dict({
        "grid": {"file": "w.p3d"},
        "flow": {"mach": 0.2, "reynolds": 1000.0, "temperature": 300.0, **(flow or {})},
        "gas": {"viscosity": "constant"}, "sgs": {"model": "none"}, "wall_model": {"type": "none"},
        "solver": {"mode": mode}, "rans": rans or {},
        "boundaries": [{"faces": ["kmin"], "type": "wall", "thermal": "isothermal", "T_wall": 1.0},
                       {"faces": ["kmax", "imin", "imax", "jmin", "jmax"], "type": "slip"}],
        "run": {"log_every": 2}, "output": {"dir": str(tmp_path / "out"), **(output or {})},
        "parallel": {"devices": ["cpu"], "partitions": partitions}}, case_dir=tmp_path))


def _shear_field(s):
    """u = 2z - 3z^2, T = 1 + 0.5z - 2z^2 at uniform p = R(1 + 0.1x): order 2 is exact."""
    R = s.gas.R

    def fn(xc):
        x, z = xc[..., 0], xc[..., 2]
        T = 1 + 0.5 * z - 2 * z * z
        p = R * (1 + 0.1 * x)
        return np.stack([p / (R * T), 2 * z - 3 * z * z, 0 * x, 0 * x, p], -1)

    s.set_primitive_field(fn)


def test_wall_heat_flux_yplus_and_stanton(tmp_path):
    s = _plate(tmp_path)
    _shear_field(s)
    g = s.gas
    wd = wall_data(s)[(0, 4)]
    mu = g.mu(1.0)
    assert wd.isothermal and np.allclose(wd.T, 1.0)
    np.testing.assert_allclose(wd.tau[..., 0], 2 * mu, rtol=1e-12)
    np.testing.assert_allclose(wd.q, mu * g.cp / g.prandtl * 0.5, rtol=1e-12)  # k dT/dz(0)
    rho_w = wd.p / g.R  # T_w = 1
    np.testing.assert_allclose(wd.yplus, rho_w * np.sqrt(2 * mu / rho_w) * 0.005 / mu, rtol=1e-12)
    T0 = 1 + 0.2 * 0.2**2  # (gamma - 1) / 2 M^2
    np.testing.assert_allclose(stanton(s, wd), wd.q / (g.cp * (T0 - 1.0)), rtol=1e-12)
    # only the cell layers next to the wall are read: the same with one partition
    s1 = _plate(tmp_path / "one", partitions=1)
    _shear_field(s1)
    w1 = wall_data(s1)[(0, 4)]
    for k in ("p", "T", "tau", "q", "yplus"):
        np.testing.assert_array_equal(getattr(w1, k), getattr(wd, k))


def test_forces_moments_and_lift_axis(tmp_path):
    """Angle of attack as beta in x-z with lift_axis z: lift (-sin b, 0, cos b), drag
    (cos b, 0, sin b), side +y; moments about moment_center over q S L."""
    b = 4.0
    s = _plate(tmp_path, flow={"beta": b, "lift_axis": "z", "ref_area": 0.1, "moment_center": [0.4, 0.0, 0.1],
                               "moment_length": 2.0})
    _shear_field(s)
    wd = wall_data(s)[(0, 4)]
    A = np.linalg.norm(wd.S, axis=-1)
    dF = np.zeros(wd.S.shape)
    dF[..., 0] = wd.tau[..., 0] * A
    dF[..., 2] = -(wd.p - s.gas.R) * A  # S = +z A (into the fluid)
    F = dF.reshape(-1, 3).sum(0)
    r = wd.xf - [0.4, 0.0, 0.1]
    M = np.array([np.sum(r[..., 1] * dF[..., 2] - r[..., 2] * dF[..., 1]),
                  np.sum(r[..., 2] * dF[..., 0] - r[..., 0] * dF[..., 2]),
                  np.sum(r[..., 0] * dF[..., 1] - r[..., 1] * dF[..., 0])])
    c = dict(zip(Solver.FORCE_COLUMNS, s.force_coefficients()))
    np.testing.assert_allclose([c["Fx"], c["Fy"], c["Fz"]], F, rtol=1e-12, atol=1e-16)
    np.testing.assert_allclose([c["Mx"], c["My"], c["Mz"]], M, rtol=1e-12, atol=1e-16)
    a, qa = np.radians(b), 0.5 * 0.1
    assert c["CL"] == pytest.approx((F @ [-np.sin(a), 0, np.cos(a)]) / qa, rel=1e-12)
    assert c["CD"] == pytest.approx((F @ [np.cos(a), 0, np.sin(a)]) / qa, rel=1e-12)
    assert c["CS"] == pytest.approx(F[1] / qa, abs=1e-12)
    np.testing.assert_allclose([c["CMx"], c["CMy"], c["CMz"]], M / (qa * 2.0), rtol=1e-12, atol=1e-14)
    with pytest.raises(ConfigError):
        _plate(tmp_path / "bad", flow={"lift_axis": "x"})


def test_surface_file_and_volume_fields(tmp_path):
    s = _plate(tmp_path)
    _shear_field(s)
    s.write_output()
    vol = pv.read(tmp_path / "out" / "flow_00000000.vtm")
    assert "mut" not in vol[0].cell_data and "rho" in vol[0].cell_data  # LES default
    surf = pv.read(tmp_path / "out" / "surface_00000000.vtm")
    assert surf.keys() == ["block0_kmin"]
    blk = surf["block0_kmin"]
    assert blk.n_cells == 3 and blk.cell_data["cf"].shape == (3, 3)
    assert set(blk.cell_data.keys()) >= {"yplus", "cf", "cp", "ch"}
    wd = wall_data(s)[(0, 4)]
    np.testing.assert_allclose(blk.cell_data["cf"][:, 0], wd.tau[:, 0, 0] / 0.5, rtol=1e-12)
    np.testing.assert_allclose(blk.cell_data["yplus"], wd.yplus[:, 0], rtol=1e-12)
    assert (tmp_path / "out" / "surface.pvd").exists()
    # defaults per mode; an explicit list wins; [] disables the surface file
    cfg = _plate(tmp_path / "r", mode="rans", rans={"turbulence": "sa"}).cfg
    assert volume_fields(cfg)[-1] == "mut"
    assert "mut" not in volume_fields(_plate(tmp_path / "l", mode="rans").cfg)
    s2 = _plate(tmp_path / "e", output={"fields": ["rho"], "surface_fields": []})
    assert volume_fields(s2.cfg) == ["rho"]
    s2.write_output()
    assert not (tmp_path / "e" / "out" / "surface_00000000.vtm").exists()


def test_steady_forces_history_and_rans_output(tmp_path):
    """run_steady logs forces.dat at log_every (and the last iteration); the final output has mut
    in the volume and the surface file."""
    s = _plate(tmp_path, mode="rans", rans={"turbulence": "sa", "max_iterations": 5, "tolerance": 1e-30},
               flow={"ref_area": 0.1})
    s.run_steady()
    rows = np.loadtxt(tmp_path / "out" / "forces.dat")
    assert list(rows[:, 0]) == [1, 2, 4, 5] and rows.shape[1] == 2 + len(Solver.FORCE_COLUMNS)
    assert np.isfinite(rows).all()
    np.testing.assert_allclose(rows[-1, 2:], s.force_coefficients(), rtol=1e-9)  # %.10e
    assert "mut" in pv.read(tmp_path / "out" / "flow_00000005.vtm")[0].cell_data
    assert (tmp_path / "out" / "surface_00000005.vtm").exists()


def test_modeled_wall_surface(tmp_path):
    """Wall-modeled faces: C_f from the modeled tau_w, y+ with the first-cell distance."""
    s = _channel(tmp_path)
    s.advance(nsteps=2)
    walls = modeled_wall_data(s)
    assert sorted(walls) == [(0, 2), (0, 3)] and not wall_data(s)  # not treated as resolved walls
    subs = {b.id: b for b in s.subs}
    for sid, d in s.integrator.data.items():
        for (ax, side), f in d.wm.items():
            wd = walls[(0, 2 * ax + side)]
            sl = s._wall_slices(subs[sid], ax)
            np.testing.assert_allclose(wd.tau[sl], f.tw.numpy(), rtol=1e-12)
    wd = walls[(0, 2)]
    assert wd.modeled and np.all(wd.yplus > 0)
    s.write_output()
    surf = pv.read(tmp_path / "out" / "surface_00000002.vtm")
    assert surf.keys() == ["block0_jmin", "block0_jmax"] and "ch" not in surf["block0_jmin"].cell_data
