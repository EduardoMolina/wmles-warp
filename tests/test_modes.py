"""R8: motion modes (structure/modes.py) and the motion: block (forced harmonic motion)."""

import numpy as np
import pytest

from test_aeroelastic import _bdf, _deform
from test_deform import _box_blocks, _box_case, _set_state
from wmles_wrap.aeroelastic import StaticAeroelastic
from wmles_wrap.config import ConfigError
from wmles_wrap.grid.deform import face_nodes
from wmles_wrap.structure.modes import build_modes, generalized_forces, wall_forces


def _massive_bdf(path, n=5):
    """The test beam with a lumped mass and inertia at every node."""
    name = _bdf(path, n)
    add = [f"CONM2,{500 + i},{i + 1},,0.2,0.0,0.0,0.0\n,0.01,0.0,0.01,0.0,0.0,0.01" for i in range(n)]
    path.write_text(path.read_text().replace("SPC,1,1,123456", "\n".join(add) + "\nSPC,1,1,123456"))
    return name


def test_rigid_modes(tmp_path):
    """Plunge and pitch displace the walls as rigid bodies, leave the far field in place, and the
    generalized forces are the lift and the moment about the pitch axis."""
    s = _box_case(tmp_path, _box_blocks(), extra={
        "flow": {"ref_area": 1.0, "moment_center": [0.7, 0.1, 0.4]},
        "modes": [{"type": "plunge"}, {"type": "pitch"},
                  {"type": "pitch", "name": "roll", "axis": [2, 0, 0], "center": [0, 0, 0.5]}]})
    modes = build_modes(s)
    assert [m.name for m in modes] == ["plunge", "pitch", "roll"] and [m.length for m in modes] == [True, False, False]
    for b, f in modes[0].faces:
        P = face_nodes(s.parent_blocks[b], f)
        np.testing.assert_array_equal(face_nodes(modes[0].dx[b], f), np.broadcast_to([0.0, 1.0, 0.0], P.shape))
        np.testing.assert_allclose(face_nodes(modes[1].dx[b], f), np.cross([0, 0, -1.0], P - [0.7, 0.1, 0.4]), atol=1e-14)
        np.testing.assert_allclose(face_nodes(modes[2].dx[b], f), np.cross([1.0, 0, 0], P - [0, 0, 0.5]), atol=1e-14)
    still = sum(np.sum(np.all(d == 0.0, axis=-1)) for d in modes[0].dx)
    assert still > 0
    _set_state(s)
    s.integrator.rhs(0.0, 0)
    Q = generalized_forces(modes, wall_forces(s))
    c = s.force_coefficients()
    np.testing.assert_allclose(Q[:2], [c[1], -c[8]], rtol=1e-10)
    assert [m.name for m in build_modes(s, ["roll"])] == ["roll"]
    with pytest.raises(ValueError, match="unknown mode"):
        build_modes(s, ["yaw"])


def test_beam_modes_about_the_aeroelastic_shape(tmp_path):
    """x_hat of a beam mode = derivative of the deformed grid with respect to the modal coordinate, on the
    jig and on a statically deformed shape; frequencies and unit generalized masses of the beam."""
    s = _box_case(tmp_path, _box_blocks(), extra={
        "flow": {"ref_area": 1.0}, "deform": _deform({"axis": {"bdf": _massive_bdf(tmp_path / "b.bdf"), "scale": 2.0}}),
        "aeroelastic": {"q_inf": 50.0}, "modes": [{"type": "beam", "count": 3}]})
    ae = StaticAeroelastic(s)
    ae.u = 0.01 * np.sin(np.arange(ae.beam.n))
    ae.u[ae.beam.dofs(ae.wing.gids[0])] = 0.0
    s.update_grid(ae.wing.blocks(ae.wing.node_dofs(ae.u)))
    modes = build_modes(s)
    hz, shapes = ae.beam.modes(3)
    assert [m.name for m in modes] == ["beam1", "beam2", "beam3"]
    np.testing.assert_allclose([m.frequency for m in modes], 2 * np.pi * hz)
    for i, m in enumerate(modes):
        assert m.mass == 1.0
        eps = 1e-3 / np.abs(shapes[:, i]).max()
        new = ae.wing.blocks(ae.wing.node_dofs(ae.u + eps * shapes[:, i]))
        for x, y, d in zip(s.parent_blocks, new, m.dx):
            np.testing.assert_allclose((y - x) / eps, d, atol=1e-9 * np.abs(d).max() + 1e-12 / eps)
        assert max(np.abs(d).max() for d in m.dx) > 0
    # units: 2 q_inf k^3 x (nondimensional generalized force) = mode shape . beam load vector (up to the face
    # quadrature: 2e-2 here, second order in the cell size)
    states = s.parent_states()
    for U, x in zip(states, s.parent_blocks):
        zc = 0.5 * (x[:-1, :-1, :-1, 2] + x[1:, 1:, 1:, 2])
        U[..., 4] *= 1.0 + 0.3 * np.tanh(zc)
    s.load_parent_states(states)
    Q = 2.0 * 50.0 * ae.wing.k**3 * generalized_forces(modes, wall_forces(s))
    want = shapes.T @ ae.load_vector()
    assert ae.wing.k == 2.0 and np.abs(want).max() > 0
    np.testing.assert_allclose(Q, want, atol=0.02 * np.abs(want).max())


CASE = {"modes": [{"type": "plunge"}, {"type": "pitch", "center": [1.0, 0.0, 0.5]}],
        "solver": {"mode": "urans"}, "numerics": {"flux": "roe_muscl"},
        "motion": {"mode": "pitch", "amplitude": 0.01, "reduced_frequency": 1.5, "ramp": 0.1},
        "run": {"dt": 0.05, "steps": 4, "restart_every": 2, "log_every": 1}}


def test_forced_motion_run_and_restart(tmp_path):
    (tmp_path / "re").mkdir()
    a = _box_case(tmp_path, _box_blocks(), extra={**CASE, "output": {"dir": "out"}})
    x0 = [x.copy() for x in a.parent_blocks]
    a.run()
    h = a.harmonic
    assert h.omega == 3.0
    q = h.coordinate(a.time)
    assert q != 0 and all(np.allclose(x, y + q * d, rtol=0, atol=1e-15)
                          for x, y, d in zip(a.parent_blocks, x0, h.mode.dx))
    tab = np.loadtxt(a.out_dir / "motion.dat")
    assert tab.shape == (4, 5) and np.allclose(tab[:, 1], 0.05 * np.arange(1, 5)) and np.isclose(tab[-1, 2], q)
    b = _box_case(tmp_path / "re", _box_blocks(), extra={**CASE, "output": {"dir": "out"}})
    b.read_restart(a.out_dir / "restart_00000002.npz")
    b.run()
    assert all(np.array_equal(x, y) for x, y in zip(a.parent_states(), b.parent_states()))
    np.testing.assert_array_equal(np.loadtxt(b.out_dir / "motion.dat"), tab[2:])


@pytest.mark.parametrize("change,msg", [
    ({"solver": {"mode": "rans"}}, "urans"), ({"modes": []}, "needs modes"),
    ({"numerics": {"flux": "keep_pe"}}, "roe_muscl"), ({"numerics": {"flux": "roe_muscl", "precision": "float32"}}, "float64"),
    ({"rans": {"turbulence": "sa-rc"}}, "SA-RC"), ({"modes": [{"type": "plunge"}, {"type": "plunge"}]}, "duplicate"),
    ({"modes": [{"type": "beam"}]}, "deform.axis.bdf")])
def test_motion_validation(tmp_path, change, msg):
    with pytest.raises(ConfigError, match=msg):
        _box_case(tmp_path, _box_blocks(), extra={**CASE, **change})
