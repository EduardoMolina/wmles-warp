"""R8: p-k flutter solver (structure/flutter.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.optimize import fsolve

from wmles_wrap.cli import main
from wmles_wrap.config import load_config
from wmles_wrap.structure.flutter import PkSolver, run_flutter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))


def test_frequency_coalescence_closed_form():
    """M = I, no damping, constant G = [[0, a], [-b, 0]]: p^4 + (w1^2 + w2^2) p^2 + w1^2 w2^2 + q^2 a b = 0,
    so the frequencies merge at q = (w2^2 - w1^2) / (2 sqrt(a b)), omega^2 = (w1^2 + w2^2) / 2."""
    a, b, w = 3.0, 0.5, np.array([2.0, 5.0])
    G = np.array([[0.0, a], [-b, 0.0]])
    pk = PkSolver([0.0, 1.0], [G, G], [1.0, 1.0], w, velocity=10.0, k_length=0.5)
    r = pk.solve(15.0, 60)
    qf = (w[1] ** 2 - w[0] ** 2) / (2 * np.sqrt(a * b))
    assert len(r.points) == 1 and r.divergence is None
    assert r.points[0].q == pytest.approx(qf, rel=1e-6) and r.points[0].omega == pytest.approx(np.sqrt(14.5), rel=1e-3)
    s = r.q < qf
    disc = np.sqrt((29.0 / 2) ** 2 - 100.0 - r.q[s] ** 2 * a * b)
    np.testing.assert_allclose(np.sort(r.p.imag[s] ** 2, axis=1), np.stack([14.5 - disc, 14.5 + disc], 1), rtol=1e-9)
    assert np.abs(r.p.real[s]).max() < 1e-9


def test_single_mode_damping_and_divergence():
    """One mode, G = g0 + i k g1: omega^2 and sigma from the quadratic; divergence at q = K / g0."""
    m, w, g0, g1, U, b, z = 2.0, 3.0, 1.5, -0.8, 7.0, 0.5, 0.02
    k = np.array([0.0, 0.2, 0.5, 1.0])
    pk = PkSolver(k, (g0 + 1j * k * g1)[:, None, None], [m], [w], U, b, damping=z)
    r = pk.solve(5.0, 10)
    assert r.divergence == pytest.approx(m * w * w / g0)
    assert not r.points
    for q, p in zip(r.q, r.p[:, 0]):
        G = g0 + 1j * p.imag * b / U * g1
        assert abs(p * p * m + 2 * z * w * m * p + m * w * w - q * G) < 1e-8 * m * w * w
    assert (np.diff(r.p.real[:, 0]) < 0).all()  # g1 < 0 adds damping


def test_flutter_point_satisfies_the_exact_equations(tmp_path):
    """Plunge and pitch (about 40 % chord) of a section with Theodorsen aerodynamics, chord = span = 0.3: the
    p-k flutter point from GAFs at 12 frequencies, through lfd.npz, the flutter: block and the command line,
    against the exact condition det(-w^2 M + K - q G(w)) = 0 with the dimensional lift and moment."""
    from lfd_naca0012 import theodorsen

    ch, U = 0.3, 30.0
    k = np.array([0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5])
    gaf = np.array([theodorsen(x, a=-0.2).T / 2.0 for x in k])  # [k, force i, mode j]: p = 2 q C / (2 q_ref)
    out = tmp_path / "out"
    out.mkdir()
    np.savez(out / "lfd.npz", gaf=gaf, reduced_frequencies=k, k_length=0.5, names=np.array(["plunge", "pitch"]),
             frequency=[np.nan] * 2, mass=[np.nan] * 2, length_mode=[True, False], structure_length=np.nan)
    M, w = np.array([2.0, 0.012]), np.array([30.0, 45.0])
    case = {
        "grid": {"file": "none.p3d"}, "flow": {"mach": 0.2, "reynolds": 1e6, "temperature": 300.0},
        "sgs": {"model": "none"}, "wall_model": {"type": "none"}, "numerics": {"flux": "roe_muscl"},
        "solver": {"mode": "rans"}, "output": {"dir": "out"},
        "modes": [{"type": "plunge", "mass": 2.0, "frequency": 30.0}, {"type": "pitch", "mass": 0.012, "frequency": 45.0}],
        "lfd": {"reduced_frequencies": [0.0]}, "flutter": {"velocity": U, "q_max": 900.0, "length": ch, "points": 90}}
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(case))
    assert main(["flutter", str(path)]) == 0
    r = run_flutter(load_config(path))
    assert len(r.points) == 1 and "# flutter: mode" in (out / "flutter.dat").read_text()
    fp = r.points[0]

    def det(x):
        q, om = x[0] * fp.q, x[1] * fp.omega
        (lh, mh), (la, ma) = theodorsen(om * 0.5 * ch / U, a=-0.2)  # per plunge / chord and per radian
        G = np.array([[lh * ch**2 / ch, la * ch**2], [mh * ch**3 / ch, ma * ch**3]])  # lift, moment over q
        D = np.linalg.det((np.diag(M * (w * w - om * om)) - q * G) / np.sqrt(np.outer(M, M))) / w[0] ** 4
        return [D.real, D.imag]

    x, _, ok, _ = fsolve(det, [1.0, 1.0], full_output=True, xtol=1e-12)
    assert ok == 1
    np.testing.assert_allclose(x, 1.0, atol=2e-3)  # interpolation of the GAFs

    case["modes"][0].pop("mass")
    path.write_text(yaml.safe_dump(case))
    with pytest.raises(ValueError, match="plunge.*mass"):
        run_flutter(load_config(path))
