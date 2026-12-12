"""R8: the lfd: driver (harmonic.py): GAF files, resuming, modes, validation."""

import copy

import numpy as np
import pytest

from test_lfd import _case
from test_modes import _massive_bdf
from wmles_wrap.config import AeroelasticCfg, ConfigError, DeformAxisCfg, DeformCfg, ModeCfg
from wmles_wrap.harmonic import LfdAnalysis
from wmles_wrap.numerics.lfd import LfdSolver
from wmles_wrap.solver import Solver

LFD = {"reduced_frequencies": [0.0, 0.25, 0.5], "k_length": 0.5, "tolerance": 1e-7}


def test_driver_files_and_resume(tmp_path, monkeypatch):
    a = _case(tmp_path / "a", lfd=LFD)
    a.run()
    tab = np.loadtxt(a.out_dir / "gafs.dat")
    assert tab.shape == (6, 2 + 4)
    np.testing.assert_array_equal(tab[:, :2], [[n, j] for n in (1, 2, 3) for j in (1, 2)])  # modes innermost
    z = np.load(a.out_dir / "lfd.npz")
    assert z["gaf"].shape == (3, 2, 2) and list(z["names"]) == ["plunge", "pitch"] and list(z["length_mode"]) == [1, 0]
    np.testing.assert_allclose(z["omega"], [0.0, 0.5, 1.0])
    for n, j, *v in tab:
        np.testing.assert_allclose(z["gaf"][int(n) - 1, :, int(j) - 1], np.array(v[0::2]) + 1j * np.array(v[1::2]), rtol=1e-12)
    assert np.abs(z["gaf"][0].imag).max() == 0.0 and np.abs(z["gaf"][1].imag).min() > 0.0
    assert (z["drop"] <= 1e-7).all() and (a.out_dir / "lfd_surface_pitch.pvd").exists()

    # interrupted: the last line is cut and two solutions are missing; only those are computed again
    text = (a.out_dir / "gafs.dat").read_text().splitlines(keepends=True)
    (a.out_dir / "gafs.dat").write_text("".join(text[:-2]) + text[-2][:40])
    calls = []
    solve = LfdSolver.solve
    monkeypatch.setattr(LfdSolver, "solve", lambda self, rhs, s, **k: calls.append((rhs.name, s)) or solve(self, rhs, s, **k))
    gaf = LfdAnalysis(a).run()
    assert calls == [("plunge", 1.0j), ("pitch", 1.0j)]
    np.testing.assert_allclose(gaf, z["gaf"], rtol=1e-5)
    assert (np.load(a.out_dir / "lfd.npz")["vectors"] > 0).all()  # with those of the earlier run
    # another steady state or frequency list is refused
    a.cfg.lfd.reduced_frequencies = [0.0, 0.3]
    with pytest.raises(ValueError, match="another case"):
        LfdAnalysis(a).run()


def test_selected_modes_from_a_restart_file(tmp_path):
    a = _case(tmp_path / "a", lfd={**LFD, "reduced_frequencies": [0.5]})
    a.run()
    b = _case(tmp_path / "b", lfd={**LFD, "reduced_frequencies": [0.5], "modes": ["pitch"], "steady": False})
    b.read_restart(a.out_dir / "restart_final.npz")
    b.run()
    ga, gb = (np.load(s.out_dir / "lfd.npz")["gaf"] for s in (a, b))
    assert np.isnan(gb[0, :, 0]).all()
    np.testing.assert_allclose(gb[0, :, 1], ga[0, :, 1], rtol=1e-5)
    with pytest.raises(ValueError, match="unknown"):
        LfdAnalysis(_case(tmp_path / "c", lfd={**LFD, "modes": ["roll"]}))


def test_beam_modes_about_the_aeroelastic_restart(tmp_path):
    """Static aeroelastic state -> restart -> LFD of the beam modes about the deformed shape."""
    base = _case(tmp_path / "a", lfd={**LFD, "reduced_frequencies": [0.4], "tolerance": 1e-6})
    cfg = copy.deepcopy(base.cfg)
    cfg.deform = DeformCfg(axis=DeformAxisCfg(bdf=_massive_bdf(tmp_path / "a" / "b.bdf")), span_axis="x", up_axis="y", junction=-1.0)
    cfg.aeroelastic = AeroelasticCfg(q_inf=2.0, coupling_iterations=3, inner_iterations=20)
    cfg.modes = [ModeCfg("beam", count=2)]
    s = Solver(cfg)
    s.run()
    gaf = np.load(s.out_dir / "lfd.npz")
    assert list(gaf["names"]) == ["beam1", "beam2"] and (gaf["mass"] == 1.0).all() and gaf["structure_length"] == 1.0
    cfg2 = copy.deepcopy(cfg)
    cfg2.lfd.steady, cfg2.output.dir = False, str(tmp_path / "b")
    t = Solver(cfg2)
    t.read_restart(s.out_dir / "restart_final.npz")
    t.run()
    assert all(np.array_equal(x, y) for x, y in zip(s.parent_blocks, t.parent_blocks))
    np.testing.assert_allclose(np.load(t.out_dir / "lfd.npz")["gaf"], gaf["gaf"], rtol=1e-4)


@pytest.mark.parametrize("lfd,rans,msg", [
    ({"reduced_frequencies": []}, {}, "reduced_frequencies"), ({"reduced_frequencies": [-0.1]}, {}, "reduced_frequencies"),
    ({"preconditioner": "multigrid"}, {}, "multigrid.levels"), ({"difference": "complex"}, {}, "lfd.difference"),
    ({"tolerance": 2.0}, {}, "tolerance"), ({}, {"turbulence": "sa-rc"}, "SA-RC")])
def test_validation(tmp_path, lfd, rans, msg):
    with pytest.raises(ConfigError, match=msg):
        _case(tmp_path, lfd={**LFD, **lfd}, rans=rans)
