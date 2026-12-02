"""R8 beam solver: NASTRAN bulk data reader and the 12x12 frame element (structure/)."""

from pathlib import Path

import numpy as np
import pytest

from wmles_wrap.structure.bdf import nastran_value, read_bdf, read_model
from wmles_wrap.structure.beam import BeamModel, rigid_link

CRM = Path(__file__).resolve().parents[1] / "cases" / "crm" / "equivalent_beam.bdf"


def _card(name, *fields) -> str:
    """Free-field card with full precision (continuations every 8 data fields)."""
    vals = ["" if f is None else (repr(float(f)) if isinstance(f, (float, np.floating)) else str(f))
            for f in fields]
    lines = []
    for k in range(0, max(len(vals), 1), 8):
        lines.append(",".join([name if k == 0 else "+"] + vals[k:k + 8]))
    return "\n".join(lines)


def _write(tmp_path, bulk: list[str], case="SPC = 1\nLOAD = 1") -> Path:
    p = tmp_path / "m.bdf"
    p.write_text("SOL 101\nCEND\n" + case + "\nBEGIN BULK\n" + "\n".join(bulk) + "\nENDDATA\n")
    return p


def _cantilever(tmp_path, axis, n_el=1, L=2.0, EA=3.0e3, EI1=50.0, EI2=80.0, GJ=20.0, v=(0.0, 0.0, 1.0),
                loads=(), masses=(), shear=False, wtmass=None):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    bulk = [_card("MAT1", 1, 1.0, 1.0)]
    bulk.append(_card("PBEAM", 1, 1, float(EA), float(EI1), float(EI2), None, float(GJ)))
    for i in range(n_el + 1):
        x = axis * L * i / n_el + np.array([0.3, -0.2, 0.1])
        bulk.append(_card("GRID", i + 1, None, *(float(c) for c in x)))
    for i in range(n_el):
        bulk.append(_card("CBEAM", i + 1, 1, i + 1, i + 2, *(float(c) for c in v)))
    bulk.append(_card("SPC", 1, 1, 123456))
    for name, g, vec in loads:
        mag = float(np.linalg.norm(vec))
        bulk.append(_card(name, 1, g, None, mag, *(float(c) for c in np.asarray(vec) / mag)))
    for k, (g, m) in enumerate(masses):
        bulk.append(_card("CONM2", 100 + k, g, None, float(m)))
    if wtmass is not None:
        bulk.append(_card("PARAM", "WTMASS", float(wtmass)))
    return BeamModel(read_model(_write(tmp_path, bulk)), shear=shear), axis


def test_nastran_numbers():
    assert nastran_value("5.8193-1") == pytest.approx(0.58193)
    assert nastran_value("-1.+3") == pytest.approx(-1000.0)
    assert nastran_value(".5-2") == pytest.approx(0.005)
    assert nastran_value("1.D3") == pytest.approx(1000.0)
    assert nastran_value("3.7371e8") == pytest.approx(3.7371e8)
    assert nastran_value("  12 ") == 12 and isinstance(nastran_value("12"), int)
    assert nastran_value("") is None
    assert nastran_value("thru") == "THRU"


def test_field_formats(tmp_path):
    p = tmp_path / "f.bdf"
    p.write_text("BEGIN BULK\n"
                 "GRID,1,,1.0,2.0,3.0\n"
                 + "GRID*".ljust(8) + "2".rjust(16) + "".rjust(16) + "4.0".rjust(16) + "5.0".rjust(16) + "\n"
                 + "*".ljust(8) + "6.0".rjust(16) + "\n"
                 "GRID    3               7.      8.      9.     \n"
                 "ENDDATA\n")
    m = read_model(p)
    assert np.allclose(m.grids[1], [1, 2, 3]) and np.allclose(m.grids[2], [4, 5, 6])
    assert np.allclose(m.grids[3], [7, 8, 9])
    with pytest.raises(ValueError, match="unsupported"):
        p.write_text("BEGIN BULK\nCBAR    1\nENDDATA\n")
        read_bdf(p)


@pytest.mark.parametrize("shear", [False, True])
def test_cantilever_closed_form(tmp_path, shear):
    L, EA, EI1, EI2, GJ, P = 2.0, 3.0e3, 50.0, 80.0, 20.0, 1.5
    axis = np.array([1.0, 2.0, 0.5])
    b, ex = _cantilever(tmp_path, axis, n_el=3, L=L, EA=EA, EI1=EI1, EI2=EI2, GJ=GJ, shear=shear,
                        loads=[("FORCE", 4, [0.0, 0.0, P])])
    R = b.elements[0].R
    ey, ez = R[1], R[2]
    F = np.array([0.0, 0.0, P])
    u = b.grid_displacements(b.solve(b.load_vector()))[4]
    # components of the tip load in the element frame; A = EA here because E = G = 1
    Fx, Fy, Fz = R @ F
    kGA = EA
    dy = Fy * L**3 / (3 * EI1) + (Fy * L / kGA if shear else 0.0)
    dz = Fz * L**3 / (3 * EI2) + (Fz * L / kGA if shear else 0.0)
    dx = Fx * L / EA
    assert np.allclose(R @ u[:3], [dx, dy, dz], rtol=1e-10, atol=1e-12)
    # end rotations: plane 1 rz = Fy L^2 / 2EI1, plane 2 ry = -Fz L^2 / 2EI2
    assert np.allclose(R @ u[3:], [0.0, -Fz * L**2 / (2 * EI2), Fy * L**2 / (2 * EI1)], rtol=1e-10, atol=1e-12)


def test_cantilever_moment_and_torque(tmp_path):
    L, EI1, GJ = 2.0, 50.0, 20.0
    b, ex = _cantilever(tmp_path, [0.0, 1.0, 0.0], n_el=2, L=L, EI1=EI1, GJ=GJ,
                        loads=[("MOMENT", 3, [0.7, 0.0, 0.0]), ("MOMENT", 3, [0.0, 0.4, 0.0])])
    u = b.grid_displacements(b.solve(b.load_vector()))[3]
    R = b.elements[0].R  # x = +y, plane-1 y_elem = +z (v), z_elem = x x y = -x
    Mloc = R @ np.array([0.7, 0.4, 0.0])
    assert np.isclose((R @ u[3:])[0], Mloc[0] * L / GJ)  # torsion
    # moment about z_elem bends plane 1: rz = M L / EI1, v = M L^2 / 2EI1
    assert np.isclose((R @ u[3:])[2], Mloc[2] * L / EI1)
    assert np.isclose((R @ u[:3])[1], Mloc[2] * L**2 / (2 * EI1))


def test_rigid_body_null_space():
    """K annihilates rigid motions of all grids (offsets, element frames, RBE2 off)."""
    b = BeamModel(read_model(CRM))
    rng = np.random.default_rng(0)
    for _ in range(3):
        t, w = rng.normal(size=3), rng.normal(size=3)
        u = np.concatenate([np.concatenate([t + np.cross(w, x), w]) for x in b.x])
        assert np.abs(b.K @ u).max() < 1e-7 * np.abs(b.K).max() * np.abs(u).max()


def test_rotation_invariance(tmp_path):
    """Rotating the whole model (grids, orientation, offsets, loads) rotates the response."""
    base = read_model(CRM)
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rot = read_model(CRM)
    for g in rot.grids:
        rot.grids[g] = Q @ rot.grids[g]
    for e in rot.beams:
        e.v, e.wa, e.wb = Q @ e.v, Q @ e.wa, Q @ e.wb
    for m in rot.masses:
        m.offset, m.inertia = Q @ m.offset, Q @ m.inertia @ Q.T
    for pl in rot.loads[1]:
        pl.vec = Q @ pl.vec
    b0, b1 = BeamModel(base), BeamModel(rot)
    u0 = b0.grid_displacements(b0.solve(b0.load_vector()))
    u1 = b1.grid_displacements(b1.solve(b1.load_vector()))
    for g in u0:
        assert np.allclose(Q @ u0[g][:3], u1[g][:3], atol=1e-12)
        assert np.allclose(Q @ u0[g][3:], u1[g][3:], atol=1e-12)
    f0, _ = b0.modes(6)
    f1, _ = b1.modes(6)
    assert np.allclose(f0, f1, rtol=1e-10)


def test_offset_equals_rigid_link(tmp_path):
    """A CBEAM with offsets equals a CBEAM between extra grids tied to the grids by RBE2."""
    wa, wb = (0.1, -0.2, 0.05), (-0.15, 0.1, -0.03)
    common = [_card("MAT1", 1, 1.0, 1.0), _card("PBEAM", 1, 1, 3.0e3, 50.0, 80.0, None, 20.0),
              _card("GRID", 1, None, 0.0, 0.0, 0.0), _card("GRID", 2, None, 0.3, 2.0, 0.2),
              _card("SPC", 1, 1, 123456), _card("FORCE", 1, 2, None, 1.0, 0.3, -0.2, 1.0),
              _card("MOMENT", 1, 2, None, 0.5, 1.0, 0.0, 0.0)]
    a = common + [_card("CBEAM", 1, 1, 1, 2, 0.0, 0.0, 1.0, None, None, None, *wa, *wb)]
    pa = tmp_path / "a"
    pa.mkdir()
    ba = BeamModel(read_model(_write(pa, a)))
    b = common + [_card("GRID", 11, None, *wa), _card("GRID", 12, None, *(np.array([0.3, 2.0, 0.2]) + wb)),
                  _card("CBEAM", 1, 1, 11, 12, 0.0, 0.0, 1.0),
                  _card("RBE2", 101, 1, 123456, 11), _card("RBE2", 102, 2, 123456, 12)]
    pb = tmp_path / "b"
    pb.mkdir()
    bb = BeamModel(read_model(_write(pb, b)))
    ua = ba.grid_displacements(ba.solve(ba.load_vector()))[2]
    ub = bb.grid_displacements(bb.solve(bb.load_vector()))
    assert np.allclose(ua, ub[2], rtol=1e-11, atol=1e-14)
    assert np.allclose(ub[12], rigid_link(np.array(wb)) @ ub[2])


def test_tip_mass_frequency(tmp_path):
    """Massless cantilever with a tip point mass (massless rotations): f = sqrt(3EI/mL^3)/2pi."""
    L, EI1, EI2, m, wt = 2.0, 50.0, 80.0, 0.3, 0.5
    b, _ = _cantilever(tmp_path, [1.0, 0.0, 0.0], n_el=4, L=L, EI1=EI1, EI2=EI2,
                       masses=[(5, m)], wtmass=wt)
    f, X = b.modes(3)
    ref = sorted([np.sqrt(3 * EI1 / (wt * m * L**3)), np.sqrt(3 * EI2 / (wt * m * L**3)),
                  np.sqrt(3.0e3 / (wt * m * L))])
    assert np.allclose(f, np.array(ref) / (2 * np.pi), rtol=1e-10)
    Mx = b.M
    assert np.allclose(X.T @ Mx @ X, np.eye(3), atol=1e-10)  # mass normalized


def test_conm2_rigid_body_mass(tmp_path):
    m, r = 2.5, np.array([0.3, -0.4, 0.2])
    I11, I21, I22, I31, I32, I33 = 1.0, 0.1, 2.0, -0.2, 0.05, 3.0
    xg = np.array([1.0, 2.0, 0.5])
    bulk = [_card("MAT1", 1, 1.0, 1.0), _card("PBEAM", 1, 1, 1.0, 1.0, 1.0, None, 1.0),
            _card("GRID", 1, None, *xg), _card("GRID", 2, None, 1.0, 3.0, 0.5),
            _card("CBEAM", 1, 1, 1, 2, 0.0, 0.0, 1.0), _card("SPC", 1, 1, 123456),
            _card("CONM2", 7, 2, None, m, *r, None, I11, I21, I22, I31, I32, I33)]
    b = BeamModel(read_model(_write(tmp_path, bulk, case="SPC = 1")))
    M0 = b.rigid_body_mass()
    c = np.array([1.0, 3.0, 0.5]) + r
    Icg = np.array([[I11, -I21, -I31], [-I21, I22, -I32], [-I31, -I32, I33]])
    I0 = Icg + m * (c @ c * np.eye(3) - np.outer(c, c))
    assert np.isclose(M0[0, 0], m)
    # coupling block: m [c]x^T, so the CG comes back as M0[1,5] / m = cx, -M0[0,5] / m = cy, M0[0,4]/m = cz
    assert np.allclose([M0[1, 5] / m, -M0[0, 5] / m, M0[0, 4] / m], c)
    assert np.allclose(M0[3:, 3:], I0)


def test_crm_deck_equilibrium():
    """CRM equivalent beam (DPW-8/AEPW-4): reactions balance the unit tip load."""
    b = BeamModel(read_model(CRM))
    f = b.load_vector()
    u = b.solve(f)
    r = b.spc_forces(u, f)[1]
    x17, x1 = b.x[b.pos[17]], b.x[b.pos[1]]
    assert np.allclose(r[:3], [0.0, 0.0, -1.0], atol=1e-9)
    assert np.allclose(r[3:], -np.cross(x17 - x1, [0.0, 0.0, 1.0]), atol=1e-8)
    d = b.grid_displacements(u)
    assert d[17][2] > 0.0
    # LE/TE grids follow the beam grid rigidly
    for s in range(2, 18):
        for dep in (100 + s, 200 + s):
            assert np.allclose(d[dep], rigid_link(b.x[b.pos[dep]] - b.x[b.pos[s]]) @ d[s])


def _f06_text(b, u, freq, shapes, M0) -> str:
    """An .f06 excerpt in the MSC layout (carriage-control column, page headers)."""
    row = lambda g, v: f"{g:14d}      G   " + "".join(f"{x:15.6E}" for x in v)  # noqa: E731
    hdr = "      POINT ID.   TYPE          T1             T2             T3             R1             R2             R3"
    out = ["1    MSC.NASTRAN JOB                                                    DECEMBER   2, 2026  PAGE     5",
           "0                                                                                                SUBCASE 1",
           " ", "                                             D I S P L A C E M E N T   V E C T O R", " ", hdr]
    out += [row(g, u[6 * i:6 * i + 6]) for g, i in b.pos.items()]
    out += ["1    MSC.NASTRAN JOB                                                                     PAGE     6",
            "                                              R E A L   E I G E N V A L U E S",
            "   MODE    EXTRACTION      EIGENVALUE            RADIANS             CYCLES            GENERALIZED         GENERALIZED",
            "    NO.       ORDER                                                                       MASS              STIFFNESS"]
    for k, f in enumerate(freq, 1):
        w = 2 * np.pi * f
        out.append(f"{k:9d}{k:10d}        {w * w:13.6E}       {w:13.6E}       {f:13.6E}       {1.0:13.6E}       {w * w:13.6E}")
    for k in range(len(freq)):
        w = 2 * np.pi * freq[k]
        out += [f"      EIGENVALUE = {w * w:13.6E}",
                f"          CYCLES = {freq[k]:13.6E}         R E A L   E I G E N V E C T O R   N O .{k + 1:11d}",
                " ", hdr]
        out += [row(g, shapes[6 * i:6 * i + 6, k]) for g, i in b.pos.items()]
    out += ["                           O U T P U T   F R O M   G R I D   P O I N T   W E I G H T   G E N E R A T O R",
            "0                                                     REFERENCE POINT =        0",
            "                                                                M O"]
    out += ["                      *" + "".join(f" {x:13.6E}" for x in r) + " *" for r in M0]
    return "\n".join(out) + "\n"


def test_f06_reader(tmp_path):
    from wmles_wrap.structure.nastran import mac, read_f06

    b = BeamModel(read_model(CRM))
    u = b.solve(b.load_vector())
    freq, shapes = b.modes(4)
    M0 = b.rigid_body_mass()
    p = tmp_path / "x.f06"
    p.write_text(_f06_text(b, u, freq, shapes, M0))
    f = read_f06(p)
    assert set(f.displacements) == set(b.gids)
    assert np.allclose(f.displacements[17], u[6 * b.pos[17]:6 * b.pos[17] + 6], rtol=1e-6)
    assert np.allclose(f.frequencies(), freq, rtol=1e-6)
    assert sorted(f.eigenvectors) == [1, 2, 3, 4]
    k = 2
    a = np.concatenate([f.eigenvectors[k][g] for g in b.gids])
    assert mac(a, shapes[:, k - 1]) > 1 - 1e-10
    assert np.allclose(f.mo, M0, rtol=1e-6)
