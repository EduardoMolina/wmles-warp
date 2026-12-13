"""OVERFLOW grid-system inputs (io/overflow.py): run.0.inp namelists -> BC patches, MIXSUR
(fomoco) input, Pegasus-5 XINTOUT and DCF X-ray files, and grid.in (Plot3D with IBLANK) loaded
with grid.overflow. The files are written here in the layouts of the NASA Ames DPW-8 grid system
(cases/crm/ames_jigwb/README.md); the test on the real L1 files is skipped when they are missing."""

from pathlib import Path

import numpy as np
import pytest

from wmles_wrap.config import ConfigError, config_from_dict
from wmles_wrap.io.overflow import (
    OverflowInputError,
    parse_namelists,
    read_fomoco,
    read_overflow_inp,
    read_xintout,
    read_xrays,
)
from wmles_wrap.grid.overset import holes_from_iblank
from wmles_wrap.io.plot3d import read_plot3d, read_plot3d_iblank
from wmles_wrap.solver import load_grid

AMES = Path(__file__).resolve().parents[1] / "cases" / "crm" / "ames_jigwb" / "L1"


def _record(fh, arr):
    data = np.ascontiguousarray(arr).tobytes()
    m = np.array([len(data)], "<i4").tobytes()
    fh.write(m + data + m)


def _write_grid_in(path, blocks, iblanks=None):
    """Multi-grid Plot3D, Fortran unformatted, float64 x, y, z + int32 IBLANK (as OVERFLOW's grid.in)."""
    with open(path, "wb") as fh:
        _record(fh, np.array([len(blocks)], "<i4"))
        _record(fh, np.array([b.shape[:3] for b in blocks], "<i4").ravel())
        for n, b in enumerate(blocks):
            xyz = np.ascontiguousarray(b.transpose(3, 2, 1, 0)).astype("<f8").tobytes()
            ib = np.ones(b.shape[:3], "<i4") if iblanks is None else np.asarray(iblanks[n], "<i4")
            ib = np.ascontiguousarray(ib.transpose(2, 1, 0)).tobytes()
            data = xyz + ib
            m = np.array([len(data)], "<i4").tobytes()
            fh.write(m + data + m)


def _box(n, origin=(0.0, 0.0, 0.0)):
    ax = [np.linspace(o, o + 1.0, k) for o, k in zip(origin, n)]
    return np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1)


RUN_INP = """\
$GLOBAL
    RESTRT = .F., NSTEPS =    10,  FMGCYC = 2*100,
    $END
$FLOINP
    FSMACH = 0.85, ALPHA = 0.0, REY = 18129.08D0, TINF = 508.0,
    $END
$GBRICK
   OBGRIDS = .T., DS = 8.14387, DFAR = 120000.0, I_YMIN = 1,
   $END
$XRINFO
   IDXRAY = 1, IGXBEG = -1, IGXEND = -1, XDELTA =    33.0,  ! the off-body grids
   $END
$GRDNAM
    NAME = 'G-1',
    $END
$BCINP
    IBTYP =  5,
    IBDIR =  3,
    JBCS  =  1,
    JBCE  = -1,
    KBCS  =  1,
    KBCE  = -1,
    LBCS  =  1,
    LBCE  =  1,
    $END
$GRDNAM
    NAME = 'G-2',
    $END
$NITERS $END
$BCINP
    IBTYP =  5,  1,
    IBDIR =  3,  2,
    JBCS  =  1,  1,
    JBCE  = -1, -1,
    KBCS  =  1,  1,
    KBCE  = -1,  1,
    LBCS  =  1,  1,
    LBCE  =  1, -1,
    $END
$GRDNAM
    NAME = 'Off-Body',
    $END
$BCINP $END
"""


def test_parse_namelists():
    g = dict(parse_namelists(RUN_INP))
    assert g["GLOBAL"] == {"RESTRT": False, "NSTEPS": 10, "FMGCYC": [100, 100]}
    assert g["FLOINP"]["REY"] == pytest.approx(18129.08)
    assert g["XRINFO"] == {"IDXRAY": 1, "IGXBEG": -1, "IGXEND": -1, "XDELTA": 33.0}
    assert g["BCINP"] == {}  # the last (empty) group


def test_run_inp_patches(tmp_path):
    (tmp_path / "run.0.inp").write_text(RUN_INP)
    dims = [(4, 3, 5), (6, 4, 5)]
    inp = read_overflow_inp(tmp_path / "run.0.inp", dims)
    assert inp.names == ["G-1", "G-2"]
    assert inp.offbody and inp.globals["GBRICK"]["DS"] == pytest.approx(8.14387)
    assert inp.xrays[0]["XDELTA"] == 33.0
    got = sorted((p.block, p.face, p.lo, p.hi, p.names) for p in inp.patches)
    assert got == [
        (0, 4, (0, 0, 0), (3, 2, 0), ("ibtyp5",)),  # L = 1: kmin, the whole face
        (1, 2, (0, 0, 0), (5, 0, 4), ("ibtyp1",)),  # IBDIR 2 at K = 1: jmin
        (1, 4, (0, 0, 0), (5, 3, 0), ("ibtyp5",)),
    ]
    with pytest.raises(OverflowInputError, match="GRDNAM"):
        read_overflow_inp(tmp_path / "run.0.inp", dims * 2)
    bad = RUN_INP.replace("LBCE  =  1,\n    $END\n$GRDNAM\n    NAME = 'G-2'", "LBCE  =  2,\n    $END\n$GRDNAM\n    NAME = 'G-2'")
    (tmp_path / "bad.inp").write_text(bad)
    with pytest.raises(OverflowInputError, match="not on the boundary plane"):
        read_overflow_inp(tmp_path / "bad.inp", dims)


def test_load_grid_with_overflow_bcs(tmp_path):
    """grid.in (with IBLANK) + run.0.inp: the BC labels select boundaries; a partial-face BC
    splits the block (G-2's ibtyp1 covers K = 1 for L >= 3 only). The IBLANK hole nodes become
    hole cells of the split blocks (overset.holes_from_iblank)."""
    blocks = [_box((4, 3, 5)), _box((6, 4, 5), origin=(3.0, 0.0, 0.0))]
    iblanks = [np.ones(b.shape[:3], dtype=np.int32) for b in blocks]
    iblanks[0][0, 0, 0] = -2  # surface fringe node: not a hole
    iblanks[1][2, 1, 3] = 0
    _write_grid_in(tmp_path / "grid.in", blocks, iblanks)
    for a, b in zip(read_plot3d(tmp_path / "grid.in"), blocks):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(read_plot3d_iblank(tmp_path / "grid.in"), iblanks):
        np.testing.assert_array_equal(a, b)
    (tmp_path / "run.0.inp").write_text(RUN_INP.replace("LBCS  =  1,  1,", "LBCS  =  1,  3,"))
    cfg = config_from_dict({
        "grid": {"file": "grid.in", "overflow": "run.0.inp"},
        "flow": {"mach": 0.85, "reynolds": 5e6, "temperature": 282.2},
        "boundaries": [{"faces": ["imin", "imax", "jmin", "jmax", "kmin", "kmax"], "type": "farfield"},
                       {"patches": ["ibtyp5"], "type": "wall"}, {"patches": ["ibtyp1"], "type": "slip"}],
    }, case_dir=tmp_path)
    grid = load_grid(cfg)
    assert len(grid.blocks) == 3  # G-2 cut at L = 3
    assert grid.labels[0] == {4: ("ibtyp5",)}
    labels = sorted(tuple(sorted(lab.items())) for lab in grid.labels[1:])
    assert labels == [((2, ("ibtyp1",)),), ((4, ("ibtyp5",)),)]
    holes = holes_from_iblank(grid, read_plot3d_iblank(tmp_path / "grid.in"))
    assert [h.shape for h in holes] == [(3, 2, 4), (5, 3, 2), (5, 3, 2)]
    assert not holes[0].any() and not holes[1].any()  # G-2 pieces: L = 1..3 and L = 3..5
    assert holes[2].sum() == 8 and holes[2][1:3, 0:2, 0:2].all()  # the cells around node (2, 1, 1)
    with pytest.raises(ConfigError, match="grid.overflow"):
        config_from_dict({"grid": {"file": "g.cgns", "format": "cgns", "overflow": "run.0.inp"},
                          "flow": {"mach": 0.2, "reynolds": 1e4, "temperature": 300.0}})


FOMOCO = """\
  0.85,  0.00,  0.00,  18129.08,  0.00, 508.0     FSMACH,ALPHA,BETA,REY,GAMINF,TINF
  1,  0,  0,  1.00,  1.00,  1.00                     NREF,INTPR,OUTUNITS,RHOINF,AINF,GRLEN
 275.8,  297360.0,  1325.89,  0.0, 177.96            REFL,REFA,XMC,YMC,ZMC
  2                                                  NSURF

 2,  1                                             NSUB,IREF (Fuselage)
    1,  3,    1,   -1,    1,   -1,    1,    1     NG,IBDIR,JS,JE,KS,KE,LS,LE (1)
    2,  3,    1,   -1,    2,   -2,    1,    1     NG,IBDIR,JS,JE,KS,KE,LS,LE (2)
    1                                             NPRI
       2,    1

 1,  1                                             NSUB,IREF (Right_Wing)
    2,  3,    1,   -1,    1,   -1,    1,    1     NG,IBDIR,JS,JE,KS,KE,LS,LE (1)
    0                                             NPRI

    2     NCOMP

Total
  2,  1     NIS,IREF
1,2

Right_Wing
  1,  1     NIS,IREF
  2
"""


def test_fomoco(tmp_path):
    (tmp_path / "fomoco.i").write_text(FOMOCO)
    f = read_fomoco(tmp_path / "fomoco.i", [(4, 3, 5), (6, 4, 5)])
    assert (f.mach, f.reynolds) == (0.85, 18129.08)
    assert f.refs == [{"REFL": 275.8, "REFA": 297360.0, "XMC": 1325.89, "YMC": 0.0, "ZMC": 177.96}]
    fus, wing = f.surfaces
    assert fus["name"] == "Fuselage" and wing["name"] == "Right_Wing"
    assert [(s.grid, s.ibdir, s.lo, s.hi) for s in fus["subsets"]] == [
        (0, 3, (0, 0, 0), (3, 2, 0)), (1, 3, (0, 1, 0), (5, 2, 0))]
    assert fus["priorities"] == [(1, 0)] and wing["priorities"] == []
    assert [(c["name"], c["surfaces"]) for c in f.components] == [("Total", [0, 1]), ("Right_Wing", [1])]


def test_xintout_and_xrays(tmp_path):
    dims = [(3, 2, 4), (2, 2, 2)]
    with open(tmp_path / "XINTOUT", "wb") as fh:
        for g, nn in enumerate(dims):
            fr = np.array([[1, 2], [1, 1], [4, 3]], "<i4") if g == 0 else np.zeros((3, 0), "<i4")
            nf = fr.shape[1]
            nd = 1 if g == 1 else 0
            _record(fh, np.array([nf, nd, nd, 1], "<i4"))
            if nd:
                fh.write(np.array([36], "<i4").tobytes() + np.array([1, 2, 1], "<i4").tobytes()
                         + np.array([0.25, 0.5, 0.75], "<f8").tobytes() + np.array([36], "<i4").tobytes())
            else:
                _record(fh, np.zeros(0, "<i4"))
            _record(fh, np.concatenate([fr, np.zeros((1, nf), "<i4")]).ravel())
            ib = np.ones(nn, "<i4")
            if g == 0:
                ib[0, 0, 3] = 0
            _record(fh, ib.transpose(2, 1, 0))
    X = read_xintout(tmp_path / "XINTOUT", dims)
    np.testing.assert_array_equal(X[0].fringe, [[0, 0, 3], [1, 0, 2]])
    assert X[0].iblank.shape == (3, 2, 4) and X[0].iblank[0, 0, 3] == 0 and X[0].iblank.sum() == 23
    np.testing.assert_array_equal(X[1].donors, [[0, 1, 0]])
    np.testing.assert_allclose(X[1].offsets, [[0.25, 0.5, 0.75]])

    # one X-ray, 3 x 2 rays; ray (1, 0) pierces the body at z = 1..2 and z = 3..4
    ni, nj = 3, 2
    first = np.ones((nj, ni), "<i4")
    last = np.zeros((nj, ni), "<i4")
    first[0, 1], last[0, 1] = 1, 4
    first[1, 2], last[1, 2] = 5, 6
    with open(tmp_path / "xrays.in", "wb") as fh:
        _record(fh, np.array([1], "<i4"))
        _record(fh, np.array([ni, nj, 1], "<i4"))
        _record(fh, np.array([0.0, 2.0, 0.0, 1.0, 0.0, 5.0], "<f8"))
        _record(fh, np.array([6], "<i4"))
        _record(fh, np.concatenate([first.ravel(), last.ravel()]))
        _record(fh, np.array([1.0, 2.0, 3.0, 4.0, 0.5, 0.7], "<f8"))
    xr = read_xrays(tmp_path / "xrays.in")[0]
    assert (xr.end - xr.start)[1, 0] == 4 and (xr.end - xr.start)[2, 1] == 2 and (xr.end - xr.start)[0, 0] == 0
    p = np.array([[1.0, 0.0, 1.5], [1.0, 0.0, 2.5], [1.0, 0.0, 3.5], [2.0, 1.0, 0.6], [0.0, 0.0, 1.5]])
    np.testing.assert_array_equal(xr.inside(p), [True, False, True, True, False])
    assert xr.inside(p[1:2], delta=0.6)[0]


@pytest.mark.skipif(not (AMES / "grid.in").exists(), reason="Ames DPW-8 L1 grid system not present")
def test_ames_l1_files():
    """The NASA Ames DPW-8 jig wing-body L1 files: 67 near-body grids with an L = 1 wall each,
    a K = 1 symmetry face on y = 0 on 21 of them, and the off-body/X-ray parameters."""
    blocks = read_plot3d(AMES / "grid.in")
    dims = [b.shape[:3] for b in blocks]
    assert len(blocks) == 67 and all(d[2] == 62 for d in dims)
    inp = read_overflow_inp(AMES / "run.0.inp", dims)
    walls = [p for p in inp.patches if p.names == ("ibtyp5",)]
    sym = [p for p in inp.patches if p.names == ("ibtyp1",)]
    assert len(walls) == 67 and all(p.face == 4 for p in walls)
    assert len(sym) == 21
    for p in sym:
        assert p.face == 2 and np.abs(blocks[p.block][:, 0, :, 1]).max() == 0.0
    assert inp.offbody and inp.xrays[0]["XDELTA"] == 33.0
    f = read_fomoco(AMES / "fomoco_wmc.i", dims)
    assert [len(s["subsets"]) for s in f.surfaces] == [49, 22]
    X = read_xintout(AMES / "XINTOUT", dims)
    assert sum(len(x.fringe) for x in X) == 1339806 and all(len(x.donors) == 0 for x in X)
    xr = read_xrays(AMES / "xrays.in")[0]
    assert (xr.ni, xr.nj) == (166, 78) and (xr.end - xr.start).sum() == len(xr.z) == 4490
