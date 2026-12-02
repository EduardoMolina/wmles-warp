"""R8 mesh deformation: IDW (grid/deform.py) and the solver geometry/free-stream updates."""

import numpy as np
import warp as wp

from helpers import _perturbed_box
from wmles_wrap.config import FACE_NAMES, config_from_dict
from wmles_wrap.grid.connectivity import assign_boundary_conditions, parent_blocks_as_subs
from wmles_wrap.grid.deform import FARFIELD, MOVING, SLIP, IdwParams, MeshDeformer, classify_faces
from wmles_wrap.io.plot3d import write_plot3d
from wmles_wrap.solver import Solver


def _box_blocks(dims=(13, 9, 7)):
    """Two curvilinear blocks of [0,2]x[0,1]x[0,1], split along x; the second reoriented
    ((i,j,k) -> (j,k,i), two axes flipped). Flat y = 0 wall (block 0 jmin, block 1 imax), flat
    z = 0 symmetry plane (block 0 kmin, block 1 jmin)."""
    g = _perturbed_box(*dims)
    h = dims[0] // 2
    a, b = g[:h + 1], g[h:]
    b = b.transpose(1, 2, 0, 3)[::-1, :, ::-1]
    return [np.ascontiguousarray(a), np.ascontiguousarray(b)]


WALL = {0: 2, 1: 1}  # block -> face on y = 0
SYM = {0: 4, 1: 2}  # block -> face on z = 0


def _faces():
    out = {(b, f): FARFIELD for b in range(2) for f in range(6)}
    del out[(0, 1)], out[(1, 5)]  # the shared interface (block 0 imax, block 1 kmax)
    for b in range(2):
        out[(b, WALL[b])] = MOVING
        out[(b, SYM[b])] = SLIP
    return out


def _wall_bump(p):
    """Smooth wall displacement (zero at the wall edges x = 0, 2)."""
    x, z = p[:, 0], p[:, 2]
    d = np.zeros_like(p)
    d[:, 1] = 0.02 * np.sin(np.pi * x / 2.0) ** 2 * (1.0 + z)
    d[:, 0] = 0.01 * np.sin(np.pi * x / 2.0) ** 2
    return d


def _by_position(jig, moved):
    """jig position -> list of deformed positions of all nodes at that position."""
    out = {}
    for xj, xm in zip(jig, moved):
        for pj, pm in zip(xj.reshape(-1, 3), xm.reshape(-1, 3)):
            out.setdefault(pj.tobytes(), []).append(pm)
    return out


def test_idw_translation_exact():
    blocks = _box_blocks()
    faces = {k: MOVING for k in _faces()}
    dfm = MeshDeformer(blocks, faces)
    t = np.array([0.03, -0.02, 0.01])
    out = dfm.deform(np.tile(t, (dfm.n_moving, 1)))
    for x0, x1 in zip(blocks, out):
        assert np.allclose(x1 - x0, t, rtol=0, atol=1e-14)


def test_idw_rotation_exact_on_boundary_bounded_inside():
    blocks = _box_blocks()
    faces = {k: MOVING for k in _faces()}
    dfm = MeshDeformer(blocks, faces)
    w = np.array([0.0, 0.01, 0.02])
    d = np.cross(w, dfm.moving_points)
    out = dfm.displacement(d)
    for b, (x0, dd) in enumerate(zip(blocks, out)):
        exact = np.cross(w, x0)
        for f in range(6):
            if (b, f) not in faces:  # the interface
                continue
            ax, side = f // 2, f % 2
            sl = [slice(None)] * 3
            sl[ax] = 0 if side == 0 else x0.shape[ax] - 1
            assert np.allclose(dd[tuple(sl)], exact[tuple(sl)], atol=1e-15)
        assert np.abs(dd - exact).max() < 0.5 * np.abs(exact).max()


def test_idw_interfaces_slip_and_far_field():
    blocks = _box_blocks()
    dfm = MeshDeformer(blocks, _faces())
    out = dfm.deform(_wall_bump(dfm.moving_points))
    # coincident nodes of the two blocks stay coincident (bitwise)
    for pos, moved in _by_position(blocks, out).items():
        for m in moved[1:]:
            assert np.array_equal(m, moved[0])
    # wall nodes exact, symmetry plane nodes stay at z = 0, far field fixed
    for b, x in enumerate(out):
        P0 = np.take(blocks[b], 0 if WALL[b] % 2 == 0 else -1, axis=WALL[b] // 2).reshape(-1, 3)
        P1 = np.take(x, 0 if WALL[b] % 2 == 0 else -1, axis=WALL[b] // 2).reshape(-1, 3)
        assert np.allclose(P1 - P0, _wall_bump(P0), atol=1e-15)
        S = np.take(x, 0 if SYM[b] % 2 == 0 else -1, axis=SYM[b] // 2)
        assert np.abs(S[..., 2]).max() < 1e-15
    assert np.array_equal(out[0][0], blocks[0][0])  # x = 0 far field
    # interior moves smoothly and decays away from the wall
    d = out[0] - blocks[0]
    assert np.abs(d[:, -1]).max() < 1e-15 and np.abs(d[3:5, 2, 3, 1]).min() > 1e-3


def _box_case(tmp_path, blocks, extra=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    write_plot3d(tmp_path / "g.p3d", blocks)
    allf = list(FACE_NAMES)
    data = {
        "grid": {"file": "g.p3d"},
        "flow": {"mach": 0.3, "reynolds": 1e4, "temperature": 300.0, "beta": 2.0},
        "boundaries": [
            {"faces": allf, "type": "farfield"},
            {"faces": [FACE_NAMES[WALL[0]]], "type": "wall", "block": 0},
            {"faces": [FACE_NAMES[WALL[1]]], "type": "wall", "block": 1},
            {"faces": [FACE_NAMES[SYM[0]]], "type": "slip", "block": 0},
            {"faces": [FACE_NAMES[SYM[1]]], "type": "slip", "block": 1},
        ],
        "sgs": {"model": "none"}, "wall_model": {"type": "none"},
        "numerics": {"flux": "roe_muscl"}, "solver": {"mode": "rans"},
        "rans": {"multigrid": {"levels": 1}, "linear_solver": "multigrid"},
        "parallel": {"devices": ["cpu"], "partitions": 3},
    }
    for k, v in (extra or {}).items():
        data[k] = {**data[k], **v} if isinstance(v, dict) and isinstance(data.get(k), dict) else v
    return Solver(config_from_dict(data, case_dir=tmp_path))


def _set_state(s, seed=3):
    rng = np.random.default_rng(seed)
    st = s.parent_states()
    out = []
    for a in st:
        b = a.copy()
        b[..., 0] *= 1.0 + 0.05 * rng.uniform(-1, 1, a.shape[:3])
        b[..., 1:4] += 0.02 * rng.uniform(-1, 1, a.shape[:3] + (3,))
        out.append(b)
    s.load_parent_states(out)


def _residuals(s):
    s.integrator.rhs(0.0, 0)
    return {sid: d.R.numpy().copy() for sid, d in s.integrator.data.items()}


def test_classify_faces_from_boundaries(tmp_path):
    s = _box_case(tmp_path, _box_blocks())
    parents = parent_blocks_as_subs(s.parent_blocks)
    assign_boundary_conditions(parents, s.interfaces, s.cfg.boundaries, s.grid.labels)
    assert classify_faces(parents, s.interfaces) == _faces()


def test_update_grid_equals_fresh_solver(tmp_path):
    """Solver.update_grid(X') == a Solver built on X' (residual, coarse level, one implicit
    iteration with the multigrid solver); update_grid with the jig is a no-op."""
    blocks = _box_blocks()
    dfm = MeshDeformer(blocks, _faces())
    moved = dfm.deform(_wall_bump(dfm.moving_points))
    a = _box_case(tmp_path / "a", blocks)
    _set_state(a)
    r0 = _residuals(a)
    a.update_grid([x.copy() for x in a.parent_blocks])
    r1 = _residuals(a)
    assert all(np.array_equal(r0[k], r1[k]) for k in r0)
    a.coarse_levels()
    a.update_grid(moved)
    b = _box_case(tmp_path / "b", moved)
    _set_state(b)
    ra, rb = _residuals(a), _residuals(b)
    assert all(np.array_equal(ra[k], rb[k]) for k in ra)
    assert not all(np.array_equal(ra[k], r0[k]) for k in ra)
    for la, lb in zip(a.coarse_levels(), b.coarse_levels()):
        for sid in la.metrics:
            assert np.array_equal(la.metrics[sid].vol.numpy(), lb.metrics[sid].vol.numpy())
            assert np.array_equal(la.metrics[sid].Si.numpy(), lb.metrics[sid].Si.numpy())
    from wmles_wrap.numerics.implicit import ImplicitSolver

    for s in (a, b):
        s.implicit = ImplicitSolver(s)
        s.implicit.iterate()
    for sid in a.U:
        assert np.array_equal(a.U[sid].numpy(), b.U[sid].numpy())


def test_set_incidence_equals_fresh_solver(tmp_path):
    blocks = _box_blocks()
    a = _box_case(tmp_path / "a", blocks)
    a.coarse_levels()
    a.set_incidence(beta=4.5)
    b = _box_case(tmp_path / "b", blocks, extra={"flow": {"beta": 4.5}})
    _set_state(a)
    b.load_parent_states(a.parent_states())
    ra, rb = _residuals(a), _residuals(b)
    assert all(np.array_equal(ra[k], rb[k]) for k in ra)
    assert np.allclose(np.array(a.force_axes()), np.array(b.force_axes()), atol=0)
    for la, lb in zip(a.coarse_levels(), b.coarse_levels()):
        assert np.array_equal(np.array(la.integrator.params.w_inf), np.array(lb.integrator.params.w_inf))


def test_wall_distance_refreshed(tmp_path):
    blocks = _box_blocks()
    a = _box_case(tmp_path / "a", blocks)
    d0 = {k: v.numpy().copy() for k, v in a.wall_distance().d.items()}
    dfm = MeshDeformer(blocks, _faces())
    a.update_grid(dfm.deform(_wall_bump(dfm.moving_points)))
    d1 = {k: v.numpy() for k, v in a.wall_distance().d.items()}
    assert not all(np.array_equal(d0[k], d1[k]) for k in d0)


def test_idw_device_kernel_matches_numpy():
    rng = np.random.default_rng(5)
    blocks = _box_blocks((7, 5, 5))
    dfm = MeshDeformer(blocks, _faces(), IdwParams(a=3, b=5, alpha=0.2, farfield_stride=1))
    delta = rng.normal(size=(dfm.n_moving, 3)) * 1e-3
    ds = np.zeros((dfm.n_sources, 3))
    ds[:dfm.n_moving] = delta
    xs, As = dfm._xs.numpy(), dfm._As.numpy()
    x = blocks[0].reshape(-1, 3)[37]
    r = np.linalg.norm(x - xs, axis=1)
    q = dfm.L / r
    w = As * (q**3 + (0.2 * q) ** 5)
    ref = (w[:, None] * ds).sum(0) / w.sum()
    o = wp.zeros(1, dtype=wp.vec3d, device="cpu")
    from wmles_wrap.grid.deform import k_idw

    ds_w = wp.array(ds, dtype=wp.vec3d, device="cpu")
    wp.launch(k_idw, dim=1, device="cpu", inputs=[wp.array(x[None], dtype=wp.vec3d, device="cpu"), dfm._xs, ds_w,
                                                  dfm._As, dfm.n_sources, wp.float64(dfm.L), wp.float64(0.2),
                                                  wp.float64(3.0), wp.float64(5.0), wp.float64(0.0), o])
    assert np.allclose(o.numpy()[0], ref, rtol=1e-13, atol=1e-18)
