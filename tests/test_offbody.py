"""Off-body Cartesian bricks (grid/offbody.py, R10 O4): the merged boxes partition the occupied
bricks exactly with full shared faces; levels nest (each level covers the finer one plus its
buffer, level 1 the near-body nodes), the last level is the far-field box; face conditions
(interface, overset, far field, symmetry and span slip faces); through the solver, a cylinder
O-grid in 2D bricks (no orphans, partition-independent implicit iterations) and a rotated cube in
3D bricks (several boxes per level joined by interfaces, free stream kept); config validation."""

import numpy as np
import pytest

from test_overset_solver import DZ, _ogrid

from wmles_wrap.config import ConfigError, config_from_dict
from wmles_wrap.grid.offbody import OffBodyOptions, _boxes, offbody_bricks
from wmles_wrap.io.plot3d import write_plot3d
from wmles_wrap.solver import Solver


def test_boxes_partition_the_occupancy():
    rng = np.random.default_rng(3)
    occ = rng.random((6, 5, 4)) < 0.6
    occ[2:5, 1:4, 1:3] = True
    idx = np.argwhere(occ) + [3, -2, 7]
    boxes = _boxes(idx)
    seen = np.zeros(len(idx), dtype=int)
    for I0, I1 in boxes:
        inside = np.all((idx >= I0) & (idx < I1), axis=1)
        assert inside.sum() == np.prod(I1 - I0)  # uniformly occupied
        seen += inside
    assert np.all(seen == 1)  # a partition
    # two boxes touch over a full face or not at all
    for a, (A0, A1) in enumerate(boxes):
        for B0, B1 in boxes[a + 1:]:
            for ax in range(3):
                if A1[ax] == B0[ax] or B1[ax] == A0[ax]:
                    t = [d for d in range(3) if d != ax]
                    overlap = all(min(A1[d], B1[d]) > max(A0[d], B0[d]) for d in t)
                    if overlap:
                        assert all(A0[d] == B0[d] and A1[d] == B1[d] for d in t)


def _cells(bricks, level):
    """Cell boxes (lo, hi) of one level (3D bricks)."""
    lo, hi = [], []
    for b in bricks:
        if b.level == level:
            x = b.x
            c0 = x[:-1, :-1, :-1]
            lo.append(c0.reshape(-1, 3))
            hi.append(x[1:, 1:, 1:].reshape(-1, 3))
    return np.concatenate(lo), np.concatenate(hi)


def test_levels_nest_and_reach_the_far_field():
    th, ph = np.meshgrid(np.linspace(0, np.pi, 15), np.linspace(0, np.pi, 15), indexing="ij")
    body = np.stack([np.cos(th), 1.0 + np.sin(th) * np.sin(ph), np.sin(th) * np.cos(ph)], -1) * [1.5, 1.0, 0.7]
    body[..., 1] -= body[..., 1].min()  # on the symmetry plane y = 0
    opt = OffBodyOptions(spacing=0.1, far=30.0, brick=8, buffer=3, symmetry=(1, 0.0))
    bricks = offbody_bricks([body], opt)
    nlev = max(b.level for b in bricks)
    assert nlev >= 5
    pts = body.reshape(-1, 3)
    for n in range(1, nlev + 1):
        lo, hi = _cells(bricks, n)
        h = 0.1 * 2 ** (n - 1)
        np.testing.assert_allclose(hi - lo, h, rtol=1e-12)
        assert lo[:, 1].min() >= 0.0  # nothing below the symmetry plane
        if n == 1:  # every near-body node with buffer cells of level 1 around it
            probes = pts
        else:  # the corners of the finer level's cells pushed out by the buffer
            plo, phi = _cells(bricks, n - 1)
            probes = np.concatenate([plo, phi])
        m = opt.buffer * h * (1 - 1e-9)
        for d in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1], indexing="ij")).reshape(3, -1).T:
            q = probes + m * d
            q = q[q[:, 1] >= 0.0]
            box_lo, box_hi = pts.min(0) - opt.far, pts.max(0) + opt.far
            q = q[np.all((q > box_lo) & (q < box_hi), axis=1)]
            inside = np.zeros(len(q), dtype=bool)
            for a, b in zip(*_level_boxes(bricks, n)):
                inside |= np.all((q >= a) & (q <= b), axis=1)
            assert inside.all(), n
    # the last level covers the far-field box, and only its outer faces are far field
    a, b = _level_boxes(bricks, nlev)
    assert np.all(a.min(0) <= [pts[:, 0].min() - 30, 0.0, pts[:, 2].min() - 30])
    assert np.all(b.max(0) >= pts.max(0) + 30)
    # far-field faces lie on (or beyond) the far-field box, slip faces on the symmetry plane
    box_lo, box_hi = pts.min(0) - opt.far, pts.max(0) + opt.far
    for br in bricks:
        for f, k in br.faces.items():
            ax, side = f // 2, f % 2
            plane = br.x.reshape(-1, 3)[:, ax].max() if side else br.x.reshape(-1, 3)[:, ax].min()
            if k == "slip":
                assert f == 2 and np.allclose(br.x[:, 0, :, 1], 0.0)
            if k == "farfield":
                assert plane >= box_hi[ax] if side else plane <= box_lo[ax]
            if k == "overset":
                assert box_lo[ax] < plane < box_hi[ax]
    assert {k for br in bricks if br.level == nlev for k in br.faces.values()} <= {"farfield", "slip"}


def _level_boxes(bricks, n):
    sel = [b.x for b in bricks if b.level == n]
    return np.array([x.reshape(-1, 3).min(0) for x in sel]), np.array([x.reshape(-1, 3).max(0) for x in sel])


def test_span_and_validation():
    ring = _ogrid(17, 9, 0.5, 1.0, 0.0, 2 * np.pi)
    bricks = offbody_bricks([ring], OffBodyOptions(spacing=0.1, far=20.0, brick=8, span=2))
    for b in bricks:
        assert b.x.shape[2] == 2 and np.allclose(b.x[:, :, 0, 2], 0.0) and np.allclose(b.x[:, :, 1, 2], DZ)
        assert b.faces[4] == "slip" and b.faces[5] == "slip"
    # a symmetry plane through the near-body grid: bricks only on its upper side
    half = offbody_bricks([ring], OffBodyOptions(spacing=0.1, far=20.0, brick=8, span=2, symmetry=(0, 0.0)))
    assert min(b.x[..., 0].min() for b in half) == 0.0
    with pytest.raises(ValueError, match="span axis"):
        offbody_bricks([ring], OffBodyOptions(spacing=0.1, far=20.0, brick=8, span=2, symmetry=(2, 0.0)))
    with pytest.raises(ValueError, match="far field is not reached"):
        offbody_bricks([ring], OffBodyOptions(spacing=0.1, far=1e6, brick=8, span=2, max_levels=4))


def _cylinder(tmp_path, partitions=1, mode="les", rans=None, wall=True):
    """Cylinder O-grid (two halves, r 0.5 to 1.5) in off-body bricks (2D: one box per level);
    ``wall`` False: an annulus whose inner face is overset too (no body)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    write_plot3d(tmp_path / "g.p3d", [np.ascontiguousarray(_ogrid(33, 17, 0.5, 1.5, 0.0, np.pi)),
                                      np.ascontiguousarray(_ogrid(33, 17, 0.5, 1.5, np.pi, 2 * np.pi))])
    implicit = mode != "les"
    ovs = {"offbody": {"spacing": 0.15, "far": 20.0, "brick": 8, "buffer": 3, "span": "z"}}
    if wall:
        ovs["components"] = [{"name": "cylinder", "blocks": [0, 1]}]
    return Solver(config_from_dict({
        "grid": {"file": "g.p3d"}, "flow": {"mach": 0.3, "reynolds": 40.0, "temperature": 300.0, "alpha": 10.0},
        "sgs": {"model": "none"}, "wall_model": {"type": "none"},
        "numerics": {"flux": "roe_muscl"} if implicit else {"dissipation": "roe"},
        "solver": {"mode": mode}, "rans": {"cfl_start": 5.0, "cfl_max": 1e3, "max_iterations": 6, **(rans or {})},
        "boundaries": [{"faces": ["jmin"], "type": "wall" if wall else "overset"},
                       {"faces": ["jmax"], "type": "overset"}, {"faces": ["kmin", "kmax"], "type": "slip"}],
        "overset": ovs,
        "run": {"log_every": 10**6}, "output": {"dir": str(tmp_path / "out")},
        "parallel": {"devices": ["cpu"], "partitions": partitions, "keep_lines": implicit}}, case_dir=tmp_path))


def test_cylinder_in_offbody_bricks(tmp_path):
    s = _cylinder(tmp_path)
    nb = len(s.parent_blocks)
    assert nb > 6 and all(s.grid.origin[b][0] == -1 for b in range(2, nb))
    st = s.overset_connectivity.stats
    assert st["orphans"] == 0 and st["holes"] > 0 and st["receivers"] > 0
    types = {bc.type for sb in s.subs if sb.parent >= 2 for bc in sb.face_bc.values()}
    assert types == {"overset", "farfield", "slip"}


def _cube(n=6, side=0.6, angle=(0.4, 0.3)):
    q = np.stack(np.meshgrid(*(np.linspace(-side / 2, side / 2, n + 1),) * 3, indexing="ij"), -1)
    cz, sz, cx, sx = np.cos(angle[0]), np.sin(angle[0]), np.cos(angle[1]), np.sin(angle[1])
    r = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return np.ascontiguousarray(q @ r.T + 0.05)


def test_offbody_free_stream_3d(tmp_path):
    """A rotated cube with six overset faces in 3D off-body levels of several boxes each (joined
    by interfaces): uniform flow kept to round-off by explicit steps."""
    write_plot3d(tmp_path / "g.p3d", [_cube()])
    s = Solver(config_from_dict({
        "grid": {"file": "g.p3d"}, "flow": {"mach": 0.3, "reynolds": 40.0, "temperature": 300.0, "alpha": 10.0,
                                            "beta": 5.0},
        "sgs": {"model": "none"}, "numerics": {"dissipation": "roe"},
        "boundaries": [{"faces": ["imin", "imax", "jmin", "jmax", "kmin", "kmax"], "type": "overset"}],
        "overset": {"offbody": {"spacing": 0.1, "far": 2.0, "brick": 4, "buffer": 2}},
        "output": {"dir": str(tmp_path / "out")}, "parallel": {"devices": ["cpu"], "partitions": 3}}, case_dir=tmp_path))
    levels = [b.level for b in offbody_bricks([_cube()], OffBodyOptions(spacing=0.1, far=2.0, brick=4, buffer=2))]
    assert max(levels.count(n) for n in set(levels)) > 1  # a level of several boxes
    assert any(i.recv >= 1 and i.donor >= 1 for i in s.interfaces)  # joined by interfaces
    st = s.overset_connectivity.stats
    assert st["orphans"] == 0 and st["holes"] > 0
    U0 = s.parent_states()
    s.advance(nsteps=4)
    for a, a0 in zip(s.parent_states(), U0):
        assert np.abs(a - a0).max() < 1e-12


def test_offbody_partition_independent(tmp_path):
    """Implicit iterations around the cylinder in off-body bricks: bitwise the same for 1 and 3
    partitions."""
    states = []
    for n in (1, 3):
        si = _cylinder(tmp_path / f"p{n}", partitions=n, mode="rans")
        si.run_steady(write=False)
        h = si.implicit.history
        assert np.isfinite(h[-1][2]) and h[-1][2] < h[0][2]
        states.append(si.parent_states())
    assert all(np.array_equal(a, b) for a, b in zip(*states))


def test_offbody_config(tmp_path):
    base = {"grid": {"file": "g.p3d"}, "flow": {"mach": 0.3, "reynolds": 40.0, "temperature": 300.0},
            "boundaries": [{"faces": ["jmin"], "type": "wall"}, {"faces": ["jmax"], "type": "overset"}]}
    cfg = config_from_dict({**base, "overset": {"offbody": {"spacing": 0.1, "far": 10.0}}}, case_dir=tmp_path)
    labels = [b.patches for b in cfg.boundaries[-3:]]
    assert labels == [["offbody_overset"], ["offbody_farfield"], ["offbody_slip"]]
    for bad, match in (({"spacing": 0.0, "far": 10.0}, "spacing"), ({"spacing": 0.1, "far": 10.0, "buffer": 40}, "buffer"),
                       ({"spacing": 0.1, "far": 10.0, "span": "w"}, "span"),
                       ({"spacing": 0.1, "far": 10.0, "span": "y", "symmetry": {"axis": "y"}}, "symmetry")):
        with pytest.raises(ConfigError, match=match):
            config_from_dict({**base, "overset": {"offbody": bad}}, case_dir=tmp_path)
