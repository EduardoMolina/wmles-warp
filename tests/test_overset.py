"""Overset connectivity on the host (grid/overset.py, R10 O1): trilinear inversion, donor
search against a brute-force search over all dual cells, hole cutting by winding number
(closed by a mirror plane, open 2D extrusions), and the full classification of a cylinder
O-grid (two blocks joined by interfaces) inside a Cartesian background: no orphans, linear
fields interpolated exactly, donor stencils made of field cells only, field cells never next
to holes, and overlap minimization in both directions."""

import numpy as np
import pytest

from wmles_wrap.grid.connectivity import build_padded_nodes, detect_interfaces, parent_blocks_as_subs
from wmles_wrap.grid.overset import (
    FIELD,
    HOLE,
    OFFSETS,
    RECEIVER,
    Component,
    DonorBlock,
    OversetOptions,
    WallSurface,
    build_overset,
    component_surface,
    extrusion_axis,
    inside_surface,
    invert_trilinear,
    padded_centroids,
    padded_volumes,
    trilinear_weights,
)

NG = 2


def _ogrid(nt, nr, r0, r1, t0, t1, dz=0.05, stretch=1.15, nz=1):
    s = np.cumsum(np.r_[0.0, stretch ** np.arange(nr - 1)])
    r = r0 + (r1 - r0) * s / s[-1]
    T, R, Z = np.meshgrid(np.linspace(t0, t1, nt), r, np.linspace(0.0, dz, nz + 1), indexing="ij")
    return np.stack([R * np.cos(T), R * np.sin(T), Z], axis=-1)


def _cartesian(n, half=3.0, dz=0.05, nz=1, shift=(0.0, 0.0)):
    x = np.linspace(-half, half, n + 1)
    X, Y, Z = np.meshgrid(x + shift[0], x + shift[1], np.linspace(0.0, dz, nz + 1), indexing="ij")
    return np.stack([X, Y, Z], axis=-1)


def _system(blocks, overset_faces, components=(), **opts):
    parents = parent_blocks_as_subs(blocks)
    itf = detect_interfaces(parents)
    build_padded_nodes(parents, itf, NG)
    res = build_overset(parents, itf, overset_faces, NG, OversetOptions(**opts), list(components))
    return parents, itf, res


def test_trilinear_inverse_and_linear_exactness():
    rng = np.random.default_rng(1)
    X8 = OFFSETS[None].astype(float) * [1.0, 2.0, 0.5] + 0.15 * rng.standard_normal((40, 8, 3))
    xi = rng.uniform(0.0, 1.0, (40, 3))
    w = trilinear_weights(xi)
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-15)
    q = np.einsum("mc,mcd->md", w, X8)
    xi2, ok = invert_trilinear(X8, q)
    assert ok.all()
    np.testing.assert_allclose(xi2, xi, atol=1e-10)
    a, c = np.array([0.3, -1.2, 2.0]), 0.7  # a linear field
    np.testing.assert_allclose(np.einsum("mc,mc->m", trilinear_weights(xi2), X8 @ a + c), q @ a + c, atol=1e-12)
    _, dw = trilinear_weights(xi, deriv=True)  # derivatives against differences
    e = 1e-7
    for ax in range(3):
        xp = xi.copy()
        xp[:, ax] += e
        np.testing.assert_allclose(dw[:, :, ax], (trilinear_weights(xp) - w) / e, atol=1e-6)


def test_donor_search_matches_brute_force():
    """Points located by the nearest-centroid walk lie in the same dual cell (or one sharing the
    point, on a face) as an exhaustive Newton search over all dual cells finds."""
    x = _ogrid(13, 9, 0.5, 1.5, 0.2, 2.5, nz=2)
    p = parent_blocks_as_subs([x])
    build_padded_nodes(p, [], NG)
    xc = padded_centroids(p[0].xp)
    loc = DonorBlock(xc)
    rng = np.random.default_rng(3)
    r, t = rng.uniform(0.3, 1.7, 120), rng.uniform(0.0, 2.7, 120)
    q = np.stack([r * np.cos(t), r * np.sin(t), rng.uniform(-0.02, 0.07, 120)], axis=-1)
    found, base, xi = loc.locate(q)
    f2, b2, x2 = loc.locate_numpy(q)  # Warp kernel against the numpy reference
    np.testing.assert_array_equal(found, f2)
    np.testing.assert_array_equal(base[found], b2[found])
    np.testing.assert_allclose(xi[found], x2[found], atol=1e-11)
    P = np.array(xc.shape[:3])
    bases = np.stack(np.meshgrid(*[np.arange(n - 1) for n in P], indexing="ij"), -1).reshape(-1, 3)
    X8 = loc.stencil(bases)
    for m in range(len(q)):
        xb, ok = invert_trilinear(X8, np.repeat(q[m : m + 1], len(bases), axis=0))
        hits = ok & np.all((xb >= -1e-6) & (xb <= 1 + 1e-6), axis=1)
        assert found[m] == hits.any(), m
        if found[m]:
            np.testing.assert_allclose(np.einsum("c,cd->d", trilinear_weights(xi[m : m + 1])[0],
                                                 loc.stencil(base[m : m + 1])[0]), q[m], atol=1e-12)
    assert 0 < found.sum() < len(q)


def test_inside_surface_mirror_and_extrusion():
    """A half cylinder wall (y >= 0, one cell in span) closed by the mirror plane y = 0: the
    surface is an extrusion in z, so the test stretches the span and points inside the circle
    are inside at any height. Without the mirror, the open half cylinder is not closed."""
    x = _ogrid(25, 5, 0.5, 1.0, 0.0, np.pi)
    surf = component_surface([x], [(0, 2)], mirror=((1, 0.0),))
    assert extrusion_axis(surf) == 2
    rng = np.random.default_rng(5)
    q = np.stack([rng.uniform(-1, 1, 400), rng.uniform(-1, 1, 400), rng.uniform(-0.1, 0.15, 400)], axis=-1)
    r = np.hypot(q[:, 0], q[:, 1])
    keep = np.abs(r - 0.5) > 0.01  # the polygon is inscribed in the circle
    ins = inside_surface(q, surf)
    np.testing.assert_array_equal(ins[keep], (r < 0.5)[keep])
    near = inside_surface(q, surf, offset=0.1)
    np.testing.assert_array_equal(near[keep & (np.abs(r - 0.5) > 0.11)], (r < 0.5)[keep & (np.abs(r - 0.5) > 0.11)])
    assert (near & ~ins & (r < 0.59)).any()
    # 3D closed surface: the wall of a half sphere shell closed by y = 0, an open-ended check
    th, ph = np.meshgrid(np.linspace(0.0, np.pi, 21), np.linspace(0.0, np.pi, 17), indexing="ij")
    d = np.stack([np.cos(ph) * np.sin(th), np.sin(ph) * np.sin(th), np.cos(th)], axis=-1)
    S = np.array([0.4, 0.8])[None, None, :, None] * d[:, :, None, :]  # (theta, phi, r): wall at kmin
    surf3 = component_surface([S], [(0, 4)], mirror=((1, 0.0),))
    assert extrusion_axis(surf3) is None
    q3 = rng.uniform(-0.6, 0.6, (500, 3))
    q3[:, 1] = np.abs(q3[:, 1])
    rho = np.linalg.norm(q3, axis=1)
    k3 = np.abs(rho - 0.4) > 0.02
    np.testing.assert_array_equal(inside_surface(q3, surf3)[k3], (rho < 0.4)[k3])


def _check_connectivity(parents, res):
    cents = [padded_centroids(p.xp) for p in parents]
    a, c = np.array([0.7, -0.4, 1.3]), 0.25
    for d in res.donors:
        np.testing.assert_allclose(d.weights.sum(axis=1), 1.0, atol=1e-13)
        st = d.base_idx[:, None, :].astype(int) + OFFSETS[None]
        xd = cents[d.donor][st[..., 0], st[..., 1], st[..., 2]]
        xr = cents[d.recv][d.recv_idx[:, 0], d.recv_idx[:, 1], d.recv_idx[:, 2]]
        np.testing.assert_allclose(np.einsum("mc,mc->m", d.weights, xd @ a + c), xr @ a + c, atol=1e-12)
        ibd = res.iblank[d.donor][st[..., 0], st[..., 1], st[..., 2]]
        assert np.all((d.weights == 0.0) | (ibd == FIELD))
        assert np.all(res.iblank[d.recv][d.recv_idx[:, 0], d.recv_idx[:, 1], d.recv_idx[:, 2]] == RECEIVER)
    listed = {(d.recv, *map(int, r)) for d in res.donors for r in d.recv_idx}
    for b, ib in enumerate(res.iblank):
        inner = ib[NG:-NG, NG:-NG, NG:-NG]
        for r in np.argwhere(inner == RECEIVER):
            assert (b, *(r + NG)) in listed  # every interior receiver has a donor
        fld = np.argwhere(inner == FIELD)
        for h in np.argwhere(inner == HOLE):  # no hole within the fringe (L1 distance 2) of a field cell
            assert np.abs(fld - h).sum(axis=1).min() > 2


def test_cylinder_in_background():
    blocks = [_ogrid(33, 25, 0.5, 1.5, 0.0, np.pi), _ogrid(33, 25, 0.5, 1.5, np.pi, 2 * np.pi), _cartesian(48)]
    comp = [Component("cylinder", blocks=[0, 1], walls=[(0, 2), (1, 2)])]
    parents, itf, res = _system(blocks, {(0, 3), (1, 3)}, comp)
    assert len(itf) == 4  # the two halves, joined at theta = 0 and pi: one grid
    assert res.stats["orphans"] == 0 and res.stats["cut"] > 0
    _check_connectivity(parents, res)
    # background: cells inside the cylinder are never field; cells outside the near-body
    # grid are all field; the hole is surrounded by receivers
    xc = padded_centroids(parents[2].xp)[NG:-NG, NG:-NG, NG:-NG]
    r = np.hypot(xc[..., 0], xc[..., 1])
    ib = res.iblank[2][NG:-NG, NG:-NG, NG:-NG]
    assert np.all(ib[r < 0.5] != FIELD)
    assert np.all(ib[r > 1.6] == FIELD)
    assert (ib == HOLE).sum() > (r < 0.5).sum()  # overlap minimization enlarges the hole
    # near body: the stretched outer cells, coarser than the background, become receivers
    # (and holes beyond them), while the wall region stays field
    for b in (0, 1):
        ibn = res.iblank[b]
        assert np.all(ibn[NG:-NG, -NG:, NG:-NG] != FIELD)
        assert np.all(ibn[NG:-NG, NG : NG + 10, NG:-NG] == FIELD)
        assert (ibn[NG:-NG, NG:-NG, NG:-NG] == RECEIVER).any()
    vol = padded_volumes(parents[0].xp)
    assert vol[NG + 5, -NG - 1, NG] > vol[NG, NG, NG]  # the stretching that drives it


def test_cylinder_without_overlap_minimization():
    """size_ratio = 0: only the cut makes holes; the near-body interior stays field. The cut
    needs an offset (as OVERFLOW's XDELTA): the fringe of a cut at the wall itself would lie
    inside the body, where no grid has donors (orphans)."""
    blocks = [_ogrid(33, 25, 0.5, 1.5, 0.0, np.pi), _ogrid(33, 25, 0.5, 1.5, np.pi, 2 * np.pi), _cartesian(48)]
    comp = [Component("cylinder", blocks=[0, 1], walls=[(0, 2), (1, 2)])]
    parents, _, res = _system(blocks, {(0, 3), (1, 3)}, comp, size_ratio=0.0, hole_offset=0.3)
    assert res.stats["orphans"] == 0
    _check_connectivity(parents, res)
    for b in (0, 1):
        assert np.all(res.iblank[b][NG:-NG, NG:-NG, NG:-NG] == FIELD)
    xc = padded_centroids(parents[2].xp)[NG:-NG, NG:-NG, NG:-NG]
    ib = res.iblank[2][NG:-NG, NG:-NG, NG:-NG]
    assert (ib == HOLE).sum() + (ib == RECEIVER).sum() == res.stats["cut"]  # the cut cells only
    r = np.hypot(xc[..., 0], xc[..., 1])
    assert np.all(ib[r < 0.8] != FIELD) and np.all(ib[r > 0.9] == FIELD)
    _, _, bad = _system(blocks, {(0, 3), (1, 3)}, comp, size_ratio=0.0)
    assert bad.stats["orphans"] > 0


def test_overlapping_cartesian_blocks_and_orphans():
    """Two Cartesian blocks, the second finer and shifted, several cells in span: receivers of
    both, linear exactness in 3D stencils. A block reaching outside the other gets orphans
    on that side, which take the nearest field cell."""
    blocks = [_cartesian(24, half=1.0, nz=10, dz=1.0), _cartesian(36, half=0.6, nz=15, dz=1.0, shift=(0.2, 0.1))]
    blocks[1] = blocks[1].copy()
    blocks[1][..., 2] = np.linspace(0.05, 0.95, 16)[None, None, :]
    parents, _, res = _system(blocks, {(1, f) for f in range(6)})
    assert res.stats["orphans"] == 0
    _check_connectivity(parents, res)
    assert (res.iblank[0] == HOLE).any() and (res.iblank[0] == RECEIVER).any()
    far = [_cartesian(12, half=1.0, nz=2, dz=0.4), _cartesian(8, half=0.5, nz=2, dz=0.4, shift=(0.8, 0.0))]
    parents, _, res = _system(far, {(1, f) for f in range(4)})
    assert res.stats["orphans"] > 0
    assert sum(len(o) for _, o in res.orphans) == res.stats["orphans"]
    with pytest.raises(ValueError, match="fringe"):
        _system(far, {(1, 0)}, fringe=3)


def test_near_wall_projection():
    """Two O-grid sectors around one cylinder overlap in theta. Their walls are polygons with
    different facets, and the ghost nodes beyond an overset face continue the grid lines
    straight, so the ghost "wall" rises off the circle (1.5e-2 here, 150 first-cell heights).
    Without projection the near-wall receiver ghosts take donors far out in the boundary layer;
    with it, every receiver's donor point lies as far from the donor's wall as the receiver
    lies from its own (extended) wall."""

    def sector(nt, t0, t1):
        s = np.r_[0.0, np.cumsum(1e-4 * 1.3 ** np.arange(30))]
        r = 0.5 + s[s <= 0.6]
        T, R, Z = np.meshgrid(np.linspace(t0, t1, nt), r, [0.0, 0.05], indexing="ij")
        return np.stack([R * np.cos(T), R * np.sin(T), Z], axis=-1)

    blocks = [sector(9, 0.0, 2.0), sector(13, 1.2, 3.4)]
    walls = {(0, 2), (1, 2)}
    ovs = {(0, 1), (1, 0)}
    parents = parent_blocks_as_subs(blocks)
    build_padded_nodes(parents, [], NG)
    cents = [padded_centroids(p.xp) for p in parents]
    wall = [WallSurface(component_surface([p.xp for p in parents], [(b, 2)], ng=NG)) for b in range(2)]

    def distances(res):
        dr_all, dd_all = [], []
        for d in res.donors:
            st = d.base_idx[:, None, :].astype(int) + OFFSETS[None]
            xd = np.einsum("mc,mcd->md", d.weights, cents[d.donor][st[..., 0], st[..., 1], st[..., 2]])
            xr = cents[d.recv][d.recv_idx[:, 0], d.recv_idx[:, 1], d.recv_idx[:, 2]]
            dr_all.append(np.linalg.norm(xr - wall[d.recv].closest(xr)[0], axis=1))
            dd_all.append(np.linalg.norm(xd - wall[d.donor].closest(xd)[0], axis=1))
        return np.concatenate(dr_all), np.concatenate(dd_all)

    off = build_overset(parents, [], ovs, NG, OversetOptions(size_ratio=0.0))
    dr, dd = distances(off)
    near = dr < 2e-3
    assert near.sum() > 10 and np.abs(dd - dr)[near].max() > 5e-3
    opt = OversetOptions(size_ratio=0.0, wall_gap=0.1, wall_blend=0.4)  # > ghost-wall rise (2 ds)^2 kappa / 2
    res = build_overset(parents, [], ovs, NG, opt, walls=walls)
    assert res.stats["orphans"] == 0 and res.stats["projected"] > 0
    dr, dd = distances(res)
    near = dr < 2e-3
    np.testing.assert_allclose(dd[near], dr[near], rtol=0.01)


def test_no_donors_inside_the_cut_region():
    """A half O-grid (closed by the mirror plane y = 0, as a half model) whose lateral faces are
    overset, so its near-wall ghosts beyond them have no near-body donor, in a coarse background
    cut with an offset: coarse background cells whose centroids lie outside the cut but whose
    dual cells reach the wall must not donate inside the cut region; those receivers are orphans
    instead."""
    blocks = [_ogrid(17, 13, 0.5, 1.5, 0.0, np.pi), _cartesian(4, half=3.0)]  # background cells 1.5 > body
    comp = [Component("half cylinder", blocks=[0], walls=[(0, 2)])]
    parents, _, res = _system(blocks, {(0, 0), (0, 1), (0, 3)}, comp, hole_offset=0.3, mirror=((1, 0.0),))
    cent = padded_centroids(parents[0].xp)
    orphans = {tuple(i) for b, o in res.orphans if b == 0 for i in o.tolist()}
    assert res.stats["orphans"] > 0 and orphans
    for d in res.donors:
        if d.recv == 0 and d.donor == 1:
            interp = np.array([tuple(i) not in orphans for i in d.recv_idx.tolist()])
            r = np.hypot(*cent[tuple(d.recv_idx[interp].T)][:, :2].T)
            assert r.min() > 0.8 - 1e-9  # interpolated receivers lie outside the cylinder + offset
