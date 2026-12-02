"""R8 beam <-> surface transfer (structure/transfer.py)."""

import numpy as np

from wmles_wrap.structure.transfer import BeamAxis, prescribed_node_dofs, smoothstep


def _axis(rng, n=7):
    y = np.cumsum(rng.uniform(0.5, 1.5, n))
    nodes = np.stack([0.3 * y + 0.1 * np.sin(y), y, 0.05 * y**1.5], axis=1)  # swept, curved, dihedral
    return BeamAxis(nodes, span_axis=1)


def _points(rng, axis, n=400):
    y = rng.uniform(axis.s[0] - 0.5, axis.s[-1] + 0.5, n)  # includes points beyond both ends
    return np.stack([rng.uniform(-2, 3, n), y, rng.uniform(-0.5, 0.5, n)], axis=1)


def test_rigid_motion_reproduced():
    rng = np.random.default_rng(0)
    ax = _axis(rng)
    p = _points(rng, ax)
    H = ax.transfer(p)
    t, w = rng.normal(size=3), rng.normal(size=3)
    q = np.hstack([t + np.cross(w, ax.nodes), np.tile(w, (ax.n, 1))])
    assert np.allclose(H.apply(q), t + np.cross(w, p), atol=1e-12)


def test_loads_conserve_force_and_moment():
    rng = np.random.default_rng(1)
    ax = _axis(rng)
    p = _points(rng, ax)
    F = rng.normal(size=p.shape)
    f = ax.transfer(p).transpose(F)
    assert np.allclose(f[:, :3].sum(0), F.sum(0), atol=1e-12)
    m_nodes = np.cross(ax.nodes, f[:, :3]).sum(0) + f[:, 3:].sum(0)
    assert np.allclose(m_nodes, np.cross(p, F).sum(0), atol=1e-10)


def test_virtual_work_transpose():
    rng = np.random.default_rng(2)
    ax = _axis(rng)
    p = _points(rng, ax)
    H = ax.transfer(p)
    q, F = rng.normal(size=(ax.n, 6)), rng.normal(size=p.shape)
    assert np.isclose(np.sum(H.apply(q) * F), np.sum(q * H.transpose(F)))


def test_hermite_reproduces_cubic_bending():
    """Straight axis along y: nodal w and slopes of a cubic give the cubic everywhere on the line."""
    nodes = np.stack([np.zeros(5), np.linspace(0.0, 4.0, 5), np.zeros(5)], axis=1)
    ax = BeamAxis(nodes)
    w = lambda y: 0.01 * y**3 - 0.02 * y**2 + 0.003 * y  # noqa: E731
    dw = lambda y: 0.03 * y**2 - 0.04 * y + 0.003  # noqa: E731
    q = np.zeros((5, 6))
    q[:, 2] = w(nodes[:, 1])
    q[:, 3] = dw(nodes[:, 1])  # rotation about +x lifts +y points: theta x t = dw/dy e_z
    y = np.linspace(0.0, 4.0, 41)
    p = np.stack([np.zeros_like(y), y, np.zeros_like(y)], axis=1)
    u = ax.transfer(p).apply(q)
    assert np.allclose(u[:, 2], w(y), atol=1e-14)
    # an off-axis point at the same station rotates with the slope (section normal to the axis)
    p2 = p + np.array([0.0, 0.0, 0.1])
    u2 = ax.transfer(p2).apply(q)
    assert np.allclose(u2[:, 1], -0.1 * dw(y), atol=1e-14)


def test_prescribed_twist_and_bending_rectangular_wing():
    """R8 step 1 on a straight rectangular wing: sections take the prescribed w and twist."""
    s = np.linspace(0.0, 10.0, 11)
    ax = BeamAxis(np.stack([np.full(11, 1.0), s, np.zeros(11)], axis=1))
    eta = np.linspace(0.0, 1.0, 6)
    w = 0.02 * eta**2
    th = -1.5 * eta**2  # deg, washout
    q = prescribed_node_dofs(ax, eta, w, th, semispan=10.0)
    ys = s[1:]  # stations at the nodes
    le = np.stack([np.zeros_like(ys), ys, np.zeros_like(ys)], axis=1)
    te = le + np.array([4.0, 0.0, 0.0])
    H = ax.transfer(np.vstack([le, te]))
    u = H.apply(q)
    dz_le, dz_te = u[:len(ys), 2], u[len(ys):, 2]
    twist = np.degrees((dz_le - dz_te) / 4.0)
    from scipy.interpolate import CubicSpline

    assert np.allclose(twist, CubicSpline(eta, th)(ys / 10.0), atol=1e-12)
    # axis at x = 1 (quarter chord): the bending at the axis point is (3 dz_le + dz_te)/4
    assert np.allclose(0.75 * dz_le + 0.25 * dz_te, CubicSpline(eta, w)(ys / 10.0), atol=1e-14)


def test_smoothstep():
    s = np.array([-1.0, 0.0, 0.5, 1.0, 2.0])
    r = smoothstep(s, 0.0, 1.0)
    assert np.allclose(r, [0.0, 0.0, 0.5, 1.0, 1.0])
