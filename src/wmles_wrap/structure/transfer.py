"""Beam <-> surface transfer (R8): one linear operator H maps the 6-DOF displacements of the nodes
of a beam axis (polyline) to the translation of any point p attached to it; its transpose maps point
forces to nodal forces and moments.

Stations are planes normal to the span axis (streamwise sections, as the RBE2 leading/trailing edge
grids of the DPW equivalent beam). A point with span coordinate s lies in segment (i, i+1) with
xi = (s - s_i) / (s_{i+1} - s_i), clamped to [0, 1] (points beyond the end nodes follow them
rigidly). On a segment with unit tangent t and length L:

- beam-line translation: axial part linear, transverse part cubic Hermite with nodal slopes
  theta x t (the Euler-Bernoulli shape functions);
- section rotation: axial (torsion) part linear, bending part t x du/ds (the section stays normal to
  the deflected axis);
- point: u_p = u_b(xi) + theta(xi) x (p - x_b(xi)) (linearized rotation, so H is linear).

H reproduces rigid translations and rotations exactly, so the transferred loads H^T F conserve the
total force and moment, and the transfer is energy-consistent (virtual work) when the forces and
displacements use the same points.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _skew_batch(v: np.ndarray) -> np.ndarray:
    """(N, 3) -> (N, 3, 3) with skew(v) a = v x a."""
    S = np.zeros(v.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2] = -v[..., 2], v[..., 1]
    S[..., 1, 0], S[..., 1, 2] = v[..., 2], -v[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -v[..., 1], v[..., 0]
    return S


@dataclass
class Transfer:
    """H for a fixed set of points: per point a 3x12 block acting on the DOFs (u, theta) of the two
    nodes of its segment."""

    seg: np.ndarray  # (N,) segment index i (nodes i, i+1)
    blocks: np.ndarray  # (N, 3, 12)
    n_nodes: int

    def apply(self, q: np.ndarray) -> np.ndarray:
        """Point translations (N, 3) from nodal DOFs q (n_nodes, 6)."""
        qe = np.concatenate([q[self.seg], q[self.seg + 1]], axis=1)  # (N, 12)
        return np.einsum("nij,nj->ni", self.blocks, qe)

    def transpose(self, F: np.ndarray) -> np.ndarray:
        """Nodal forces and moments (n_nodes, 6) from point forces F (N, 3)."""
        fe = np.einsum("nij,ni->nj", self.blocks, F)  # (N, 12)
        out = np.zeros((self.n_nodes, 6))
        np.add.at(out, self.seg, fe[:, :6])
        np.add.at(out, self.seg + 1, fe[:, 6:])
        return out


class BeamAxis:
    """Polyline of beam nodes ordered by span coordinate (root to tip)."""

    def __init__(self, nodes: np.ndarray, span_axis: int = 1):
        nodes = np.asarray(nodes, dtype=np.float64)
        s = nodes[:, span_axis]
        if np.any(np.diff(s) <= 0.0):
            raise ValueError("beam axis nodes must be strictly increasing along the span axis")
        self.nodes = nodes
        self.span_axis = span_axis
        self.s = s

    @property
    def n(self) -> int:
        return len(self.nodes)

    def locate(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(segment, clamped xi) of points p (N, 3)."""
        sp = p[:, self.span_axis]
        seg = np.clip(np.searchsorted(self.s, sp, side="right") - 1, 0, self.n - 2)
        xi = (sp - self.s[seg]) / (self.s[seg + 1] - self.s[seg])
        return seg, np.clip(xi, 0.0, 1.0)

    def transfer(self, p: np.ndarray) -> Transfer:
        p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        seg, xi = self.locate(p)
        xa, xb = self.nodes[seg], self.nodes[seg + 1]
        d = xb - xa
        L = np.linalg.norm(d, axis=1)
        t = d / L[:, None]
        N = len(p)
        T = np.einsum("ni,nj->nij", t, t)
        P = np.eye(3)[None] - T
        St = _skew_batch(t)  # t x .
        x2, x3 = xi * xi, xi * xi * xi
        N1, N2, N3, N4 = 1 - 3 * x2 + 2 * x3, L * (xi - 2 * x2 + x3), 3 * x2 - 2 * x3, L * (x3 - x2)
        D1, D2, D3, D4 = (-6 * xi + 6 * x2) / L, 1 - 4 * xi + 3 * x2, (6 * xi - 6 * x2) / L, 3 * x2 - 2 * xi
        mSt = -St  # theta x t = -(t x theta)
        # beam-line translation u_b = Au_i u_i + At_i th_i + Au_j u_j + At_j th_j
        A = np.zeros((N, 3, 12))
        A[:, :, 0:3] = (1 - xi)[:, None, None] * T + N1[:, None, None] * P
        A[:, :, 3:6] = N2[:, None, None] * mSt
        A[:, :, 6:9] = xi[:, None, None] * T + N3[:, None, None] * P
        A[:, :, 9:12] = N4[:, None, None] * mSt
        # du_b/ds (transverse part) and the section rotation theta = T theta_lin + t x du/ds
        D = np.zeros((N, 3, 12))
        D[:, :, 0:3] = D1[:, None, None] * P
        D[:, :, 3:6] = D2[:, None, None] * mSt
        D[:, :, 6:9] = D3[:, None, None] * P
        D[:, :, 9:12] = D4[:, None, None] * mSt
        Th = np.einsum("nij,njk->nik", St, D)
        Th[:, :, 3:6] += (1 - xi)[:, None, None] * T
        Th[:, :, 9:12] += xi[:, None, None] * T
        xbp = xa + xi[:, None] * d
        r = p - xbp
        H = A - np.einsum("nij,njk->nik", _skew_batch(r), Th)  # + theta x r = -[r]x theta
        return Transfer(seg=seg, blocks=H, n_nodes=self.n)


def smoothstep(s: np.ndarray, s0: float, width: float) -> np.ndarray:
    """C1 ramp: 0 for s <= s0, 1 for s >= s0 + width."""
    if width <= 0.0:
        return (np.asarray(s) > s0).astype(np.float64)
    q = np.clip((np.asarray(s) - s0) / width, 0.0, 1.0)
    return q * q * (3.0 - 2.0 * q)


def prescribed_node_dofs(axis: BeamAxis, eta: np.ndarray, w: np.ndarray, theta_deg: np.ndarray,
                         semispan: float, up_axis: int = 2, v: np.ndarray | None = None) -> np.ndarray:
    """Nodal 6-DOF displacements (n_nodes, 6) of the axis from tables of bending w(eta), streamwise
    twist theta(eta) [deg, nose-up positive] and optional in-plane (chordwise-direction) deflection
    v(eta), eta = s / semispan. Cubic splines; nodal rotation = theta e_span + (dw/ds) e_chord, with
    e_chord = e_span x e_up, so sections rotate with the bending slope (R8 step 1)."""
    from scipy.interpolate import CubicSpline

    es = np.eye(3)[axis.span_axis]
    eu = np.eye(3)[up_axis]
    ec = np.cross(es, eu)
    eta_n = axis.s / semispan
    sw = CubicSpline(eta, w)
    st = CubicSpline(eta, np.radians(theta_deg))
    q = np.zeros((axis.n, 6))
    q[:, :3] = sw(eta_n)[:, None] * eu
    q[:, 3:] = st(eta_n)[:, None] * es + (sw(eta_n, 1) / semispan)[:, None] * ec
    if v is not None:
        sv = CubicSpline(eta, v)
        q[:, :3] += sv(eta_n)[:, None] * ec
        # in-plane slope rotates sections about e_up: d(v e_c)/ds = omega x e_s with omega = -(dv/ds) e_u
        q[:, 3:] += -(sv(eta_n, 1) / semispan)[:, None] * eu
    return q
