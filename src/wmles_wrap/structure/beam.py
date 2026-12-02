"""Linear 3D beam (space frame) solver for the static aeroelastic coupling (R8).

Host-side numpy/scipy in float64: the equivalent beams have O(100) degrees of freedom.

- Element: the 12x12 two-node frame element (Przemieniecki): axial EA/L, torsion GJ/L and two
  bending planes. ``shear=False`` (default) is Euler-Bernoulli; ``shear=True`` adds the transverse
  shear parameter phi = 12 EI / (k A G L^2) with k = 1, which is what NASTRAN uses for a PBEAM
  without K1/K2 (default 1.0).
- NASTRAN CBEAM conventions: element x from offset end A (GA + WA) to offset end B (GB + WB),
  plane 1 = (x, v), I1 bends in plane 1 (about z_elem), I2 in plane 2; rigid offsets
  u_end = u_grid + theta_grid x w.
- CONM2: 6x6 rigid-body mass about the grid (offset CG, inertia about the CG); PARAM WTMASS scales
  every mass term.
- RBE2: dependent components u_d = u_i + theta_i x (x_d - x_i), theta_d = theta_i, eliminated with a
  transformation u = G u_a.
- SPC (and GRID PS) remove constrained DOFs; DOFs left without stiffness are removed as well (like
  NASTRAN AUTOSPC), with a warning.

Degrees of freedom are ordered by ascending grid id, 6 per grid: T1 T2 T3 R1 R2 R3.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla

from .bdf import StructuralModel, read_model

log = logging.getLogger(__name__)


def skew(r: np.ndarray) -> np.ndarray:
    """[r]x such that skew(r) @ a = r x a."""
    return np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])


def rigid_link(r: np.ndarray) -> np.ndarray:
    """6x6 T with [u_p; theta_p] = T [u_g; theta_g] for a point p = g + r on a rigid arm:
    u_p = u_g + theta_g x r = u_g - [r]x theta_g."""
    T = np.eye(6)
    T[:3, 3:] = -skew(r)
    return T


def frame_local_stiffness(L: float, EA: float, GJ: float, EI1: float, EI2: float,
                          phi1: float = 0.0, phi2: float = 0.0) -> np.ndarray:
    """12x12 local stiffness, DOFs (u, v, w, rx, ry, rz) at A then B. Plane 1 (x-y, v and rz) uses
    EI1 = E*I1 and phi1; plane 2 (x-z, w and ry) uses EI2 and phi2."""
    k = np.zeros((12, 12))
    a = EA / L
    k[np.ix_([0, 6], [0, 6])] = a * np.array([[1.0, -1.0], [-1.0, 1.0]])
    t = GJ / L
    k[np.ix_([3, 9], [3, 9])] = t * np.array([[1.0, -1.0], [-1.0, 1.0]])
    # plane 1: (v1, rz1, v2, rz2)
    c = EI1 / ((1.0 + phi1) * L**3)
    kb = c * np.array([[12.0, 6 * L, -12.0, 6 * L],
                       [6 * L, (4 + phi1) * L * L, -6 * L, (2 - phi1) * L * L],
                       [-12.0, -6 * L, 12.0, -6 * L],
                       [6 * L, (2 - phi1) * L * L, -6 * L, (4 + phi1) * L * L]])
    k[np.ix_([1, 5, 7, 11], [1, 5, 7, 11])] = kb
    # plane 2: (w1, ry1, w2, ry2); positive ry rotates +z towards -x, hence the sign flips
    c = EI2 / ((1.0 + phi2) * L**3)
    kb = c * np.array([[12.0, -6 * L, -12.0, -6 * L],
                       [-6 * L, (4 + phi2) * L * L, 6 * L, (2 - phi2) * L * L],
                       [-12.0, 6 * L, 12.0, 6 * L],
                       [-6 * L, (2 - phi2) * L * L, 6 * L, (4 + phi2) * L * L]])
    k[np.ix_([2, 4, 8, 10], [2, 4, 8, 10])] = kb
    return k


def element_frame(xa: np.ndarray, xb: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, float]:
    """(3x3 rotation with rows x, y, z of the element frame, length) from the end points and the
    orientation vector (NASTRAN: plane 1 contains x and v)."""
    ex = xb - xa
    L = float(np.linalg.norm(ex))
    if L <= 0.0:
        raise ValueError("zero-length beam element")
    ex = ex / L
    vy = v - np.dot(v, ex) * ex
    nv = np.linalg.norm(vy)
    if nv < 1e-8 * np.linalg.norm(v):
        raise ValueError("beam orientation vector is parallel to the element axis")
    ey = vy / nv
    ez = np.cross(ex, ey)
    return np.vstack([ex, ey, ez]), L


@dataclass
class ElementData:
    eid: int
    ga: int
    gb: int
    xa: np.ndarray  # offset end points (basic)
    xb: np.ndarray
    R: np.ndarray  # rows: element x, y, z
    L: float
    k_local: np.ndarray


class BeamModel:
    """Assembled linear beam model of a NASTRAN BDF (see the module docstring)."""

    def __init__(self, model: StructuralModel, shear: bool = False, spc: int | None = None):
        self.model = model
        self.shear = shear
        self.gids = sorted(model.grids)
        self.pos = {g: i for i, g in enumerate(self.gids)}
        self.x = np.array([model.grids[g] for g in self.gids])
        n = 6 * len(self.gids)
        self.n = n
        self.elements: list[ElementData] = []
        self.K = np.zeros((n, n))
        for e in model.beams:
            self._add_beam(e)
        self.M = np.zeros((n, n))
        for m in model.masses:
            self._add_mass(m)
        self.M *= model.wtmass
        self.G, self.a_dofs = self._rbe2_transform()
        spc_id = spc if spc is not None else model.case.get("SPC")
        self.constrained = self._constrained(spc_id)
        Ka = self.G.T @ self.K @ self.G
        free = [i for i in range(Ka.shape[0]) if i not in self.constrained]
        diag = np.abs(np.diag(Ka))
        scale = diag.max() if diag.size else 1.0
        singular = [i for i in free if diag[i] <= 1e-12 * scale]
        if singular:
            log.warning("beam: %d DOFs without stiffness removed (AUTOSPC): %s", len(singular),
                        [self._dof_name(self.a_dofs[i]) for i in singular][:12])
        self.free = np.array([i for i in free if i not in set(singular)], dtype=int)
        self.Ka = Ka
        self.Kff = Ka[np.ix_(self.free, self.free)]
        self._chol = None

    # ---- assembly -----------------------------------------------------------------------
    def _dof_name(self, i: int) -> str:
        return f"{self.gids[i // 6]}:{'T1 T2 T3 R1 R2 R3'.split()[i % 6]}"

    def dofs(self, gid: int) -> np.ndarray:
        p = self.pos[gid]
        return np.arange(6 * p, 6 * p + 6)

    def _add_beam(self, e) -> None:
        m = self.model
        prop = m.props[e.pid]
        mat = m.mats[prop.mid]
        if prop.I12 != 0.0:
            raise ValueError(f"CBEAM {e.eid}: I12 != 0 is not supported")
        xa = m.grids[e.ga] + e.wa
        xb = m.grids[e.gb] + e.wb
        v = e.v if e.v is not None else m.grids[e.g0] - m.grids[e.ga]
        R, L = element_frame(xa, xb, v)
        E, G = mat.E, mat.G
        phi1 = phi2 = 0.0
        if self.shear:
            phi1 = 12.0 * E * prop.I1 / (G * prop.A * L * L)
            phi2 = 12.0 * E * prop.I2 / (G * prop.A * L * L)
        kl = frame_local_stiffness(L, E * prop.A, G * prop.J, E * prop.I1, E * prop.I2, phi1, phi2)
        T = np.zeros((12, 12))
        for b in range(4):
            T[3 * b:3 * b + 3, 3 * b:3 * b + 3] = R
        O = np.zeros((12, 12))
        O[:6, :6] = rigid_link(e.wa)
        O[6:, 6:] = rigid_link(e.wb)
        TO = T @ O
        kg = TO.T @ kl @ TO
        idx = np.concatenate([self.dofs(e.ga), self.dofs(e.gb)])
        self.K[np.ix_(idx, idx)] += kg
        self.elements.append(ElementData(e.eid, e.ga, e.gb, xa, xb, R, L, kl))

    def _add_mass(self, c) -> None:
        mc = np.zeros((6, 6))
        mc[:3, :3] = c.m * np.eye(3)
        mc[3:, 3:] = c.inertia
        T = rigid_link(c.offset)
        idx = self.dofs(c.grid)
        self.M[np.ix_(idx, idx)] += T.T @ mc @ T

    def _rbe2_transform(self) -> tuple[np.ndarray, list[int]]:
        """G (n x na) with u = G u_a; a_dofs: full DOF index of each column."""
        dep: dict[int, tuple[int, int]] = {}  # dependent full dof -> (independent grid, rbe eid)
        rows: dict[int, np.ndarray] = {}
        for r in self.model.rbe2:
            for gm in r.gm:
                T = rigid_link(self.model.grids[gm] - self.model.grids[r.gn])
                for ch in r.cm:
                    c = int(ch) - 1
                    d = 6 * self.pos[gm] + c
                    if d in dep:
                        raise ValueError(f"RBE2 {r.eid}: grid {gm} component {ch} is already dependent")
                    dep[d] = (r.gn, r.eid)
                    rows[d] = T[c]
        indep_dofs = {6 * self.pos[gn] + c for (gn, _) in dep.values() for c in range(6)}
        if indep_dofs & set(dep):
            raise ValueError("RBE2 chains (an independent grid that is itself dependent) are not supported")
        a_dofs = [i for i in range(self.n) if i not in dep]
        col = {d: j for j, d in enumerate(a_dofs)}
        G = np.zeros((self.n, len(a_dofs)))
        for d, j in col.items():
            G[d, j] = 1.0
        for d, (gn, _) in dep.items():
            base = 6 * self.pos[gn]
            for c in range(6):
                G[d, col[base + c]] = rows[d][c]
        return G, a_dofs

    def _constrained(self, spc_id: int | None) -> set[int]:
        col = {d: j for j, d in enumerate(self.a_dofs)}
        out: set[int] = set()
        entries = list(self.model.spc.get(spc_id, [])) if spc_id is not None else []
        if spc_id is not None and spc_id not in self.model.spc:
            raise ValueError(f"SPC set {spc_id} is not defined")
        entries += list(self.model.ps.items())
        for g, comp in entries:
            for ch in comp:
                d = 6 * self.pos[g] + int(ch) - 1
                if d not in col:
                    raise ValueError(f"SPC on grid {g} component {ch}, which is RBE2-dependent")
                out.add(col[d])
        return out

    # ---- solves -------------------------------------------------------------------------
    def load_vector(self, sid: int | None = None) -> np.ndarray:
        sid = sid if sid is not None else self.model.case.get("LOAD")
        f = np.zeros(self.n)
        for pl in self.model.loads.get(sid, []):
            d = self.dofs(pl.grid)
            f[d[3:] if pl.moment else d[:3]] += pl.vec
        return f

    def solve(self, f: np.ndarray) -> np.ndarray:
        """Displacements (n,) of all grids (dependent ones recovered) for the full load vector f."""
        if self._chol is None:
            self._chol = sla.cho_factor(self.Kff)
        fa = self.G.T @ f
        ua = np.zeros(self.G.shape[1])
        ua[self.free] = sla.cho_solve(self._chol, fa[self.free])
        return self.G @ ua

    def spc_forces(self, u: np.ndarray, f: np.ndarray) -> dict[int, np.ndarray]:
        """Reactions at constrained DOFs, per grid (6,), as NASTRAN's SPC forces."""
        ua = u[self.a_dofs]
        r = self.Ka @ ua - self.G.T @ f
        out: dict[int, np.ndarray] = {}
        for j in sorted(self.constrained):
            d = self.a_dofs[j]
            g = self.gids[d // 6]
            out.setdefault(g, np.zeros(6))[d % 6] = r[j]
        return out

    def modes(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Lowest n natural frequencies [Hz] and mass-normalized mode shapes (n_dof, n) of all
        grids. Massless DOFs are allowed: solves M x = mu K x (K positive definite) and keeps the
        largest mu = 1/omega^2."""
        Ma = (self.G.T @ self.M @ self.G)[np.ix_(self.free, self.free)]
        nf = len(self.free)
        n = min(n, nf)
        mu, X = sla.eigh(Ma, self.Kff, subset_by_index=[nf - n, nf - 1])
        order = np.argsort(mu)[::-1]
        mu, X = mu[order], X[:, order]
        if np.any(mu <= 0.0):
            raise ValueError("fewer massive modes than requested")
        omega2 = 1.0 / mu
        shapes = np.zeros((self.n, n))
        for k in range(n):
            x = X[:, k]
            x = x / np.sqrt(x @ Ma @ x)
            ua = np.zeros(self.G.shape[1])
            ua[self.free] = x
            shapes[:, k] = self.G @ ua
        return np.sqrt(omega2) / (2.0 * np.pi), shapes

    def rigid_body_mass(self, ref: np.ndarray | None = None, weight_units: bool = True) -> np.ndarray:
        """6x6 rigid-body mass matrix about ``ref`` (default origin), as the NASTRAN grid point
        weight generator MO (in input weight units, i.e. divided by WTMASS, by default)."""
        ref = np.zeros(3) if ref is None else np.asarray(ref, float)
        D = np.zeros((self.n, 6))
        for g, i in self.pos.items():
            D[6 * i:6 * i + 6] = rigid_link(self.x[i] - ref)
        M0 = D.T @ self.M @ D
        return M0 / self.model.wtmass if weight_units else M0

    def grid_displacements(self, u: np.ndarray) -> dict[int, np.ndarray]:
        return {g: u[6 * i:6 * i + 6] for g, i in self.pos.items()}


def load_beam(path, shear: bool = False) -> BeamModel:
    return BeamModel(read_model(path), shear=shear)
