"""Motion modes of the moving walls and their volume displacement (R8), shared by the forced-motion
URANS (``motion:``) and the linearized frequency domain solver (``lfd:``).

A mode is a displacement field x_hat of all grid nodes per unit generalized coordinate, in
nondimensional lengths: the moving wall nodes follow the mode shape, the volume follows by IDW
(grid/deform.py), the far field stays. X(t) = X_0 + x_hat q(t). Types (``modes:`` entries):

    plunge   translation along ``direction`` (default flow.lift_axis); q in reference lengths
    pitch    linearized rotation about ``axis`` through ``center``, x_hat = a x (X - c); q in radians.
             Default axis: positive q is nose up for x downstream (-z with lift axis y, +y with z)
    beam     the first ``count`` natural modes of the beam in deform.axis.bdf, mass-normalized as
             structure/beam.py gives them; x_hat = phi / k with k the structure length of one
             nondimensional length

Generalized force of mode i: Q_i = sum over the moving wall faces of phi_i . F with phi_i the mean of
x_hat over the four nodes of the face and F the force of the fluid on it (post/surface.py). In
structure units it is 2 q_inf k^3 c_i Q_i, with c_i = 1/k for a generalized coordinate that is a length
(plunge) and 1 otherwise (structure/flutter.py).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from ..grid.connectivity import assign_boundary_conditions, parent_blocks_as_subs
from ..grid.deform import MOVING, IdwParams, MeshDeformer, classify_faces
from ..grid.motion import face_mean

log = logging.getLogger("wmles_wrap")


@dataclass
class Mode:
    name: str
    dx: list[np.ndarray]  # nondimensional node displacement per parent block and unit coordinate
    faces: list[tuple[int, int]]  # (parent block, face) of the moving walls
    length: bool = False  # the generalized coordinate is a length (plunge)
    frequency: float | None = None  # natural frequency [rad/s]
    mass: float | None = None  # generalized mass [structure units]

    def shape(self, b: int, f: int) -> np.ndarray:
        """phi (n1, n2, 3) at the face centroids of a moving wall face."""
        ax = f // 2
        return face_mean(self.dx[b], ax, 0 if f % 2 == 0 else self.dx[b].shape[ax] - 1)


def _rigid_deformer(solver, blocks: list[int] | None) -> MeshDeformer:
    cfg = solver.cfg
    parents = parent_blocks_as_subs(solver.parent_blocks)
    assign_boundary_conditions(parents, solver.interfaces, cfg.boundaries, solver.grid.labels)
    faces = classify_faces(parents, solver.interfaces, blocks)
    p = cfg.deform.idw if cfg.deform is not None else None
    params = IdwParams(p.a, p.b, p.alpha, p.farfield_stride) if p is not None else IdwParams()
    return MeshDeformer([x.copy() for x in solver.parent_blocks], faces, params, device=solver.devices[0])


def build_modes(solver, names: list[str] | None = None) -> list[Mode]:
    """The modes of ``cfg.modes`` about the solver's current grid (only those in ``names`` if given)."""
    cfg = solver.cfg
    lift = cfg.flow.lift_axis
    out: list[Mode] = []
    deformers: dict = {}
    for m in cfg.modes:
        if m.type == "beam":
            if names is not None and not any(n.startswith(m.label) for n in names):
                continue
            out += [x for x in _beam_modes(solver, m) if names is None or x.name in names]
            continue
        if names is not None and m.label not in names:
            continue
        key = tuple(m.blocks) if m.blocks is not None else None
        if key not in deformers:
            deformers[key] = _rigid_deformer(solver, m.blocks)
        d = deformers[key]
        if d.n_moving == 0:
            raise ValueError(f"mode {m.label}: no moving wall (modes[].blocks)")
        P = d.moving_points
        if m.type == "plunge":
            e = np.asarray(m.direction if m.direction is not None else np.eye(3)["xyz".index(lift)], dtype=np.float64)
            delta = np.broadcast_to(e / np.linalg.norm(e), P.shape)
        else:
            a = np.asarray(m.axis if m.axis is not None else ((0, 0, -1) if lift == "y" else (0, 1, 0)), dtype=np.float64)
            c = np.asarray(m.center if m.center is not None else cfg.flow.moment_center, dtype=np.float64)
            delta = np.cross(a / np.linalg.norm(a), P - c)
        out.append(Mode(m.label, d.displacement(delta), _moving(d.faces), length=m.type == "plunge",
                        frequency=m.frequency, mass=m.mass))
    if names is not None:
        missing = [n for n in names if n not in [m.name for m in out]]
        if missing:
            raise ValueError(f"unknown mode(s) {missing}; modes: {[m.name for m in out]}")
    return out


def _moving(faces) -> list[tuple[int, int]]:
    return sorted(k for k, kind in faces.items() if kind == MOVING)


def _beam_modes(solver, m) -> list[Mode]:
    """The wall and volume follow the beam through the same operators as the static deformation, from
    the jig grid: X = X_jig + IDW(H (u_static + phi q)), so phi enters linearly on any static shape."""
    wing = wing_deformation(solver)
    hz, shapes = wing.beam.modes(m.count)
    if len(hz) < m.count:
        raise ValueError(f"modes: the beam has only {len(hz)} modes, {m.count} requested")
    faces = _moving(wing.faces)
    out = []
    for i in range(m.count):
        dx = wing.deformer.displacement(wing.surface_displacement(wing.node_dofs(shapes[:, i])))
        out.append(Mode(f"{m.label}{i + 1}", dx, faces, frequency=2.0 * np.pi * float(hz[i]), mass=1.0))
    log.info("beam modes: %s Hz", ", ".join(f"{f:.4g}" for f in hz))
    return out


def wing_deformation(solver):
    """The solver's WingDeformation: that of the static aeroelastic coupling or of deform.tables (both
    built on the jig grid), else a new one on the current grid."""
    if solver.aeroelastic is not None:
        return solver.aeroelastic.wing
    if solver.wing is None:
        from ..aeroelastic import WingDeformation

        solver.wing = WingDeformation(solver)
    return solver.wing


def generalized_forces(modes: list[Mode], forces: dict[tuple[int, int], np.ndarray]) -> np.ndarray:
    """Q_i = sum phi_i . F over the moving wall faces, ``forces``: (parent block, face) -> (n1, n2, 3)
    (real or complex), nondimensional."""
    return np.array([sum(np.sum(m.shape(*key) * forces[key]) for key in m.faces) for m in modes])


def wall_forces(solver) -> dict[tuple[int, int], np.ndarray]:
    """Force of the fluid (shear and pressure relative to p_inf) on every wall face."""
    from ..post.surface import surface_data

    return {k: wd.face_forces(solver.gas.R) for k, wd in surface_data(solver).items()}


class HarmonicMotion:
    """``motion:`` block: X(t) = X_0 + x_hat q(t), q = amplitude r(t) sin(omega t), about the grid the
    solver has when this is built; omega = reduced_frequency / k_length (free-stream speed 1) and r a
    C1 ramp from 0 to 1 over the first ``ramp`` periods."""

    def __init__(self, solver):
        m = solver.cfg.motion
        self.cfg = m
        self.s = solver
        self.omega = m.reduced_frequency / m.k_length
        self.modes = build_modes(solver)
        sel = [x for x in self.modes if x.name == m.mode]
        if not sel:
            raise ValueError(f"motion.mode {m.mode!r}; modes: {[x.name for x in self.modes]}")
        self.mode = sel[0]
        self.base = [x.copy() for x in solver.parent_blocks]
        self.rows: list[tuple] = []  # (step, t, q, generalized force of every mode)
        self._written = 0

    @property
    def period(self) -> float:
        return 2.0 * np.pi / self.omega

    def coordinate(self, t: float) -> float:
        m = self.cfg
        r = 1.0
        if m.ramp > 0.0:
            x = min(max(t / (m.ramp * self.period), 0.0), 1.0)
            r = x * x * (3.0 - 2.0 * x)
        return float(m.amplitude * r * np.sin(self.omega * t))

    def positions(self, t: float) -> list[np.ndarray]:
        q = self.coordinate(t)
        return [x + q * d for x, d in zip(self.base, self.mode.dx)]

    def sample(self) -> None:
        """Generalized forces of the current state."""
        s = self.s
        self.rows.append((s.step, s.time, self.coordinate(s.time),
                          *generalized_forces(self.modes, wall_forces(s))))

    def write(self) -> None:
        """Append the samples not yet written to motion.dat."""
        if self._written >= len(self.rows):
            return
        path = self.s.out_dir / "motion.dat"
        new = not path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as fh:
            if new:
                fh.write(f"# step time q[{self.mode.name}] " + " ".join(f"Q[{m.name}]" for m in self.modes)
                         + "  (generalized forces sum phi . F, nondimensional; structure/modes.py)\n")
            for r in self.rows[self._written:]:
                fh.write(f"{r[0]} " + " ".join(f"{v:.12e}" for v in r[1:]) + "\n")
        self._written = len(self.rows)
