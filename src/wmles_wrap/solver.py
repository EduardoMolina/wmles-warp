"""Solver orchestrator.

Grid loading, decomposition, connectivity, metrics, state allocation, halo exchange,
time integration loop, output and restart.
"""

from __future__ import annotations

import logging
import time as _time
from pathlib import Path

import numpy as np
import warp as wp

from .config import FACE_NAMES, FORCE_COLUMNS, CaseConfig, OversetCfg, has_overset, volume_fields
from .grid.block import SubBlock
from .grid.coarsen import alignment, coarsen_grid, coarsen_subs, coarsening_plan
from .grid.connectivity import (
    assign_boundary_conditions,
    build_halo_maps,
    build_padded_nodes,
    detect_interfaces,
    parent_blocks_as_subs,
    slice_padded_nodes,
)
from .grid.metrics import Metrics, compute_metrics
from .grid.partition import WALL_BC_TYPES, assign_devices, line_axes, split_blocks
from .grid.patches import SplitGrid, split_at_patches, unsplit
from .grid.wall_distance import WallDistance, compute_wall_distance, wall_faces
from .io.cgns import read_cgns
from .io.extrude import extrude_block
from .io.nmf import read_nmf
from .io.overflow import read_overflow_inp
from .io.output import SnapshotWriter
from .io.plot3d import read_plot3d
from .io.restart import read_restart, write_restart
from .numerics.integrator import Integrator
from .parallel.devices import enable_peer_access, init_warp, resolve_devices, resolve_partitions
from .parallel.halo import HaloExchanger
from .physics.gas import GasModel
from .precision import get_precision

log = logging.getLogger("wmles_wrap")


def load_grid(cfg: CaseConfig) -> SplitGrid:
    """Read, split at patches (NMF/OVERFLOW/CGNS), scale, extrude and orient (right-handed) the parent
    grid blocks. Returns the blocks with the patch labels of their faces."""
    if cfg.grid.format == "cgns":
        blocks, patches, _ = read_cgns(cfg.grid_path, base=cfg.grid.base)
        grid = split_at_patches(blocks, patches)
    else:
        blocks = read_plot3d(cfg.grid_path)
        if cfg.nmf_path is not None:
            grid = split_at_patches(blocks, read_nmf(cfg.nmf_path, [b.shape[:3] for b in blocks]))
        elif cfg.overflow_path is not None:
            inp = read_overflow_inp(cfg.overflow_path, [b.shape[:3] for b in blocks])
            grid = split_at_patches(blocks, inp.patches)
        else:
            grid = unsplit(blocks)
    for b, x in enumerate(grid.blocks):
        if cfg.grid.extrude is not None:
            if x.shape[2] != 1:
                raise ValueError(f"grid.extrude given but block {b} is already 3D {x.shape}")
            x = extrude_block(x, cfg.grid.extrude.nk, cfg.grid.extrude.length)
        if min(x.shape[:3]) < 2:
            raise ValueError(f"block {b} has fewer than 2 nodes in a direction: {x.shape}; "
                             "2D grids need grid.extrude")
        grid.blocks[b] = x * cfg.grid_scale
        if _handedness(grid.blocks[b]) < 0:
            log.warning("block %d is left-handed; reversing k index", b)
            grid.flip_k(b)
    if cfg.overset is not None and cfg.overset.offbody is not None:
        add_offbody_bricks(grid, cfg)
    return grid


def add_offbody_bricks(grid: SplitGrid, cfg: CaseConfig) -> None:
    """Append the off-body bricks (grid/offbody.py) to the grid, with the patch labels of their
    boundary faces (config.OFFBODY_BCS) and file block -1."""
    from .grid.offbody import FACE_LABELS, OffBodyOptions, level_summary, offbody_bricks

    ob, sc = cfg.overset.offbody, cfg.grid_scale
    opt = OffBodyOptions(spacing=ob.spacing * sc, far=ob.far * sc, brick=ob.brick, buffer=ob.buffer,
                         symmetry=None if ob.symmetry is None else ("xyz".index(ob.symmetry.axis), ob.symmetry.value * sc),
                         span=None if ob.span is None else "xyz".index(ob.span))
    bricks = offbody_bricks(grid.blocks, opt)
    for br in bricks:
        grid.blocks.append(br.x)
        grid.labels.append({f: (FACE_LABELS[t],) for f, t in br.faces.items()})
        grid.origin.append((-1, (0, 0, 0)))
    log.info("off-body bricks: %s", ", ".join(f"level {n}: {nb} blocks, {nc:,} cells"
                                              for n, nb, nc in level_summary(bricks)))


def check_imported_interfaces(grid: SplitGrid, interfaces) -> None:
    """Every face on a 1-to-1 patch of the grid file must have been matched geometrically."""
    from .config import FACE_NAMES

    connected = {(i.recv, i.recv_face) for i in interfaces}
    missing = sorted(grid.interface_faces - connected)
    if missing:
        raise ValueError("1-to-1 interfaces in the grid file without a geometric match: "
                         + ", ".join(f"block {b} {FACE_NAMES[f]}" for b, f in missing))


def overset_options(cfg: CaseConfig):
    """OversetOptions of the case: lengths from grid-file units to the solver's."""
    from .grid.overset import OversetOptions

    o, sc = cfg.overset or OversetCfg(), cfg.grid_scale
    return OversetOptions(
        fringe=o.fringe, size_ratio=o.size_ratio, hole_offset=o.hole_offset * sc,
        mirror=tuple(("xyz".index(m.axis), m.value * sc) for m in o.mirror),
        wall_gap=o.wall_gap * sc, wall_blend=None if o.wall_blend is None else o.wall_blend * sc,
        wall_angle=o.wall_angle)


def _handedness(x: np.ndarray) -> float:
    e1 = x[1, 0, 0] - x[0, 0, 0]
    e2 = x[0, 1, 0] - x[0, 0, 0]
    e3 = x[0, 0, 1] - x[0, 0, 0]
    return float(np.dot(np.cross(e1, e2), e3))


class Solver:
    def __init__(self, cfg: CaseConfig, *, coarse_of: Solver | None = None):
        """``coarse_of``: build the next multigrid level below that solver instead of reading the
        grid (grid/coarsen.py): its grid with every other node along the coarsened axes, its
        sub-blocks with halved ranges on the same devices, its line axes, no turbulence model."""
        init_warp()
        self.cfg = cfg
        self.prec = get_precision(cfg.numerics.precision)
        self.ng = cfg.numerics.ghost_layers
        self.gas = GasModel.from_config(cfg)
        self.step = 0
        self.time = 0.0
        self.level = 0 if coarse_of is None else coarse_of.level + 1
        self._coarse: list[Solver] | None = None
        self.aeroelastic = None  # StaticAeroelastic (aeroelastic.py), when coupled
        self.wing = None  # WingDeformation (aeroelastic.py) of deform.tables or of the beam modes
        self.restart_extra: dict | None = None
        self.motion = None  # MovingGrid (grid/motion.py): prescribed motion, solver.mode urans
        self.harmonic = None  # HarmonicMotion (structure/modes.py) of the motion: block
        self.node_velocity: list[np.ndarray] | None = None  # per parent block, on a moving grid

        t0 = _time.perf_counter()
        if coarse_of is None:
            self.grid = load_grid(cfg)
        else:
            self.grid = coarsen_grid(coarse_of.grid, coarse_of.mg_plan[0])
        self.parent_blocks = self.grid.blocks
        parents = parent_blocks_as_subs(self.parent_blocks)
        translations = [p.translation for p in cfg.periodic]
        self.interfaces = detect_interfaces(parents, translations, bc_faces=self.grid.bc_faces)  # parent level
        check_imported_interfaces(self.grid, self.interfaces)
        build_padded_nodes(parents, self.interfaces, self.ng)

        if coarse_of is None:
            self.devices = resolve_devices(cfg.parallel.devices)
            self.peer = enable_peer_access(self.devices)
            nparts = resolve_partitions(cfg.parallel.partitions, self.devices)
            self.line_axes: list[int] | None = None  # per parent block, with parallel.keep_lines
            if cfg.parallel.keep_lines or cfg.implicit:
                assign_boundary_conditions(parents, self.interfaces, cfg.boundaries, self.grid.labels)
                walls = {(p.id, f) for p in parents for f, bc in p.face_bc.items() if bc.type in WALL_BC_TYPES}
                self.line_axes = line_axes(self.parent_blocks, walls)
            mg = cfg.rans.multigrid
            # coarsening factors of the levels below this one (implicit modes only)
            self.mg_plan = (coarsening_plan(self.parent_blocks, mg.levels, max(mg.min_cells, self.ng))
                            if cfg.implicit and mg.levels > 0 else [])
            if 0 < len(self.mg_plan) < mg.levels:
                log.warning("rans.multigrid.levels = %d: the grid allows only %d coarse levels",
                            mg.levels, len(self.mg_plan))
            align = alignment(self.mg_plan, len(self.parent_blocks)) if self.mg_plan else None
            self.subs: list[SubBlock] = split_blocks(self.parent_blocks, nparts, min_cells=max(4, self.ng),
                                                     keep_axes=self.line_axes, align=align)
            self.device_load = assign_devices(self.subs, self.devices)
        else:
            self.devices, self.peer = coarse_of.devices, coarse_of.peer
            # the fine line axes: coarse lines are then the fine (whole) lines halved
            self.line_axes = coarse_of.line_axes
            self.mg_plan = coarse_of.mg_plan[1:]
            self.subs = coarsen_subs(coarse_of.subs, coarse_of.mg_plan[0], self.parent_blocks)
            self.device_load = {d: sum(s.ncells for s in self.subs if s.device == d) for d in self.devices}
        slice_padded_nodes(self.subs, parents, self.ng)
        assign_boundary_conditions(self.subs, self.interfaces, cfg.boundaries, self.grid.labels)

        self.metrics: dict[int, Metrics] = {
            s.id: compute_metrics(s.xp, self.prec, s.device) for s in self.subs
        }
        self.halo = HaloExchanger(self.subs, build_halo_maps(self.subs, self.interfaces, self.ng))
        # overset grids (R10): interpolation between grids, masks of receivers and holes
        self.overset = None
        self.overset_connectivity = None
        if has_overset(cfg) and self.level == 0:
            self.overset = self._build_overset(parents)
        self._wall_distance: WallDistance | None = None
        self._surface_writer: SnapshotWriter | None = None
        self.U = {s.id: self._alloc_state(s) for s in self.subs}
        self.init_freestream()
        self.turbulence = None
        self.implicit = None  # ImplicitSolver (rans, urans), built on first use (implicit_solver)
        self._steps_written = 0  # rows of implicit.steps already in subiterations.dat
        self.integrator = Integrator(self)
        if cfg.implicit and cfg.rans.turbulence.startswith("sa") and self.level == 0:
            from .numerics.sa import SAModel

            self.turbulence = SAModel(self)
            if self.turbulence.rc and cfg.solver.mode == "urans":
                log.warning("SA-RC in solver.mode: urans uses the steady DS/Dt = u.grad S (no time derivative of S)")
        if cfg.init.type == "channel" and self.level == 0:
            self.init_channel()
        if coarse_of is None and cfg.deform is not None and cfg.deform.tables is not None:
            from .aeroelastic import apply_prescribed

            self.wing = apply_prescribed(self)  # R8 step 1: flight shape from the deflection tables
        self.setup_time = _time.perf_counter() - t0

    def coarse_levels(self) -> list[Solver]:
        """The multigrid levels below this one (rans.multigrid), finest first, built on first use."""
        if self._coarse is None:
            self._coarse = []
            cur = self
            while cur.mg_plan:
                cur = Solver(self.cfg, coarse_of=cur)
                self._coarse.append(cur)
            if self._coarse:
                log.info("multigrid: %d coarse levels, cells %s", len(self._coarse),
                         " / ".join(str(sum(s.ncells for s in lev.subs)) for lev in [self, *self._coarse]))
        return self._coarse

    # ---- geometry and free-stream updates (R8: deformation, aeroelastic coupling) ------------
    def update_grid(self, blocks: list[np.ndarray]) -> None:
        """Replace the node coordinates of the parent blocks by ``blocks`` (same shapes,
        nondimensional, e.g. a deformed grid) and recompute everything that depends on them:
        padded nodes (interfaces and their index maps are kept, so the new grid must stay point
        matched), metrics, wall distance, the integrator's cached geometry and the multigrid
        levels. The flow state is kept cell by cell."""
        if len(blocks) != len(self.parent_blocks):
            raise ValueError(f"update_grid: {len(blocks)} blocks, expected {len(self.parent_blocks)}")
        for b, x in enumerate(blocks):
            if x.shape != self.parent_blocks[b].shape:
                raise ValueError(f"update_grid: block {b} has shape {x.shape}, expected {self.parent_blocks[b].shape}")
            self.parent_blocks[b] = np.ascontiguousarray(x, dtype=np.float64)  # also self.grid.blocks
        self._refresh_geometry()
        fine = self
        for lev in self._coarse or []:
            for b, x in enumerate(coarsen_grid(fine.grid, fine.mg_plan[0]).blocks):
                lev.parent_blocks[b] = x
            lev._refresh_geometry()
            fine = lev

    def _refresh_geometry(self) -> None:
        parents = parent_blocks_as_subs(self.parent_blocks)
        build_padded_nodes(parents, self.interfaces, self.ng)
        for s in self.subs:
            lo, hi = s.lo, s.hi
            s.x = self.parent_blocks[s.parent][lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1].copy()
        slice_padded_nodes(self.subs, parents, self.ng)
        for s in self.subs:  # same dict object: holders of solver.metrics see the new entries
            self.metrics[s.id] = compute_metrics(s.xp, self.prec, s.device)
        self._wall_distance = None
        self._last_force = None  # the cached forces.dat row belongs to the old geometry
        self.integrator.refresh_geometry()

    def set_incidence(self, alpha: float | None = None, beta: float | None = None) -> None:
        """Change the free-stream direction (flow.alpha / flow.beta, degrees) on all levels: the
        far-field state, the inflow_total directions and the force axes follow."""
        if alpha is not None:
            self.cfg.flow.alpha = float(alpha)
        if beta is not None:
            self.cfg.flow.beta = float(beta)
        self._last_force = None  # the force axes changed
        for lev in [self, *(self._coarse or [])]:
            lev.integrator.refresh_freestream()

    def implicit_solver(self):
        """The implicit solver (solver.mode: rans, urans), built on first use."""
        if self.implicit is None:
            from .numerics.implicit import ImplicitSolver

            self.implicit = ImplicitSolver(self)
        return self.implicit

    # ---- state ------------------------------------------------------------------------------
    def _alloc_state(self, s: SubBlock) -> wp.array:
        return wp.zeros(s.padded_shape_cells(self.ng), dtype=self.prec.vec5, device=s.device)

    def set_state(self, sid: int, U_padded: np.ndarray) -> None:
        s = next(b for b in self.subs if b.id == sid)
        self.U[sid] = wp.array(U_padded.astype(self.prec.np_dtype), dtype=self.prec.vec5, device=s.device)

    def init_freestream(self) -> None:
        rho, u, v, w, T = self.gas.freestream(self.cfg.flow.alpha, self.cfg.flow.beta)
        q = self.gas.conservative(np.float64(rho), u, v, w, np.float64(T))
        for s in self.subs:
            arr = np.broadcast_to(q, s.padded_shape_cells(self.ng) + (5,))
            self.set_state(s.id, np.ascontiguousarray(arr))

    def set_primitive_field(self, fn) -> None:
        """Initialize from ``fn(xc) -> W`` with xc (..., 3) cell centroids and W (..., 5) =
        [rho, u, v, w, p] (nondimensional)."""
        for s in self.subs:
            xc = self.metrics[s.id].xc.numpy().astype(np.float64)
            W = np.asarray(fn(xc), dtype=np.float64)
            rho, p = W[..., 0], W[..., 4]
            T = p / (rho * self.gas.R)
            self.set_state(s.id, self.gas.conservative(rho, W[..., 1], W[..., 2], W[..., 3], T))

    def init_channel(self) -> None:
        """Turbulent-like channel initial condition: 1/7 power-law mean profile with bulk velocity
        1 along forcing.direction (wall-normal = y), random + streak perturbations vanishing at
        the walls, uniform T = 1 and p = R (rho = 1)."""
        ic = self.cfg.init
        d = self.integrator.force_dir
        R = self.gas.R
        self._all_x = np.concatenate([b[..., 0].ravel() for b in self.parent_blocks])
        self._all_z = np.concatenate([b[..., 2].ravel() for b in self.parent_blocks])

        def noise(xc, comp):
            """Deterministic pseudo-random field in [-1, 1] from the cell position, so the initial
            condition does not depend on the partitioning."""
            k = np.array([12.9898, 78.233, 37.719]) * (1.0 + 0.37 * comp) + 0.1 * ic.seed
            v = np.sin(xc @ k * 1e3) * 43758.5453
            return 2.0 * (v - np.floor(v)) - 1.0

        def fn(xc):
            eta = (xc[..., 1] - ic.center) / ic.half_height
            damp = np.clip(1.0 - eta**2, 0.0, 1.0)
            umean = 8.0 / 7.0 * np.clip(1.0 - np.abs(eta), 0.0, 1.0) ** (1.0 / 7.0)
            x, z = xc[..., 0], xc[..., 2]
            lx, lz = max(np.ptp(self._all_x), 1e-12), max(np.ptp(self._all_z), 1e-12)
            A = ic.amplitude
            W = np.zeros(xc.shape[:-1] + (5,))
            W[..., 0] = 1.0
            vel = umean[..., None] * d
            pert = A * damp[..., None] * np.stack([noise(xc, c) for c in range(3)], axis=-1)
            # large-scale streamwise vortices / streaks to accelerate transition
            pert[..., 0] += 2 * A * damp * np.cos(4 * np.pi * z / lz) * np.sin(np.pi * eta)
            pert[..., 1] += A * damp * np.sin(4 * np.pi * x / lx) * np.cos(4 * np.pi * z / lz)
            W[..., 1:4] = vel + pert
            W[..., 4] = R
            return W

        self.set_primitive_field(fn)
        if self.integrator.mass_flux:
            self.integrator.apply_mass_flux_control(1.0, 0.0)
            self.integrator.forcing_history.clear()

    def write_stats(self) -> Path | None:
        """Write time-averaged fields (vtm) and per-parent-block arrays (npz). Wall-modeled faces
        add ``wall{b:04d}_{face}`` (means of WALL_FIELDS), ``wallxf...`` (face centroids) and
        ``wallS...`` (face area vectors pointing into the fluid)."""
        I = self.integrator
        if I.stats_count == 0:
            return None
        from .config import FACE_NAMES
        from .numerics.kernels import STAT_FIELDS, WALL_FIELDS

        blocks = []
        parent = [np.zeros(tuple(n - 1 for n in x.shape[:3]) + (len(STAT_FIELDS),)) for x in self.parent_blocks]
        for s in self.subs:
            m = I.stats_mean(s.id)
            blocks.append((f"block{s.parent}_part{s.id}", s.x, m))
            lo, hi = s.lo, s.hi
            parent[s.parent][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = np.stack([m[k] for k in STAT_FIELDS], -1)
        writer = SnapshotWriter(self.out_dir, basename="stats")
        path = writer.write(self.step, self.time, blocks)
        walls = {}
        for (b, f), a in self._parent_wall_sums().items():
            key = f"{b:04d}_{FACE_NAMES[f]}"
            xf, S = self._wall_face_geometry(b, f)
            walls.update({f"wall{key}": a / I.stats_count, f"wallxf{key}": xf, f"wallS{key}": S})
        np.savez(self.out_dir / "stats.npz", fields=np.array(STAT_FIELDS), count=I.stats_count, step=self.step,
                 time=self.time, **{f"block{b:04d}": a for b, a in enumerate(parent)},
                 **{f"xc{b:04d}": self._parent_centroids(b) for b in range(len(parent))},
                 forcing=np.array(I.forcing_history), wall_fields=np.array(WALL_FIELDS), **walls)
        return path

    # ---- statistics in parent-block layout (stats.npz, restart) -------------------------------
    def _parent_stats_sums(self) -> list[np.ndarray]:
        """Raw (un-normalized) cell statistics sums per parent block."""
        from .numerics.kernels import STAT_FIELDS

        out = [np.zeros(tuple(n - 1 for n in x.shape[:3]) + (len(STAT_FIELDS),)) for x in self.parent_blocks]
        for s in self.subs:
            if s.id in self.integrator.stats:
                lo, hi = s.lo, s.hi
                a = self.integrator.stats[s.id].numpy()
                out[s.parent][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = a.reshape(a.shape[:3] + (len(STAT_FIELDS),))
        return out

    def _wall_slices(self, s: SubBlock, ax: int) -> tuple[slice, slice]:
        """Slices of a sub-block's wall face (tangential cells) in the parent face array."""
        t = [a for a in range(3) if a != ax]
        return slice(s.lo[t[0]], s.hi[t[0]]), slice(s.lo[t[1]], s.hi[t[1]])

    def _parent_face_arrays(self, values: dict[tuple[int, int, int], np.ndarray]) -> dict[tuple[int, int], np.ndarray]:
        """Assemble per-sub-block face arrays {(sid, axis, side): (n_t1, n_t2[, ...])} into
        parent-face arrays {(parent block, face): ...}."""
        out: dict[tuple[int, int], np.ndarray] = {}
        subs = {s.id: s for s in self.subs}
        for (sid, ax, side), a in values.items():
            s = subs[sid]
            key = (s.parent, 2 * ax + side)
            if key not in out:
                pnc = [n - 1 for n in s.parent_nn]
                out[key] = np.zeros(tuple(pnc[t] for t in range(3) if t != ax) + a.shape[2:])
            out[key][self._wall_slices(s, ax)] = a
        return out

    def _parent_wall_sums(self) -> dict[tuple[int, int], np.ndarray]:
        """(parent block, face) -> raw sums (n_t1, n_t2, len(WALL_FIELDS)) on wall-modeled faces."""
        return self._parent_face_arrays(self.integrator.wall_sums())

    def _wall_face_geometry(self, b: int, f: int) -> tuple[np.ndarray, np.ndarray]:
        """Face centroids and area vectors (pointing into the fluid) of a parent block face."""
        x = self.parent_blocks[b]
        ax, side = f // 2, f % 2

        def layer(idx):
            P = np.take(x, idx, axis=ax)
            return P, 0.25 * (P[:-1, :-1] + P[1:, :-1] + P[:-1, 1:] + P[1:, 1:])

        P, xf = layer(0 if side == 0 else x.shape[ax] - 1)
        _, x2 = layer(1 if side == 0 else x.shape[ax] - 2)
        S = 0.5 * np.cross(P[1:, 1:] - P[:-1, :-1], P[:-1, 1:] - P[1:, :-1])
        if np.sum(S * (x2 - xf)) < 0:
            S = -S
        return xf, S

    def wall_velocity(self, b: int, f: int) -> np.ndarray | None:
        """Grid velocity at the face centroids of a parent block face (None: static grid)."""
        if self.node_velocity is None:
            return None
        from .grid.motion import face_mean

        ax = f // 2
        return face_mean(self.node_velocity[b], ax, 0 if f % 2 == 0 else self.parent_blocks[b].shape[ax] - 1)

    # ---- force monitor ------------------------------------------------------------------------
    FORCE_COLUMNS = FORCE_COLUMNS

    def force_axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(drag, lift, side) unit vectors: drag along the free stream, lift = flow.lift_axis made
        normal to it, side = lift x drag."""
        _, u, v, w, _ = self.gas.freestream(self.cfg.flow.alpha, self.cfg.flow.beta)
        drag = np.array([u, v, w]) / np.linalg.norm([u, v, w])
        up = np.eye(3)["xyz".index(self.cfg.flow.lift_axis)]
        lift = up - (up @ drag) * drag
        lift /= np.linalg.norm(lift)
        return drag, lift, np.cross(lift, drag)

    def force_coefficients(self) -> np.ndarray:
        """FORCE_COLUMNS on all wall faces (resolved and wall-modeled; post/surface.py): force of the
        fluid (shear plus pressure relative to p_inf), C_L, C_D, C_S (flow.lift_axis), moment about
        flow.moment_center in the grid axes and C_M = M / (q_inf ref_area moment_length), with
        q_inf = 1/2. Coefficients are NaN without flow.ref_area; all NaN without walls."""
        from .post.surface import loads, surface_data

        walls = surface_data(self)
        if not walls:
            return np.full(len(self.FORCE_COLUMNS), np.nan)
        fl = self.cfg.flow
        F, M = loads(walls, self.gas.R, fl.moment_center)  # p_inf = rho R T = R
        c = np.full(6, np.nan)
        if fl.ref_area:
            qa = 0.5 * fl.ref_area
            drag, lift, side = self.force_axes()
            c = np.array([F @ lift, F @ drag, F @ side, *M / fl.moment_length]) / qa
        return np.array([*F, *c[:3], *M, *c[3:]])

    def has_walls(self) -> bool:
        return bool(wall_faces(self.subs))

    def _log_forces(self, step: int | None = None) -> str:
        """Append a row (step, time, FORCE_COLUMNS) to forces.dat; returns a summary for the log."""
        return self._force_summary(self._force_row(step))

    def _force_row(self, step: int | None = None) -> np.ndarray:
        """FORCE_COLUMNS of the current state, appended to forces.dat as (step, time, columns); a
        second call at the same step (steady runs: log line and convergence sample) reuses the row."""
        step = self.step if step is None else step
        cached = getattr(self, "_last_force", None)
        if cached is not None and cached[0] == step and cached[1] == self.time:
            return cached[2]
        c = self.force_coefficients()
        path = self.out_dir / "forces.dat"
        new = not path.exists()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as fh:
            if new:
                fh.write("# step time " + " ".join(self.FORCE_COLUMNS)
                         + "  (all wall faces, nondimensional; moments about flow.moment_center; "
                           "time 0 in steady runs)\n")
            fh.write(f"{step} {self.time:.10e} " + " ".join(f"{v:.10e}" for v in c) + "\n")
        self._last_force = (step, self.time, c)
        return c

    def _force_summary(self, c: np.ndarray) -> str:
        return (f"  CL {c[3]:.5f} CD {c[4]:.5f} CM {c[10]:.5f}" if self.cfg.flow.ref_area
                else f"  F {c[0]:.4e} {c[1]:.4e} {c[2]:.4e}")

    def _take_stats_sample(self) -> bool:
        r = self.cfg.run
        if r.stats_start_time is not None:
            t0 = r.stats_start_time
            return self.step % r.stats_every == 0 and self.time >= t0 - 1e-12 * max(1.0, abs(t0))
        return bool(r.stats_start) and self.step >= r.stats_start and (self.step - r.stats_start) % r.stats_every == 0

    def _parent_centroids(self, b: int) -> np.ndarray:
        x = self.parent_blocks[b]
        return 0.125 * sum(x[i:x.shape[0] - 1 + i, j:x.shape[1] - 1 + j, k:x.shape[2] - 1 + k]
                           for i in (0, 1) for j in (0, 1) for k in (0, 1))

    def advance(self, nsteps: int | None = None, t_end: float | None = None, log_every: int = 0) -> None:
        """Advance ``nsteps`` steps and/or until ``t_end`` (final step clipped to hit t_end):
        explicit RK3 steps or, with solver.mode: urans, implicit dual-time steps of size run.dt."""
        cfg = self.cfg
        dual = cfg.solver.mode == "urans"
        if cfg.motion is not None and self.motion is None:
            self.start_motion()
        n = 0
        t_wall = _time.perf_counter()
        while (nsteps is None or n < nsteps) and (t_end is None or self.time < t_end - 1e-14 * max(1.0, t_end)):
            dt = cfg.run.dt if cfg.run.dt is not None else self.integrator.compute_dt(cfg.numerics.cfl)
            if t_end is not None:
                dt = min(dt, t_end - self.time)
                if dual and t_end - self.time - dt < 1e-6 * dt:
                    dt = t_end - self.time  # no round-off sized last step
            if dual:
                sub = self.implicit_solver().step(dt, self.time)
            else:
                self.integrator.step(dt, self.time)
            self.time += dt
            self.step += 1
            n += 1
            if self.harmonic is not None:
                self.harmonic.sample()
            if self.integrator.mass_flux:
                self.integrator.apply_mass_flux_control(dt, self.time)
            if self._take_stats_sample():
                self.integrator.accumulate_stats()
            if log_every and self.step % log_every == 0:
                res = self.integrator.residual_norms()
                el = _time.perf_counter() - t_wall
                ncell = sum(s.ncells for s in self.subs)
                extra = ""
                if self.integrator.forcing_history:
                    extra = f"  forcing {self.integrator.forcing_history[-1][1]:.4e}"
                if any(d.wm for d in self.integrator.data.values()):
                    extra += f"  u_tau(wm) {self.integrator.wall_friction_velocity():.5f}"
                if self.has_walls():
                    extra += self._log_forces()
                if dual:
                    self._write_subiterations()
                    nut = f" nut {sub[7]:.1e}" if self.turbulence is not None else ""
                    log.info("step %8d  t %.6e  dt %.3e  subits %d  drop %.1e%s  (%.1f s)%s", self.step, self.time, dt,
                             sub[3], sub[6], nut, el, extra)
                    continue
                log.info("step %8d  t %.6e  dt %.3e  res(rho,rhoE) %.3e %.3e  %.3g Mcell-steps/s%s",
                         self.step, self.time, dt, res[0], res[4], ncell * n / el / 1e6, extra)
                if not np.all(np.isfinite(res)):
                    raise FloatingPointError(f"non-finite residual at step {self.step}")
            if nsteps is None and t_end is None:
                break

    def start_motion(self) -> None:
        """Build the forced motion of the ``motion:`` block about the current grid (called by the first
        ``advance``, after a restart file has been read)."""
        from .grid.motion import MovingGrid
        from .structure.modes import HarmonicMotion

        self.harmonic = HarmonicMotion(self)
        t_prev = (self.restart_extra or {}).get("motion_t_prev") if self.step > 0 else None
        MovingGrid(self, self.harmonic.positions, None if t_prev is None else float(t_prev))
        h = self.harmonic
        log.info("motion: mode %s, omega %.6g (period %.6g, %.4g steps)", h.mode.name, h.omega, h.period,
                 h.period / self.cfg.run.dt)

    def run(self) -> None:
        """Run according to cfg.run: steps/t_end, output, restart cadence (solver.mode: les, urans),
        or the steady implicit iterations (solver.mode: rans), coupled with the beam when an
        aeroelastic block is given and followed by the linearized frequency domain analysis of an lfd
        block."""
        if self.cfg.solver.mode == "rans":
            steady = self.cfg.lfd is None or self.cfg.lfd.steady
            if self.cfg.aeroelastic is not None:
                from .aeroelastic import StaticAeroelastic

                ae = StaticAeroelastic(self)  # with the shape and incidence of the restart file, if any
                if steady:
                    ae.run()
            elif steady:
                self.run_steady()
            if self.cfg.lfd is not None:
                from .harmonic import LfdAnalysis

                LfdAnalysis(self).run()
            return
        cfg = self.cfg.run
        for history in (self.out_dir / n for n in ("forces.dat", "subiterations.dat", "motion.dat")):
            if self.step == 0:  # fresh run: start a new history
                history.unlink(missing_ok=True)
            elif history.exists():  # restart: append, dropping rows written after the restart step
                keep = [ln for ln in history.read_text().splitlines(keepends=True)
                        if ln.startswith("#") or int(ln.split()[0]) <= self.step]
                history.write_text("".join(keep))
        writer = SnapshotWriter(self.out_dir)
        self.write_output(writer)
        target = cfg.steps if cfg.steps > 0 else None
        chunk_points = [c for c in (cfg.output_every, cfg.restart_every) if c > 0]
        while True:
            done = (target is not None and self.step >= target) or (
                cfg.t_end is not None and self.time >= cfg.t_end - 1e-14 * max(1.0, cfg.t_end))
            if done or (target is None and cfg.t_end is None):
                break
            n = min([c - self.step % c for c in chunk_points] + ([target - self.step] if target else []) or [10**9])
            self.advance(nsteps=n, t_end=cfg.t_end, log_every=cfg.log_every)
            if self.harmonic is not None:
                self.harmonic.write()
            if cfg.output_every and self.step % cfg.output_every == 0:
                self.write_output(writer)
                self.write_stats()
            if cfg.restart_every and self.step % cfg.restart_every == 0:
                self.write_restart(self.out_dir / f"restart_{self.step:08d}.npz")
                if cfg.restart_keep > 0:
                    for old in sorted(self.out_dir.glob("restart_[0-9]*.npz"))[:-cfg.restart_keep]:
                        old.unlink()
        if not cfg.output_every or self.step % cfg.output_every != 0:
            self.write_output(writer)
        self.write_stats()
        self._write_subiterations()
        if self.implicit is not None and self.implicit.unconverged:
            log.warning("dual time: %d of %d steps ended at rans.dual_time.max_subiterations before the unsteady "
                        "residual dropped by %g (subiterations.dat); rans.linear_solver: fgmres, a larger "
                        "rans.krylov_restart or a smaller run.dt converge faster", self.implicit.unconverged, len(self.implicit.steps),
                        self.cfg.rans.dual_time.tolerance)
        self.write_restart(self.out_dir / "restart_final.npz")

    def _write_subiterations(self) -> None:
        """Append the physical steps (ImplicitSolver.STEP_COLUMNS) not yet written to subiterations.dat."""
        imp = self.implicit
        if imp is None or self._steps_written >= len(imp.steps):
            return
        path = self.out_dir / "subiterations.dat"
        new = not path.exists()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as fh:
            if new:
                fh.write("# " + " ".join(imp.STEP_COLUMNS) + "  (dual time: unsteady residual of the first and last "
                         "subiteration; linear: sweeps, Krylov vectors or multigrid cycles)\n")
            for n, t, dt, sub, r0, r1, drop, nut, lin in imp.steps[self._steps_written:]:
                fh.write(f"{n} {t:.10e} {dt:.6e} {sub} {r0:.6e} {r1:.6e} {drop:.3e} {nut:.3e} {lin}\n")
        self._steps_written = len(imp.steps)

    def run_steady(self, max_iterations: int | None = None, write: bool = True) -> bool:
        """Implicit pseudo-time iterations to a steady state (numerics/implicit.py): until the
        residual has dropped by rans.tolerance, every rans.force_convergence criterion holds
        (post/convergence.py) or ``max_iterations`` (default rans.max_iterations). Writes the
        convergence history (convergence.dat), the force history (forces.dat: every log line and
        force sample) and, with ``write``, the final field and a restart. Returns True unless the
        iteration limit stopped the run."""
        from .post.convergence import ForceConvergence

        imp = self.implicit_solver()
        fc = ForceConvergence(self.cfg.rans.force_convergence)
        if fc and not self.has_walls():
            raise ValueError("rans.force_convergence needs wall boundaries (forces are integrated over walls)")
        monitor = stop = None
        sampled = {}  # iteration -> all criteria hold (each due iteration enters the windows once)

        def sample() -> bool:
            it = imp.iteration
            if it not in sampled:
                sampled.clear()
                sampled[it] = fc.add(it, self._force_row(step=it))
            return sampled[it]

        if self.has_walls():
            if imp.iteration == 0:  # fresh run: start a new force history
                (self.out_dir / "forces.dat").unlink(missing_ok=True)
                self._last_force = None

            def monitor():
                if fc.due(imp.iteration):
                    sample()  # the status in the log line includes this iteration
                text = self._force_summary(self._force_row(step=imp.iteration))
                return text + (f"  [{fc.status()}]" if fc else "")

        if fc:
            def stop():
                return fc.due(imp.iteration) and sample()

        converged = imp.run(max_iterations, log_every=self.cfg.run.log_every,
                            history_file=self.out_dir / "convergence.dat", monitor=monitor, stop=stop)
        self.step = imp.iteration
        drop = imp.history[-1][2] / imp.res0 if imp.history else float("nan")
        if imp.stop_reason == "stop":
            log.info("steady solver: forces converged after %d iterations (residual drop %.3e): %s",
                     self.step, drop, fc.status())
        else:
            log.info("steady solver %s after %d iterations (residual drop %.3e)",
                     "converged" if converged else "stopped", self.step, drop)
        if write:
            self.write_output()
            self.write_restart(self.out_dir / "restart_final.npz")
        return converged

    def interior(self, a: np.ndarray) -> np.ndarray:
        g = self.ng
        return a[g:-g, g:-g, g:-g]

    def parent_states(self, U: dict[int, wp.array] | None = None) -> list[np.ndarray]:
        """Assemble interior conservative states per parent block (float64): the current state, or
        the padded arrays ``U`` per sub-block (a time level)."""
        U = self.U if U is None else U
        out = [np.zeros(tuple(n - 1 for n in x.shape[:3]) + (5,)) for x in self.parent_blocks]
        for s in self.subs:
            lo, hi = s.lo, s.hi
            out[s.parent][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = self.interior(U[s.id].numpy())
        return out

    def load_parent_states(self, states: list[np.ndarray]) -> None:
        for s in self.subs:
            arr = np.zeros(s.padded_shape_cells(self.ng) + (5,))
            lo, hi = s.lo, s.hi
            g = self.ng
            arr[g:-g, g:-g, g:-g] = states[s.parent][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            self.set_state(s.id, arr)
        self.halo.exchange(self.U)

    # ---- I/O --------------------------------------------------------------------------------
    @property
    def out_dir(self) -> Path:
        p = Path(self.cfg.output.dir)
        return p if p.is_absolute() else self.cfg.case_dir / p

    def _build_overset(self, parents: list[SubBlock]):
        """Overset connectivity of the parent blocks (grid/overset.py) and its exchanger."""
        from .grid.overset import Component, build_overset, holes_from_iblank
        from .io.plot3d import read_plot3d_iblank
        from .parallel.overset import OversetExchanger

        cfg = self.cfg
        o = cfg.overset or OversetCfg()
        assign_boundary_conditions(parents, self.interfaces, cfg.boundaries, self.grid.labels)
        ovs = {(p.id, f) for p in parents for f, bc in p.face_bc.items() if bc.type == "overset"}
        walls = {(p.id, f) for p in parents for f, bc in p.face_bc.items() if bc.type in WALL_BC_TYPES}
        comps = []
        for c in o.components:
            blocks = set(c.blocks)
            if not blocks <= set(range(len(parents))):
                raise ValueError(f"overset component {c.name}: blocks {sorted(blocks)} not in 0..{len(parents) - 1}")
            comps.append(Component(c.name, sorted(blocks), sorted(w for w in walls if w[0] in blocks)))
        holes = None
        if o.import_holes:
            ib = read_plot3d_iblank(cfg.grid_path)
            if cfg.grid.extrude is not None or any(i is None for i in ib):
                raise ValueError("overset.import_holes needs a 3D grid file with IBLANK (not extruded)")
            holes = holes_from_iblank(self.grid, ib)
        t0 = _time.perf_counter()
        conn = build_overset(parents, self.interfaces, ovs, self.ng, overset_options(cfg), comps, holes, walls)
        st = conn.stats
        log.info("overset: %d field, %d receivers (+%d ghosts), %d holes, %d orphans (%.1f s)", st["field"],
                 st["receivers"], st["receiver_ghosts"], st["holes"], st["orphans"], _time.perf_counter() - t0)
        self.overset_connectivity = conn
        return OversetExchanger(self.subs, conn, self.ng)

    def wall_distance(self) -> WallDistance:
        """Distance from every padded cell centroid to the nearest wall (BVH selection, float64
        distance; see grid/wall_distance.py). Computed on first use."""
        if self._wall_distance is None:
            self._wall_distance = compute_wall_distance(self.subs, self.parent_blocks, self.prec, self.ng)
        return self._wall_distance

    def set_wall_distance(self, fn) -> None:
        """Replace the wall distance by ``fn(x) -> d`` at the padded cell centroids (verification,
        e.g. manufactured solutions without walls)."""
        from .grid.wall_distance import WallDistance, WallSurface

        d, face = {}, {}
        for sb in self.subs:
            xc = self.metrics[sb.id].xc.numpy().astype(np.float64)
            d[sb.id] = wp.array(np.asarray(fn(xc)).astype(self.prec.np_dtype), dtype=self.prec.scalar,
                                device=sb.device)
            face[sb.id] = wp.full(xc.shape[:3], -1, dtype=wp.int32, device=sb.device)
        self._wall_distance = WallDistance(face, d, WallSurface(np.zeros((0, 3)), np.zeros((0, 3), np.int32),
                                                                np.zeros(3)))

    def write_output(self, writer: SnapshotWriter | None = None) -> Path:
        """Volume fields (volume_fields(cfg), plus the cell volume and, with overset grids, iblank)
        as flow_*.vtm and, with output.surface_fields and walls, the surface fields as
        surface_*.vtm (one .pvd each)."""
        writer = writer or SnapshotWriter(self.out_dir)
        blocks = []
        fields = volume_fields(self.cfg)
        for s in self.subs:
            prim = self.gas.primitives(self.interior(self.U[s.id].numpy()).astype(np.float64))
            data = {k: prim[k] for k in fields if k in prim}
            data["volume"] = self.interior(self.metrics[s.id].vol.numpy()).astype(np.float64)
            if self.overset is not None:  # 1 field, 0 hole, -1 receiver
                data["iblank"] = self.interior(self.overset.iblank_host[s.id]).astype(np.float64)
            if "wall_distance" in fields:
                data["wall_distance"] = self.interior(self.wall_distance().d[s.id].numpy()).astype(np.float64)
            if "nut" in fields and self.turbulence is not None:
                data["nut"] = self.interior(self.turbulence.nut[s.id].numpy()).astype(np.float64)
            if "mut" in fields:  # eddy viscosity: RANS model or SGS model, as of the last residual
                data["mut"] = self.interior(self.integrator.data[s.id].mut.numpy()).astype(np.float64)
            blocks.append((f"block{s.parent}_part{s.id}", s.x, data))
        path = writer.write(self.step, self.time, blocks)
        if self.cfg.output.surface_fields and self.has_walls():
            self.write_surface()
        return path

    def write_surface(self) -> Path:
        """Wall faces as 2D structured grids with output.surface_fields (post/surface.py), one
        block per parent face (block{b}_{face}); ch only on isothermal walls."""
        from .post.surface import stanton, surface_data

        if self._surface_writer is None:
            self._surface_writer = SnapshotWriter(self.out_dir, basename="surface")
        q_inf = 0.5
        blocks = []
        for (b, f), wd in sorted(surface_data(self).items()):
            x = self.parent_blocks[b]
            ax = f // 2
            nodes = np.take(x, 0 if f % 2 == 0 else x.shape[ax] - 1, axis=ax)[:, :, None, :]
            avail = {"yplus": wd.yplus, "cf": wd.tau / q_inf, "cp": wd.cp, "p": wd.p, "T": wd.T, "q": wd.q}
            if wd.isothermal:
                avail["ch"] = stanton(self, wd)
            data = {k: avail[k][:, :, None] for k in self.cfg.output.surface_fields if k in avail}
            blocks.append((f"block{b}_{FACE_NAMES[f]}", nodes, data))
        return self._surface_writer.write(self.step, self.time, blocks)

    def write_restart(self, path: str | Path) -> None:
        """State per parent block, the wall-model state (tau_w, q: the equilibrium model resumes
        warm-started, as in an uninterrupted run) and, once sampling has started, the accumulated
        statistics sums (so long averaging windows survive interruptions). Dual time adds the previous
        time level and the last step, so BDF2 continues as in an uninterrupted run."""
        from .config import FACE_NAMES

        extra = {}
        I = self.integrator
        wm = {(sid, ax, sd): f for sid, d in I.data.items() for (ax, sd), f in d.wm.items()}
        if wm and all(f.warm for f in wm.values()):
            tw = self._parent_face_arrays({k: f.tw.numpy().astype(np.float64) for k, f in wm.items()})
            q = self._parent_face_arrays({k: f.q.numpy().astype(np.float64) for k, f in wm.items()})
            extra.update({f"wmtw{b:04d}_{FACE_NAMES[f]}": a for (b, f), a in tw.items()})
            extra.update({f"wmq{b:04d}_{FACE_NAMES[f]}": a for (b, f), a in q.items()})
        if I.stats_count > 0:
            extra["stats_count"] = I.stats_count
            extra.update({f"stats{b:04d}": a for b, a in enumerate(self._parent_stats_sums())})
            extra.update({f"wallsum{b:04d}_{FACE_NAMES[f]}": a for (b, f), a in self._parent_wall_sums().items()})
        if self.turbulence is not None:
            extra.update({f"nut{b:04d}": a for b, a in enumerate(self.turbulence.parent_nut())})
        if self.aeroelastic is not None:
            extra.update(self.aeroelastic.restart_extra())
        if I.dt_prev is not None:
            extra["dt_prev"] = I.dt_prev
            levels = self.parent_states({sid: d.U0 for sid, d in I.data.items()})
            extra.update({f"prev{b:04d}": a for b, a in enumerate(levels)})
            if self.turbulence is not None:
                levels = self.turbulence.parent_nut(self.turbulence.nut_n)
                extra.update({f"prevnut{b:04d}": a for b, a in enumerate(levels)})
            if self.motion is not None and self.motion.t_prev is not None:
                extra["motion_t_prev"] = self.motion.t_prev
        write_restart(path, self.step, self.time, self.parent_states(), self.prec.name, extra)

    def read_restart(self, path: str | Path) -> None:
        from .config import FACE_NAMES

        self.step, self.time, states, extra = read_restart(path, with_extra=True)
        self.restart_extra = extra  # e.g. the aeroelastic state (aeroelastic.py)
        self.load_parent_states(states)
        if self.turbulence is not None and "nut0000" in extra:
            self.turbulence.load_parent_nut([extra[f"nut{b:04d}"] for b in range(len(states))])
        if self.cfg.solver.mode == "urans" and not self._load_time_level(len(states), extra):
            log.info("restart: no previous time level in %s (steady run): starting at step 0, t = 0 with BDF1", path)
            self.step, self.time = 0, 0.0
            return
        for d in self.integrator.data.values():
            s = d.sub
            for (ax, side), f in d.wm.items():
                key = f"{s.parent:04d}_{FACE_NAMES[2 * ax + side]}"
                if f"wmtw{key}" in extra:
                    sl = self._wall_slices(s, ax)
                    f.tw = wp.array(np.ascontiguousarray(extra[f"wmtw{key}"][sl]).astype(self.prec.np_dtype),
                                    dtype=self.prec.vec3, device=s.device)
                    f.q = wp.array(np.ascontiguousarray(extra[f"wmq{key}"][sl]).astype(self.prec.np_dtype),
                                   dtype=self.prec.scalar, device=s.device)
                    f.warm = True
        if "stats_count" not in extra:
            return
        cell, wall = {}, {}
        for s in self.subs:
            lo, hi = s.lo, s.hi
            cell[s.id] = extra[f"stats{s.parent:04d}"][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        for sid, d in self.integrator.data.items():
            s = d.sub
            for ax, side in d.wm:
                key = f"wallsum{s.parent:04d}_{FACE_NAMES[2 * ax + side]}"
                if key in extra:
                    wall[(sid, ax, side)] = extra[key][self._wall_slices(s, ax)]
        self.integrator.set_stats_sums(int(extra["stats_count"]), cell, wall)
        log.info("restart: resumed statistics with %d samples", int(extra["stats_count"]))

    def _load_time_level(self, nblocks: int, extra: dict) -> bool:
        """Dual time: the previous time level and step of a restart file; False if it has none."""
        I, T = self.integrator, self.turbulence
        if "dt_prev" not in extra or (T is not None and "prevnut0000" not in extra):
            return False
        g = self.ng
        for s in self.subs:
            arr = np.zeros(s.padded_shape_cells(g) + (5,))
            lo, hi = s.lo, s.hi
            arr[g:-g, g:-g, g:-g] = extra[f"prev{s.parent:04d}"][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            I.data[s.id].U0 = wp.array(arr.astype(self.prec.np_dtype), dtype=self.prec.vec5, device=s.device)
        if T is not None:
            T.load_parent_nut([extra[f"prevnut{b:04d}"] for b in range(nblocks)], into=T.nut_n)
        I.dt_prev = float(extra["dt_prev"])
        return True

    # ---- diagnostics ------------------------------------------------------------------------
    def summary(self) -> str:
        from .config import FACE_NAMES

        lines = [
            f"precision        : {self.prec.name}",
            f"devices          : {self.devices}",
            f"parent blocks    : {[tuple(x.shape[:3]) for x in self.parent_blocks]} (nodes)",
        ]
        split = any(o != (b, (0, 0, 0)) for b, o in enumerate(self.grid.origin))
        for b, x in enumerate(self.parent_blocks):
            fb, lo = self.grid.origin[b]
            lab = {FACE_NAMES[f]: "/".join(v) for f, v in sorted(self.grid.labels[b].items())}
            if fb < 0:
                lines.append(f"  parent {b:3d} = off-body brick, patches {lab}")
            elif split or lab:
                rng = ", ".join(f"{l}:{l + n - 1}" for l, n in zip(lo, x.shape[:3]))
                lines.append(f"  parent {b:3d} = file block {fb} nodes [{rng}] patches {lab}")
        lines += [
            f"total cells      : {sum(s.ncells for s in self.subs):,}",
            f"sub-blocks       : {len(self.subs)}",
        ]
        for s in self.subs:
            bcs = {FACE_NAMES[f]: b.type for f, b in s.face_bc.items()}
            lines.append(f"  sub {s.id:3d} parent {s.parent} cells {s.nc} on {s.device} bc {bcs}")
        lines.append(f"device load      : {self.device_load}")
        if self.line_axes is not None:
            lines.append(f"line axes        : {['ijk'[a] for a in self.line_axes]} (kept whole by the partitioner)")
        if self.cfg.implicit:
            r = self.cfg.rans
            from .numerics.implicit import jacobian_type

            lines.append(f"implicit solver  : {r.smoother}, {r.sweeps} sweeps, {jacobian_type(self.cfg)} Jacobian "
                         f"x {r.implicit_dissipation} (floor {r.jacobian_entropy_fix:g}), turbulence {r.turbulence}, "
                         f"residual {self.prec.name} / solve {r.solve_precision}, CFL {r.cfl_start:g} -> {r.cfl_max:g}")
            if self.cfg.solver.mode == "urans":
                q = r.dual_time
                lines.append(f"dual time        : {q.scheme}, dt {self.cfg.run.dt:g}, {q.min_subiterations} to "
                             f"{q.max_subiterations} subiterations, drop {q.tolerance:g}, CFL from {q.cfl_start:g}")
        nper = sum(1 for i in self.interfaces if i.periodic)
        lines.append(f"block interfaces : {len(self.interfaces)} one-sided ({nper} periodic)")
        gcl = max(m.gcl_max() for m in self.metrics.values())
        vmin = min(m.min_volume(self.ng) for m in self.metrics.values())
        lines.append(f"GCL max residual : {gcl:.3e} (relative)")
        lines.append(f"min cell volume  : {vmin:.6e}")
        lines.append(f"setup time       : {self.setup_time:.2f} s")
        return "\n".join(lines)
