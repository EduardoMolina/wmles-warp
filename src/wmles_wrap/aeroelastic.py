"""Wing mesh deformation and static aeroelastic coupling (R8).

- ``WingDeformation``: the moving wall nodes follow a beam axis through the transfer operator of
  structure/transfer.py (with a C1 ramp to zero at the wing-fuselage junction), and the volume
  follows by IDW (grid/deform.py). Always from the jig grid: X = X_jig + IDW(delta).
- ``apply_prescribed``: R8 step 1, the deflection tables of ``deform.tables``.
- ``StaticAeroelastic``: RANS loads on the wing -> linear beam (structure/beam.py) -> relaxed
  displacement -> deformed grid -> RANS, with an optional C_L driver on the angle of attack.

Units: grid-file coordinates x_file, solver (nondimensional) coordinates x* = x_file * grid_scale,
structure coordinates x_s = deform.axis.scale * x_file. Nondimensional forces are in units of
rho_inf U_inf^2 (1 nondimensional length)^2, so a force of the model is 2 q_inf (k)^2 F* with
k = scale / grid_scale the structure length of one nondimensional length.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .grid.connectivity import assign_boundary_conditions, parent_blocks_as_subs
from .grid.deform import MOVING, IdwParams, MeshDeformer, classify_faces
from .structure.beam import BeamModel
from .structure.bdf import read_model
from .structure.transfer import BeamAxis, prescribed_node_dofs, smoothstep

log = logging.getLogger("wmles_wrap")


def _axis_index(name: str) -> int:
    return "xyz".index(name)


def beam_axis_grids(beam: BeamModel, span_axis: int) -> list[int]:
    """Grid ids of the CBEAM element ends, ordered along the span axis."""
    gids = sorted({g for e in beam.model.beams for g in (e.ga, e.gb)}, key=lambda g: beam.model.grids[g][span_axis])
    return gids


@dataclass
class Station:
    """A beam axis node with its RBE2 leading/trailing edge points (if any), for the output."""

    gid: int
    le: int | None
    te: int | None


class WingDeformation:
    def __init__(self, solver, beam: BeamModel | None = None):
        cfg = solver.cfg
        d = cfg.deform
        if d is None:
            raise ValueError("WingDeformation needs a deform: block")
        self.s = solver
        self.cfg = d
        self.span = _axis_index(d.span_axis)
        self.up = _axis_index(d.up_axis)
        self.scale = d.axis.scale
        self.k = d.axis.scale / cfg.grid_scale  # structure length per nondimensional length
        self.beam = beam
        if d.axis.bdf is not None:
            if beam is None:
                self.beam = beam = BeamModel(read_model(cfg.case_dir / d.axis.bdf))
            self.gids = beam_axis_grids(beam, self.span)
            nodes = np.array([beam.model.grids[g] for g in self.gids])
        else:
            self.gids = None
            nodes = np.asarray(d.axis.points, dtype=np.float64) * self.scale
        self.axis = BeamAxis(nodes, self.span)
        s_root, s_tip = self.axis.s[0], self.axis.s[-1]
        self.semispan = d.semispan * self.scale if d.semispan is not None else s_tip  # structure units
        self.junction = d.junction * self.scale if d.junction is not None else s_root
        # boundary faces and their roles, on the jig grid
        parents = parent_blocks_as_subs(solver.parent_blocks)
        assign_boundary_conditions(parents, solver.interfaces, cfg.boundaries, solver.grid.labels)
        self.faces = classify_faces(parents, solver.interfaces, d.blocks)
        idw = d.idw
        self.deformer = MeshDeformer([x.copy() for x in solver.parent_blocks], self.faces,
                                     IdwParams(idw.a, idw.b, idw.alpha, idw.farfield_stride),
                                     device=solver.devices[0])
        P = self.deformer.moving_points * self.k
        self.H = self.axis.transfer(P)
        self.ramp = smoothstep(P[:, self.span], self.junction, d.ramp * self.semispan)
        log.info("deform: %d moving wall nodes, %d IDW sources, %d axis nodes, junction %.6g, ramp %.6g "
                 "(structure units)", self.deformer.n_moving, self.deformer.n_sources, self.axis.n,
                 self.junction, d.ramp * self.semispan)

    # ---- displacements ------------------------------------------------------------------------
    def node_dofs(self, u: np.ndarray) -> np.ndarray:
        """(n_axis, 6) axis-node DOFs from a full beam displacement vector."""
        return np.array([u[self.beam.dofs(g)] for g in self.gids])

    def surface_displacement(self, q: np.ndarray) -> np.ndarray:
        """Nondimensional displacements of the moving wall nodes for axis-node DOFs q (structure
        units)."""
        return self.ramp[:, None] * self.H.apply(q) / self.k

    def blocks(self, q: np.ndarray) -> list[np.ndarray]:
        return self.deformer.deform(self.surface_displacement(q))

    def prescribed_dofs(self) -> np.ndarray:
        t = self.cfg.tables
        sc = self.scale
        return prescribed_node_dofs(self.axis, np.asarray(t.eta), np.asarray(t.w) * sc, np.asarray(t.theta),
                                    self.semispan, self.up, None if t.v is None else np.asarray(t.v) * sc)

    # ---- loads ------------------------------------------------------------------------------
    def node_loads(self, q_inf: float) -> np.ndarray:
        """(n_axis, 6) forces and moments [structure units] of the fluid on the moving walls
        outboard of the junction (gauge pressure plus shear, current geometry)."""
        from .post.surface import surface_data

        s = self.s
        P, F = [], []
        for key, wd in surface_data(s).items():
            if self.faces.get(key) != MOVING:
                continue
            xs = wd.xf.reshape(-1, 3) * self.k
            f = wd.face_forces(s.gas.R).reshape(-1, 3)
            keep = xs[:, self.span] >= self.junction
            P.append(xs[keep])
            F.append(f[keep])
        if not P:
            return np.zeros((self.axis.n, 6))
        P, F = np.concatenate(P), np.concatenate(F)
        return self.axis.transfer(P).transpose(F * 2.0 * q_inf * self.k**2)

    # ---- output -------------------------------------------------------------------------------
    def stations(self) -> list[Station]:
        out = []
        ec = np.cross(np.eye(3)[self.span], np.eye(3)[self.up])
        rbe = {r.gn: r.gm for r in self.beam.model.rbe2} if self.beam is not None else {}
        for g in self.gids or []:
            le = te = None
            gm = rbe.get(g, [])
            if len(gm) == 2:
                c = [self.beam.model.grids[m] @ ec for m in gm]
                le, te = (gm[0], gm[1]) if c[0] < c[1] else (gm[1], gm[0])
            out.append(Station(g, le, te))
        return out

    def station_table(self, u: np.ndarray) -> tuple[list[str], np.ndarray]:
        """Columns: eta, span coordinate, axis-node bending (up) and twist about the span axis
        [deg]; with RBE2 leading/trailing edge points, their bending and the streamwise twist
        atan((w_LE - w_TE) / chord) [deg] (nose-up positive), as measured in wind tunnels."""
        ec = np.cross(np.eye(3)[self.span], np.eye(3)[self.up])
        names = ["eta", "s", "w_axis", "twist_axis_deg", "w_le", "w_te", "twist_deg"]
        rows = []
        for st in self.stations():
            x = self.beam.model.grids[st.gid]
            ug = u[self.beam.dofs(st.gid)]
            row = [x[self.span] / self.semispan, x[self.span], ug[self.up], np.degrees(ug[3 + self.span])]
            if st.le is not None:
                ul, ut = u[self.beam.dofs(st.le)], u[self.beam.dofs(st.te)]
                chord = (self.beam.model.grids[st.te] - self.beam.model.grids[st.le]) @ ec
                row += [ul[self.up], ut[self.up], np.degrees(np.arctan2(ul[self.up] - ut[self.up], chord))]
            else:
                row += [np.nan] * 3
            rows.append(row)
        return names, np.array(rows)


def apply_prescribed(solver) -> WingDeformation:
    """R8 step 1: deform the solver's grid with the deform.tables deflection."""
    w = WingDeformation(solver)
    solver.update_grid(w.blocks(w.prescribed_dofs()))
    return w


class StaticAeroelastic:
    """Loosely coupled static aeroelastic solution (see the module docstring)."""

    def __init__(self, solver):
        cfg = solver.cfg
        self.s = solver
        self.cfg = cfg.aeroelastic
        beam = BeamModel(read_model(cfg.case_dir / cfg.deform.axis.bdf), shear=self.cfg.shear == "bdf")
        self.beam = beam
        self.wing = WingDeformation(solver, beam)
        self.u = np.zeros(beam.n)
        self.cycle = 0
        self.history: list[dict] = []
        self.angle_name = "beta" if cfg.flow.lift_axis == "z" else "alpha"
        extra = getattr(solver, "restart_extra", None) or {}
        if "ae_u" in extra:
            self.u = np.asarray(extra["ae_u"], dtype=np.float64)
            self.cycle = int(extra.get("ae_cycle", 0))
            solver.set_incidence(alpha=float(extra["ae_alpha"]), beta=float(extra["ae_beta"]))
            solver.update_grid(self.wing.blocks(self.wing.node_dofs(self.u)))
            log.info("aeroelastic: restarted at cycle %d, %s = %.6g", self.cycle, self.angle_name, self.angle)
        solver.aeroelastic = self

    @property
    def angle(self) -> float:
        return float(getattr(self.s.cfg.flow, self.angle_name))

    def restart_extra(self) -> dict:
        f = self.s.cfg.flow
        return {"ae_u": self.u, "ae_cycle": self.cycle, "ae_alpha": f.alpha, "ae_beta": f.beta}

    def load_vector(self) -> np.ndarray:
        nodal = self.wing.node_loads(self.cfg.q_inf)
        f = np.zeros(self.beam.n)
        for i, g in enumerate(self.wing.gids):
            f[self.beam.dofs(g)] += nodal[i]
        return f

    def check_loads(self, f: np.ndarray, u: np.ndarray, cl: float) -> float:
        """Lift of the beam load vector f [structure force units] (logged with q_inf S_ref, so a unit
        error in aeroelastic.q_inf shows in the first cycle); warns when the unrelaxed beam response u
        deflects by more than 10 % of the semispan (outside the linear range)."""
        lift_dir = self.s.force_axes()[1]
        lift = float(f.reshape(-1, 6)[:, :3].sum(0) @ lift_dir)
        ref_area = self.s.cfg.flow.ref_area
        msg = f"aeroelastic: beam lift {lift:.6g} (structure force units, q_inf = {self.cfg.q_inf:.6g})"
        if ref_area:
            qs = self.cfg.q_inf * ref_area * self.wing.k**2
            msg += f"; C_L q_inf S_ref = {cl * qs:.6g} (q_inf S_ref = {qs:.6g}, S_ref = ref_area k^2)"
        log.info(msg)
        dmax = float(np.abs(u.reshape(-1, 6)[:, :3]).max())
        if dmax > 0.1 * self.wing.semispan:
            log.warning("aeroelastic: beam deflection %.4g = %.0f %% of the semispan %.4g, outside the linear "
                        "range: check aeroelastic.q_inf (force / length^2 in the beam units, e.g. psi for an "
                        "inch-lbf beam)", dmax, 100.0 * dmax / self.wing.semispan, self.wing.semispan)
        return lift

    def _tip(self, u: np.ndarray) -> tuple[float, float]:
        g = self.wing.gids[-1]
        ug = u[self.beam.dofs(g)]
        return float(ug[self.wing.up]), float(np.degrees(ug[3 + self.wing.span]))

    def run(self) -> bool:
        a = self.cfg
        s = self.s
        out = s.out_dir
        out.mkdir(parents=True, exist_ok=True)
        hist = out / "aeroelastic.dat"
        if self.cycle == 0:
            hist.write_text("# cycle iteration " + self.angle_name
                            + " CL CD CMy tip_w tip_twist_deg omega du_rel beam_lift\n")
        omega = a.omega
        r_prev = None
        prev_angle = prev_cl = None
        converged = False
        while self.cycle < a.coupling_iterations:
            self.cycle += 1
            n = a.initial_iterations if self.cycle == 1 and a.initial_iterations else a.inner_iterations
            s.run_steady(max_iterations=n, write=False)
            c = s.force_coefficients()
            cl, cd, cmy = float(c[3]), float(c[4]), float(c[10])
            f = self.load_vector()
            u_new = self.beam.solve(f)
            beam_lift = self.check_loads(f, u_new, cl)
            r = u_new - self.u
            if a.relaxation == "aitken" and r_prev is not None:
                dr = r - r_prev
                den = float(dr @ dr)
                if den > 0.0:
                    omega = float(np.clip(-omega * float(r_prev @ dr) / den, 0.05, 1.0))
            trans = np.concatenate([np.arange(6 * i, 6 * i + 3) for i in range(len(self.beam.gids))])
            du_rel = float(np.abs(r[trans]).max() / max(np.abs(u_new[trans]).max(), 1e-300))
            self.u = self.u + omega * r
            r_prev = r
            s.update_grid(self.wing.blocks(self.wing.node_dofs(self.u)))
            cl_ok = True
            if a.cl_target is not None:
                cl_ok = abs(cl - a.cl_target) <= a.cl_tolerance
                slope = a.cl_slope
                ang = self.angle
                if prev_angle is not None and abs(ang - prev_angle) > 1e-9:
                    est = (cl - prev_cl) / (ang - prev_angle)
                    slope = float(np.clip(est, 0.3 * a.cl_slope, 3.0 * a.cl_slope))
                prev_angle, prev_cl = ang, cl
                if not cl_ok:
                    step = float(np.clip((a.cl_target - cl) / slope, -a.max_angle_step, a.max_angle_step))
                    s.set_incidence(**{self.angle_name: ang + step})
            tw, tt = self._tip(self.u)
            with hist.open("a") as fh:
                fh.write(f"{self.cycle:5d} {s.step:7d} {self.angle:.8f} {cl:.8f} {cd:.8f} {cmy:.8f} "
                         f"{tw:.8e} {tt:.8e} {omega:.4f} {du_rel:.4e} {beam_lift:.8e}\n")
            log.info("aeroelastic cycle %d: %s = %.5f, CL = %.6f, CD = %.6f, tip w = %.5g, tip twist = %.4f deg, "
                     "omega = %.3f, du/u = %.3e", self.cycle, self.angle_name, self.angle, cl, cd, tw, tt, omega,
                     du_rel)
            self.history.append({"cycle": self.cycle, "cl": cl, "cd": cd, "du_rel": du_rel})
            if du_rel <= a.tolerance and cl_ok:
                converged = True
                break
        log.info("aeroelastic coupling %s after %d cycles; converging the flow on the final shape",
                 "converged" if converged else "stopped", self.cycle)
        s.run_steady(write=False)
        self.write_results()
        s.write_output()
        s.write_restart(out / "restart_final.npz")
        return converged

    def write_results(self) -> None:
        out = self.s.out_dir
        names, tab = self.wing.station_table(self.u)
        np.savetxt(out / "deflection.dat", tab, fmt="%.8e",
                   header=f"{self.angle_name} = {self.angle:.8f} (structure length units, deg)\n" + " ".join(names))
        with (out / "beam_displacements.dat").open("w") as fh:
            fh.write("# grid T1 T2 T3 R1 R2 R3 (structure units, rad)\n")
            for g, d in self.beam.grid_displacements(self.u).items():
                fh.write(f"{g:8d} " + " ".join(f"{v:.8e}" for v in d) + "\n")


# ---- deformed grid files ------------------------------------------------------------------------

def file_blocks(solver) -> list[np.ndarray]:
    """The solver's (possibly deformed) parent blocks assembled back into the grid-file blocks, in
    grid-file units (undoes patch splitting, scaling and the k flip)."""
    cfg = solver.cfg
    if cfg.grid.extrude is not None:
        raise ValueError("cannot write a deformed grid of an extruded 2D grid")
    grid = solver.grid
    nfile = 1 + max(fb for fb, _ in grid.origin)
    shapes = [[0, 0, 0] for _ in range(nfile)]
    for (fb, off), x in zip(grid.origin, grid.blocks):
        for a in range(3):
            shapes[fb][a] = max(shapes[fb][a], off[a] + x.shape[a])
    out = [np.zeros(tuple(sh) + (3,)) for sh in shapes]
    for b, ((fb, off), x) in enumerate(zip(grid.origin, grid.blocks)):
        y = (x[:, :, ::-1] if b in grid.flipped else x) / cfg.grid_scale
        out[fb][off[0]:off[0] + y.shape[0], off[1]:off[1] + y.shape[1], off[2]:off[2] + y.shape[2]] = y
    return out


def write_grid(solver, path: str | Path) -> Path:
    """Write the solver's grid in the grid-file layout: Plot3D (.p3d/.xyz/.x: double precision
    binary) or, for a CGNS/HDF5 input, a copy of the input with the coordinates replaced (BCs and
    interfaces kept)."""
    from .io.plot3d import write_plot3d

    path = Path(path)
    blocks = file_blocks(solver)
    cfg = solver.cfg
    if path.suffix.lower() == ".cgns":
        if cfg.grid.format != "cgns":
            raise ValueError("a .cgns output needs a CGNS input grid (its tree is copied)")
        import h5py

        from .io.cgns import read_cgns

        with open(cfg.grid_path, "rb") as fh:
            if not fh.read(8).startswith(b"\x89HDF"):
                raise ValueError("CGNS output needs a CGNS/HDF5 input (ADF is not supported)")
        _, _, zones = read_cgns(cfg.grid_path, base=cfg.grid.base)
        shutil.copyfile(cfg.grid_path, path)
        with h5py.File(path, "r+") as f:
            bases = [k for k in f.keys() if isinstance(f[k], h5py.Group)
                     and f[k].attrs.get("label", b"") in (b"CGNSBase_t", "CGNSBase_t")]
            base = cfg.grid.base or bases[0]
            for z, x in zip(zones, blocks):
                gc = f[base][z]["GridCoordinates"]
                for c, name in enumerate(("CoordinateX", "CoordinateY", "CoordinateZ")):
                    ds = gc[name][" data"]
                    ds[...] = x[..., c].T.astype(ds.dtype)
    else:
        write_plot3d(path, blocks)
    return path
