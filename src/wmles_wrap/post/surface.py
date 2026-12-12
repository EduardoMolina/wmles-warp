"""Surface quantities on walls: pressure, shear stress, heat flux, y+, C_p, C_f, forces, moments.

Host-side float64 evaluation. Only the cell layers next to each wall face are copied from the
devices (no full-field transfers), so the force monitor can run every ``log_every`` iterations.

Resolved (no-slip) walls (``wall``, and ``wall_modeled`` with ``wall_model.type: none``): the
wall-normal derivatives of velocity and temperature use the first two cell centroids (``order=2``,
one-sided quadratic through the wall value: df/dn = (df_1 d_2^2 - df_2 d_1^2) / (d_1 d_2 (d_2 - d_1)),
df_k = f_k - f_wall) or the first cell only (``order=1``, df_1 / d_1, the value the solver's wall
flux uses with mirrored ghosts; also used on one-cell-thick blocks). d_k is the normal distance of cell centroid k from the wall face.
Wall pressure and (adiabatic) wall temperature are extrapolated with zero normal gradient to the
same order.

Wall-modeled faces (``wall_modeled`` with a wall model): the modeled tau_w and q of the last
evaluation, the first-cell pressure (the slip-mirror ghost has zero normal pressure gradient, as
in the solver's force kernel) and T_w = T_wall (isothermal) or the first-cell temperature
(adiabatic; the model does not store its wall temperature, and in the inner layer of an adiabatic
wall T is close to it).

Nondimensional: free-stream rho = |u| = T = 1, so q_inf = 1/2, C_f = tau / q_inf and
C_p = (p_w - p_inf) / q_inf. Heat flux q = k dT/dn with n into the fluid (positive into the wall).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..grid.wall_distance import wall_faces


@dataclass
class WallData:
    xf: np.ndarray  # (n1, n2, 3) face centroids
    S: np.ndarray  # (n1, n2, 3) area vectors, pointing into the fluid
    p: np.ndarray  # (n1, n2) wall pressure
    T: np.ndarray  # (n1, n2) wall temperature
    tau: np.ndarray  # (n1, n2, 3) shear stress exerted by the fluid on the wall
    cf: np.ndarray  # (n1, n2) |tau| / q_inf, signed by tau . t_ref when a reference direction is given
    cp: np.ndarray  # (n1, n2)
    q: np.ndarray | None = None  # (n1, n2) heat flux into the wall, k dT/dn (0 on adiabatic walls)
    yplus: np.ndarray | None = None  # (n1, n2) first cell centroid in wall units
    isothermal: bool = False
    modeled: bool = False

    def force(self, p_inf: float) -> np.ndarray:
        """Total force (3,) of the fluid on this face: shear plus pressure relative to p_inf."""
        return self.face_forces(p_inf).reshape(-1, 3).sum(axis=0)

    def face_forces(self, p_inf: float) -> np.ndarray:
        """(n1, n2, 3) force of the fluid on each wall face."""
        A = np.linalg.norm(self.S, axis=-1)[..., None]
        return self.tau * A - (self.p - p_inf)[..., None] * self.S


def _centroids(x: np.ndarray, ax: int, layers: tuple[int, ...]) -> list[np.ndarray]:
    """Cell centroids (8-node averages) of cell layers normal to axis ax."""
    out = []
    for c in layers:
        xs = np.take(x, [c, c + 1], axis=ax)
        cc = 0.125 * sum(xs[i:xs.shape[0] - 1 + i, j:xs.shape[1] - 1 + j, k:xs.shape[2] - 1 + k]
                         for i in (0, 1) for j in (0, 1) for k in (0, 1))
        out.append(np.take(cc, 0, axis=ax))
    return out


def wall_layers(solver, b: int, f: int, nlayers: int) -> list[np.ndarray]:
    """Conservative states (n_t1, n_t2, 5), float64, of the first ``nlayers`` cell layers next to
    face f of parent block b, copied from the devices one layer slice per sub-block."""
    ax, side, g = f // 2, f % 2, solver.ng
    pnc = [n - 1 for n in solver.parent_blocks[b].shape[:3]]
    t = [a for a in range(3) if a != ax]
    out = [np.zeros((pnc[t[0]], pnc[t[1]], 5)) for _ in range(nlayers)]
    for s in solver.subs:
        if s.parent != b or (s.lo[ax] != 0 if side == 0 else s.hi[ax] != pnc[ax]):
            continue
        nc = s.nc
        if nc[ax] < nlayers:
            raise ValueError(f"wall data needs {nlayers} cells normal to block {b} face {f} "
                             f"(sub-block {s.id} has {nc[ax]})")
        for lay in range(nlayers):
            i = g + lay if side == 0 else g + nc[ax] - 1 - lay
            sl = [slice(g, g + n) for n in nc]
            sl[ax] = slice(i, i + 1)
            a = solver.U[s.id][tuple(sl)].numpy()
            out[lay][solver._wall_slices(s, ax)] = np.take(a, 0, axis=ax).astype(np.float64)
    return out


def _face_bcs(solver) -> dict[tuple[int, int], object]:
    return {(s.parent, f): bc for s in solver.subs for f, bc in s.face_bc.items() if bc is not None}


def modeled_faces(solver) -> set[tuple[int, int]]:
    """(parent block, face) of the wall-modeled faces (with a wall model active)."""
    subs = {s.id: s for s in solver.subs}
    return {(subs[sid].parent, 2 * ax + side) for sid, d in solver.integrator.data.items() for ax, side in d.wm}


def _free_stream(solver, direction):
    gas, cfg = solver.gas, solver.cfg
    rho, u, v, w, T = gas.freestream(cfg.flow.alpha, cfg.flow.beta)
    p_inf, q_inf = rho * gas.R * T, 0.5 * rho * (u * u + v * v + w * w)
    tref = np.asarray(direction if direction is not None else (u, v, w), dtype=np.float64)
    return p_inf, q_inf, tref / np.linalg.norm(tref)


def _finish(solver, xf, S, d1, pw, Tw, tau, q, tref, p_inf, q_inf, bc, modeled) -> WallData:
    gas = solver.gas
    rho_w = pw / (gas.R * Tw)
    yplus = rho_w * np.sqrt(np.linalg.norm(tau, axis=-1) / rho_w) * d1 / gas.mu(Tw)
    sgn = np.where(np.sum(tau * tref, axis=-1) < 0, -1.0, 1.0)
    return WallData(xf, S, pw, Tw, tau, sgn * np.linalg.norm(tau, axis=-1) / q_inf, (pw - p_inf) / q_inf,
                    q=q, yplus=yplus, isothermal=bc.thermal == "isothermal", modeled=modeled)


def wall_data(solver, order: int = 2, direction=None) -> dict[tuple[int, int], WallData]:
    """(parent block, face) -> WallData on every resolved (no-slip) wall face. ``direction`` (3,)
    signs C_f by the shear component along it (default: the free-stream direction)."""
    gas = solver.gas
    p_inf, q_inf, tref = _free_stream(solver, direction)
    bcs = _face_bcs(solver)
    skip = modeled_faces(solver)
    out = {}
    for b, f in wall_faces(solver.subs):
        if (b, f) in skip:
            continue
        x = solver.parent_blocks[b]
        ax, side = f // 2, f % 2
        nc = x.shape[ax] - 1
        o = min(order, nc)  # one-cell-thick blocks: first-cell derivative
        xf, S = solver._wall_face_geometry(b, f)
        n = S / np.linalg.norm(S, axis=-1, keepdims=True)
        lay = ((0, 1) if side == 0 else (nc - 1, nc - 2))[:o]
        c = _centroids(x, ax, lay)
        d1 = np.sum((c[0] - xf) * n, axis=-1)
        d2 = np.sum((c[-1] - xf) * n, axis=-1)
        Ws = [gas.primitives(U) for U in wall_layers(solver, b, f, o)]
        W1, W2 = Ws[0], Ws[-1]
        bc = bcs[(b, f)]
        uw = np.asarray(bc.params.get("u_wall", (0.0, 0.0, 0.0)), dtype=np.float64)
        vg = solver.wall_velocity(b, f)
        if vg is not None:  # moving grid: shear from the velocity relative to the wall
            uw = uw + vg
        du1 = np.stack([W1["u"], W1["v"], W1["w"]], -1) - uw
        du2 = np.stack([W2["u"], W2["v"], W2["w"]], -1) - uw
        def ddn(f1, f2):
            """Wall-normal derivative from the differences to the wall value (scalars or vectors)."""
            e = (lambda a: a[..., None]) if f1.ndim > d1.ndim else (lambda a: a)
            if o == 2:
                return (f1 * e(d2 * d2) - f2 * e(d1 * d1)) / e(d1 * d2 * (d2 - d1))
            return f1 / e(d1)

        def zg(a1, a2):
            """Wall value with zero normal gradient."""
            return (a1 * d2 * d2 - a2 * d1 * d1) / (d2 * d2 - d1 * d1) if o == 2 else a1

        dudn = ddn(du1, du2)
        pw = zg(W1["p"], W2["p"])
        iso = bc.thermal == "isothermal"
        Tw = np.full_like(pw, float(bc.T_wall)) if iso else zg(W1["T"], W2["T"])
        dudn_t = dudn - np.sum(dudn * n, axis=-1, keepdims=True) * n
        mu = gas.mu(Tw)
        tau = mu[..., None] * dudn_t
        q = mu * gas.cp / gas.prandtl * ddn(W1["T"] - Tw, W2["T"] - Tw) if iso else np.zeros_like(pw)
        out[(b, f)] = _finish(solver, xf, S, d1, pw, Tw, tau, q, tref, p_inf, q_inf, bc, False)
    return out


def modeled_wall_data(solver, direction=None) -> dict[tuple[int, int], WallData]:
    """(parent block, face) -> WallData on every wall-modeled face, from the modeled tau_w and q."""
    gas, I = solver.gas, solver.integrator
    p_inf, q_inf, tref = _free_stream(solver, direction)
    bcs = _face_bcs(solver)
    tw = solver._parent_face_arrays({(sid, ax, side): f.tw.numpy().astype(np.float64)
                                     for sid, d in I.data.items() for (ax, side), f in d.wm.items()})
    qw = solver._parent_face_arrays({(sid, ax, side): f.q.numpy().astype(np.float64)
                                     for sid, d in I.data.items() for (ax, side), f in d.wm.items()})
    out = {}
    for (b, f) in sorted(tw):
        x = solver.parent_blocks[b]
        ax, side = f // 2, f % 2
        xf, S = solver._wall_face_geometry(b, f)
        n = S / np.linalg.norm(S, axis=-1, keepdims=True)
        (c1,) = _centroids(x, ax, (0 if side == 0 else x.shape[ax] - 2,))
        d1 = np.sum((c1 - xf) * n, axis=-1)
        W1 = gas.primitives(wall_layers(solver, b, f, 1)[0])
        bc = bcs[(b, f)]
        Tw = np.full_like(W1["T"], float(bc.T_wall)) if bc.thermal == "isothermal" else W1["T"]
        out[(b, f)] = _finish(solver, xf, S, d1, W1["p"], Tw, tw[(b, f)], qw[(b, f)], tref, p_inf, q_inf,
                              bc, True)
    return out


def surface_data(solver, direction=None) -> dict[tuple[int, int], WallData]:
    """All wall faces: resolved (two-cell derivatives) and wall-modeled."""
    return {**wall_data(solver, direction=direction), **modeled_wall_data(solver, direction=direction)}


def loads(walls: dict[tuple[int, int], WallData], p_inf: float, center) -> tuple[np.ndarray, np.ndarray]:
    """Total force (3,) of the fluid on the walls and its moment (3,) about ``center``."""
    F, M = np.zeros(3), np.zeros(3)
    c = np.asarray(center, dtype=np.float64)
    for wd in walls.values():
        dF = wd.face_forces(p_inf)
        F += dF.reshape(-1, 3).sum(axis=0)
        M += np.cross(wd.xf - c, dF).reshape(-1, 3).sum(axis=0)
    return F, M


def stanton(solver, wd: WallData) -> np.ndarray:
    """C_h = q_w / (rho_inf U_inf c_p (T0_inf - T_w)), T0_inf the free-stream total temperature."""
    g = solver.gas
    T0 = 1.0 + 0.5 * (g.gamma - 1.0) * g.mach**2
    return wd.q / (g.cp * (T0 - wd.T))
