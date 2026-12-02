"""Volume mesh deformation by inverse-distance weighting (R8; Luke, Collins & Blades 2012).

The displacement of every node is the IDW average of the boundary-node displacements

    d(x) = sum_i w_i(x) d_i / sum_i w_i(x),   w_i = A_i [(L/r_i)^a + (alpha L/r_i)^b],

with A_i the node's share of the boundary area, r_i = |x - x_i|, and L the size of the moving
surface (largest distance from its centroid). Sources: the nodes of the moving walls (prescribed
displacement), of the fixed walls and other open boundaries (zero), and of the far field (zero,
subsampled with ``farfield_stride``). Slip (symmetry) faces are not sources; their nodes slide in
their plane (normal component removed). Boundary nodes then take their exact values.

IDW is linear in the source displacements (only translations are interpolated), so the operator is
transposable for the adjoint (R9). One FP64 Warp kernel per block over all its nodes; cost
O(N_nodes x N_sources). Nodes of different blocks at the same position get the same displacement,
so point-matched interfaces stay matched.
"""

from dataclasses import dataclass

import numpy as np
import warp as wp

MOVING, FIXED, SLIP, FARFIELD = "moving", "fixed", "slip", "farfield"


@wp.kernel
def k_idw(x: wp.array(dtype=wp.vec3d), xs: wp.array(dtype=wp.vec3d), ds: wp.array(dtype=wp.vec3d),
          As: wp.array(dtype=wp.float64), n_src: int, L: wp.float64, alpha: wp.float64, a: wp.float64,
          b: wp.float64, eps2: wp.float64, out: wp.array(dtype=wp.vec3d)):
    tid = wp.tid()
    p = x[tid]
    num = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    den = wp.float64(0.0)
    hit = int(-1)
    for i in range(n_src):
        dx = p - xs[i]
        r2 = wp.dot(dx, dx)
        if r2 <= eps2:
            hit = i
        else:
            q = L / wp.sqrt(r2)
            w = As[i] * (wp.pow(q, a) + wp.pow(alpha * q, b))
            num = num + w * ds[i]
            den = den + w
    if hit >= 0:
        out[tid] = ds[hit]
    else:
        out[tid] = num / den


def face_nodes(x: np.ndarray, f: int) -> np.ndarray:
    """(n1, n2, 3) nodes of face f of a block, in the face's tangential axis order."""
    ax, side = f // 2, f % 2
    return np.take(x, 0 if side == 0 else x.shape[ax] - 1, axis=ax)


def face_node_areas(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(node area share (n1, n2), node area vectors (n1, n2, 3)) of a structured face: a quarter of
    each adjacent quad."""
    S = 0.5 * np.cross(P[1:, 1:] - P[:-1, :-1], P[:-1, 1:] - P[1:, :-1])
    Sn = np.zeros(P.shape)
    for di in (0, 1):
        for dj in (0, 1):
            Sn[di:di + S.shape[0], dj:dj + S.shape[1]] += 0.25 * S
    a = np.zeros(P.shape[:2])
    Sa = np.linalg.norm(S, axis=-1)
    for di in (0, 1):
        for dj in (0, 1):
            a[di:di + S.shape[0], dj:dj + S.shape[1]] += 0.25 * Sa
    return a, Sn


@dataclass
class IdwParams:
    a: float = 3.0
    b: float = 5.0
    alpha: float = 0.2
    farfield_stride: int = 2


def _unique_rows(x: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """(index of the first occurrence of each distinct point, inverse map) with points closer
    than ~tol merged (rounded keys)."""
    key = np.round(x / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return first, inv.reshape(-1)


class MeshDeformer:
    """IDW deformation of a set of blocks from their reference (jig) coordinates.

    ``faces``: (block, face) -> MOVING | FIXED | SLIP | FARFIELD for every boundary face (interface
    faces are left out). ``moving_points`` are the distinct moving-wall nodes; ``deform(delta)``
    takes their displacements (same order) and returns the deformed blocks X_jig + d.
    """

    def __init__(self, blocks: list[np.ndarray], faces: dict[tuple[int, int], str],
                 params: IdwParams | None = None, device="cpu"):
        self.params = params or IdwParams()
        self.jig = [np.ascontiguousarray(b, dtype=np.float64) for b in blocks]
        self.faces = dict(faces)
        self.device = device
        ext = max(float(np.ptp(b.reshape(-1, 3), axis=0).max()) for b in self.jig)
        self.tol = 1e-9 * ext
        groups: dict[str, list] = {MOVING: [], FIXED: [], FARFIELD: []}
        self.slip_faces: list[tuple[int, int, np.ndarray]] = []  # (block, face, unit normals)
        for (b, f), kind in sorted(self.faces.items()):
            P = face_nodes(self.jig[b], f)
            area, Sn = face_node_areas(P)
            if kind == SLIP:
                n = Sn / np.maximum(np.linalg.norm(Sn, axis=-1, keepdims=True), 1e-300)
                self.slip_faces.append((b, f, n))
                continue
            if kind == FARFIELD:
                st = max(1, int(self.params.farfield_stride))
                P, area = P[::st, ::st], area[::st, ::st] * st * st
            groups[kind].append((b, f, P.reshape(-1, 3), area.reshape(-1)))
        # moving nodes (distinct), with the map from every moving face node to them
        mx = [g[2] for g in groups[MOVING]]
        if mx:
            allm = np.concatenate(mx)
            first, inv = _unique_rows(allm, self.tol)
            self.moving_points = allm[first]
            am = np.zeros(len(first))
            np.add.at(am, inv, np.concatenate([g[3] for g in groups[MOVING]]))
            self._moving_faces = []
            off = 0
            for b, f, P, _ in groups[MOVING]:
                self._moving_faces.append((b, f, inv[off:off + len(P)]))
                off += len(P)
        else:
            self.moving_points, am, self._moving_faces = np.zeros((0, 3)), np.zeros(0), []
        fx = [g[2] for g in groups[FIXED] + groups[FARFIELD]]
        if fx:
            allf = np.concatenate(fx)
            af_all = np.concatenate([g[3] for g in groups[FIXED] + groups[FARFIELD]])
            first, inv = _unique_rows(allf, self.tol)
            fixed = allf[first]
            af = np.zeros(len(first))
            np.add.at(af, inv, af_all)
            if len(self.moving_points):  # a node on both a moving and a fixed face is moving
                key_m = {tuple(k) for k in np.round(self.moving_points / self.tol).astype(np.int64)}
                keep = np.array([tuple(k) not in key_m for k in np.round(fixed / self.tol).astype(np.int64)])
                fixed, af = fixed[keep], af[keep]
        else:
            fixed, af = np.zeros((0, 3)), np.zeros(0)
        self.n_moving = len(self.moving_points)
        src = np.concatenate([self.moving_points, fixed])
        if len(src) == 0:
            raise ValueError("mesh deformation: no boundary nodes to interpolate from")
        ref = self.moving_points if self.n_moving else src
        c = ref.mean(axis=0)
        self.L = float(np.linalg.norm(ref - c, axis=1).max()) or ext
        self.n_sources = len(src)
        self._xs = wp.array(src, dtype=wp.vec3d, device=device)
        self._As = wp.array(np.concatenate([am, af]), dtype=wp.float64, device=device)
        self._x = [wp.array(b.reshape(-1, 3), dtype=wp.vec3d, device=device) for b in self.jig]

    def displacement(self, delta: np.ndarray) -> list[np.ndarray]:
        """Node displacements of every block for the moving-node displacements ``delta``."""
        delta = np.asarray(delta, dtype=np.float64).reshape(self.n_moving, 3)
        ds = np.zeros((self.n_sources, 3))
        ds[:self.n_moving] = delta
        ds_w = wp.array(ds, dtype=wp.vec3d, device=self.device)
        p = self.params
        out = []
        for xb, jig in zip(self._x, self.jig):
            o = wp.zeros(xb.shape[0], dtype=wp.vec3d, device=self.device)
            wp.launch(k_idw, dim=xb.shape[0], device=self.device,
                      inputs=[xb, self._xs, ds_w, self._As, self.n_sources, wp.float64(self.L),
                              wp.float64(p.alpha), wp.float64(p.a), wp.float64(p.b),
                              wp.float64(self.tol * self.tol), o])
            out.append(o.numpy().reshape(jig.shape))
        # boundary nodes: slip faces slide, far field and fixed faces stay, moving faces exact
        for b, f, n in self.slip_faces:
            sl = _face_slice(out[b], f)
            d = out[b][sl]
            out[b][sl] = d - np.sum(d * n, axis=-1, keepdims=True) * n
        for (b, f), kind in self.faces.items():
            if kind in (FIXED, FARFIELD):
                out[b][_face_slice(out[b], f)] = 0.0
        for b, f, idx in self._moving_faces:
            sl = _face_slice(out[b], f)
            out[b][sl] = delta[idx].reshape(out[b][sl].shape)
        return out

    def deform(self, delta: np.ndarray) -> list[np.ndarray]:
        return [x + d for x, d in zip(self.jig, self.displacement(delta))]


def _face_slice(x: np.ndarray, f: int):
    ax, side = f // 2, f % 2
    sl = [slice(None)] * 3
    sl[ax] = 0 if side == 0 else x.shape[ax] - 1
    return tuple(sl)


def classify_faces(parents, interfaces, moving_blocks: list[int] | None = None) -> dict[tuple[int, int], str]:
    """Deformation role of every boundary face of parent blocks with ``face_bc`` assigned
    (grid/connectivity.py assign_boundary_conditions): walls move (optionally only on
    ``moving_blocks``), slip faces slide, far field and other open boundaries stay fixed."""
    from .partition import WALL_BC_TYPES

    connected = {(i.recv, i.recv_face) for i in interfaces}
    out = {}
    for p in parents:
        for f, bc in p.face_bc.items():
            if (p.id, f) in connected or bc is None:
                continue
            if bc.type in WALL_BC_TYPES:
                moving = moving_blocks is None or p.id in moving_blocks
                out[(p.id, f)] = MOVING if moving else FIXED
            elif bc.type == "slip":
                out[(p.id, f)] = SLIP
            elif bc.type == "farfield":
                out[(p.id, f)] = FARFIELD
            else:
                out[(p.id, f)] = FIXED
    return out
