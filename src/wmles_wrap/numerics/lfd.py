"""Linearized frequency domain (LFD) solver of the RANS-SA equations on an oscillating grid (R8).

The semi-discrete moving-grid equations V dQ/dt = R(Q, X, Xdot) - Q dV/dt (grid/motion.py) are
linearized about a steady state (Q0, X0), Xdot = 0. With X = X0 + x e^{st} and Q = Q0 + q e^{st}:

    [s V - dR/dQ] q = dR/dX x + s (dR/dXdot x - Q0 dV/dX x)  =:  b_X + s b_Xdot,

s = i omega for a harmonic motion (any complex s is accepted: with the symbol of a time-stepping scheme,
``bdf2_symbol``, the solution is that of small-amplitude dual time stepping without time error). nu tilde
is part of q, coupled; its equation is in advective form, so it has no volume term. References: FUN3D
training session 11 (2023); Jacobson et al., NTRS 20200002901.

- **Products.** dR/dQ is real, so one complex product is two real Jacobian-free products on the frozen
  base state, one for the real and one for the imaginary part: (R(Q0 + eps z) - R(Q0)) / eps, or central
  differences (``lfd.difference``), in the residual precision with eps = rans.fd_epsilon / max |z|. This
  is the full residual (second-order flux, limiter, eddy viscosity, boundary conditions).
- **Right-hand side.** b_X by central differences of the residual over ``Solver.update_grid`` (X0 +- h x),
  so metrics, boundary conditions, wall distance and SA follow without any hand-written derivative;
  b_Xdot over node velocities +- h x (``velocity_motion``) plus the exact volume rate. Both are real and
  do not depend on the frequency: computed once per mode. The grid is restored bitwise.
- **Linear solver.** Restarted GMRES in complex arithmetic, right-preconditioned: A M^-1 u = r, q += M^-1 u.
  M is a fixed linear operator (fixed sweeps), so M^-1 V_j need not be stored; at every restart the
  residual is updated with the product of the applied correction, i.e. the true one.
- **Preconditioner.** M = V/dtau + |s| V - J~ with the first-order operator J~ of the implicit solver (line
  sweeps or a multigrid cycle, plus the SA sweeps), applied to the real and the imaginary part
  separately: no complex kernels. For an operator A with positive real spectrum and B = |s| V the
  eigenvalues of (A + B)^-1 (A + i B) are (1 + i m) / (1 + m), m >= 0, bounded for every frequency.

All sums go through the partition-independent reductions of numerics/krylov.py. Complex vectors are pairs
of real arrays: basis vector j is V[2 j] + i V[2 j + 1].
"""

# NOTE: no "from __future__ import annotations": Warp must resolve closure types in kernel signatures.

import logging
import math
import time as _time
from dataclasses import dataclass

import numpy as np
import warp as wp

from ..grid.motion import padded_nodes, swept_volumes, velocity_motion, volume_change
from ..precision import MixedPrecision, kernel_factory
from .krylov import KrylovSpace

log = logging.getLogger("wmles_wrap")


def bdf2_symbol(omega: float, dt: float) -> complex:
    """Eigenvalue of the BDF2 time derivative on e^{i omega t} at a constant step: the s that reproduces
    small-amplitude dual time stepping (solver.mode: urans) with step dt."""
    e = np.exp(-1j * omega * dt)
    return complex((3.0 - 4.0 * e + e * e) / (2.0 * dt))


@kernel_factory
def lfd_kernels(mp: MixedPrecision):
    """For the mean flow (suffix 5) and nu tilde (suffix 1): x, r, b are interior arrays in the residual
    precision, z and w padded ones in the solve precision."""
    rs, s = mp.residual.scalar, mp.solve.scalar
    r5, s5 = mp.residual.vec5, mp.solve.vec5

    @wp.func
    def to_s5(x: r5):
        return s5(s(x[0]), s(x[1]), s(x[2]), s(x[3]), s(x[4]))

    @wp.func
    def to_r5(x: s5):
        return r5(rs(x[0]), rs(x[1]), rs(x[2]), rs(x[3]), rs(x[4]))

    @wp.kernel(module="unique")
    def k_product5(z1: wp.array3d(dtype=s5), z2: wp.array3d(dtype=s5), a: rs, b: rs, Rp: wp.array3d(dtype=r5),
                   Rm: wp.array3d(dtype=r5), inv_eps: rs, vol: wp.array3d(dtype=rs), ng: int, w: wp.array3d(dtype=s5)):
        """w = V (a z1 + b z2) - (Rp - Rm) inv_eps."""
        i, j, k = wp.tid()
        p, q, r = i + ng, j + ng, k + ng
        w[p, q, r] = to_s5(vol[p, q, r] * (a * to_r5(z1[p, q, r]) + b * to_r5(z2[p, q, r]))
                           - inv_eps * (Rp[i, j, k] - Rm[i, j, k]))

    @wp.kernel(module="unique")
    def k_product1(z1: wp.array3d(dtype=s), z2: wp.array3d(dtype=s), a: rs, b: rs, Rp: wp.array3d(dtype=rs),
                   Rm: wp.array3d(dtype=rs), inv_eps: rs, vol: wp.array3d(dtype=rs), ng: int, w: wp.array3d(dtype=s)):
        i, j, k = wp.tid()
        p, q, r = i + ng, j + ng, k + ng
        w[p, q, r] = s(vol[p, q, r] * (a * rs(z1[p, q, r]) + b * rs(z2[p, q, r])) - inv_eps * (Rp[i, j, k] - Rm[i, j, k]))

    @wp.kernel(module="unique")
    def k_add5(z: wp.array3d(dtype=s5), c: rs, ng: int, x: wp.array3d(dtype=r5)):
        """x += c z."""
        i, j, k = wp.tid()
        x[i, j, k] = x[i, j, k] + c * to_r5(z[i + ng, j + ng, k + ng])

    @wp.kernel(module="unique")
    def k_add1(z: wp.array3d(dtype=s), c: rs, ng: int, x: wp.array3d(dtype=rs)):
        i, j, k = wp.tid()
        x[i, j, k] = x[i, j, k] + c * rs(z[i + ng, j + ng, k + ng])

    @wp.kernel(module="unique")
    def k_cast5(x: wp.array3d(dtype=r5), c: rs, ng: int, z: wp.array3d(dtype=s5)):
        """z = c x."""
        i, j, k = wp.tid()
        z[i + ng, j + ng, k + ng] = to_s5(c * x[i, j, k])

    @wp.kernel(module="unique")
    def k_cast1(x: wp.array3d(dtype=rs), c: rs, ng: int, z: wp.array3d(dtype=s)):
        i, j, k = wp.tid()
        z[i + ng, j + ng, k + ng] = s(c * x[i, j, k])

    @wp.kernel(module="unique")
    def k_lin5(x: wp.array3d(dtype=r5), y: wp.array3d(dtype=r5), a: rs, b: rs, out: wp.array3d(dtype=r5)):
        """out = a x + b y."""
        i, j, k = wp.tid()
        out[i, j, k] = a * x[i, j, k] + b * y[i, j, k]

    @wp.kernel(module="unique")
    def k_lin1(x: wp.array3d(dtype=rs), y: wp.array3d(dtype=rs), a: rs, b: rs, out: wp.array3d(dtype=rs)):
        i, j, k = wp.tid()
        out[i, j, k] = a * x[i, j, k] + b * y[i, j, k]

    @wp.kernel(module="unique")
    def k_perturb5(U0: wp.array3d(dtype=r5), x: wp.array3d(dtype=r5), eps: rs, ng: int, U: wp.array3d(dtype=r5)):
        i, j, k = wp.tid()
        U[i + ng, j + ng, k + ng] = U0[i + ng, j + ng, k + ng] + eps * x[i, j, k]

    @wp.kernel(module="unique")
    def k_volume_term(U0: wp.array3d(dtype=r5), dv: wp.array3d(dtype=wp.float64), ng: int, b: wp.array3d(dtype=r5)):
        """b -= Q0 V^."""
        i, j, k = wp.tid()
        b[i, j, k] = b[i, j, k] - rs(dv[i, j, k]) * U0[i + ng, j + ng, k + ng]

    return dict(product=(k_product5, k_product1), add=(k_add5, k_add1), cast=(k_cast5, k_cast1),
                lin=(k_lin5, k_lin1), perturb=k_perturb5, volume=k_volume_term)


@dataclass
class ModeRhs:
    """Frequency-independent linearization of one mode: per sub-block (mean flow, nu tilde or None) and
    the surface sensitivities at fixed Q ((block, face) -> force per face and C_p)."""

    name: str
    bX: dict
    bV: dict  # b_Xdot
    sX: dict
    sV: dict


@dataclass
class LfdInfo:
    s: complex
    vectors: int
    drop: float  # true linear residual relative to the right-hand side
    converged: bool
    seconds: float
    history: list  # (vectors, relative residual) at every restart


def surface_sample(solver) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    """(force of the fluid per face (n1, n2, 3), C_p (n1, n2)) of every wall face of the current state."""
    from ..post.surface import surface_data

    return {k: (wd.face_forces(solver.gas.R), wd.cp) for k, wd in surface_data(solver).items()}


def _difference(a, b, c):
    """(a - b) c for two surface samples."""
    return {k: tuple((x - y) * c for x, y in zip(a[k], b[k])) for k in a}


class LfdSolver(KrylovSpace):
    """Solutions of the linearized equations about the current state and grid of ``solver`` (see the
    module docstring). ``linearize`` a mode, then ``solve`` it at any s; ``surface_response`` gives the
    complex force and C_p amplitudes of the last solution. The state and grid are left as they were."""

    VELOCITY_STEP = 1e-5  # grid velocity of the b_Xdot differences, relative to the free-stream speed

    def __init__(self, solver, cfg=None):
        from .implicit import ImplicitSolver

        self.cfg = cfg = cfg if cfg is not None else solver.cfg.lfd
        if solver.integrator.motion is not None or solver.integrator.bdf != (0.0, 0.0):
            raise RuntimeError("the LFD solver linearizes about a steady state on a grid at rest")
        imp = ImplicitSolver(solver, krylov=False)
        if cfg.preconditioner == "multigrid":
            from .multigrid import Multigrid

            imp.mg = Multigrid(imp)
        super().__init__(imp, nv=2 * (cfg.restart + 1), nz=2, jfnk=True)
        self.nsweeps = cfg.sweeps
        self.central = cfg.difference == "central"
        self.KL = lfd_kernels(imp.mp)
        self.parts = (0, 1) if self.coupled else (0,)  # mean flow, nu tilde
        sp = imp.mp.solve
        for b in solver.subs:
            w, dev, pad = self.ws[b.id], b.device, b.padded_shape_cells(self.ng)
            w["W"] = wp.zeros((2,) + pad, dtype=sp.vec5, device=dev)
            w["Wt"] = wp.zeros((2,) + (pad if self.coupled else (1, 1, 1)), dtype=sp.scalar, device=dev)
            # solution and residual, (real, imaginary) x (mean flow, nu tilde)
            for key in ("x", "r"):
                w[key] = [[self._interior(b, p) for p in self.parts] for _ in range(2)]
            if self.central:
                w["Rp"] = [self._interior(b, p) for p in self.parts]
        self.s_value: complex | None = None
        self.products = 0
        self._base()
        self.save_state()

    # ---- helpers -----------------------------------------------------------------------------
    def _interior(self, b, part: int) -> wp.array:
        rp = self.imp.mp.residual
        return wp.zeros(b.nc, dtype=rp.vec5 if part == 0 else rp.scalar, device=b.device)

    def _base(self) -> None:
        """Residuals of the current state (primitives, ghosts, gradients and mu_t follow)."""
        self.imp.I.rhs(self.imp.time, 0)
        if self.coupled:
            self.turb.residual()

    def _residuals(self, sid: int) -> list[wp.array]:
        return [self.imp.I.data[sid].R] + ([self.turb.R[sid]] if self.coupled else [])

    def _launch(self, name: str, part: int, sid: int, inputs, outputs) -> None:
        w = self.ws[sid]
        wp.launch(self.KL[name][part], dim=w["nc"], inputs=inputs, outputs=outputs, device=w["dev"])

    # ---- right-hand side -----------------------------------------------------------------------
    def linearize(self, name: str, dx: list[np.ndarray], epsilon: float | None = None) -> ModeRhs:
        """b_X, b_Xdot and the surface sensitivities of the node displacement ``dx`` (per parent
        block), by central differences with a largest displacement of ``epsilon`` (lfd.grid_epsilon)
        and a largest grid velocity of VELOCITY_STEP."""
        s, rs = self.s, self.imp.mp.residual.scalar
        size = max(float(np.linalg.norm(d, axis=-1).max()) for d in dx)
        hx = (self.cfg.grid_epsilon if epsilon is None else epsilon) / size
        X0 = [x.copy() for x in s.parent_blocks]
        self.restore_state()

        def central(set_point, h) -> tuple[dict, dict]:
            b, samples = {}, []
            for sign in (1.0, -1.0):
                set_point(sign * h)
                self._base()
                samples.append(surface_sample(s))
                for sid in self.ws:
                    for p, R in enumerate(self._residuals(sid)):
                        if sign > 0:
                            b.setdefault(sid, []).append(wp.clone(R))
                        else:
                            self._launch("lin", p, sid, [b[sid][p], R, rs(0.5 / h), rs(-0.5 / h)], [b[sid][p]])
            return b, _difference(samples[0], samples[1], 0.5 / h)

        bX, sX = central(lambda e: s.update_grid([x + e * d for x, d in zip(X0, dx)]), hx)
        s.update_grid(X0)
        bV, sV = central(lambda e: velocity_motion(s, [e * d for d in dx]), self.VELOCITY_STEP / size)
        s.integrator.motion, s.node_velocity = None, None
        # exact volume rate of the displacement on the base grid
        x1 = padded_nodes(s, [x + d for x, d in zip(X0, dx)])
        for sb in s.subs:
            dv = volume_change(swept_volumes(sb.xp, sb.xp, x1[sb.id] - sb.xp, s.ng, sb.device), sb.device)
            wp.launch(self.KL["volume"], dim=sb.nc, inputs=[self.ws[sb.id]["U0"], dv, s.ng], outputs=[bV[sb.id][0]],
                      device=sb.device)
        self._base()
        self.s_value = None  # the preconditioner reads the primitives of the base state: assemble again
        return ModeRhs(name, bX, bV, sX, sV)

    # ---- operator and preconditioner ------------------------------------------------------------
    def set_frequency(self, s: complex) -> None:
        """Assemble the preconditioner V/dtau + |s| V - J~ at the base state."""
        imp, cfl, c0 = self.imp, self.cfg.cfl, abs(s)
        self.restore_state()
        self._base()
        imp.assemble_operator(cfl, c0)
        if self.coupled:
            self.turb.assemble(cfl, c0)
        if imp.mg is not None:
            imp.mg.assemble(cfl, c0)
        self.set_weights()
        self.s_value = complex(s)

    def apply_operator(self) -> None:
        """W = (s V - dR/dQ) Z, complex (slots 0 and 1 = real and imaginary part)."""
        s = self.s_value
        rs = self.imp.mp.residual.scalar
        for part, (other, a, b) in enumerate(((1, s.real, -s.imag), (0, s.real, s.imag))):
            z = ("Z", "Zt", part)
            zmax = self.maxabs(z)
            inv = 0.0
            if zmax > 0.0:
                eps = self.imp.cfg.fd_epsilon / zmax
                inv = 1.0 / eps
                if self.central:
                    self.perturbed_residual(z, eps)
                    for sid, w in self.ws.items():
                        for p, R in enumerate(self._residuals(sid)):
                            wp.copy(w["Rp"][p], R)
                    inv = 0.5 / eps
                    eps = -eps
                self.perturbed_residual(z, eps)
                self.products += 2 if self.central else 1
            for sid, w in self.ws.items():
                vol = self.s.metrics[sid].vol
                for p, R in enumerate(self._residuals(sid)):
                    base = w["R0"] if p == 0 else w["Rt0"]
                    Rp, Rm = (w["Rp"][p], R) if self.central else (R, base)
                    Z, W = w["Zt" if p else "Z"], w["Wt" if p else "W"]
                    self._launch("product", p, sid, [Z[part], Z[other], rs(a), rs(b), Rp, Rm, rs(inv), vol, self.ng],
                                 [W[part]])

    # ---- complex vectors --------------------------------------------------------------------------
    def _cdots(self, n: int) -> np.ndarray:
        """<V_k, W> = sum conj(V_k) W for k < n."""
        a, b = self.dots(2 * n, ("W", "Wt", 0)), self.dots(2 * n, ("W", "Wt", 1))
        return (a[0::2] + b[1::2]) + 1j * (b[0::2] - a[1::2])

    def _ccombo(self, c: np.ndarray, alpha: float) -> None:
        """W = alpha W + sum_k c_k V_k."""
        n = len(c)
        re, im = np.zeros(2 * n), np.zeros(2 * n)
        re[0::2], re[1::2] = c.real, -c.imag
        im[0::2], im[1::2] = c.imag, c.real
        for slot, coef in enumerate((re, im)):
            w = ("W", "Wt", slot)
            self.combo("V", coef, w, alpha, w)

    def _cnorm(self, j: int) -> float:
        """|V_j|."""
        a = self.dots(1, ("V", "Vt", 2 * j), first=2 * j)[0] + self.dots(1, ("V", "Vt", 2 * j + 1), first=2 * j + 1)[0]
        return math.sqrt(max(float(a), 0.0))

    def _cscale(self, j: int, c: float) -> None:
        for k in (2 * j, 2 * j + 1):
            self.combo("V", np.zeros(0), ("V", "Vt", k), c, ("V", "Vt", k))

    def _cprecondition(self, key: str, j: int) -> None:
        """Z = M^-1 (V_j or, with key "W", W)."""
        for part in range(2):
            self.precondition((key, key + "t", 2 * j + part), part)

    # ---- solve ---------------------------------------------------------------------------------------
    def solve(self, rhs: ModeRhs, s: complex, initial: bool = False) -> LfdInfo:
        """Solve for the amplitude at ``s`` (left in ``ws[*]["x"]``). ``initial``: start from the
        current amplitude (the previous frequency of the same mode) instead of zero."""
        t0 = _time.perf_counter()
        cfg, rs = self.cfg, self.imp.mp.residual.scalar
        s = complex(s)
        if self.s_value != s:
            self.set_frequency(s)
        self._set_rhs(rhs, s)
        bnorm = self._load_residual()
        if bnorm == 0.0:
            self._zero_solution()
            self._restore()
            return LfdInfo(s, 0, 0.0, True, 0.0, [])
        beta = bnorm
        if initial:
            for sid, w in self.ws.items():
                for part in range(2):
                    for p in self.parts:
                        Z = w["Zt" if p else "Z"][part]
                        self._launch("cast", p, sid, [w["x"][part][p], rs(1.0), self.ng], [Z])
                        w["x"][part][p].zero_()
            self._apply_correction()
            beta = self._load_residual()
            if not beta < bnorm:  # no better than zero
                self._zero_solution()
                self._set_rhs(rhs, s)
                beta = self._load_residual()
        else:
            self._zero_solution()
        total, hist = 0, [(0, beta / bnorm)]
        target = cfg.tolerance * bnorm
        while beta > target and total < cfg.max_vectors:
            total += self._cycle(beta, target, min(cfg.restart, cfg.max_vectors - total))
            new = self._load_residual()
            hist.append((total, new / bnorm))
            log.debug("lfd: %d vectors, residual %.3e", total, new / bnorm)
            if not math.isfinite(new):
                raise FloatingPointError(f"LFD: non-finite residual at s = {s} after {total} vectors")
            stalled = new > 0.999 * beta
            beta = new
            if stalled:
                break
        self._restore()
        return LfdInfo(s, total, beta / bnorm, beta <= target, _time.perf_counter() - t0, hist)

    def _set_rhs(self, rhs: ModeRhs, s: complex) -> None:
        """r = b_X + s b_Xdot."""
        rs = self.imp.mp.residual.scalar
        for sid, w in self.ws.items():
            for p in self.parts:
                self._launch("lin", p, sid, [rhs.bX[sid][p], rhs.bV[sid][p], rs(1.0), rs(s.real)], [w["r"][0][p]])
                self._launch("lin", p, sid, [rhs.bX[sid][p], rhs.bV[sid][p], rs(0.0), rs(s.imag)], [w["r"][1][p]])

    def _load_residual(self) -> float:
        """V_0 = r; returns |r|."""
        rs = self.imp.mp.residual.scalar
        for sid, w in self.ws.items():
            for part in range(2):
                for p in self.parts:
                    self._launch("cast", p, sid, [w["r"][part][p], rs(1.0), self.ng], [w["Vt" if p else "V"][part]])
        return self._cnorm(0)

    def _cycle(self, beta: float, target: float, m: int) -> int:
        """One GMRES cycle from the residual in V_0 (norm beta): updates x and r; returns the vectors."""
        self._cscale(0, 1.0 / beta)
        H = np.zeros((m + 1, m), dtype=complex)
        g = np.zeros(m + 1, dtype=complex)
        g[0] = beta
        cs, sn = np.zeros(m), np.zeros(m, dtype=complex)
        k = 0
        for j in range(m):
            self._cprecondition("V", j)
            self.apply_operator()
            h = self._cdots(j + 1)
            self._ccombo(-h, 1.0)
            h2 = self._cdots(j + 1)  # reorthogonalization
            self._ccombo(-h2, 1.0)
            H[:j + 1, j] = h + h2
            for part in range(2):
                self.combo("V", np.zeros(0), ("W", "Wt", part), 1.0, ("V", "Vt", 2 * j + 2 + part))
            hn = self._cnorm(j + 1)
            H[j + 1, j] = hn
            if hn > 0.0:
                self._cscale(j + 1, 1.0 / hn)
            for i in range(j):
                a, b = H[i, j], H[i + 1, j]
                H[i, j], H[i + 1, j] = cs[i] * a + sn[i] * b, -np.conj(sn[i]) * a + cs[i] * b
            a = H[j, j]
            r = math.hypot(abs(a), hn)
            if r > 0.0:
                ph = a / abs(a) if abs(a) > 0.0 else 1.0
                cs[j], sn[j] = abs(a) / r, ph * hn / r
                H[j, j], H[j + 1, j] = ph * r, 0.0
            else:
                cs[j] = 1.0
            g[j], g[j + 1] = cs[j] * g[j], -np.conj(sn[j]) * g[j]
            k = j + 1
            if abs(g[k]) <= target or hn == 0.0:
                break
        y = np.zeros(k, dtype=complex)
        for i in range(k - 1, -1, -1):
            y[i] = (g[i] - H[i, i + 1:k] @ y[i + 1:]) / H[i, i] if H[i, i] != 0.0 else 0.0
        self._ccombo(y, 0.0)
        self._cprecondition("W", 0)
        self._apply_correction()
        return k

    def _apply_correction(self) -> None:
        """x += Z, r -= A Z."""
        rs = self.imp.mp.residual.scalar
        self.apply_operator()
        for sid, w in self.ws.items():
            for part in range(2):
                for p in self.parts:
                    Z, W = w["Zt" if p else "Z"][part], w["Wt" if p else "W"][part]
                    self._launch("add", p, sid, [Z, rs(1.0), self.ng], [w["x"][part][p]])
                    self._launch("add", p, sid, [W, rs(-1.0), self.ng], [w["r"][part][p]])

    def _zero_solution(self) -> None:
        for w in self.ws.values():
            for part in w["x"]:
                for a in part:
                    a.zero_()

    def _restore(self) -> None:
        """Base state with its primitives, gradients and eddy viscosity (the preconditioner reads them)."""
        self.restore_state()
        self._base()

    # ---- results --------------------------------------------------------------------------------------
    def surface_response(self, rhs: ModeRhs) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
        """Complex amplitudes (force per wall face, C_p) of the last solution, per unit generalized
        coordinate: df/dQ q (central differences of the wall data) + df/dX x + s df/dXdot x."""
        rs, s = self.imp.mp.residual.scalar, self.s_value
        out = {k: [a + s * b for a, b in zip(rhs.sX[k], rhs.sV[k])] for k in rhs.sX}
        for part, unit in enumerate((1.0, 1j)):
            for sid, w in self.ws.items():
                self._launch("cast", 0, sid, [w["x"][part][0], rs(1.0), self.ng], [w["Z"][part]])
                if self.coupled:
                    w["Zt"][part].zero_()
            zmax = self.maxabs(("Z", "Zt", part))
            if zmax == 0.0:
                continue
            eps = 1e-5 / zmax
            samples = []
            for sign in (1.0, -1.0):
                for sid, w in self.ws.items():
                    wp.launch(self.KL["perturb"], dim=w["nc"], inputs=[w["U0"], w["x"][part][0], rs(sign * eps), self.ng],
                              outputs=[self.s.U[sid]], device=w["dev"])
                samples.append(surface_sample(self.s))
            for k, v in _difference(samples[0], samples[1], 0.5 / eps).items():
                for q in range(2):
                    out[k][q] = out[k][q] + unit * v[q]
        self.restore_state()
        return {k: (v[0], v[1]) for k, v in out.items()}

    def solution(self) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
        """Complex amplitudes per parent block: (Q, nu tilde or None)."""
        out = []
        for p in self.parts:
            blocks = [np.zeros(tuple(n - 1 for n in x.shape[:3]) + ((5,) if p == 0 else ()), dtype=complex)
                      for x in self.s.parent_blocks]
            for b in self.s.subs:
                w = self.ws[b.id]["x"]
                sl = tuple(slice(a, c) for a, c in zip(b.lo, b.hi))
                blocks[b.parent][sl] = w[0][p].numpy() + 1j * w[1][p].numpy()
            out.append(blocks)
        return out[0], (out[1] if self.coupled else None)
