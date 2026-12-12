"""p-k flutter analysis with the generalized aerodynamic forces (GAFs) of the LFD solver (R8).

For generalized coordinates xi e^{pt}, p = sigma + i omega [1/s],

    (p^2 M + p C + K - q G(k)) xi = 0,    k = omega L_k / U,

with q the dynamic pressure, U the speed, M, K = M omega_s^2 and C = 2 zeta omega_s M the (diagonal) modal
mass, stiffness and damping in structure units, and G the GAFs per unit dynamic pressure,

    G_ij = 2 l^3 c_i c_j GAF_ij,    c = 1 / l for a coordinate that is a length (plunge), else 1,

l = structure length of one nondimensional length (structure/modes.py). G is interpolated in k with a cubic
spline through the computed frequencies and their mirror images G(-k) = conj G(k), so the real part is even
and the imaginary part odd in k. The aerodynamics are those of undamped oscillations (the p-k approximation:
exact at the flutter point, sigma = 0).

The speed and the Mach number are fixed and q is varied (through the density), as in the reference (NTRS
20200002901). Every mode is followed from q = 0, where p is the structural root, with the mode-shape
correlation (MAC) of consecutive steps; the q step is halved where a mode changes fast, and two modes never
share a root. Flutter: sigma crosses zero upwards (refined by bisection; where two frequencies coalesce, which
of the two modes is called the unstable one is arbitrary). Divergence: the smallest q > 0 with det(K - q Re G(0)) = 0.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.linalg as sla
from scipy.interpolate import CubicSpline

log = logging.getLogger("wmles_wrap")


@dataclass
class FlutterPoint:
    mode: int
    q: float
    omega: float  # [rad/s]


@dataclass
class FlutterResult:
    q: np.ndarray
    p: np.ndarray  # (n_q, n_modes) roots [1/s]
    points: list[FlutterPoint] = field(default_factory=list)  # ordered by q
    divergence: float | None = None

    @property
    def damping(self) -> np.ndarray:
        """Damping ratio -sigma / |p|."""
        return -self.p.real / np.maximum(np.abs(self.p), 1e-300)


class PkSolver:
    MIN_STEP = 1e-4  # smallest q step, relative to the range
    MAC = 0.95  # mode-shape correlation below which the step is halved

    def __init__(self, k, gaf, mass, omega, velocity: float, k_length: float, damping=0.0):
        """``k``, ``gaf`` [frequency, i, j]: G per unit dynamic pressure (structure units) at the reduced
        frequencies omega k_length / velocity; ``omega`` natural frequencies [rad/s]."""
        self.M = np.asarray(mass, dtype=np.float64)
        w = np.asarray(omega, dtype=np.float64)
        n = self.n = len(self.M)
        self.w = w
        self.K = self.M * w * w
        self.C = 2.0 * np.broadcast_to(np.asarray(damping, dtype=np.float64), (n,)) * w * self.M
        self.velocity, self.k_length = velocity, k_length
        k = np.asarray(k, dtype=np.float64)
        order = np.argsort(k)
        k, G = k[order], np.asarray(gaf, dtype=complex)[order]
        if np.isnan(G).any():
            raise ValueError("flutter: GAFs missing (the LFD analysis is not complete for these modes)")
        self.kmin, self.kmax = float(k[0]), float(k[-1])
        pos = k > 0
        kk = np.concatenate([-k[pos][::-1], k])
        GG = np.concatenate([np.conj(G[pos][::-1]), G])
        self._spline = CubicSpline(kk, GG) if len(kk) > 1 else (lambda x: G[0])
        self.extrapolated = False

    def G(self, k: float) -> np.ndarray:
        if k > self.kmax:
            self.extrapolated = True  # constant beyond the last computed frequency
            k = self.kmax
        return self._spline(k)

    def roots(self, q: float, omega: float) -> tuple[np.ndarray, np.ndarray]:
        """Eigenvalues p with Im p >= 0 and their shapes xi (columns) for the aerodynamics at omega."""
        n = self.n
        A = np.zeros((2 * n, 2 * n), dtype=complex)
        A[:n, n:] = np.eye(n)
        A[n:, :n] = (-np.diag(self.K) + q * self.G(omega * self.k_length / self.velocity)) / self.M[:, None]
        A[n:, n:] = -np.diag(self.C / self.M)
        p, X = sla.eig(A)
        keep = p.imag >= -1e-9 * np.abs(p).max()
        return p[keep], X[:n, keep]

    def _follow(self, q: float, p0: complex, x0: np.ndarray, taken: list[complex]) -> tuple[complex, np.ndarray, float]:
        """The root continuing (p0, x0) at q: fixed-point iteration on omega = Im p. (p, shape, MAC)
        ``taken``: roots of the modes already followed to q."""
        omega, p = max(p0.imag, 0.0), p0
        scale = np.sqrt(self.M)  # mass-weighted shapes: independent of the units of the coordinates
        for it in range(200):
            lam, X = self.roots(q, omega)
            Y = scale[:, None] * X
            y0 = scale * x0
            mac = np.abs(np.conj(y0) @ Y) ** 2 / (np.sum(np.abs(Y) ** 2, axis=0) * np.sum(np.abs(y0) ** 2))
            cost = np.abs(lam - p0) / max(abs(p0), 1e-300) + (1.0 - mac)
            for t in taken:
                cost[np.abs(lam - t) <= 1e-7 * max(abs(t), 1e-300)] += 1e3
            i = int(np.argmin(cost))
            p, x, m = complex(lam[i]), X[:, i], float(mac[i])
            new = max(p.imag, 0.0)
            if abs(new - omega) <= 1e-10 * max(abs(p), 1e-300):
                return p, x, m
            omega = new if it < 20 else 0.5 * (omega + new)
        log.warning("p-k iteration not converged at q = %.6g (omega %.6g)", q, omega)
        return p, x, m

    def _step(self, q0: float, q1: float, state, hmin: float):
        """Continue all modes from q0 to q1, halving the step where a shape changes fast."""
        q, h = q0, q1 - q0
        while q < q1:
            h = min(h, q1 - q)
            new = []
            for st in state:
                new.append(self._follow(q + h, *st, [p for p, *_ in new]))
            if min(m for *_, m in new) < self.MAC and h > hmin:
                h *= 0.5
                continue
            state = [(p, x) for p, x, _ in new]
            q = q1 if h >= q1 - q else q + h
            h *= 2.0
        return state

    def solve(self, q_max: float, points: int = 100) -> FlutterResult:
        qs = np.linspace(0.0, q_max, points + 1)
        hmin = self.MIN_STEP * q_max
        tol = 1e-7 * float(self.w.max())  # neutral stability (no damping) is not a crossing
        state = []
        for i in range(self.n):  # structural roots
            z = self.C[i] / (2.0 * self.M[i])
            x = np.zeros(self.n, dtype=complex)
            x[i] = 1.0
            state.append((complex(-z, np.sqrt(max(self.w[i] ** 2 - z * z, 0.0))), x))
        unstable = lambda st: sum(p.real > tol for p, _ in st)  # noqa: E731
        P, found = [[p for p, _ in state]], []
        for q0, q1 in zip(qs[:-1], qs[1:]):
            new = self._step(q0, q1, state, hmin)
            for i in range(self.n):
                if state[i][0].real <= tol < new[i][0].real:
                    a, b, sa, sb = q0, q1, state, new
                    for _ in range(60):
                        c = 0.5 * (a + b)
                        if c in (a, b) or b - a <= 1e-12 * q_max:
                            break
                        sc = self._step(a, c, sa, hmin)
                        if sc[i][0].real > tol or unstable(sc) > unstable(state):
                            b, sb = c, sc
                        else:
                            a, sa = c, sc
                    found.append(FlutterPoint(i, b, sb[i][0].imag))
            state = new
            P.append([p for p, _ in state])
        if self.extrapolated:
            log.warning("flutter: reduced frequencies above the largest computed one (%.4g): constant GAFs used there",
                        self.kmax)
        return FlutterResult(qs, np.array(P), sorted(found, key=lambda f: f.q), self.divergence())

    def divergence(self) -> float | None:
        """Smallest q > 0 with det(K - q Re G(0)) = 0 (needs a computed or interpolated k = 0)."""
        lam = sla.eigvals(self.G(0.0).real / np.sqrt(self.M[:, None] * self.M[None, :]), np.diag(self.K / self.M))
        lam = lam[np.isfinite(lam)]
        real = lam.real[(np.abs(lam.imag) < 1e-9 * np.maximum(np.abs(lam), 1e-300)) & (lam.real > 0)]
        return float(1.0 / real.max()) if len(real) else None


def solver_from_file(cfg, path: str | Path | None = None) -> tuple[PkSolver, list[str]]:
    """PkSolver from a case with a ``flutter:`` block and its lfd.npz. Returns it with the mode names."""
    f = cfg.flutter
    if path is None:
        out = Path(cfg.output.dir)
        path = (out if out.is_absolute() else cfg.case_dir / out) / "lfd.npz"
    z = np.load(path)
    names = [str(n) for n in z["names"]]
    use = f.modes if f.modes is not None else names
    unknown = [n for n in use if n not in names]
    if unknown:
        raise ValueError(f"flutter.modes: {unknown} not in {path} (modes {names})")
    idx = [names.index(n) for n in use]
    given = {m.label: m for m in cfg.modes if m.type != "beam"}  # the case file overrides the stored values
    freq, mass = z["frequency"].copy(), z["mass"].copy()
    for i, n in enumerate(names):
        if n in given:
            freq[i] = np.nan if given[n].frequency is None else given[n].frequency
            mass[i] = np.nan if given[n].mass is None else given[n].mass
    missing = [names[i] for i in idx if np.isnan(freq[i]) or np.isnan(mass[i])]
    if missing:
        raise ValueError(f"flutter: modes {missing} need modes[].frequency [rad/s] and modes[].mass")
    length = f.length if f.length is not None else float(z["structure_length"])
    if np.isnan(length):
        raise ValueError("flutter.length (structure length of one nondimensional length) is needed without a deform: block")
    c = np.where(z["length_mode"], 1.0 / length, 1.0)
    G = 2.0 * length**3 * c[None, :, None] * c[None, None, :] * z["gaf"]
    G = G[np.ix_(range(len(G)), idx, idx)]
    pk = PkSolver(z["reduced_frequencies"], G, mass[idx], freq[idx], f.velocity, float(z["k_length"]) * length, f.damping)
    return pk, use


def run_flutter(cfg, path: str | Path | None = None) -> FlutterResult:
    """The ``flutter:`` block: q sweep, flutter.dat in the output directory, summary in the log."""
    pk, names = solver_from_file(cfg, path)
    r = pk.solve(cfg.flutter.q_max, cfg.flutter.points)
    out = Path(cfg.output.dir)
    out = out if out.is_absolute() else cfg.case_dir / out
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "flutter.dat", "w") as fh:
        fh.write(f"# p-k method, U = {cfg.flutter.velocity:.8g}\n")
        for fp in r.points:
            fh.write(f"# flutter: mode {names[fp.mode]} q = {fp.q:.8g} omega = {fp.omega:.8g} rad/s\n")
        if r.divergence is not None:
            fh.write(f"# divergence: q = {r.divergence:.8g}\n")
        fh.write("# q " + " ".join(f"sigma[{n}] omega[{n}] zeta[{n}]" for n in names) + "\n")
        for q, p, d in zip(r.q, r.p, r.damping):
            fh.write(f"{q:.10e} " + " ".join(f"{a.real:.10e} {a.imag:.10e} {b:.6e}" for a, b in zip(p, d)) + "\n")
    return r
