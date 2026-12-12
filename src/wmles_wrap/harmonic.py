"""Linearized frequency domain analysis (``lfd:`` block, R8): generalized aerodynamic forces of motion modes.

Run by ``Solver.run`` in solver.mode: rans after the steady or static aeroelastic solution (or about a restart
file, ``lfd.steady: false``). For every perturbed mode j the equations are linearized once and solved at every
reduced frequency k (numerics/lfd.py), omega = k U_inf / k_length; the generalized force in every mode i is

    GAF_ij(k) = sum over the wall faces of phi_i . f_j,    f_j = amplitude of the fluid force per unit q_j,

nondimensional (forces in rho_inf U_inf^2 L_ref^2, mode shapes as in structure/modes.py).

Output in the case's output directory:

- ``gafs.dat``: one row per frequency and perturbed mode: frequency index, mode index (from 1), then the real
  and imaginary part of the generalized force in every mode (the row layout of FUN3D's gafs.dat). Rows are
  appended after every solve; a new run of the same case about the same state continues with the missing ones.
- ``lfd.npz``: everything the flutter analysis (structure/flutter.py) needs, and the solver statistics (after every
  solve; missing solutions are NaN).
- ``lfd_surface_*.vtm``: real and imaginary C_p amplitude on the walls.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .config import FACE_NAMES
from .io.output import SnapshotWriter
from .numerics.lfd import LfdSolver
from .structure.modes import build_modes, generalized_forces, wall_forces

log = logging.getLogger("wmles_wrap")


class LfdAnalysis:
    def __init__(self, solver):
        self.s = solver
        self.cfg = cfg = solver.cfg.lfd
        self.modes = build_modes(solver)
        names = [m.name for m in self.modes]
        self.names = names
        want = cfg.modes if cfg.modes is not None else names
        unknown = [n for n in want if n not in names]
        if unknown:
            raise ValueError(f"lfd.modes: unknown {unknown}; modes: {names}")
        self.perturbed = [names.index(n) for n in want]
        self.k = np.array(cfg.reduced_frequencies, dtype=np.float64)
        self.omega = self.k / cfg.k_length  # nondimensional (U_inf / L_ref)
        n = len(names)
        self.gaf = np.full((len(self.k), n, n), np.nan, dtype=complex)  # [frequency, force mode i, perturbed mode j]
        self.vectors = np.zeros((len(self.k), n), dtype=int)
        self.drop = np.full((len(self.k), n), np.nan)
        self.seconds = np.zeros((len(self.k), n))
        self._writers: dict[int, SnapshotWriter] = {}  # per perturbed mode
        self.steady = generalized_forces(self.modes, wall_forces(solver))

    # ---- files -----------------------------------------------------------------------------------
    @property
    def path(self) -> Path:
        return self.s.out_dir / "gafs.dat"

    @property
    def npz(self) -> Path:
        return self.s.out_dir / "lfd.npz"

    def _header(self) -> str:
        f = self.s.cfg.flow
        return (f"# M {f.mach:.8g} Re {f.reynolds:.8g} alpha {f.alpha:.8g} beta {f.beta:.8g} k_length {self.cfg.k_length:.8g}\n"
                "# reduced frequencies " + " ".join(f"{k:.10g}" for k in self.k) + "\n"
                "# modes " + " ".join(self.names) + "\n"
                "# steady generalized forces " + " ".join(f"{q:.8e}" for q in self.steady) + "\n"
                "# frequency_index mode_index (Re Im) of the generalized force in every mode\n")

    def _row(self, n: int, j: int) -> str:
        return f"{n + 1:4d} {j + 1:4d} " + " ".join(f"{v.real:.15e} {v.imag:.15e}" for v in self.gaf[n, :, j]) + "\n"

    def _resume(self) -> int:
        """Read the rows of an earlier run of the same case; returns their number."""
        if not self.path.exists():
            return 0
        lines = self.path.read_text().splitlines()
        new = self._header().splitlines()
        old = [ln for ln in lines if ln.startswith("#")]
        same = old[:3] == new[:3]
        if same:  # the base state: its generalized forces
            a, b = (np.array([float(x) for x in ln.split()[4:]]) for ln in (old[3], new[3]))
            same = np.allclose(a, b, rtol=1e-5, atol=1e-8)
        if not same:
            raise ValueError(f"{self.path} belongs to another case, frequency list, mode list or steady state; move it "
                             "away to start again")
        rows = [ln.split() for ln in lines if ln.strip() and not ln.startswith("#")]
        for r in rows:
            if len(r) == 2 + 2 * len(self.names):  # a last line cut by an interruption is dropped
                v = np.array([float(x) for x in r[2:]])
                self.gaf[int(r[0]) - 1, :, int(r[1]) - 1] = v[0::2] + 1j * v[1::2]
        if self.npz.exists():  # solver statistics of the earlier solutions
            with np.load(self.npz) as z:
                if z["vectors"].shape == self.vectors.shape:
                    self.vectors[:], self.drop[:], self.seconds[:] = z["vectors"], z["drop"], z["seconds"]
        return int(np.sum(~np.isnan(self.gaf[:, 0, :].real)))

    def write(self) -> None:
        """gafs.dat, sorted (frequency outer loop, perturbed mode inner loop), and lfd.npz."""
        done = ~np.isnan(self.gaf[:, 0, :].real)
        with open(self.path, "w") as fh:
            fh.write(self._header())
            for n, j in np.argwhere(done):
                fh.write(self._row(n, j))
        self._write_npz()

    def _write_npz(self) -> None:
        f, w = self.s.cfg.flow, self.s.wing if self.s.aeroelastic is None else self.s.aeroelastic.wing
        none = lambda v: np.nan if v is None else v  # noqa: E731
        tmp = self.npz.with_name("lfd_tmp.npz")  # an interruption leaves the old file
        np.savez(tmp, gaf=self.gaf, reduced_frequencies=self.k, omega=self.omega,
                 k_length=self.cfg.k_length, names=np.array(self.names), steady=self.steady, vectors=self.vectors,
                 drop=self.drop, seconds=self.seconds, frequency=[none(m.frequency) for m in self.modes],
                 mass=[none(m.mass) for m in self.modes], length_mode=[m.length for m in self.modes],
                 structure_length=w.k if w is not None else np.nan, mach=f.mach, alpha=f.alpha, beta=f.beta,
                 reynolds=f.reynolds)
        tmp.replace(self.npz)

    def _write_surface(self, response, n: int, j: int) -> None:
        s = self.s
        blocks = []
        for (b, f), (_, cp) in sorted(response.items()):
            x = s.parent_blocks[b]
            nodes = np.take(x, 0 if f % 2 == 0 else x.shape[f // 2] - 1, axis=f // 2)[:, :, None, :]
            blocks.append((f"block{b}_{FACE_NAMES[f]}", nodes,
                           {"cp_re": cp.real[:, :, None], "cp_im": cp.imag[:, :, None]}))
        if j not in self._writers:
            self._writers[j] = SnapshotWriter(s.out_dir, basename=f"lfd_surface_{self.names[j]}")
        self._writers[j].write(n + 1, float(self.k[n]), blocks)

    # ---- analysis ------------------------------------------------------------------------------------
    def run(self) -> np.ndarray:
        """All missing (frequency, mode) solutions; returns the GAFs [frequency, i, j]."""
        s, cfg = self.s, self.cfg
        s.out_dir.mkdir(parents=True, exist_ok=True)
        found = self._resume()
        if found:
            log.info("lfd: %d solutions found in %s", found, self.path)
        else:
            self.path.write_text(self._header())
        self._check_steady()
        s.implicit = None  # frees the Krylov vectors of the steady solver
        lfd = None
        for j in self.perturbed:
            todo = [n for n in np.argsort(self.omega) if np.isnan(self.gaf[n, 0, j])]
            if not todo:
                continue
            if lfd is None:
                lfd = LfdSolver(s, cfg)
            rhs = lfd.linearize(self.names[j], self.modes[j].dx)
            for q, n in enumerate(todo):
                info = lfd.solve(rhs, 1j * self.omega[n], initial=q > 0)
                resp = lfd.surface_response(rhs)
                self.gaf[n, :, j] = generalized_forces(self.modes, {k: v[0] for k, v in resp.items()})
                self.vectors[n, j], self.drop[n, j], self.seconds[n, j] = info.vectors, info.drop, info.seconds
                with open(self.path, "a") as fh:
                    fh.write(self._row(n, j))
                self._write_npz()
                self._write_surface(resp, n, j)
                log.info("lfd: mode %s k %.5g: %d vectors, residual %.2e (%.1f s)  GAF %s", self.names[j], self.k[n],
                         info.vectors, info.drop, info.seconds,
                         " ".join(f"{v.real:.5e}{v.imag:+.5e}i" for v in self.gaf[n, :, j]))
                if not info.converged:
                    log.warning("lfd: mode %s k %.5g stopped at a residual of %.2e (lfd.tolerance %.1e); a larger "
                                "lfd.restart or a smaller lfd.cfl helps", self.names[j], self.k[n], info.drop,
                                cfg.tolerance)
        self.write()
        return self.gaf

    def _check_steady(self) -> None:
        imp = self.s.implicit
        if imp is None or not imp.history:
            log.info("lfd: linearizing about the state as it is (no steady iterations in this run)")
            return
        drop = imp.history[-1][2] / imp.res0
        log.info("lfd: linearizing about a steady state with a residual drop of %.2e", drop)
        if drop > 1e-6:
            log.warning("lfd: the steady residual has dropped only to %.1e; the generalized forces carry the error of "
                        "that state", drop)
