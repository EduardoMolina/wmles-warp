"""Laminar vortex shedding behind a circular cylinder, Re_D = 100, with dual time stepping
(solver.mode: urans): Strouhal number, mean drag and lift amplitude.

Reference (incompressible, 2D): St = 0.164-0.166 (Williamson 1989: 0.164), mean C_D = 1.32-1.35,
C_L amplitude 0.32-0.34 (e.g. Park, Kwon & Choi 1998: 0.165, 1.33, 0.33). Here M = 0.2.

O-grid of two half blocks (the faces of one O-block would touch each other), one cell in span, radius
1/2 to ``--far`` diameters, geometric in r. The free stream is the initial state plus a swirl behind
the cylinder that breaks the symmetry. The statistics use the last ``--periods`` shedding periods of
the lift in forces.dat (every step).

    conda run -n pyvista env PYTHONPATH=src python verification/cylinder.py [--ni 128] [--nj 80] [--dt 0.1]
"""

from __future__ import annotations

import argparse
import logging
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

from wmles_wrap.config import config_from_dict
from wmles_wrap.io.plot3d import write_plot3d
from wmles_wrap.parallel.devices import init_warp
from wmles_wrap.solver import Solver


def o_grid(ni: int, nj: int, far: float, first: float) -> list[np.ndarray]:
    """Two half O-blocks (ni/2 x nj x 1 cells): i around the cylinder, j outwards with the first
    cell ``first`` and a constant stretching ratio that ends at radius ``far``; k = span (0.1 thick)."""
    lo, hi = 1.0 + 1e-9, 2.0
    for _ in range(200):  # ratio q with first (q^nj - 1) / (q - 1) = far - 1/2
        q = 0.5 * (lo + hi)
        lo, hi = (q, hi) if first * (q**nj - 1.0) / (q - 1.0) < far - 0.5 else (lo, q)
    r = 0.5 + first * (q ** np.arange(nj + 1) - 1.0) / (q - 1.0)
    th = -2.0 * np.pi * np.arange(ni + 1) / ni  # clockwise: right-handed with j outwards, k = +z
    th[-1] = 0.0
    z = np.array([0.0, 0.1])
    x = np.stack(np.broadcast_arrays(np.cos(th)[:, None, None] * r[None, :, None],
                                     np.sin(th)[:, None, None] * r[None, :, None], z[None, None, :]), -1)
    h = ni // 2
    return [np.ascontiguousarray(x[: h + 1]), np.ascontiguousarray(x[h:])]


def cylinder_solver(out: Path, ni: int = 128, nj: int = 80, dt: float = 0.1, t_end: float = 150.0, far: float = 50.0,
                    first: float = 0.01, reynolds: float = 100.0, mach: float = 0.2, rans: dict | None = None,
                    partitions: int = 1, device: str = "cpu", log_every: int = 1) -> Solver:
    out.mkdir(parents=True, exist_ok=True)
    write_plot3d(out / "cylinder.p3d", o_grid(ni, nj, far, first))
    s = Solver(config_from_dict({
        "grid": {"file": "cylinder.p3d"},
        "flow": {"mach": mach, "reynolds": reynolds, "temperature": 300.0, "ref_area": 0.1},
        "gas": {"viscosity": "constant"}, "sgs": {"model": "none"}, "wall_model": {"type": "none"},
        "numerics": {"flux": "roe_muscl", "limiter": "none"},
        "solver": {"mode": "urans"}, "rans": rans or {},
        "boundaries": [{"faces": ["jmin"], "type": "wall"}, {"faces": ["jmax"], "type": "farfield"},
                       {"faces": ["kmin", "kmax"], "type": "slip"}],
        "run": {"dt": dt, "t_end": t_end, "log_every": log_every}, "output": {"dir": str(out / "out")},
        "parallel": {"devices": [device], "partitions": partitions}}, case_dir=out))

    def init(xc):
        x, y = xc[..., 0], xc[..., 1]
        W = np.zeros(xc.shape[:-1] + (5,))
        W[..., 0], W[..., 1], W[..., 4] = 1.0, 1.0, s.gas.R
        e = 0.3 * np.exp(-((x - 1.5) ** 2 + (y - 0.3) ** 2))
        W[..., 1] -= (y - 0.3) * e
        W[..., 2] += (x - 1.5) * e
        return W

    s.set_primitive_field(init)
    return s


def shedding(t, cl, cd, periods: int) -> dict:
    """St, mean C_D, C_L and C_D amplitudes (half peak-to-peak) over the last ``periods`` periods,
    delimited by the upward zero crossings of C_L minus its mean; also the spread of the periods."""
    y = cl - np.mean(cl[len(cl) // 2:])
    up = np.nonzero((y[:-1] < 0) & (y[1:] >= 0))[0]
    tc = t[up] - y[up] * (t[up + 1] - t[up]) / (y[up + 1] - y[up])
    if len(tc) < periods + 1:
        raise RuntimeError(f"only {len(tc) - 1} shedding periods")
    tc = tc[-(periods + 1):]
    T = np.diff(tc)
    m = (t >= tc[0]) & (t < tc[-1])
    return {"St": 1.0 / T.mean(), "CD": float(cd[m].mean()), "CL": float(np.ptp(cl[m]) / 2),
            "CD_amp": float(np.ptp(cd[m]) / 2), "dT": float(np.ptp(T) / T.mean())}


def run(out: Path, periods: int = 5, **kw) -> tuple[dict, Solver, float]:
    s = cylinder_solver(out, **kw)
    t0 = time.perf_counter()
    s.run()
    sec = time.perf_counter() - t0
    d = np.loadtxt(out / "out" / "forces.dat")
    return shedding(d[:, 1], d[:, 5], d[:, 6], periods), s, sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ni", type=int, default=128, help="cells around the cylinder")
    ap.add_argument("--nj", type=int, default=80, help="cells in the radial direction")
    ap.add_argument("--first", type=float, default=0.01, help="first cell height / D")
    ap.add_argument("--far", type=float, default=50.0, help="outer radius / D")
    ap.add_argument("--dt", type=float, default=0.1)
    ap.add_argument("--t-end", type=float, default=150.0)
    ap.add_argument("--periods", type=int, default=5)
    ap.add_argument("--rans", default="{}", help="extra rans settings (YAML)")
    ap.add_argument("--out", default=None, help="directory (default: temporary)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    init_warp()
    out = Path(args.out or tempfile.mkdtemp()).resolve()
    r, s, sec = run(out, args.periods, ni=args.ni, nj=args.nj, first=args.first, far=args.far, dt=args.dt,
                    t_end=args.t_end, rans=yaml.safe_load(args.rans), device=args.device)
    st = np.array(s.implicit.steps)
    print(f"{args.ni}x{args.nj} dt {args.dt:g} t_end {args.t_end:g} {args.rans}: St {r['St']:.4f}  C_D {r['CD']:.4f} "
          f"(+-{r['CD_amp']:.4f})  C_L amplitude {r['CL']:.4f}  period spread {r['dT']:.1e}  "
          f"subits {st[:, 3].mean():.1f} (max {int(st[:, 3].max())}), drop <= {st[:, 6].max():.1e}, "
          f"{len(st)} steps, {sec:.0f} s")


if __name__ == "__main__":
    main()
