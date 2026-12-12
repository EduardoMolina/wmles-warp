"""Exploratory URANS-SA transonic buffet on the TMR NACA 0012 grids (family II), dual time stepping.

Conditions as in McDevitt & Okuno (NASA TP-2485, 1985): Re_c = 1e7, M = 0.70-0.80, where buffet sets
in near alpha = 4 deg at M = 0.775 with St = f c / U about 0.07. This is a trial of solver.mode: urans on
a shock-buffet flow, not a validation: the grids were made for subsonic flow (no refinement at the
shock), and the published URANS-SA onset depends on the grid and the model variant.

A steady run (a fixed number of iterations) gives the initial state. forces.dat and subiterations.dat
stay in ``--out``; the summary covers the last ``--window`` convective times.

    conda run -n pyvista env PYTHONPATH=src python verification/naca0012_buffet.py --level 6 --alpha 4 --out DIR
"""

from __future__ import annotations

import argparse
import copy
import logging
import time
from pathlib import Path

import numpy as np

import sa_naca0012
from cylinder import shedding
from wmles_wrap.parallel.devices import init_warp
from wmles_wrap.solver import Solver


def config(level: int, mach: float, alpha: float, out: Path, **rans):
    """The steady case: family II.level, Re = 1e7, van Albada limiter (shock), about c/4."""
    cfg = copy.deepcopy(sa_naca0012.solver(level).cfg)
    cfg.flow.mach, cfg.flow.reynolds, cfg.flow.beta = mach, 1.0e7, alpha
    cfg.numerics.limiter = "van_albada"
    cfg.output.dir = str(out)
    for k, v in rans.items():
        setattr(cfg.rans, k, v)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=6)
    ap.add_argument("--mach", type=float, default=0.775)
    ap.add_argument("--alpha", type=float, default=4.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--t-end", type=float, default=100.0)
    ap.add_argument("--window", type=float, default=50.0)
    ap.add_argument("--steady-iterations", type=int, default=400)
    ap.add_argument("--out", required=True)
    ap.add_argument("-v", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.v else logging.WARNING)
    init_warp()
    out = Path(args.out).resolve()
    cfg = config(args.level, args.mach, args.alpha, out / "steady", max_iterations=args.steady_iterations,
                 cfl_max=200.0)
    s = Solver(cfg)
    s.run_steady()
    h = s.implicit.history[-1]
    c = s.force_coefficients()
    print(f"II.{args.level} M {args.mach} alpha {args.alpha}: steady residual drop {h[2] / s.implicit.res0:.1e}, "
          f"C_L {c[3]:.4f} C_D {c[4]:.4f}", flush=True)
    cfg = config(args.level, args.mach, args.alpha, out / "urans", linear_solver="fgmres", krylov_restart=20)
    cfg.solver.mode, cfg.run.dt, cfg.run.t_end, cfg.run.log_every = "urans", args.dt, args.t_end, 1
    u = Solver(cfg)
    u.read_restart(out / "steady" / "restart_final.npz")
    t0 = time.perf_counter()
    u.run()
    sec = time.perf_counter() - t0
    d, st = np.loadtxt(out / "urans" / "forces.dat"), np.array(u.implicit.steps)
    m = d[:, 1] >= args.t_end - args.window
    cl, cd = d[m, 6 - 1], d[m, 6]
    print(f"  URANS dt {args.dt:g}, {len(st)} steps, {sec / len(st):.2f} s/step, subits {st[:, 3].mean():.1f} "
          f"(at the limit: {np.mean(st[:, 6] > 1e-3):.0%}), CFL retries {u.implicit.retries}")
    print(f"  last {args.window:g} c/U: C_L {cl.mean():.4f} +- {np.ptp(cl) / 2:.4f}, C_D {cd.mean():.4f} "
          f"+- {np.ptp(cd) / 2:.4f}")
    if np.ptp(cl) > 1e-3:
        try:
            r = shedding(d[:, 1], d[:, 5], d[:, 6], 2)
            print(f"  St {r['St']:.4f} over the last 2 periods (spread {r['dT']:.1e}), C_L amplitude {r['CL']:.4f}")
        except RuntimeError as e:
            print(f"  {e}")


if __name__ == "__main__":
    main()
