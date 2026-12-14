"""Overset NACA 0012 (R10 O3): the TMR NACA 0012 SA case (M = 0.15, Re_c = 6e6, alpha = 10 deg,
see sa_naca0012.py) on an overset system, against the point-matched family II grid of the same level.

Near-body grid: the inner part of the family II.level C-grid, up to the grid line whose distance from
the wall first reaches ``--r-out`` chords and, in the wake, up to x = ``--x-wake``. It is written as
three blocks (lower wake, airfoil, upper wake) joined by interfaces; the wake cut stays a
1-to-1 interface. Its outer faces and wake ends are overset boundaries.

Background: one Cartesian block in the x-z plane (one cell in span, symmetry planes as the TMR
grid). Uniform spacing ``h_core`` = 0.0667 * 2^(level - 6) c (about the cell size of the near-body grid
at 0.5 c from the wall) on [-0.8, 1.8] x [-0.8, 0.8], stretched by 1.15 per cell to the Riemann far
field at |x|, |z| = 500 c (the TMR grids have their far field at about 500 c).

With --offbody (R10 O4) the background is replaced by off-body bricks (grid/offbody.py, the
solver's overset.offbody) with the same level-1 spacing h_core, ``--brick`` cells per edge, to
500 c; the coarser levels then blank each other by overlap minimization.

The airfoil cuts the background (generalized winding number), and overlap minimization blanks the
background where the near-body cells are smaller. The difference to the point-matched result
should be within the discretization error, i.e. below the level-to-level change.

    conda run -n pyvista env PYTHONPATH=src python verification/overset_naca0012.py [--levels 6,5] \
        [--no-reference] [--offbody [--brick 16]] [--out DIR]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sa_naca0012 as pm  # noqa: E402

from wmles_wrap.config import config_from_dict  # noqa: E402
from wmles_wrap.io.nmf import read_nmf  # noqa: E402
from wmles_wrap.io.plot3d import read_plot3d, write_plot3d  # noqa: E402
from wmles_wrap.parallel.devices import init_warp  # noqa: E402
from wmles_wrap.solver import Solver  # noqa: E402

FAR = 500.0
CORE = ((-0.8, 1.8), (-0.8, 0.8))  # x, z


def wall_range(level: int) -> tuple[int, int]:
    """Node indices (0-based) of the first and last wall node along j of the C-grid."""
    w = [p for p in read_nmf(pm.TMR / f"n0012familyII.{level}.nmf") if "viscous_solid" in p.names][0]
    return w.lo[1], w.hi[1]


def near_body(level: int, r_out: float = 0.5, x_wake: float = 1.5) -> list[np.ndarray]:
    """Lower wake, airfoil and upper wake blocks (span, around, normal) of the cut C-grid."""
    x = read_plot3d(pm.TMR / f"n0012familyII.{level}.p3dfmt")[0]
    j0, j1 = wall_range(level)
    nj = x.shape[1]
    wall = x[0, j0:j1 + 1, 0]
    kc = next(k for k in range(x.shape[2])
              if min(np.linalg.norm(wall - p, axis=1).min() for p in x[0, j0:j1 + 1, k]) >= r_out)
    ja = int(np.argmax(x[0, :j0 + 1, 0, 0] <= x_wake)) - 1  # first wake node beyond x_wake
    jb = nj - 1 - ja
    g = x[:, :, :kc + 1]
    return [np.ascontiguousarray(g[:, ja:j0 + 1]), np.ascontiguousarray(g[:, j0:j1 + 1]),
            np.ascontiguousarray(g[:, j1:jb + 1])]


def stretched(lo: float, hi: float, h: float, ratio: float = 1.15, far: float = FAR) -> np.ndarray:
    """Uniform nodes on [lo, hi] (spacing about h), extended by geometric growth to +-far."""
    n = max(1, int(round((hi - lo) / h)))
    core = np.linspace(lo, hi, n + 1)
    h = (hi - lo) / n
    out = [h * ratio]
    while hi + sum(out) < far:
        out.append(out[-1] * ratio)
    right = hi + np.cumsum(out)
    out = [h * ratio]
    while lo - sum(out) > -far:
        out.append(out[-1] * ratio)
    left = lo - np.cumsum(out)
    return np.concatenate([left[::-1], core, right])


def background(h_core: float, span: tuple[float, float]) -> np.ndarray:
    xs, zs = stretched(*CORE[0], h_core), stretched(*CORE[1], h_core)
    Y, X, Z = np.meshgrid(np.array(span), xs, zs, indexing="ij")
    return np.stack([X, Y, Z], axis=-1)


def solver(level: int, alpha: float = pm.ALPHA, r_out: float = 0.5, x_wake: float = 1.5, h_core: float | None = None,
           max_iterations: int = 3000, rans: dict | None = None, out: str | None = None,
           log_every: int = 10**6, offbody: int | None = None) -> Solver:
    """``offbody``: bricks of that many cells per edge instead of the stretched background."""
    nb = near_body(level, r_out, x_wake)
    h = 0.0667 * 2.0 ** (level - 6) if h_core is None else h_core
    tag = "" if offbody is None else f"_ob{offbody}"
    tmp = Path(out) / f"overset{tag}_a{alpha:g}_II{level}" if out else Path(tempfile.mkdtemp())
    tmp.mkdir(parents=True, exist_ok=True)
    if offbody is None:
        bg = [background(h, (float(nb[0][0, 0, 0, 1]), float(nb[0][1, 0, 0, 1])))]
        extra_bc = [{"faces": ["jmin", "jmax", "kmin", "kmax"], "block": 3, "type": "farfield"}]
        ovs = {}
    else:
        bg, extra_bc = [], []
        ovs = {"offbody": {"spacing": h, "far": FAR, "brick": offbody, "span": "y"}}
    write_plot3d(tmp / "grid.p3d", nb + bg)
    return Solver(config_from_dict({
        "grid": {"file": "grid.p3d"},
        "flow": {"mach": 0.15, "reynolds": 6e6, "temperature": 300.0, "beta": alpha, "lift_axis": "z",
                 "ref_area": 1.0, "moment_center": [0.25, 0.0, 0.0]},
        "sgs": {"model": "none"}, "wall_model": {"type": "none"}, "numerics": {"flux": "roe_muscl", "limiter": "none"},
        "solver": {"mode": "rans"},
        "rans": {"turbulence": "sa", "max_iterations": max_iterations, "tolerance": 1e-10, **(rans or {})},
        "boundaries": [
            {"faces": ["imin", "imax"], "type": "slip"},
            {"faces": ["kmin"], "block": 1, "type": "wall"},
            {"faces": ["kmax"], "block": 0, "type": "overset"},
            {"faces": ["kmax"], "block": 1, "type": "overset"},
            {"faces": ["kmax"], "block": 2, "type": "overset"},
            {"faces": ["jmin"], "block": 0, "type": "overset"},
            {"faces": ["jmax"], "block": 2, "type": "overset"},
            *extra_bc,
        ],
        "overset": {"components": [{"name": "naca0012", "blocks": [0, 1, 2]}], **ovs},
        "run": {"log_every": log_every}, "output": {"dir": str(tmp / "out")},
        "parallel": {"devices": ["cpu"], "partitions": 1}}, case_dir=tmp))


def run(level: int, **kw):
    alpha = kw.get("alpha", pm.ALPHA)
    s = solver(level, **kw)
    st = s.overset_connectivity.stats
    t0 = time.perf_counter()
    converged = s.run_steady()
    return s, st, pm.forces(s, alpha), converged, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="6,5", help="family II levels (7 coarsest)")
    ap.add_argument("--alpha", type=float, default=pm.ALPHA)
    ap.add_argument("--r-out", type=float, default=0.5, help="near-body grid: distance from the wall (chords)")
    ap.add_argument("--x-wake", type=float, default=1.5, help="near-body grid: end of the wake (x/c)")
    ap.add_argument("--h-core", type=float, default=None, help="background core spacing (default 0.0667 * 2^(level-6))")
    ap.add_argument("--rans", default="{}", help="extra rans settings (YAML), e.g. '{linear_solver: fgmres}'")
    ap.add_argument("--no-reference", action="store_true", help="skip the point-matched run of the same level")
    ap.add_argument("--offbody", action="store_true", help="off-body bricks instead of the stretched background")
    ap.add_argument("--brick", type=int, default=16, help="off-body brick size (cells per edge)")
    ap.add_argument("--log-every", type=int, default=10**6)
    ap.add_argument("--out", default=None, help="keep the output (flow with iblank, forces.dat) under this directory")
    args = ap.parse_args()
    init_warp()
    rans = yaml.safe_load(args.rans) or {}
    for lev in (int(v) for v in args.levels.split(",")):
        s, st, c, ok, dt = run(lev, alpha=args.alpha, r_out=args.r_out, x_wake=args.x_wake, h_core=args.h_core,
                               rans=rans, out=args.out, log_every=args.log_every,
                               offbody=args.brick if args.offbody else None)
        n = [sb.ncells for sb in s.subs]
        print(f"overset II.{lev}: near-body {sum(n[:3])} + {'off-body' if args.offbody else 'background'} "
              f"{sum(n[3:])} cells; {st['field']} field, "
              f"{st['receivers']} receivers, {st['holes']} holes, {st['orphans']} orphans; {s.step} iterations"
              f"{'' if ok else ' (not converged)'}, residual drop {s.implicit.history[-1][2] / s.implicit.history[0][2]:.1e}"
              f", {dt:.0f} s")
        print(f"  {'':12s}" + "".join(f"{k:>12s}" for k in pm.KEYS))
        print(f"  {'overset':12s}" + "".join(f"{c[k]:12.6f}" for k in pm.KEYS))
        if args.out:
            s.write_output()
        if not args.no_reference:
            ncell, _, r, it, rok, rdt = pm.run(lev, rans=rans, alpha=args.alpha)
            print(f"  {'matched':12s}" + "".join(f"{r[k]:12.6f}" for k in pm.KEYS)
                  + f"   ({ncell} cells, {it} iterations{'' if rok else ', not converged'}, {rdt:.0f} s)")
            print(f"  {'difference':12s}" + "".join(f"{c[k] - r[k]:12.6f}" for k in pm.KEYS))


if __name__ == "__main__":
    main()
