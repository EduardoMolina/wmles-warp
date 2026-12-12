"""URANS-SA on two steady TMR cases (solver.mode: urans with large physical steps): from the free
stream, the dual-time solution must end in the steady RANS solution of the same grid, because the
physical time derivative vanishes there. NACA 0012, alpha = 10 deg, family II.7 (C_L, C_D, C_My) and
the 2DZP flat plate, 35x25 (C_D of the plate).

    conda run -n pyvista env PYTHONPATH=src python verification/urans_steady.py [--steps 60]
"""

from __future__ import annotations

import argparse
import copy
import tempfile
from pathlib import Path

import numpy as np
import yaml

import sa_naca0012
from sa_flatplate import BCS, GRIDS, TMR
from wmles_wrap.config import config_from_dict
from wmles_wrap.parallel.devices import init_warp
from wmles_wrap.solver import Solver


def plate() -> Solver:
    g = GRIDS[4]
    return Solver(config_from_dict({
        "grid": {"file": f"{g}.p3dfmt", "nmf": f"{g}.nmf"},
        "flow": {"mach": 0.2, "reynolds": 5e6, "temperature": 300.0, "ref_area": 2.0},
        "sgs": {"model": "none"}, "wall_model": {"type": "none"}, "numerics": {"flux": "roe_muscl", "limiter": "none"},
        "solver": {"mode": "rans"}, "rans": {"turbulence": "sa", "max_iterations": 1000, "tolerance": 1e-10},
        "boundaries": BCS["plot3d"], "run": {"log_every": 10**6},
        "output": {"dir": str(Path(tempfile.mkdtemp()) / "out")}, "parallel": {"devices": ["cpu"]}}, case_dir=TMR))


def airfoil() -> Solver:
    return sa_naca0012.solver(7)


def urans(steady: Solver, dt: float, steps: int, rans: dict | None = None) -> Solver:
    """The same case from the free stream in ``steps`` dual-time steps of size dt."""
    cfg = copy.deepcopy(steady.cfg)
    cfg.solver.mode, cfg.run.dt = "urans", dt
    for k, v in (rans or {}).items():
        setattr(cfg.rans, k, v)
    s = Solver(cfg)
    s.advance(nsteps=steps)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--rans", default="{linear_solver: fgmres}", help="rans settings of the URANS runs (YAML)")
    args = ap.parse_args()
    init_warp()
    for name, make, dt, cols in (("2DZP 35x25", plate, 5.0, (4,)), ("NACA 0012 II.7", airfoil, 100.0, (3, 4, 10))):
        ref = make()
        ok = ref.run_steady()
        s = urans(ref, dt, args.steps, yaml.safe_load(args.rans))
        a, b = ref.force_coefficients(), s.force_coefficients()
        st = np.array(s.implicit.steps)
        print(f"{name}: steady {ref.step} iterations{'' if ok else ' (not converged)'}; URANS {args.steps} steps of "
              f"{dt:g}, {int(st[:, 3].sum())} subiterations (last step {int(st[-1, 3])}, residual {st[-1, 5]:.1e})")
        for c in cols:
            n = ref.FORCE_COLUMNS[c]
            print(f"  {n:4s} steady {a[c]:.8f}  URANS {b[c]:.8f}  difference {b[c] - a[c]:+.1e}")


if __name__ == "__main__":
    main()
