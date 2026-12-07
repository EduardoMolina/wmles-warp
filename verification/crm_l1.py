"""NASA CRM wing-body, DPW-5 grid L1 (0.64M cells): development runs of the steady SA solver.

Not a DPW result: fixed angle of attack (no C_L driver), the coarsest grid of the family. Used to
develop the R4 multigrid on a real 3D multiblock grid (docs/plan_rans.md). Reports the residual
history and C_L, C_D (pressure / viscous) on the half model, S_ref/2 = 297360 in^2, alpha in the
x-z plane (z up).

    PYTHONPATH=src python verification/crm_l1.py --iterations 300 [--rans '{cfl_max: 200}'] [--partitions 4]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import yaml

from wmles_wrap.config import config_from_dict
from wmles_wrap.post.surface import wall_data
from wmles_wrap.solver import Solver

CASE = Path(__file__).resolve().parents[1] / "cases" / "crm"


def forces(s):
    """C_L, C_D, C_Dp, C_Dv of the half model (flow.ref_area, alpha = flow.beta in x-z)."""
    cfg = s.cfg
    p_inf = s.gas.R  # rho = T = 1
    a = np.radians(cfg.flow.beta)
    drag, lift = np.array([np.cos(a), 0.0, np.sin(a)]), np.array([-np.sin(a), 0.0, np.cos(a)])
    Fp, Fv = np.zeros(3), np.zeros(3)
    for wd in wall_data(s).values():
        A = np.linalg.norm(wd.S, axis=-1)[..., None]
        Fp += (-(wd.p - p_inf)[..., None] * wd.S).reshape(-1, 3).sum(0)
        Fv += (wd.tau * A).reshape(-1, 3).sum(0)
    q = 0.5 * cfg.flow.ref_area
    F = Fp + Fv
    return {"CL": F @ lift / q, "CD": F @ drag / q, "CDp": Fp @ drag / q, "CDv": Fv @ drag / q}


def run(iterations: int, rans: dict | None = None, partitions: int = 1, out: str | None = None):
    d = yaml.safe_load((CASE / "DPW5_l1.yaml").read_text())
    d["rans"].update({"max_iterations": iterations, **(rans or {})})
    d["parallel"]["partitions"] = partitions
    d["run"]["log_every"] = 10
    if out is not None:
        d["output"]["dir"] = out
    s = Solver(config_from_dict(d, case_dir=CASE))
    t0 = time.perf_counter()
    converged = s.run_steady()
    return s, converged, time.perf_counter() - t0


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--rans", default="{}", help="extra rans settings (YAML)")
    ap.add_argument("--partitions", type=int, default=1)
    ap.add_argument("--out", default=None, help="output directory (default: cases/crm/out)")
    args = ap.parse_args()
    if not (CASE / "L1.T.rev01.cgns").exists():
        raise SystemExit("cases/crm/L1.T.rev01.cgns not found (DPW-5 common grid, downloaded by the user)")
    s, ok, dt = run(args.iterations, yaml.safe_load(args.rans), args.partitions, args.out)
    h = s.implicit.history
    print(f"{s.implicit.iteration} iterations, {dt:.0f} s, residual drop {h[-1][2] / s.implicit.res0:.3e}, "
          f"nut drop {h[-1][4] / s.implicit.res0_turb:.3e}, CFL retries {s.implicit.retries}")
    c = forces(s)
    print("  ".join(f"{k} {v:.5f}" for k, v in c.items()))
