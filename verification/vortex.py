"""Temporal accuracy of the dual-time stepping (solver.mode: urans) on an isentropic vortex.

An inviscid isentropic vortex is convected through a doubly periodic box (one cell in span). All
runs share one grid and one spatial residual (roe_muscl, unlimited); the reference is the explicit
SSP-RK3 solution (solver.mode: les) at a much smaller step, so the differences are time errors
only. Expected: first order for BDF1, second order for BDF2. ``--tolerances`` sweeps the
subiteration drop (rans.dual_time.tolerance) at fixed time step: how far the subiterations must
converge for the time error to dominate.

    conda run -n pyvista env PYTHONPATH=src python verification/vortex.py [--n 32] [--dts 0.4,0.2,0.1,0.05]
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

from wmles_wrap.config import config_from_dict
from wmles_wrap.io.plot3d import write_plot3d
from wmles_wrap.parallel.devices import init_warp
from wmles_wrap.solver import Solver

L = 10.0  # box size (vortex radius 1, free-stream speed 1)
B = 0.5  # largest swirl velocity


def vortex_state(gas, xc, t=0.0, center=(5.0, 5.0)):
    """Exact primitives [rho, u, v, w, p] at time t: u_theta = B r exp((1 - r^2)/2) and
    c_p T = c_p - B^2/2 exp(1 - r^2) (radial equilibrium at constant entropy)."""
    d = [xc[..., 0] - center[0] - t, xc[..., 1] - center[1]]
    dx, dy = (a - L * np.round(a / L) for a in d)
    e = np.exp(0.5 * (1.0 - dx * dx - dy * dy))
    T = 1.0 - 0.5 * B * B * e * e / gas.cp
    rho = T ** (1.0 / (gas.gamma - 1.0))
    return np.stack([rho, 1.0 - B * dy * e, B * dx * e, np.zeros_like(rho), rho * gas.R * T], axis=-1)


def vortex_solver(tmp: Path, n: int, mode: str, dt: float, rans: dict | None = None, partitions: int = 1,
                  mach: float = 0.5) -> Solver:
    tmp.mkdir(parents=True, exist_ok=True)
    x = np.linspace(0.0, L, n + 1)
    write_plot3d(tmp / "box.p3d", [np.stack(np.meshgrid(x, x, np.array([0.0, L / n]), indexing="ij"), -1)])
    s = Solver(config_from_dict({
        "grid": {"file": "box.p3d"}, "flow": {"mach": mach, "reynolds": 1.0, "temperature": 300.0},
        "sgs": {"model": "none"}, "wall_model": {"type": "none"},
        "numerics": {"flux": "roe_muscl", "limiter": "none", "viscous": False},
        "solver": {"mode": mode}, "rans": rans or {},
        "boundaries": [{"faces": ["kmin", "kmax"], "type": "slip"}],
        "periodic": [{"translation": [L, 0, 0]}, {"translation": [0, L, 0]}],
        "run": {"dt": dt, "t_end": 1.0}, "output": {"dir": str(tmp / "out")},
        "parallel": {"devices": ["cpu"], "partitions": partitions}}, case_dir=tmp))
    s.set_primitive_field(lambda xc: vortex_state(s.gas, xc))
    return s


def rms(a, b) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def reference(n: int, t_end: float, dt: float = 0.0025) -> np.ndarray:
    """SSP-RK3 state (conservative, parent block 0) at t_end."""
    s = vortex_solver(Path(tempfile.mkdtemp()), n, "les", dt)
    s.advance(t_end=t_end)
    return s.parent_states()[0]


def run_dual(n: int, dt: float, t_end: float, scheme: str = "bdf2", tolerance: float = 1e-8, sub: int = 100,
             rans: dict | None = None, partitions: int = 1):
    """(state at t_end, mean subiterations per step, seconds)."""
    s = vortex_solver(Path(tempfile.mkdtemp()), n, "urans", dt, partitions=partitions, rans={
        "cfl_start": 100.0, **(rans or {}),
        "dual_time": {"scheme": scheme, "tolerance": tolerance, "max_subiterations": sub}})
    t0 = time.perf_counter()
    s.advance(t_end=t_end)
    nsub = [r[3] for r in s.implicit.steps]
    return s.parent_states()[0], float(np.mean(nsub)), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--t-end", type=float, default=2.0)
    ap.add_argument("--dts", default="0.4,0.2,0.1,0.05")
    ap.add_argument("--tolerances", default="1e-1,1e-2,1e-3,1e-4,1e-6", help="subiteration drops ('' to skip)")
    ap.add_argument("--tolerance-dt", type=float, default=0.1)
    ap.add_argument("--rans", default="{}", help="extra rans settings (YAML)")
    args = ap.parse_args()
    init_warp()
    rans = yaml.safe_load(args.rans)
    ref = reference(args.n, args.t_end)
    gas = vortex_solver(Path(tempfile.mkdtemp()), args.n, "les", 0.1).gas
    xc = (np.arange(args.n) + 0.5) * L / args.n
    x = np.stack(np.meshgrid(xc, xc, [0.0], indexing="ij"), -1)
    W = vortex_state(gas, x, args.t_end)
    exact = gas.conservative(W[..., 0], W[..., 1], W[..., 2], W[..., 3], W[..., 4] / (W[..., 0] * gas.R))
    print(f"vortex {args.n}x{args.n}, t = {args.t_end}: rms error vs SSP-RK3 on the same grid; "
          f"space error of rho v {rms(ref[..., 2], exact[..., 2]):.2e}")
    print(f"{'scheme':>6} {'dt':>7} {'subits':>6} {'rho':>10} {'ord':>5} {'rho v':>10} {'ord':>5} {'s':>6}")
    for scheme in ("bdf1", "bdf2"):
        last = None
        for dt in (float(v) for v in args.dts.split(",")):
            U, nsub, sec = run_dual(args.n, dt, args.t_end, scheme, rans=rans)
            e = rms(U[..., 0], ref[..., 0]), rms(U[..., 2], ref[..., 2])
            o = [np.log(a / b) / np.log(last[0] / dt) for a, b in zip(last[1], e)] if last else [np.nan] * 2
            last = (dt, e)
            print(f"{scheme:>6} {dt:7.4f} {nsub:6.1f} {e[0]:10.3e} {o[0]:5.2f} {e[1]:10.3e} {o[1]:5.2f} {sec:6.1f}")
    if args.tolerances:
        dt = args.tolerance_dt
        tight, _, _ = run_dual(args.n, dt, args.t_end, rans=rans)
        print(f"BDF2, dt = {dt}: subiteration tolerance (time error of rho v {rms(tight[..., 2], ref[..., 2]):.2e})")
        for tol in (float(v) for v in args.tolerances.split(",")):
            U, nsub, sec = run_dual(args.n, dt, args.t_end, tolerance=tol, rans=rans)
            print(f"  drop {tol:7.0e}: {nsub:5.1f} subits  error vs SSP-RK3 {rms(U[..., 2], ref[..., 2]):.3e}  "
                  f"iteration error {rms(U[..., 2], tight[..., 2]):.3e}  {sec:5.1f} s")


if __name__ == "__main__":
    main()
