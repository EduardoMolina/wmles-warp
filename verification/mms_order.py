"""Order-of-accuracy study with the method of manufactured solutions (MMS).

Curvilinear two-block grid (second block with permuted/flipped index axes), periodic in x,
exact-solution (Dirichlet) ghost cells on the y/z faces, decomposed into several partitions.
Unsteady manufactured solution advanced to t_end with dt proportional to h.

With --overset (R10): a Cartesian background box [0, 1]^3 (Dirichlet faces) holds a finer
curvilinear patch, rotated about z and x, whose six faces are overset boundaries; overlap
minimization blanks the background inside the patch. Errors over the field cells of both grids.

    conda run -n pyvista env PYTHONPATH=src python verification/mms_order.py [--euler] [--dissipation roe]
    conda run -n pyvista env PYTHONPATH=src python verification/mms_order.py --overset [--grids 8,16,32]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from helpers import _two_block_case  # noqa: E402

from wmles_wrap.config import config_from_dict  # noqa: E402
from wmles_wrap.io.plot3d import write_plot3d  # noqa: E402
from wmles_wrap.parallel.devices import init_warp  # noqa: E402
from wmles_wrap.solver import Solver  # noqa: E402
from wmles_wrap.verify.mms import default_solution  # noqa: E402

VARS = ("rho", "u", "v", "w", "p")


def run_mms(n: int, viscous: bool = True, dissipation: str = "none", partitions: int = 3,
            t_end: float = 0.1, precision: str = "float64") -> dict[str, tuple[float, float]]:
    """Returns {var: (L2 error, Linf error)} at t_end on a grid with n cells per unit length."""
    tmp = Path(tempfile.mkdtemp())
    dir_bc = [
        {"faces": ["jmin", "jmax", "kmin", "kmax"], "type": "dirichlet", "block": 0},
        {"faces": ["imin", "imax", "jmin", "jmax"], "type": "dirichlet", "block": 1},
    ]
    solver = _two_block_case(
        tmp, partitions, dims=(2 * n + 1, n + 1, n + 1),
        extra={
            "flow": {"mach": 0.5, "reynolds": 50.0, "temperature": 300.0},
            "numerics": {"viscous": viscous, "dissipation": dissipation, "precision": precision},
            "sgs": {"model": "none"},
            "boundaries": dir_bc,
            "periodic": [{"translation": [2.0, 0.0, 0.0]}],
            "run": {"dt": 0.05 / n},
        },
    )
    return _advance_and_measure(solver, viscous, t_end)


def overset_grids(n: int) -> list[np.ndarray]:
    """Background: n^3 cells on [0, 1]^3. Patch: n^3 cells on a wavy cube of side 0.4 (h 0.4/n),
    rotated by 0.5 rad about z and 0.3 rad about x, centred at (0.5, 0.5, 0.5)."""
    t = np.linspace(0.0, 1.0, n + 1)
    bg = np.stack(np.meshgrid(t, t, t, indexing="ij"), -1)
    q = np.stack(np.meshgrid(*(np.linspace(-0.2, 0.2, n + 1),) * 3, indexing="ij"), -1)
    w = 0.01 * np.sin(np.pi * q[..., [1, 2, 0]] / 0.2)
    q = q + w
    cz, sz, cx, sx = np.cos(0.5), np.sin(0.5), np.cos(0.3), np.sin(0.3)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    return [bg, q @ (rx @ rz).T + 0.5]


def run_mms_overset(n: int, viscous: bool = True, dissipation: str = "none", partitions: int = 3,
                    t_end: float = 0.1, precision: str = "float64") -> dict[str, tuple[float, float]]:
    """As run_mms on the overset background + patch system (errors over field cells)."""
    tmp = Path(tempfile.mkdtemp())
    write_plot3d(tmp / "g.p3d", overset_grids(n))
    solver = Solver(config_from_dict({
        "grid": {"file": "g.p3d"},
        "flow": {"mach": 0.5, "reynolds": 50.0, "temperature": 300.0},
        "numerics": {"viscous": viscous, "dissipation": dissipation, "precision": precision},
        "sgs": {"model": "none"},
        "boundaries": [{"faces": ["imin", "imax", "jmin", "jmax", "kmin", "kmax"], "type": "dirichlet", "block": 0},
                       {"faces": ["imin", "imax", "jmin", "jmax", "kmin", "kmax"], "type": "overset", "block": 1}],
        "overset": {},
        "run": {"dt": 0.02 / n},  # the patch spacing 0.4 / n sets the explicit (viscous) limit
        "output": {"dir": str(tmp / "out")},
        "parallel": {"devices": ["cpu"], "partitions": partitions}}, case_dir=tmp))
    st = solver.overset_connectivity.stats
    if st["orphans"]:
        raise RuntimeError(f"overset MMS: {st['orphans']} orphans")
    return _advance_and_measure(solver, viscous, t_end)


def _advance_and_measure(solver, viscous: bool, t_end: float) -> dict[str, tuple[float, float]]:
    ms = default_solution(solver.gas, viscous=viscous)
    solver.set_primitive_field(lambda xc: ms.primitives(xc, 0.0))
    solver.integrator.exact_fn = ms.primitives
    solver.integrator.source_fn = ms.source
    solver.advance(t_end=t_end)
    sq = np.zeros(5)
    linf = np.zeros(5)
    vol_tot = 0.0
    for s in solver.subs:
        U = solver.interior(solver.U[s.id].numpy()).astype(np.float64)
        prim = solver.gas.primitives(U)
        num = np.stack([prim[k] for k in VARS], axis=-1)
        xc = solver.interior(solver.metrics[s.id].xc.numpy()).astype(np.float64)
        vol = solver.interior(solver.metrics[s.id].vol.numpy()).astype(np.float64)
        err = num - ms.primitives(xc, solver.time)
        if solver.overset is not None:  # field cells only (receivers are interpolated, holes frozen)
            vol = vol * (solver.interior(solver.overset.iblank_host[s.id]) == 1)
            err = err * (vol > 0)[..., None]
        sq += (err**2 * vol[..., None]).sum(axis=(0, 1, 2))
        linf = np.maximum(linf, np.abs(err).max(axis=(0, 1, 2)))
        vol_tot += vol.sum()
    l2 = np.sqrt(sq / vol_tot)
    return {k: (l2[i], linf[i]) for i, k in enumerate(VARS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--euler", action="store_true")
    ap.add_argument("--dissipation", default="none")
    ap.add_argument("--grids", default="8,16,32")
    ap.add_argument("--precision", default="float64")
    ap.add_argument("--overset", action="store_true", help="background box with an overlapping rotated patch (R10)")
    args = ap.parse_args()
    init_warp()
    grids = [int(g) for g in args.grids.split(",")]
    run = run_mms_overset if args.overset else run_mms
    res = [run(n, viscous=not args.euler, dissipation=args.dissipation, precision=args.precision) for n in grids]
    print(f"MMS {'Euler' if args.euler else 'Navier-Stokes'}, dissipation={args.dissipation}"
          f"{', overset' if args.overset else ''}")
    print(f"{'n':>4} " + " ".join(f"{v + ' L2':>11} {'ord':>5}" for v in VARS))
    for i, n in enumerate(grids):
        row = f"{n:4d} "
        for v in VARS:
            e = res[i][v][0]
            o = np.log(res[i - 1][v][0] / e) / np.log(grids[i] / grids[i - 1]) if i else float("nan")
            row += f"{e:11.3e} {o:5.2f} "
        print(row)
    print("Linf:")
    for i, n in enumerate(grids):
        row = f"{n:4d} "
        for v in VARS:
            e = res[i][v][1]
            o = np.log(res[i - 1][v][1] / e) / np.log(grids[i] / grids[i - 1]) if i else float("nan")
            row += f"{e:11.3e} {o:5.2f} "
        print(row)


if __name__ == "__main__":
    main()
