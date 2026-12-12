"""R8: NACA 64A010 pitching about 0.248 c, AGARD CT case 6, with the linearized frequency domain solver.

    python verification/ct6.py                              # cases/naca64a010/case_ct6.yaml (grid: see there)
    python verification/ct6.py --data cp_di55.dat           # against the measured first harmonic of C_p

Writes OUT/ct6_cp.dat (surface +1 upper / -1 lower, x/c, Re C_p, Im C_p per radian; alpha = alpha_m + a Re e^{iwt})
and prints C_L and C_M (about the pitch axis, nose up) per radian. The data file has the same four columns; the
tables of AGARD R-702 have to be converted to this sign and normalization. Resumable like every lfd: run.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wmles_wrap.config import load_config  # noqa: E402


def section_cp(solver, n: int, k: float) -> np.ndarray:
    """(side, x, Re C_p, Im C_p) of the walls for the frequency index n, from lfd_surface_pitch."""
    import pyvista as pv

    up = {"y": 1, "z": 2}[solver.cfg.flow.lift_axis]
    rows = []
    for b in pv.read(solver.out_dir / f"lfd_surface_pitch_{n + 1:08d}.vtm"):
        g = b.compute_normals(cell_normals=True, point_normals=False) if isinstance(b, pv.PolyData) else b
        x = g.cell_centers().points
        rows.append(np.column_stack([x[:, up], x[:, 0], g.cell_data["cp_re"], g.cell_data["cp_im"]]))
    r = np.concatenate(rows)
    # upper and lower side: above or below the chord line through the leading and trailing edge points
    le, te = r[np.argmin(r[:, 1])], r[np.argmax(r[:, 1])]
    chord = le[0] + (te[0] - le[0]) * (r[:, 1] - le[1]) / (te[1] - le[1])
    r[:, 0] = np.where(r[:, 0] >= chord, 1.0, -1.0)
    return r[np.lexsort((r[:, 1], -r[:, 0]))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", type=Path, default=ROOT / "cases/naca64a010/case_ct6.yaml")
    ap.add_argument("--data", type=Path, help="measured C_p: columns side (+1, -1), x/c, Re, Im per radian")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    from wmles_wrap.solver import Solver

    cfg = load_config(args.case)
    s = Solver(cfg)
    restart = s.out_dir / "restart_final.npz"
    if restart.exists():
        s.read_restart(restart)
        cfg.lfd.steady = False
    s.run()
    z = np.load(s.out_dir / "lfd.npz")
    names = list(z["names"])
    area = cfg.flow.ref_area or 1.0
    i, m = names.index("plunge"), names.index("pitch")
    for n, k in enumerate(z["reduced_frequencies"]):
        cl, cm = 2.0 * z["gaf"][n, [i, m], m] / area
        print(f"k = {k:.4g}: C_L {cl.real:9.4f} {cl.imag:+9.4f}i   C_M {cm.real:9.4f} {cm.imag:+9.4f}i per radian "
              f"({z['vectors'][n, m]} vectors)")
    n = int(np.argmax(z["reduced_frequencies"]))
    r = section_cp(s, n, float(z["reduced_frequencies"][n]))
    path = s.out_dir / "ct6_cp.dat"
    np.savetxt(path, r, fmt="%.8e", header=f"k = {z['reduced_frequencies'][n]:g}: side x/c Re(C_p) Im(C_p) per radian")
    print(f"wrote {path}")
    if args.data is not None:
        d = np.loadtxt(args.data, ndmin=2)
        for side, name in ((1.0, "upper"), (-1.0, "lower")):
            a, e = r[r[:, 0] == side], d[d[:, 0] == side]
            if not len(e):
                continue
            c = np.column_stack([np.interp(e[:, 1], a[:, 1], a[:, q]) for q in (2, 3)])
            print(f"{name}: rms difference Re {np.sqrt(np.mean((c[:, 0] - e[:, 2]) ** 2)):.3f}, "
                  f"Im {np.sqrt(np.mean((c[:, 1] - e[:, 3]) ** 2)):.3f} (data rms "
                  f"{np.sqrt(np.mean(e[:, 2] ** 2)):.3f}, {np.sqrt(np.mean(e[:, 3] ** 2)):.3f})")
            for (x, re, im), (cr, ci) in zip(e[:, 1:], c):
                print(f"  x/c {x:.3f}  data {re:8.3f} {im:+8.3f}i   LFD {cr:8.3f} {ci:+8.3f}i")


if __name__ == "__main__":
    main()
