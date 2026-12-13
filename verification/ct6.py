"""R8: NACA 64A010 pitching about 0.248 c, AGARD CT case 6, with the linearized frequency domain solver.

    python verification/ct6.py                              # cases/naca64a010/case_ct6.yaml (grid: see there)
    python verification/ct6.py --data other.dat             # default: cases/naca64a010/agard_ct6_unsteady.dat

The steady solution starts from that on every other grid line (OUT/coarse: rans.cfl_max 200 while the shock
forms, then the rans settings of the case), injected into the grid; --no-coarse starts from the free stream.
Boundaries must be given by face.

Writes OUT/ct6_steady.dat (side, x/c, C_p), OUT/ct6_cp.dat (side = +1 upper / -1 lower, x/c, Re C_p, Im C_p per
radian; alpha = alpha_m + a Re e^{iwt}) and, with --plot, OUT/ct6.png; prints C_L and C_M (about the pitch axis, nose
up) per radian. The data file starts with the same four columns (AGARD R-702 table 2.10 already has this sign and
normalization); further columns are ignored. Resumable like every lfd: run.
"""

import argparse
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wmles_wrap.config import load_config  # noqa: E402

COARSE_ITERATIONS = (150, 100)  # rans.cfl_max 200 from the free stream, then the CFL of the case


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


def steady_cp(solver) -> np.ndarray:
    """(side, x, C_p) of the walls for the current state (side as in section_cp)."""
    from wmles_wrap.post.surface import surface_data

    up = {"y": 1, "z": 2}[solver.cfg.flow.lift_axis]
    rows = []
    for w in surface_data(solver).values():
        # S points into the fluid: upwards on the upper side
        rows.append(np.column_stack([np.sign(w.S[..., up]).ravel(), w.xf[..., 0].ravel(), w.cp.ravel()]))
    r = np.concatenate(rows)
    return r[np.lexsort((r[:, 1], -r[:, 0]))]


def coarse_start(s) -> None:
    """Initial state of ``s`` from a steady solution on every other node of the first two directions."""
    from wmles_wrap.config import config_from_dict
    from wmles_wrap.io.plot3d import write_plot3d
    from wmles_wrap.solver import Solver

    if any((n - 1) % 2 for x in s.parent_blocks for n in x.shape[:2]):
        raise SystemExit("the half-grid start needs even cell counts in i and j (--no-coarse)")
    out = s.out_dir / "coarse"
    out.mkdir(parents=True, exist_ok=True)
    write_plot3d(out / "grid.xyz", [x[::2, ::2] for x in s.parent_blocks])
    d = asdict(s.cfg)
    for key in ("case_dir", "lfd", "modes"):
        d.pop(key, None)
    d["grid"].update(file=str(out / "grid.xyz"), format="plot3d")
    d["output"]["dir"] = str(out)
    rans = s.cfg.rans
    # while the shock forms a better linear solution (60 vectors, 8 sweeps) overshoots and the iteration never settles
    start = dict(cfl_start=5.0, cfl_max=200.0, krylov_restart=40, krylov_sweeps=4)
    d["rans"].update(start)
    d["rans"].pop("force_convergence")
    c = Solver(config_from_dict(d, case_dir=s.cfg.case_dir))
    c.run_steady(max_iterations=COARSE_ITERATIONS[0], write=False)
    first = c.implicit.res0
    c.implicit = None
    for key in start:
        setattr(c.cfg.rans, key, getattr(rans, key))
    c.run_steady(max_iterations=COARSE_ITERATIONS[1])
    drop = c.implicit.history[-1][2] / first
    if not drop < 1e-4:
        raise SystemExit(f"the half-grid solution did not converge (residual drop {drop:.1e}): see {out}")
    s.load_parent_states([u.repeat(2, 0).repeat(2, 1) for u in c.parent_states()])
    s.turbulence.load_parent_nut([u.repeat(2, 0).repeat(2, 1) for u in c.turbulence.parent_nut()])


def plot(path: Path, q: np.ndarray, r: np.ndarray, steady, unsteady, k: float) -> None:
    """Steady C_p and the first harmonic of C_p (lines: computed, symbols: measured). The harmonic axes are scaled
    to the measurements; the peaks of the linear solution at the shocks are written into the panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#191919", "#666666"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted,
                         "ytick.color": muted, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    panels = ((q, steady, 2, "Steady $C_p$", "RANS"), (r, unsteady, 2, f"Re $C_p$ per radian, k = {k:g}", "LFD"),
              (r, unsteady, 3, f"Im $C_p$ per radian, k = {k:g}", "LFD"))
    for a, (c, d, col, title, name) in zip(ax, panels):
        a.axhline(0.0, color="#d9d9d9", lw=0.8, zorder=0)
        for side, label, color, face in ((1.0, "upper", "#257de0", "#257de0"), (-1.0, "lower", "#f47230", "white")):
            m = c[:, 0] == side
            a.plot(c[m, 1], c[m, col], color=color, lw=1.6, label=f"{name}, {label}")
            if d is not None:
                e = d[:, 0] == side
                a.plot(d[e, 1], d[e, col], "o", ms=5.5, mec=color, mfc=face, mew=1.3, label=f"measured, {label}")
        a.set_title(title, loc="left", color=ink)
        a.set_xlabel("x/c")
        a.set_xlim(-0.02, 1.02)
        if c is r and d is not None:
            lim = 1.5 * np.abs(d[:, 2:4]).max()
            a.set_ylim(-lim, lim)
            out = [(s, c[c[:, 0] == s]) for s in (1.0, -1.0)]
            text = [f"{'upper' if s > 0 else 'lower'}: {v[i, col]:+.0f} at x/c {v[i, 1]:.2f}" for s, v in out
                    for i in (int(np.argmax(np.abs(v[:, col]))),) if abs(v[i, col]) > lim]
            if text:
                a.text(0.98, 0.03, "LFD peaks off the axis\n" + "\n".join(text), transform=a.transAxes, ha="right",
                       va="bottom", color=muted, fontsize=8)
    ax[0].invert_yaxis()
    ax[0].legend(frameon=False, fontsize=8, labelcolor=ink)
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", type=Path, default=ROOT / "cases/naca64a010/case_ct6.yaml")
    ap.add_argument("--data", type=Path, default=ROOT / "cases/naca64a010/agard_ct6_unsteady.dat",
                    help="measured C_p: columns side (+1, -1), x/c, Re, Im per radian")
    ap.add_argument("--steady-data", type=Path, default=ROOT / "cases/naca64a010/agard_ct6_steady.dat",
                    help="measured steady C_p: columns side, x/c, C_p")
    ap.add_argument("--no-coarse", action="store_true", help="start the steady solution from the free stream")
    ap.add_argument("--plot", action="store_true", help="OUT/ct6.png: computed against measured C_p")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    from wmles_wrap.solver import Solver

    cfg = load_config(args.case)
    s = Solver(cfg)
    restart = s.out_dir / "restart_final.npz"
    if restart.exists():
        s.read_restart(restart)
        cfg.lfd.steady = False
    elif not args.no_coarse:
        coarse_start(s)
    s.run()
    c = s.force_coefficients()
    print(f"steady: C_L {c[3]:.5f}  C_D {c[4]:.6f}  C_M {c[10]:.5f}")
    q = steady_cp(s)
    np.savetxt(s.out_dir / "ct6_steady.dat", q, fmt="%.8e", header="side x/c C_p (steady)")
    if args.steady_data is not None:
        d = np.loadtxt(args.steady_data, ndmin=2)
        for side, name in ((1.0, "upper"), (-1.0, "lower")):
            a, e = q[q[:, 0] == side], d[d[:, 0] == side]
            cp = np.interp(e[:, 1], a[:, 1], a[:, 2])
            print(f"steady C_p, {name}: rms difference {np.sqrt(np.mean((cp - e[:, 2]) ** 2)):.3f}")
            for (x, m), v in zip(e[:, 1:3], cp):
                print(f"  x/c {x:.3f}  data {m:7.3f}   RANS {v:7.3f}")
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
            for (x, re, im), (cr, ci) in zip(e[:, 1:4], c):
                print(f"  x/c {x:.3f}  data {re:8.3f} {im:+8.3f}i   LFD {cr:8.3f} {ci:+8.3f}i")
    if args.plot:
        sd, ud = (None if f is None else np.loadtxt(f, ndmin=2) for f in (args.steady_data, args.data))
        plot(s.out_dir / "ct6.png", q, r, sd, ud, float(z["reduced_frequencies"][n]))


if __name__ == "__main__":
    main()
