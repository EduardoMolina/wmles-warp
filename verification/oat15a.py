"""OAT15A transonic buffet with RANS-SA / URANS-SA (solver.mode: rans, urans) on the ONERA "Rizzi" grids
(cases/oat15a/OAT15A_Rizzi_N.cgns, git-ignored): M = 0.73, Re_c = 3e6, T0 = 300 K.

Experiment: Jacquin, Molton, Deck, Maury & Soulevant, AIAA J. 47(9), 2009: buffet onset near alpha = 3.5
deg; at 3.5 deg the buffet frequency is about 69 Hz (c = 0.23 m), St = f c / U about 0.066.

For every grid level and angle: a steady run (at most ``--steady-iterations``; it stalls when the flow
buffets), then with --urans dual time stepping from it to ``--t-end`` (c/U). The wall pressure is sampled
every step; the statistics cover the last ``--window`` c/U. Everything stays in
``--out``/L<level>_a<alpha>/{steady,urans}: forces.dat, subiterations.dat, surface.npz (x/c, z/c, time,
C_p(t), C_f(t)). ``--resume`` continues a finished or interrupted run to a later --t-end (and starts a
new one if there is nothing to continue).

The grids are far too small to split over GPUs: one case uses one device (``--device``, default the first
CUDA device, else the CPU). verification/oat15a_gpu.sh runs a list of cases on the GPU node. ``--check N``
compares the CUDA device with the CPU over N steps from the same state, and gives the time per step.

    conda run -n pyvista env PYTHONPATH=src python verification/oat15a.py --levels 1,2 --alpha 1.36,2.5 --out DIR
    conda run -n pyvista env PYTHONPATH=src python verification/oat15a.py --levels 1 --alpha 3.5,3.9 --urans --out DIR
    PYTHONPATH=src python verification/oat15a.py --levels 1,3 --alpha 3.5 --check 20 --out runs/oat15a/check   # GPU node
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import warp as wp
import yaml

from cylinder import shedding
from wmles_wrap.config import config_from_dict
from wmles_wrap.parallel.devices import init_warp
from wmles_wrap.post.surface import wall_data
from wmles_wrap.solver import Solver

CASE = Path(__file__).resolve().parents[1] / "cases" / "oat15a"
RESTART_EVERY = 200  # steps between restart files (with the surface samples) of an unsteady run
DEVICE = "cpu"  # set from --device
BUFFET = 1e-3  # standard deviation of C_L over the window above which the flow counts as unsteady


def config(level: int, alpha: float, out: Path, mode: str, dt: float, t_end: float, rans: dict):
    raw = yaml.safe_load((CASE / "case.yaml").read_text())
    raw["grid"]["file"] = f"OAT15A_Rizzi_{level}.cgns"
    raw["flow"]["beta"] = alpha
    raw["solver"]["mode"] = mode
    raw["output"]["dir"] = str(out)
    raw["parallel"] = {"devices": [DEVICE], "partitions": 1}
    raw["rans"].update(rans)
    raw["run"] = {"dt": dt, "t_end": t_end, "log_every": 1} if mode == "urans" else {"log_every": 20}
    return config_from_dict(raw, case_dir=CASE)


def airfoil(s: Solver):
    """x/c, z/c, C_p, C_f (signed along the free stream), y+ on the airfoil without the blunt base
    (block 0, jmin), from the lower trailing edge around the nose to the upper one."""
    w = wall_data(s)[(0, 2)]
    return w.xf[:, 0, 0], w.xf[:, 0, 2], w.cp[:, 0], w.cf[:, 0], w.yplus[:, 0]


def shock(x, z, cp) -> float:
    """Shock position on the upper surface: the steepest pressure rise in 0.2 < x/c < 0.8."""
    i = np.nonzero((z > 0) & (x > 0.2) & (x < 0.8))[0]
    g = np.diff(cp[i]) / np.diff(x[i])
    k = int(np.argmax(g))
    return float(0.5 * (x[i][k] + x[i][k + 1]))


def steady(level: int, alpha: float, out: Path, iterations: int, rans: dict) -> None:
    opts = {"linear_solver": "relax", "cfl_max": 200.0, "tolerance": 1e-8, "max_iterations": iterations, **rans}
    s = Solver(config(level, alpha, out, "rans", 0.0, 0.0, opts))
    t0 = time.perf_counter()
    ok = s.run_steady()
    d = np.loadtxt(out / "forces.dat")
    x, z, cp, cf, yp = airfoil(s)
    np.savez(out / "surface.npz", x=x, z=z, cp=cp, cf=cf)
    m = d[:, 0] > d[-1, 0] - 200
    sep = x[(z > 0) & (x > 0.2) & (cf < 0)]
    print(f"L{level} a{alpha:g} steady: {sum(b.ncells for b in s.subs)} cells, {s.step} iterations"
          f"{'' if ok else ' (not converged)'}, drop {s.implicit.history[-1][2] / s.implicit.res0:.1e}, "
          f"{time.perf_counter() - t0:.0f} s; C_L {d[-1, 5]:.4f} C_D {d[-1, 6]:.5f} C_My {d[-1, 12]:.4f} "
          f"(C_L range of the last 200: {np.ptp(d[m, 5]):.1e}), shock x/c {shock(x, z, cp):.3f}, "
          f"C_f < 0 on {len(sep)} cells{f' x/c {sep.min():.2f}-{sep.max():.2f}' if len(sep) else ''}, "
          f"max y+ {yp.max():.2f}", flush=True)


def urans(level: int, alpha: float, out: Path, start: Path, dt: float, t_end: float, window: float,
          resume: bool, rans: dict) -> None:
    s = Solver(config(level, alpha, out, "urans", dt, t_end, rans))
    files = sorted(out.glob("restart_*.npz")) if resume else []
    T, CP, CF = [], [], []
    if files:
        s.read_restart(files[-1])
        with np.load(out / "surface.npz") as f:
            m = f["t"] <= s.time * (1 + 1e-12)
            T, CP, CF = list(f["t"][m]), list(f["cp"][m]), list(f["cf"][m])
        for name in ("forces.dat", "subiterations.dat"):  # drop rows after the restart step
            rows = (out / name).read_text().splitlines(keepends=True)
            (out / name).write_text("".join(r for r in rows if r.startswith("#") or int(r.split()[0]) <= s.step))
    else:
        for old in (*out.glob("restart_*.npz"), out / "forces.dat", out / "subiterations.dat"):
            old.unlink(missing_ok=True)
        s.read_restart(start / "restart_final.npz")
    x, z = airfoil(s)[:2]
    wall, n0 = time.perf_counter(), s.step

    def save():
        np.savez(out / "surface.npz", x=x, z=z, t=np.array(T), cp=np.array(CP), cf=np.array(CF))
        new = out / f"restart_{s.step:08d}.npz"
        s.write_restart(new)
        for old in out.glob("restart_*.npz"):  # only once the new one is complete
            if old != new:
                old.unlink()

    while s.time < t_end * (1 - 1e-12):
        s.advance(nsteps=1, t_end=t_end, log_every=1)
        _, _, cp, cf, _ = airfoil(s)
        T.append(s.time), CP.append(cp), CF.append(cf)
        if s.step % RESTART_EVERY == 0:
            save()
    if s.step > n0:
        save()
        s.write_output()
    report(level, alpha, out, window, (time.perf_counter() - wall) / max(s.step - n0, 1))


def check(level: int, alpha: float, out: Path, nsteps: int, dt: float, rans: dict) -> None:
    """``nsteps`` steps from the same steady restart on DEVICE (twice) and on the CPU: differences of the
    final state and of C_L, and the time per step. The first step (kernel compilation) is not timed."""
    global DEVICE
    dev, res = DEVICE, {}
    for name, d in (("device", dev), ("repeat", dev), ("cpu", "cpu")):
        DEVICE = d
        s = Solver(config(level, alpha, out / name, "urans", dt, 1e9, rans))
        s.read_restart(out / "steady" / "restart_final.npz")
        cl = []
        for i in range(nsteps + 1):
            if i == 1:
                wp.synchronize()
                t0 = time.perf_counter()
            s.advance(nsteps=1)
            cl.append(s.force_coefficients()[3])
        wp.synchronize()
        sec = (time.perf_counter() - t0) / nsteps
        st = np.array(s.implicit.steps)
        res[name] = (s.parent_states(), np.array(cl))
        print(f"L{level} a{alpha:g} {name:6s} {d:7s}: {sec:.3f} s/step, {st[1:, 3].mean():.1f} subits, "
              f"{st[1:, 8].mean():.0f} linear iterations per step, C_L {cl[-1]:.8f}", flush=True)
    DEVICE = dev
    same = all(np.array_equal(a, b) for a, b in zip(res["device"][0], res["repeat"][0]))
    du = max(np.abs(a - b).max() for a, b in zip(res["device"][0], res["cpu"][0]))
    print(f"  {dev} repeatable bit for bit: {same}; {dev} - cpu after {nsteps + 1} steps: max |dU| {du:.1e}, "
          f"max |dC_L| {np.abs(res['device'][1] - res['cpu'][1]).max():.1e}", flush=True)


def report(level: int, alpha: float, out: Path, window: float, sec: float = float("nan")) -> None:
    d, st = np.loadtxt(out / "forces.dat"), np.loadtxt(out / "subiterations.dat")
    t, cl, cd = d[:, 1], d[:, 5], d[:, 6]
    m = t >= t[-1] - window
    print(f"L{level} a{alpha:g} urans: t {t[-1]:g}, {len(st)} steps, {sec:.2f} s/step, {st[:, 3].mean():.1f} subits "
          f"({np.mean(st[:, 6] > 1e-3):.0%} above a drop of 1e-3); last {window:g} c/U: C_L {cl[m].mean():.4f}, "
          f"std {cl[m].std():.4f}, C_D {cd[m].mean():.5f}, std {cd[m].std():.5f}")
    with np.load(out / "surface.npz") as f:
        x, z, tt, CP = f["x"], f["z"], f["t"], f["cp"]
    w = tt >= tt[-1] - window
    xs = np.array([shock(x, z, c) for c in CP[w]])
    rms = CP[w].std(axis=0)
    up = (z > 0) & (x > 0.05) & (x < 0.95)
    k = np.nonzero(up)[0][np.argmax(rms[up])]
    print(f"  shock x/c {xs.min():.3f}-{xs.max():.3f} (time-mean C_p: {shock(x, z, CP[w].mean(0)):.3f}), "
          f"max p_rms/q_inf {rms[k]:.3f} at x/c {x[k]:.3f}")
    if cl[m].std() > BUFFET:
        try:
            r = shedding(t[m], cl[m], cd[m], 2)
            print(f"  St {r['St']:.4f} over the last 2 periods (spread {r['dT']:.1e}), C_L amplitude {r['CL']:.4f}")
        except RuntimeError as e:
            print(f"  {e}")
    # growth or decay: half peak-to-peak C_L in successive intervals of 20 c/U
    a = [np.ptp(cl[(t > b) & (t <= b + 20)]) / 2 for b in np.arange(0, t[-1] - 19.9, 20)]
    print("  C_L half range per 20 c/U: " + " ".join(f"{v:.1e}" for v in a), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="1")
    ap.add_argument("--alpha", default="3.5")
    ap.add_argument("--urans", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue the unsteady run in --out")
    ap.add_argument("--report", action="store_true", help="only evaluate the files in --out")
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--t-end", type=float, default=200.0)
    ap.add_argument("--window", type=float, default=60.0)
    ap.add_argument("--steady-iterations", type=int, default=1500)
    ap.add_argument("--rans", default="{}", help="extra rans settings of the last stage (YAML)")
    ap.add_argument("--check", type=int, default=0, metavar="N", help="compare --device with the CPU over N steps")
    ap.add_argument("--device", default=None, help="cpu, cuda:0, ... (default: cuda:0 if there is one)")
    ap.add_argument("--out", required=True)
    ap.add_argument("-v", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.v else logging.WARNING)
    init_warp()
    global DEVICE
    DEVICE = args.device or ("cuda:0" if wp.get_cuda_device_count() else "cpu")
    extra = yaml.safe_load(args.rans) or {}
    for level in (int(v) for v in args.levels.split(",")):
        for alpha in (float(v) for v in args.alpha.split(",")):
            out = Path(args.out).resolve() / f"L{level}_a{alpha:g}"
            if args.report:
                report(level, alpha, out / "urans", args.window)
                continue
            if not (out / "steady" / "restart_final.npz").exists():
                steady(level, alpha, out / "steady", args.steady_iterations,
                       {} if args.urans or args.check else extra)
            if args.check:
                check(level, alpha, out, args.check, args.dt, extra)
                continue
            if args.urans:
                urans(level, alpha, out / "urans", out / "steady", args.dt, args.t_end, args.window, args.resume, extra)


if __name__ == "__main__":
    main()
