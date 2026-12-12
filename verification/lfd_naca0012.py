"""Linearized frequency domain solver (R8, numerics/lfd.py) on the NACA 0012 (TMR family II grids, Re 6e6,
SA, pitch about c/4 and plunge), without reference data from other codes:

    steady   k = 0: dC_L/dalpha and dC_M/dalpha of the LFD solution against central differences of converged
             steady solutions on grids pitched by +-1e-4 rad
    urans    LFD against forced-motion dual time stepping (moving grid, BDF2) at small and large
             amplitude, with the LFD solution at s = i omega and at the BDF2 symbol of the time step (which
             removes the time error from the comparison)
    sweep    GAFs over the reduced frequency against Theodorsen's flat plate (incompressible, inviscid: a
             trend, not a reference value; use --mach 0.15 --alpha 0)

    conda run -n pyvista env PYTHONPATH=src python verification/lfd_naca0012.py --checks steady,urans \
        [--level 7] [--mach 0.8 --alpha 1.25] [--k 0.2] [--amplitudes 1e-3,1e-2] [--steps 32,64] [--periods 4]

Coefficients: C_L = 2 F_z (the z-force; alpha is small), C_M = 2 M about c/4, nose up, per radian (pitch)
or per chord of plunge. The steady state is kept in --out and reused. A linear solution needs a
differentiable residual: numerics.entropy_fix_linear smooths the kink of |u_n| in the Roe flux.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from sa_naca0012 import BCS, TMR
from wmles_wrap.config import LfdCfg, config_from_dict
from wmles_wrap.numerics.lfd import LfdSolver, bdf2_symbol
from wmles_wrap.parallel.devices import init_warp
from wmles_wrap.solver import Solver
from wmles_wrap.structure.modes import build_modes, generalized_forces, wall_forces

RESULTS = Path(__file__).resolve().parent / "results"


def case(args, name: str, mode: str = "rans", **extra) -> Solver:
    g = f"n0012familyII.{args.level}"
    data = {
        "grid": {"file": f"{g}.p3dfmt", "nmf": f"{g}.nmf"},
        "flow": {"mach": args.mach, "reynolds": 6e6, "temperature": 300.0, "beta": args.alpha, "lift_axis": "z",
                 "ref_area": 1.0, "moment_center": [0.25, 0.0, 0.0]},
        "sgs": {"model": "none"}, "wall_model": {"type": "none"},
        "numerics": {"flux": "roe_muscl", "limiter": args.limiter, "entropy_fix_linear": 0.05},
        "solver": {"mode": mode},
        "rans": {"turbulence": "sa", "linear_solver": "fgmres", "preconditioner": "multigrid",
                 "multigrid": {"levels": 3}, "krylov_restart": 40, "krylov_tolerance": 0.05, "max_iterations": 400,
                 "tolerance": 1e-11, "cfl_max": 1e5,
                 "dual_time": {"tolerance": 1e-4, "absolute_tolerance": 1e-12, "max_subiterations": 20}},
        "boundaries": BCS, "modes": [{"type": "plunge"}, {"type": "pitch"}], "run": {"log_every": 20},
        "output": {"dir": str(Path(args.out).resolve() / f"II{args.level}_M{args.mach:g}_a{args.alpha:g}_{args.limiter}" / name)},
        "parallel": {"devices": args.devices.split(","), "partitions": args.partitions}}
    for k, v in extra.items():
        data[k] = {**data.get(k, {}), **v}
    return Solver(config_from_dict(data, case_dir=TMR))


def steady(args) -> Solver:
    s = case(args, "steady")
    f = s.out_dir / "restart_final.npz"
    if f.exists():
        s.read_restart(f)
        s.step = 0
    else:
        ok = s.run_steady()
        h = s.implicit.history[-1]
        print(f"steady: {'converged' if ok else 'NOT converged'} in {s.step} iterations, drop {h[2] / s.implicit.res0:.1e}")
    c = s.force_coefficients()
    print(f"steady state: C_L {c[3]:.6f}  C_D {c[4]:.6f}  C_M {c[10]:.6f}")
    s.implicit = None
    return s


def lfd_config(args) -> LfdCfg:
    return LfdCfg([0.0], restart=args.restart, tolerance=args.tolerance, max_vectors=2000)


def solve(lfd, modes, rhs, s, initial=False):
    info = lfd.solve(rhs, s, initial=initial)
    if not info.converged:
        print(f"  WARNING: LFD at s = {s} stopped at {info.drop:.1e}")
    return 2.0 * generalized_forces(modes, {k: v[0] for k, v in lfd.surface_response(rhs).items()}), info


def check_steady(args, s, modes) -> dict:
    lfd = LfdSolver(s, lfd_config(args))
    (cl, cm), info = solve(lfd, modes, lfd.linearize("pitch", modes[1].dx), 0.0)
    del lfd
    X0, U0 = [x.copy() for x in s.parent_blocks], (s.parent_states(), s.turbulence.parent_nut())
    h, F, t0 = 1e-4, [], time.perf_counter()
    for sign in (1, -1):
        s.load_parent_states(U0[0])
        s.turbulence.load_parent_nut(U0[1])
        s.update_grid([x + sign * h * d for x, d in zip(X0, modes[1].dx)])
        s.implicit = None
        s.cfg.rans.cfl_start = 1e4  # from the neighbouring solution
        s.run_steady(max_iterations=60, write=False)
        F.append(2.0 * generalized_forces(modes, wall_forces(s)))
    sec = time.perf_counter() - t0
    s.update_grid(X0)
    s.load_parent_states(U0[0])
    s.turbulence.load_parent_nut(U0[1])
    s.implicit = None
    fd = (F[0] - F[1]) / (2 * h)
    print(f"k = 0   dC_L/da  LFD {cl.real:.6f}  steady differences {fd[0]:.6f}  ({abs(cl.real / fd[0] - 1):.1e})")
    print(f"        dC_M/da  LFD {cm.real:.6f}  steady differences {fd[1]:.6f}  ({abs(cm.real / fd[1] - 1):.1e})"
          f"   LFD {info.vectors} vectors, {info.seconds:.0f} s; two steady solutions {sec:.0f} s")
    return {"lfd": [cl.real, cm.real], "differences": list(fd), "vectors": info.vectors, "seconds": info.seconds}


def check_urans(args, s, modes) -> list:
    out = []
    restart = s.out_dir / "restart_final.npz"
    omega = args.k / 0.5
    lfd = LfdSolver(s, lfd_config(args))
    for j, _ in [(q, m) for q, m in enumerate(modes) if m.name in args.mode.split(",")]:
        rhs = lfd.linearize(modes[j].name, modes[j].dx)
        exact, info0 = solve(lfd, modes, rhs, 1j * omega)
        print(f"{modes[j].name}, k = {args.k:g}, M = {args.mach:g}, alpha = {args.alpha:g}:  (C_L, C_M) amplitudes")
        line = lambda v: f"{v[0].real:10.5f} {v[0].imag:+10.5f}i   {v[1].real:10.5f} {v[1].imag:+10.5f}i"  # noqa: E731
        print(f"  LFD s = i omega                  {line(exact)}   {info0.vectors} vectors, {info0.seconds:.0f} s")
        for n in (int(x) for x in args.steps.split(",")):
            dt = 2 * np.pi / omega / n
            disc, info = solve(lfd, modes, rhs, bdf2_symbol(omega, dt), initial=True)
            print(f"  LFD BDF2 symbol, {n:4d} steps      {line(disc)}   {info.vectors} vectors, {info.seconds:.0f} s")
            for amp in (float(x) for x in args.amplitudes.split(",")):
                u = case(args, f"urans_{modes[j].name}_k{args.k:g}_n{n}_a{amp:g}", "urans", run={"dt": dt, "log_every": n},
                         motion={"mode": modes[j].name, "amplitude": amp, "reduced_frequency": args.k},
                         # the launch overhead of small coarse levels makes multigrid slower on the CPU here
                         rans={"preconditioner": "lines", "multigrid": {"levels": 0}})
                u.read_restart(restart)
                t0 = time.perf_counter()
                u.advance(nsteps=args.periods * n)
                sec = time.perf_counter() - t0
                rows = np.array(u.harmonic.rows)
                amps = []
                for p in (args.periods - 1, args.periods):  # last two periods: the change shows the transient
                    r = rows[(p - 1) * n:p * n]
                    amps.append(2.0 * 1j * 2.0 / n * np.sum((r[:, 3:] - s_forces(s, modes)) * np.exp(-1j * omega * r[:, 1])[:, None], axis=0) / amp)
                d = np.abs(amps[1] - disc) / np.abs(disc)
                per = np.abs(amps[1] - amps[0]).max() / np.abs(amps[1]).max()
                print(f"  URANS {n:4d} steps, amplitude {amp:7.1e} {line(amps[1])}   {sec:.0f} s; vs LFD (BDF2) "
                      f"{d[0]:.1e} {d[1]:.1e}; last two periods differ by {per:.1e}; unconverged steps {u.implicit.unconverged}",
                      flush=True)
                out.append({"mode": modes[j].name, "k": args.k, "steps": n, "amplitude": amp, "urans": cplx(amps[1]),
                            "lfd_bdf2": cplx(disc), "lfd": cplx(exact), "periodicity": per, "seconds_urans": sec,
                            "seconds_lfd": info0.seconds, "vectors": info0.vectors})
    return out


def s_forces(s, modes) -> np.ndarray:
    """Steady generalized forces (cached)."""
    if not hasattr(s, "_steady_q"):
        s._steady_q = generalized_forces(modes, wall_forces(s))
    return s._steady_q


def cplx(v) -> list:
    return [[float(x.real), float(x.imag)] for x in v]


def theodorsen(k: float, a: float = -0.5) -> np.ndarray:
    """[[C_L, C_M] per unit plunge (up, chords), per radian of pitch about x = b (1 + a)] of a flat plate
    with semichord b = 1/2, U = 1: Theodorsen (1935), C_M nose up about the pitch axis."""
    from scipy.special import hankel2

    b = 0.5
    C = 1.0 if k == 0 else hankel2(1, k) / (hankel2(1, k) + 1j * hankel2(0, k))
    w = 1j * k / b
    out = []
    for h, al in ((-1.0, 0.0), (0.0, 1.0)):  # h positive down
        q = w * h + al + b * (0.5 - a) * w * al  # downwash at 3/4 chord
        L = np.pi * b**2 * (w * w * h + w * al - b * a * w * w * al) + 2 * np.pi * b * C * q
        M = (np.pi * b**2 * (b * a * w * w * h - b * (0.5 - a) * w * al - b * b * (0.125 + a * a) * w * w * al)
             + 2 * np.pi * b**2 * (a + 0.5) * C * q)
        out.append([2 * L, 2 * M])  # over 1/2 rho U^2 c
    return np.array(out)


def check_sweep(args, s, modes) -> dict:
    ks = [float(x) for x in args.sweep.split(",")]
    lfd = LfdSolver(s, lfd_config(args))
    out = {}
    for j, m in enumerate(modes):
        rhs = lfd.linearize(m.name, m.dx)
        print(f"{m.name}: k, (C_L, C_M) LFD, (C_L, C_M) Theodorsen")
        for q, k in enumerate(ks):
            v, info = solve(lfd, modes, rhs, 1j * k / 0.5, initial=q > 0)
            T = theodorsen(k)[j]
            line = lambda v: f"{v[0].real:9.4f} {v[0].imag:+9.4f}i {v[1].real:9.4f} {v[1].imag:+9.4f}i"  # noqa: E731
            print(f"  {k:5.2f}  {line(v)}   {line(T)}   {info.vectors} vectors, {info.seconds:.0f} s", flush=True)
            out[f"{m.name}_{k:g}"] = {"lfd": cplx(v), "theodorsen": cplx(T), "vectors": info.vectors}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checks", default="steady,urans")
    ap.add_argument("--level", type=int, default=7, help="grid family II.N (7: 112 x 32 cells, 6: 224 x 64, ...)")
    ap.add_argument("--mach", type=float, default=0.8)
    ap.add_argument("--alpha", type=float, default=1.25)
    ap.add_argument("--limiter", default="van_albada")
    ap.add_argument("--mode", default="pitch", help="urans check: plunge, pitch or both (comma-separated)")
    ap.add_argument("--k", type=float, default=0.2, help="omega c / (2 U)")
    ap.add_argument("--steps", default="32,64", help="time steps per period")
    ap.add_argument("--amplitudes", default="1e-3,1e-2")
    ap.add_argument("--periods", type=int, default=6)
    ap.add_argument("--sweep", default="0,0.05,0.1,0.2,0.4,0.8")
    ap.add_argument("--restart", type=int, default=100)
    ap.add_argument("--tolerance", type=float, default=1e-6)
    ap.add_argument("--out", default="runs/lfd_naca0012")
    ap.add_argument("--devices", default="cpu")
    ap.add_argument("--partitions", type=int, default=1)
    ap.add_argument("--save", action="store_true", help="write verification/results/lfd_naca0012_*.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.level < 6 else logging.WARNING, format="%(message)s")
    init_warp()
    s = steady(args)
    modes = build_modes(s)
    res = {"level": args.level, "mach": args.mach, "alpha": args.alpha, "cells": sum(b.ncells for b in s.subs)}
    for c in args.checks.split(","):
        res[c] = {"steady": check_steady, "urans": check_urans, "sweep": check_sweep}[c](args, s, modes)
    if args.save:
        RESULTS.mkdir(exist_ok=True)
        f = RESULTS / f"lfd_naca0012_II{args.level}_M{args.mach:g}_{args.checks.replace(',', '-')}.json"
        f.write_text(json.dumps(res, indent=1))
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
