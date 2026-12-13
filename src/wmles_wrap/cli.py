"""Command line interface: ``python -m wmles_wrap <command> ...``"""

from __future__ import annotations

import argparse
import logging
import sys


def _cmd_info(args) -> int:
    from .config import load_config
    from .solver import Solver

    solver = Solver(load_config(args.case))
    print(solver.summary())
    if args.write:
        print(f"wrote {solver.write_output()}")
    return 0


def _cmd_run(args) -> int:
    from .config import load_config
    from .solver import Solver

    cfg = load_config(args.case)
    solver = Solver(cfg)
    print(solver.summary())
    if cfg.run.restart_file:
        solver.read_restart(cfg.case_dir / cfg.run.restart_file)
    solver.run()
    print(f"finished at step {solver.step}, t = {solver.time:.6g}; output in {solver.out_dir}")
    return 0


def _cmd_extrude(args) -> int:
    from .io.extrude import extrude_block
    from .io.plot3d import read_plot3d, write_plot3d

    blocks = [extrude_block(b, args.nk, args.length) for b in read_plot3d(args.input)]
    write_plot3d(args.output, blocks)
    print(f"wrote {args.output}: {[b.shape[:3] for b in blocks]}")
    return 0


def _cmd_deform(args) -> int:
    from .aeroelastic import write_grid
    from .config import load_config
    from .solver import Solver

    cfg = load_config(args.case)
    if cfg.deform is None or cfg.deform.tables is None:
        print("deform needs a deform: block with tables (the prescribed deflection)")
        return 1
    solver = Solver(cfg)  # applies the deflection at setup
    vmin = min(m.min_volume(solver.ng) for m in solver.metrics.values())
    print(f"deformed grid: minimum cell volume {vmin:.6e}")
    if vmin <= 0:
        print("non-positive cell volumes: grid not written")
        return 1
    print(f"wrote {write_grid(solver, args.output)}")
    return 0


def _cmd_beam(args) -> int:
    import numpy as np

    from .structure.beam import load_beam

    b = load_beam(args.bdf, shear=args.shear == "bdf")
    m = b.model
    print(f"{args.bdf}: {len(m.grids)} grids, {len(m.beams)} CBEAM, {len(m.masses)} CONM2, "
          f"{len(m.rbe2)} RBE2, {len(b.free)} free DOFs, shear {args.shear}, WTMASS {m.wtmass:g}")
    np.set_printoptions(linewidth=140)
    if m.case.get("LOAD") is not None:
        f = b.load_vector()
        u = b.solve(f)
        print(f"\nDISPLACEMENTS (LOAD = {m.case['LOAD']})\n{'grid':>8s}" + "".join(f"{c:>15s}" for c in "T1 T2 T3 R1 R2 R3".split()))
        for g, d in b.grid_displacements(u).items():
            print(f"{g:8d}" + "".join(f"{v:15.6e}" for v in d))
        print(f"\nSPC FORCES\n{'grid':>8s}" + "".join(f"{c:>15s}" for c in "T1 T2 T3 R1 R2 R3".split()))
        for g, r in b.spc_forces(u, f).items():
            print(f"{g:8d}" + "".join(f"{v:15.6e}" for v in r))
    if args.modes:
        freq, _ = b.modes(args.modes)
        print("\nMODES\n    mode   frequency [Hz]")
        for k, fk in enumerate(freq, 1):
            print(f"{k:8d} {fk:16.6e}")
    M0 = b.rigid_body_mass()
    print(f"\nGRID POINT WEIGHT GENERATOR (MO, reference point 0, weight units)\n{M0}")
    return 0


def _cmd_flutter(args) -> int:
    from .config import load_config
    from .structure.flutter import run_flutter, solver_from_file

    cfg = load_config(args.case)
    if cfg.flutter is None:
        print("flutter needs a flutter: block")
        return 1
    _, names = solver_from_file(cfg, args.gafs)
    r = run_flutter(cfg, args.gafs)
    for fp in r.points:
        print(f"flutter: mode {names[fp.mode]}, q = {fp.q:.6g}, omega = {fp.omega:.6g} rad/s")
    if not r.points:
        print(f"no flutter up to q = {cfg.flutter.q_max:g}")
    if r.divergence is not None:
        print(f"divergence: q = {r.divergence:.6g}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The command line parser (also read by the documentation, docs/_ext/live.py)."""
    parser = argparse.ArgumentParser(prog="wmles_wrap", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="print debug messages")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("info", help="set up the case and print grid/partition/metrics summary")
    p.add_argument("case", help="YAML case file")
    p.add_argument("--write", action="store_true", help="also write the initial field")
    p.set_defaults(func=_cmd_info)

    p = sub.add_parser("run", help="run a case")
    p.add_argument("case", help="YAML case file")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("extrude", help="extrude a 2D Plot3D grid in z")
    p.add_argument("input", help="2D Plot3D grid (one k plane)")
    p.add_argument("output", help="extruded Plot3D grid")
    p.add_argument("--nk", type=int, required=True, help="number of nodes in z")
    p.add_argument("--length", type=float, required=True, help="extent in z, in grid units")
    p.set_defaults(func=_cmd_extrude)

    p = sub.add_parser("deform", help="write the grid deformed by deform.tables (R8 step 1: jig -> flight shape)")
    p.add_argument("case", help="YAML case file")
    p.add_argument("output", help=".p3d/.xyz (Plot3D) or .cgns (copy of a CGNS/HDF5 input with new coordinates)")
    p.set_defaults(func=_cmd_deform)

    p = sub.add_parser("beam", help="static (LOAD set) and modal solution of a NASTRAN beam BDF")
    p.add_argument("bdf", help="NASTRAN bulk data file")
    p.add_argument("--modes", type=int, default=10, help="number of modes (0: none)")
    p.add_argument("--shear", choices=["none", "bdf"], default="none",
                   help="none: Euler-Bernoulli; bdf: PBEAM shear flexibility with K1 = K2 = 1 (NASTRAN default)")
    p.set_defaults(func=_cmd_beam)

    p = sub.add_parser("flutter", help="p-k flutter analysis from the GAFs of a finished lfd: run (lfd.npz)")
    p.add_argument("case", help="YAML case file")
    p.add_argument("--gafs", help="lfd.npz (default: in the output directory of the case)")
    p.set_defaults(func=_cmd_flutter)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
