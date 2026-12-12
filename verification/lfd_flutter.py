"""R8: generalized aerodynamic forces (LFD) and p-k flutter of a case with lfd: and flutter: blocks. Default: the
CRM model wing, cases/crm/case_l1_lfd.yaml; the BSCW of AePW-2: --case cases/bscw/case_lfd.yaml --out runs/bscw.

    python verification/lfd_flutter.py --devices cuda:0         # static solution, 5 modes x 8 frequencies, flutter
    python verification/lfd_flutter.py --report                 # GAFs and flutter points from the files so far
    python verification/lfd_flutter.py --rigid 300 --count 1 --k 0.1 --tolerance 1e-2 --out runs/crm_smoke   # smoke test

Resumable: after an interruption the same command continues. The static solution is kept in
OUT/restart_final.npz (an interrupted static solution starts again); the linear solutions are kept in
OUT/gafs.dat one by one. --rigid N replaces the static aeroelastic solution by N iterations on the jig shape.
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wmles_wrap.config import config_from_dict  # noqa: E402


def case(args) -> dict:
    data = yaml.safe_load(args.case.read_text())
    data["output"]["dir"] = str(args.out)
    data["parallel"] = {"devices": args.devices.split(","), "partitions": max(args.partitions, len(args.devices.split(",")))}
    if args.rigid is not None:
        data.pop("aeroelastic", None)
        data["rans"]["max_iterations"] = args.rigid
    if args.count is not None:
        data["modes"][0]["count"] = args.count
    lfd = data["lfd"]
    if args.k:
        lfd["reduced_frequencies"] = [float(k) for k in args.k.split(",")]
    for name in ("tolerance", "restart", "max_vectors"):
        if getattr(args, name) is not None:
            lfd[name] = getattr(args, name)
    restart = args.out / "restart_final.npz"
    if restart.exists():
        data.setdefault("run", {})["restart_file"] = str(restart)
        lfd["steady"] = False
    return data


def static_deflection(cfg, out: Path, q: float) -> None:
    """Deflection of the modes under the steady generalized forces of the linearization state at q (one step of
    the static aeroelastic iteration, for rigid wings on springs)."""
    from wmles_wrap.structure.flutter import solver_from_file

    pk, names = solver_from_file(cfg)
    z = np.load(out / "lfd.npz")
    stored = [str(n) for n in z["names"]]
    length = cfg.flutter.length or float(z["structure_length"])
    for i, n in enumerate(names):
        j = stored.index(n)
        Q = 2.0 * q * length**3 * z["steady"][j] / (length if z["length_mode"][j] else 1.0)
        print(f"static deflection at q = {q:.5g}: {n} {Q / pk.K[i]:.5g}" + (f" ({np.degrees(Q / pk.K[i]):.4g} deg)" if n == "pitch" else ""))


def report(cfg, out: Path) -> None:
    """GAFs so far (gafs.dat) and, when they are complete, the flutter analysis."""
    from wmles_wrap.structure.flutter import run_flutter

    path = out / "gafs.dat"
    if not path.exists():
        print("no linear solutions yet")
        return
    lines = path.read_text().splitlines()
    print("\n".join(ln[2:] for ln in lines[:4]))
    names = lines[2].split()[2:]
    rows = [ln.split() for ln in lines if not ln.startswith("#")]
    rows = [r for r in rows if len(r) == 2 + 2 * len(names)]
    ks = cfg.lfd.reduced_frequencies
    for r in sorted(rows, key=lambda r: (int(r[1]), int(r[0]))):
        v = np.array([float(x) for x in r[2:]])
        print(f"{names[int(r[1]) - 1]:>7s} k {ks[int(r[0]) - 1]:6.3f}  "
              + " ".join(f"{a: .4e}{b:+.4e}i" for a, b in zip(v[0::2], v[1::2])))
    total = len(ks) * len(names)
    print(f"{len(rows)} of {total} linear solutions")
    if len(rows) == total and (out / "lfd.npz").exists() and cfg.flutter is not None:
        r = run_flutter(cfg)
        for fp in r.points:
            print(f"flutter: mode {names[fp.mode]}, q = {fp.q:.5g}, {fp.omega / (2 * np.pi):.5g} Hz")
        if not r.points:
            print(f"no flutter up to q = {cfg.flutter.q_max:g}")
        if cfg.aeroelastic is None and r.points:
            static_deflection(cfg, out, r.points[0].q)
        if r.divergence is not None:
            print(f"divergence: q = {r.divergence:.5g}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", type=Path, default=ROOT / "cases/crm/case_l1_lfd.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/crm_lfd")
    ap.add_argument("--devices", default="cpu")
    ap.add_argument("--partitions", type=int, default=1)
    ap.add_argument("--rigid", type=int, help="N steady iterations on the jig shape instead of the static coupling")
    ap.add_argument("--count", type=int, help="number of beam modes")
    ap.add_argument("--k", help="reduced frequencies, comma-separated")
    ap.add_argument("--tolerance", type=float)
    ap.add_argument("--restart", type=int)
    ap.add_argument("--max-vectors", type=int)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    args.out = Path(os.path.abspath(args.out))
    args.case = args.case.resolve()
    cfg = config_from_dict(case(args), case_dir=args.case.parent)
    if not args.report:
        from wmles_wrap.solver import Solver

        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
        t = time.perf_counter()
        s = Solver(cfg)
        print(s.summary(), flush=True)
        if cfg.run.restart_file:
            s.read_restart(cfg.run.restart_file)
        s.run()
        print(f"run time {time.perf_counter() - t:.0f} s")
    report(cfg, args.out)


if __name__ == "__main__":
    main()
