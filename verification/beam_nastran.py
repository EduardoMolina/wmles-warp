"""R8: verify the beam solver (src/wmles_wrap/structure) against NASTRAN SOL 101 / SOL 103 .f06 files.

    python verification/beam_nastran.py cases/crm/equivalent_beam.bdf \
        --sol101 verification/data/crm_beam/sol101.f06 --sol103 verification/data/crm_beam/sol103.f06 \
        [--shear bdf|none] [--modes 10]

``--shear bdf`` (default) uses the PBEAM default K1 = K2 = 1.0 (NASTRAN run on the deck as-is);
``--shear none`` is Euler-Bernoulli (NASTRAN: PBEAM with K1 = K2 = 0.0). SOL 101 compares the
displacements of every grid (beam, LE/TE dependent grids) for the deck's LOAD set and the SPC
forces; SOL 103 compares the natural frequencies, the MAC of each mode with the NASTRAN eigenvector and, when
PARAM GRDPNT is set, the grid point weight generator MO matrix.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wmles_wrap.structure.beam import load_beam  # noqa: E402
from wmles_wrap.structure.nastran import mac, read_f06  # noqa: E402


def compare_static(b, f06) -> float:
    f = b.load_vector()
    u = b.grid_displacements(b.solve(f))
    ref = f06.displacements
    missing = sorted(set(u) - set(ref))
    if missing:
        print(f"  grids missing in the f06: {missing}")
    common = sorted(set(u) & set(ref))
    U = np.array([u[g] for g in common])
    R = np.array([ref[g] for g in common])
    scale_t = np.abs(R[:, :3]).max()
    scale_r = np.abs(R[:, 3:]).max()
    err_t = np.abs(U[:, :3] - R[:, :3]).max() / scale_t
    err_r = np.abs(U[:, 3:] - R[:, 3:]).max() / scale_r
    print(f"SOL 101: {len(common)} grids; max |du| / max|u| translations {err_t:.3e}, rotations {err_r:.3e}")
    gmax = max(common, key=lambda g: abs(ref[g][2]))
    print(f"  grid {gmax}: T3 ours {u[gmax][2]:.6e}  NASTRAN {ref[gmax][2]:.6e}; "
          f"R2 ours {u[gmax][4]:.6e}  NASTRAN {ref[gmax][4]:.6e}")
    if f06.spc_forces:
        r = b.spc_forces(b.solve(f), f)
        for g, v in f06.spc_forces.items():
            if g in r:
                print(f"  SPC force grid {g}: max diff {np.abs(r[g] - v).max():.3e} (|F| {np.abs(v).max():.3e})")
    return max(err_t, err_r)


def compare_modal(b, f06, n: int) -> float:
    fr = f06.frequencies()
    n = min(n, len(fr)) if len(fr) else n
    freq, shapes = b.modes(n)
    worst = 0.0
    print(f"SOL 103: {n} modes")
    print("  mode   ours [Hz]      NASTRAN [Hz]   rel. diff     MAC")
    for k in range(n):
        line = f"  {k + 1:4d}  {freq[k]:13.6e}"
        if k < len(fr):
            rel = freq[k] / fr[k] - 1.0
            worst = max(worst, abs(rel))
            line += f"  {fr[k]:13.6e}  {rel:10.3e}"
            vec = f06.eigenvectors.get(k + 1)
            if vec:
                gids = [g for g in b.gids if g in vec]
                a = np.concatenate([shapes[6 * b.pos[g]:6 * b.pos[g] + 6, k] for g in gids])
                r = np.concatenate([vec[g] for g in gids])
                line += f"  {mac(a, r):8.6f}"
        print(line)
    if f06.mo is not None:
        M0 = b.rigid_body_mass()
        err = np.abs(M0 - f06.mo).max() / np.abs(f06.mo).max()
        print(f"  grid point weight generator MO: max rel. diff {err:.3e}")
        worst = max(worst, err)
    return worst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bdf")
    ap.add_argument("--sol101")
    ap.add_argument("--sol103")
    ap.add_argument("--shear", choices=["bdf", "none"], default="bdf")
    ap.add_argument("--modes", type=int, default=10)
    ap.add_argument("--tol", type=float, default=1e-5)
    a = ap.parse_args()
    b = load_beam(a.bdf, shear=a.shear == "bdf")
    worst = 0.0
    if a.sol101:
        worst = max(worst, compare_static(b, read_f06(a.sol101)))
    if a.sol103:
        worst = max(worst, compare_modal(b, read_f06(a.sol103), a.modes))
    ok = worst <= a.tol
    print(f"{'PASS' if ok else 'FAIL'}: worst relative difference {worst:.3e} (tolerance {a.tol:g})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
