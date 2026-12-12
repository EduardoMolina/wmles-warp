"""NASA TMR 3D supersonic square duct (3DSSD; validation of SA-QCR2000, Davis & Gessner 1989):
M = 3.9, Re = 508 000 per duct width D, T_ref = 520 R (288.9 K), Sutherland S = 198.6 R. Quarter
duct 0 <= y, z <= D/2, 0 <= x <= 52 D: supersonic inflow (free stream) at x = 0, extrapolation at
x = 52 D, adiabatic walls at y = 0 and z = 0, symmetry at y = z = D/2 (the BCs of the TMR CGNS
files). Grids cases/tmr/3DSSD/duct_{241_41_41,481_81_81,961_161_161}.cgns (git-ignored; nested,
481x81x81 is the TMR validation grid).

Compared with the TMR data in cases/tmr/3DSSD:
  - centreline u/a_inf (y = z = D/2) at x/D = 40 and 50 and the duct-wall drag coefficient C_D
    (quarter duct, reference area D^2) against FUN3D SA-QCR2000 (first-order turbulence advection,
    as ours) on the same grid family (fun3d_convergence_*.dat; N = nodes, 481x81x81 = 3.16e6);
  - u/u_CL along the vertical (y = D/2, z from the wall) and diagonal (y = z) cuts and |C_f| along
    the wall y = 0 at x/D = 50, against FUN3D (fun3d_u_*_50new.dat, fun3d_cf_40_50.dat) and the
    experiment (uprofiles_exp.dat, cfinf_exp.dat: digitized, approximate).
The secondary flow (QCR: corner vortices) shows as the in-plane velocity at x/D = 50.

    conda run -n pyvista env PYTHONPATH=src python verification/sa_duct.py --grid 241 [--turbulence sa-qcr2000]
    PYTHONPATH=src python verification/sa_duct.py --grid 481 --devices cuda:0 --precision float32   # GPU node
Options: --stride N subsamples the grid (smoke tests), --fc YAML sets rans.force_convergence (the
default stops on C_D), --rans YAML adds rans settings, --plot writes verification/results/sa_duct_*.png.
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

from wmles_wrap.config import config_from_dict
from wmles_wrap.io.cgns import read_cgns
from wmles_wrap.io.plot3d import write_plot3d
from wmles_wrap.parallel.devices import init_warp
from wmles_wrap.post.surface import wall_data
from wmles_wrap.solver import Solver

ROOT = Path(__file__).resolve().parents[1]
TMR = ROOT / "cases" / "tmr" / "3DSSD"
GRIDS = {241: "duct_241_41_41.cgns", 481: "duct_481_81_81.cgns", 961: "duct_961_161_161.cgns"}
BCS = [{"faces": ["imin"], "type": "inflow"},  # supersonic: the free-stream state
       {"faces": ["imax"], "type": "extrapolate"},
       {"faces": ["jmin", "kmin"], "type": "wall"},  # adiabatic
       {"faces": ["jmax", "kmax"], "type": "slip"}]
FC_DEFAULT = {"criteria": [{"field": "CD", "tolerance": 2.0e-6, "window": 100}], "every": 5}
# FUN3D SA-QCR2000 (TMR 3dsqduct_mod_numerics_2021): nodes -> (u/a at x/D = 40, 50; C_D)
FUN3D_NODES = {241: 241 * 41 * 41, 481: 481 * 81 * 81, 961: 961 * 161 * 161}


def read_zones(path: Path) -> dict[str, np.ndarray]:
    """Tecplot ASCII zones {title: rows}."""
    out, name, rows = {}, None, []
    for line in path.read_text().splitlines():
        s = line.strip()
        if s.lower().startswith("zone"):
            if name is not None:
                out[name] = np.array(rows)
            name, rows = s.split("=", 1)[1].strip().strip('"') if "=" in s else s, []
        elif s and (s[0].isdigit() or s[0] in "-+."):
            rows.append([float(v) for v in s.split()])
    if name is not None:
        out[name] = np.array(rows)
    return out


def fun3d_reference() -> dict:
    """{nodes: {"u40", "u50", "CD"}} of FUN3D SA-QCR2000 on the TMR grid family."""
    u = read_zones(TMR / "fun3d_convergence_centerline_u.dat")
    cd = read_zones(TMR / "fun3d_convergence_cd_and_maxmut.dat")["FUN3D"]
    out = {}
    for zone, key in (("FUN3D, X/D=40", "u40"), ("FUN3D, X/D=50", "u50")):
        for n, _, v in u[zone]:
            out.setdefault(int(round(n)), {})[key] = v
    for n, _, c, m in cd:  # the node counts differ in the last digit between the two files
        out[min(out, key=lambda k: abs(k - n))].update(CD=c, max_mut=m)
    return out


def solver(grid: int = 241, turbulence: str = "sa-qcr2000", stride: int = 1, rans: dict | None = None,
           devices=("cpu",), precision: str = "float64", partitions: int = 1, out: str | None = None,
           log_every: int = 50) -> Solver:
    tmp = Path(tempfile.mkdtemp())
    gfile = {"file": str(TMR / GRIDS[grid]), "format": "cgns"}
    if stride > 1:  # smoke tests: every stride-th node (the grids are nested by 2)
        x = read_cgns(TMR / GRIDS[grid])[0][0][::stride, ::stride, ::stride]
        write_plot3d(tmp / "duct.p3d", [np.ascontiguousarray(x)])
        gfile = {"file": str(tmp / "duct.p3d")}
    # the Roe implicit operator (jacobian auto with roe_muscl) diverges in the first ~20 iterations
    # of this M = 3.9 impulsive start even at CFL 2-5; the Rusanov operator ramps to the CFL cap
    r = {"turbulence": turbulence, "max_iterations": 3000, "tolerance": 1e-10, "force_convergence": FC_DEFAULT,
         "jacobian": "rusanov"}
    return Solver(config_from_dict({
        "grid": gfile,
        "flow": {"mach": 3.9, "reynolds": 508000.0, "temperature": 520.0 / 1.8, "ref_area": 1.0},
        "gas": {"sutherland_s": 198.6 / 1.8},
        "sgs": {"model": "none"}, "wall_model": {"type": "none"},
        "numerics": {"flux": "roe_muscl", "precision": precision},
        "solver": {"mode": "rans"}, "rans": {**r, **(rans or {})},
        "boundaries": BCS, "run": {"log_every": log_every}, "output": {"dir": out or str(tmp / "out")},
        "parallel": {"devices": list(devices), "partitions": partitions}}, case_dir=TMR))


def _cells(s: Solver) -> tuple[np.ndarray, dict]:
    """Cell centroids (ni, nj, nk, 3) and primitives (parent block 0) normalized by a_inf."""
    xc = s._parent_centroids(0)
    U = s.parent_states()[0]
    W = s.gas.primitives(U)
    a_inf = 1.0 / s.cfg.flow.mach  # velocities are in units of U_inf = M a_inf
    return xc, {k: W[k] / a_inf for k in ("u", "v", "w")}


def results(s: Solver) -> dict:
    """Centreline u/a, C_D, profiles and C_f at x/D = 50 (cut planes interpolated linearly in x)."""
    xc, W = _cells(s)
    x = xc[:, -1, -1, 0]
    ucl = W["u"][:, -1, -1]  # corner cell at the two symmetry planes (y = z = D/2)
    res = {"x": x, "ucl": ucl, "u40": float(np.interp(40.0, x, ucl)), "u50": float(np.interp(50.0, x, ucl)),
           "CD": float(s.force_coefficients()[4])}

    def plane(f, xp):
        i = int(np.searchsorted(x, xp)) - 1
        t = (xp - x[i]) / (x[i + 1] - x[i])
        return (1 - t) * f[i] + t * f[i + 1]

    u50, v50, w50 = (plane(W[k], 50.0) for k in ("u", "v", "w"))
    y50, z50 = plane(xc[..., 1], 50.0), plane(xc[..., 2], 50.0)
    uc = plane(ucl, 50.0)
    # vertical cut: y = D/2 (last j cells), z from the wall (k); diagonal: j = k (square grid)
    res["vert50"] = np.stack([u50[-1, :] / uc, 2 * z50[-1, :]], -1)
    n = min(u50.shape)
    res["diag50"] = np.stack([np.diagonal(u50)[:n] / uc, 2 * np.diagonal(z50)[:n]], -1)
    res["plane50"] = {"y": y50, "z": z50, "v": v50, "w": w50, "u": u50}
    wd = wall_data(s)
    jw = wd[(0, 2)]  # y = 0 wall: faces (i, k)
    xf = jw.xf[:, :, 0]
    i = int(np.searchsorted(xf[:, 0], 50.0)) - 1
    t = (50.0 - xf[i, 0]) / (xf[i + 1, 0] - xf[i, 0])
    cfm = np.linalg.norm(jw.tau, axis=-1) / 0.5
    res["cf50"] = np.stack([2 * ((1 - t) * jw.xf[i, :, 2] + t * jw.xf[i + 1, :, 2]),
                            (1 - t) * cfm[i] + t * cfm[i + 1]], -1)
    mut = s.integrator.data
    res["max_mut"] = max(float(s.interior(d.mut.numpy()).max()) for d in mut.values()) / float(s.gas.mu(np.float64(1.0)))
    return res


def compare(res: dict, grid: int, stride: int) -> None:
    ref = fun3d_reference()
    nodes = FUN3D_NODES.get(grid) if stride == 1 else None
    print(f"  {'':16s}{'u/a(40)':>10s}{'u/a(50)':>10s}{'C_D':>11s}{'max mut/mu':>12s}")
    print(f"  {'ours':16s}{res['u40']:10.5f}{res['u50']:10.5f}{res['CD']:11.6f}{res['max_mut']:12.1f}")
    for n in sorted(ref):
        r = ref[n]
        tag = "  <- same grid" if nodes is not None and abs(n - nodes) < 0.01 * nodes else ""
        print(f"  FUN3D N={n:10.3e}{r['u40']:10.5f}{r['u50']:10.5f}{r['CD']:11.6f}{r['max_mut']:12.1f}{tag}")
    fz = read_zones(TMR / "fun3d_cf_40_50.dat")
    cfr = next(v for k, v in fz.items() if "50" in k)
    for zc in (0.2, 0.6, 1.0):
        print(f"  |C_f| at x/D = 50, 2z/D = {zc}: ours {np.interp(zc, res['cf50'][:, 0], res['cf50'][:, 1]):.5e}, "
              f"FUN3D (finest) {np.interp(zc, cfr[::-1, 0], cfr[::-1, 1]):.5e}")


def plot(res: dict, tag: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    exp = read_zones(TMR / "uprofiles_exp.dat")
    cfe = read_zones(TMR / "cfinf_exp.dat")
    fv = next(iter(read_zones(TMR / "fun3d_u_vert_50new.dat").values()))
    fd = next(iter(read_zones(TMR / "fun3d_u_diag_50new.dat").values()))
    fcf = next(v for k, v in read_zones(TMR / "fun3d_cf_40_50.dat").items() if "50" in k)
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.4))
    for a, (cut, f3, ez) in zip(ax[:2], (("vert50", fv, "vertical cut at x/D=50"),
                                          ("diag50", fd, "diagonal cut at x/D=50"))):
        a.plot(f3[:, 0], f3[:, 1], "k-", lw=1, label="FUN3D SA-QCR2000 (finest)")
        a.plot(res[cut][:, 0], res[cut][:, 1], "C0.-", ms=3, label=f"ours ({tag})")
        if ez in exp:
            a.plot(exp[ez][:, 0], exp[ez][:, 1], "o", mfc="none", color="C3", label="Davis & Gessner")
        a.set(xlabel="u/u_CL", ylabel="2z/D", title=cut.replace("50", " x/D = 50"), xlim=(0, 1.05), ylim=(0, 1))
        a.legend(fontsize=7)
    a = ax[2]
    a.plot(fcf[:, 0], fcf[:, 1], "k-", lw=1, label="FUN3D (finest)")
    a.plot(res["cf50"][:, 0], res["cf50"][:, 1], "C0.-", ms=3, label="ours")
    if "x/D=50.0" in cfe:
        a.plot(cfe["x/D=50.0"][:, 0], cfe["x/D=50.0"][:, 1], "o", mfc="none", color="C3", label="exp.")
    a.set(xlabel="2z/D", ylabel="|C_f|", title="wall y = 0, x/D = 50")
    a.legend(fontsize=7)
    a = ax[3]
    from scipy.interpolate import griddata

    p = res["plane50"]
    g = np.linspace(0.02, 0.48, 18)
    Z, Y = np.meshgrid(g, g)
    pts = np.stack([p["z"].ravel(), p["y"].ravel()], -1)
    V, Wz = (griddata(pts, p[k].ravel(), (Z, Y)) for k in ("v", "w"))
    a.quiver(Z, Y, Wz, V, angles="xy")
    a.set(aspect="equal", xlim=(0, 0.5), ylim=(0, 0.5), xlabel="z/D", ylabel="y/D",
          title=f"in-plane velocity x/D = 50 (max {np.nanmax(np.hypot(V, Wz)):.3f} a_inf)")
    fig.tight_layout()
    out = ROOT / "verification" / "results" / f"sa_duct_{tag}.png"
    fig.savefig(out, dpi=130)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=241, choices=sorted(GRIDS))
    ap.add_argument("--turbulence", default="sa-qcr2000")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--rans", default="{}")
    ap.add_argument("--fc", default=None, help="rans.force_convergence (YAML); default: C_D half-range 2e-6 over 100")
    ap.add_argument("--devices", default="cpu")
    ap.add_argument("--precision", default="float64")
    ap.add_argument("--partitions", type=int, default=1)
    ap.add_argument("--out", default=None, help="output directory (default: a temporary one)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    init_warp()
    rans = yaml.safe_load(args.rans) or {}
    if args.fc is not None:
        rans["force_convergence"] = yaml.safe_load(args.fc)
    s = solver(args.grid, args.turbulence, args.stride, rans, args.devices.split(","), args.precision,
               args.partitions, args.out, args.log_every)
    t0 = time.perf_counter()
    ok = s.run_steady()
    dt = time.perf_counter() - t0
    res = results(s)
    tag = f"{args.grid}{'' if args.stride == 1 else f's{args.stride}'}_{args.turbulence}"
    print(f"3DSSD grid {args.grid} (stride {args.stride}, {sum(b.ncells for b in s.subs)} cells), {args.turbulence}: "
          f"{s.step} iterations ({s.implicit.stop_reason or 'limit'}){'' if ok else ' NOT CONVERGED'}, {dt:.0f} s")
    compare(res, args.grid, args.stride)
    summary = {k: res[k] for k in ("u40", "u50", "CD", "max_mut")}
    summary.update(grid=args.grid, stride=args.stride, turbulence=args.turbulence, iterations=s.step,
                   stop=s.implicit.stop_reason, seconds=dt)
    out = ROOT / "verification" / "results" / f"sa_duct_{tag}.json"
    out.write_text(json.dumps(summary, indent=1))
    np.savez(out.with_suffix(".npz"), x=res["x"], ucl=res["ucl"], vert50=res["vert50"], diag50=res["diag50"],
             cf50=res["cf50"], **{f"plane50_{k}": v for k, v in res["plane50"].items()})
    if args.plot:
        print("plot:", plot(res, tag))


if __name__ == "__main__":
    main()
