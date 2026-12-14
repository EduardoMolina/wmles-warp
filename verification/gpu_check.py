"""First GPU check of the implicit RANS-SA solver (docs/plan_rans.md, R4), for one GPU.

1. correct  : TMR 2DZP SA, converged with relax and with FGMRES on the device and on the CPU: both
              must converge to the same C_f(0.97) and C_D (needs the 2DZP *.p3dfmt grids in
              cases/tmr/2DZP/, git-ignored).
2. race     : a small 3D box (relax, FGMRES, multigrid) run twice and with 1 and 4 partitions on
              the device must give the same bits (the CPU build runs kernels serially, so the tests
              cannot see a data race), also for the multigrid coarse operators and for the 4
              sub-blocks' line kernels on concurrent streams vs one after the other
              (rans.line_streams: 1); device vs CPU differences are reported.
3. timing   : the pieces of an outer iteration and of the multigrid levels, a multigrid cycle and
              outer iterations with it (linear solver, FGMRES preconditioner) on an n^3 box, FP64
              residual / FP32 solve, and the line sweeps again with an FP32 residual (W and metrics
              then need no FP64 -> FP32 conversion inside the sweeps). The two kernels of a line
              sweep are timed apart on every level, and the assembly also with Rusanov dissipation.
4. memory   : device memory in use per cell.

    PYTHONPATH=src python verification/gpu_check.py                      # on the GPU node (cuda:0)
    PYTHONPATH=src python verification/gpu_check.py --n 160 --levels 3,2,1
    PYTHONPATH=src python verification/gpu_check.py --device cpu --n 16 --levels 4 --reps 2  # smoke test

The report is printed and written to runs/gpu_check_<device>.json (send that file back). The first
run compiles the kernels for the GPU, which takes a few minutes.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).parent))
import sa_flatplate  # noqa: E402

from wmles_wrap.config import config_from_dict  # noqa: E402
from wmles_wrap.io.plot3d import write_plot3d  # noqa: E402
from wmles_wrap.numerics.implicit import ImplicitSolver, sweep_converged  # noqa: E402
from wmles_wrap.numerics.multigrid import Multigrid  # noqa: E402
from wmles_wrap.parallel.devices import init_warp  # noqa: E402
from wmles_wrap.parallel.streams import launch_concurrent  # noqa: E402
from wmles_wrap.solver import Solver  # noqa: E402

LX, LY, LZ = 2.0, 1.0, 1.0


# ---- cases ---------------------------------------------------------------------------------------
def box_grid(n: int) -> np.ndarray:
    """Curvilinear n^3-cell box, periodic in x and z, walls at y = 0, LY with wall clustering."""
    x, e, z = np.meshgrid(np.linspace(0, LX, n + 1), np.linspace(-1, 1, n + 1), np.linspace(0, LZ, n + 1),
                          indexing="ij")
    y = 0.5 * LY * (1.0 + np.tanh(2.0 * e) / np.tanh(2.0))
    s = np.sin(2 * np.pi * x / LX) * np.sin(2 * np.pi * z / LZ) * np.sin(np.pi * y / LY)
    return np.stack([x + 0.02 * s, y + 0.005 * s, z + 0.02 * s], axis=-1)


def box_case(tmp: Path, n: int, device: str, partitions: int = 1, precision: str = "float64", levels: int = 3,
             linear_solver: str = "fgmres", rans: dict | None = None) -> Solver:
    grid = tmp / f"box{n}.p3d"
    if not grid.exists():
        write_plot3d(grid, [box_grid(n)])
    return Solver(config_from_dict({
        "grid": {"file": grid.name},
        "flow": {"mach": 0.3, "reynolds": 1e5, "temperature": 300.0},
        "sgs": {"model": "none"}, "wall_model": {"type": "none"},
        "numerics": {"flux": "roe_muscl", "precision": precision},
        "solver": {"mode": "rans"},
        "rans": {"turbulence": "sa", "linear_solver": linear_solver, "multigrid": {"levels": levels}, **(rans or {})},
        "boundaries": [{"faces": ["jmin", "jmax"], "type": "wall"}],
        "periodic": [{"translation": [LX, 0, 0]}, {"translation": [0, 0, LZ]}],
        "run": {"log_every": 10**6}, "output": {"dir": str(tmp / "out")},
        "parallel": {"devices": [device], "partitions": partitions}}, case_dir=tmp))


def smooth_state(xc):
    x, y, z = xc[..., 0], xc[..., 1], xc[..., 2]
    W = np.zeros(xc.shape[:-1] + (5,))
    W[..., 0] = 1.0 + 0.05 * np.sin(np.pi * x) * np.cos(2 * np.pi * z)
    W[..., 1] = (1.0 + 0.1 * np.cos(np.pi * x + 3.0 * y)) * np.sin(np.pi * y)
    W[..., 2] = 0.05 * np.sin(2 * np.pi * z) * np.sin(np.pi * y)
    W[..., 3] = 0.05 * np.cos(np.pi * x) * np.sin(np.pi * y)
    W[..., 4] = 1.0 / (1.4 * 0.3**2) * (1.0 + 0.02 * np.sin(np.pi * x + 2.0 * y))
    return W


def parent_field(level: Solver, arrays: dict) -> np.ndarray:
    """Interiors of padded sub-block arrays of the single parent block."""
    out = None
    for sb in level.subs:
        a = level.interior(arrays[sb.id].numpy())
        if out is None:
            out = np.zeros(tuple(n - 1 for n in sb.parent_nn) + a.shape[3:], a.dtype)
        out[tuple(slice(lo, hi) for lo, hi in zip(sb.lo, sb.hi))] = a
    return out


def max_rel(a, b) -> float:
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


# ---- 1. correctness ------------------------------------------------------------------------------
def check_correct(device: str, levels: list[int], cpu: bool) -> dict:
    rows, ok = [], True
    for level in levels:
        grid = sa_flatplate.TMR / f"{sa_flatplate.GRIDS[level]}.p3dfmt"
        if not grid.exists():
            print(f"  level {level}: {grid} not found, skipped (copy the TMR grid files)")
            ok = False
            continue
        for solver in ("relax", "fgmres"):
            row = {"level": level, "solver": solver}
            for name, dev in (("device", device), *((("cpu", "cpu"),) if cpu and device != "cpu" else ())):
                n, cf, cd, it, conv, dt = sa_flatplate.run(level, rans={"linear_solver": solver}, device=dev)
                row[name] = {"cells": n, "cf": cf, "cd": cd, "iterations": it, "converged": bool(conv), "seconds": dt}
                print(f"  {n:6d} cells {solver:6s} {dev:7s}: Cf {cf:.8e}  C_D {cd:.8e}  {it:4d} iterations "
                      f"{'' if conv else '(NOT CONVERGED) '}{dt:.1f} s", flush=True)
                ok &= bool(conv)
            if "cpu" in row:
                row["cf_diff"] = abs(row["device"]["cf"] / row["cpu"]["cf"] - 1)
                row["cd_diff"] = abs(row["device"]["cd"] / row["cpu"]["cd"] - 1)
                print(f"         relative difference: Cf {row['cf_diff']:.1e}, C_D {row['cd_diff']:.1e}")
                ok &= row["cf_diff"] < 1e-6 and row["cd_diff"] < 1e-6
            rows.append(row)
    return {"pass": bool(ok), "rows": rows}


# ---- 2. data races and partition independence ----------------------------------------------------
def _iterate(tmp, n, device, partitions, solver, iterations, rans=None):
    s = box_case(tmp, n, device, partitions, linear_solver=solver, rans=rans)
    s.implicit = ImplicitSolver(s)
    for _ in range(iterations):
        s.implicit.iterate()
    hist = np.array([(h[1], h[2], h[4], h[5]) for h in s.implicit.history])  # cfl, res, res nut, linear its
    nut = parent_field(s, s.turbulence.nut)
    return {"U": parent_field(s, s.U), "nut": nut, "history": hist}


def _coarse_operators(tmp, n, device, partitions):
    s = box_case(tmp, n, device, partitions)
    s.set_primitive_field(smooth_state)
    s.integrator.rhs(0.0, 0)
    mg = Multigrid(ImplicitSolver(s, krylov=False))
    mg.assemble(50.0)
    return {f"level{op.s.level}_{k}": parent_field(op.s, {i: getattr(L, k) for i, L in op.lines.items()})
            for op in mg.operators[1:] for k in ("D", "Lo", "Up", "dts")}


def check_race(tmp: Path, device: str, cpu: bool, n: int = 32, iterations: int = 10) -> dict:
    out, ok = {}, True
    for solver in ("relax", "fgmres", "multigrid"):
        a = _iterate(tmp, n, device, 1, solver, iterations)
        four = _iterate(tmp, n, device, 4, solver, iterations)
        for name, b in (("repeat", _iterate(tmp, n, device, 1, solver, iterations)),
                        ("4 partitions", four)):
            same = all(np.array_equal(a[k], b[k]) for k in a)
            diff = max(max_rel(b["U"], a["U"]), max_rel(b["nut"], a["nut"]))
            out[f"{solver} {name}"] = {"identical": same, "max_rel_diff": diff}
            print(f"  {solver:6s} {name:13s}: {'identical' if same else f'DIFFERENT (max relative {diff:.1e})'}")
            ok &= same
        # the line kernels of the 4 sub-blocks run concurrently on CUDA streams (rans.line_streams)
        seq = _iterate(tmp, n, device, 4, solver, iterations, rans={"line_streams": 1})
        same = all(np.array_equal(four[k], seq[k]) for k in four)
        out[f"{solver} streams"] = {"identical": same}
        print(f"  {solver:6s} {'streams':13s}: {'identical' if same else 'DIFFERENT'} to sequential launches")
        ok &= same
        if cpu and device != "cpu":
            c = _iterate(tmp, n, "cpu", 1, solver, iterations)
            diff = max(max_rel(a["U"], c["U"]), max_rel(a["nut"], c["nut"]))
            out[f"{solver} vs cpu"] = {"max_rel_diff": diff}
            print(f"  {solver:6s} vs cpu       : max relative difference {diff:.1e} after {iterations} iterations")
    a, b = _coarse_operators(tmp, n, device, 1), _coarse_operators(tmp, n, device, 4)
    same = all(np.array_equal(a[k], b[k]) for k in a)
    out["coarse operators 4 partitions"] = {"identical": same}
    print(f"  coarse operators, 1 vs 4 partitions: {'identical' if same else 'DIFFERENT'}")
    ok &= same
    if cpu and device != "cpu":
        c = _coarse_operators(tmp, n, "cpu", 1)
        diff = max(max_rel(a[k], c[k]) for k in a)
        out["coarse operators vs cpu"] = {"max_rel_diff": diff}
        print(f"  coarse operators vs cpu: max relative difference {diff:.1e}")
        ok &= diff < 1e-4  # FP32 blocks
    return {"pass": bool(ok), **out}


# ---- 3. timing and 4. memory ---------------------------------------------------------------------
class Timer:
    def __init__(self, device: str, reps: int, ncells: int):
        self.device, self.reps, self.ncells = device, reps, ncells
        self.data: dict[str, dict] = {}

    def __call__(self, name: str, fn, ncells: int | None = None, reps: int | None = None, note: str = "") -> float:
        reps = reps or self.reps
        fn()  # compile and warm up
        wp.synchronize_device(self.device)
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            wp.synchronize_device(self.device)
            times.append(time.perf_counter() - t0)
        t, n = float(np.median(times)), ncells or self.ncells
        self.data[name] = {"ms": 1e3 * t, "ns_per_cell": 1e9 * t / n, "cells": n}
        print(f"  {name:38s} {1e3 * t:10.3f} ms {1e9 * t / n:9.2f} ns/cell {note}", flush=True)
        return t


def mem_used(device: str) -> float | None:
    try:
        wp.synchronize_device(device)
        return float(wp.get_mempool_used_mem_current(device))
    except Exception:  # not available on the CPU
        return None


def _apply(op, out):
    s, ng = op.s, op.s.ng
    for sid, d in op.I.data.items():
        L, m = op.lines[sid], s.metrics[sid]
        wp.launch(op.k_apply, dim=d.sub.nc,
                  inputs=[d.W, d.mut, m.Si, m.Sj, m.Sk, m.vol, ng, wp.vec3i(*d.sub.nc), L.la, L.fcode, op.I.params,
                          op.jc, L.D, L.Lo, L.Up, L.dq], outputs=[out[sid]], device=d.sub.device)


def _half_sweep(op, part: int) -> None:
    """Only k_offrhs (part 0: one thread per cell) or k_line (part 1: one thread per line) of a line
    sweep, both colours, without the halo exchange. k_line alone overwrites Y with its forward result,
    so the values are meaningless (the timing does not depend on them): reassemble afterwards."""
    for color in (0, 1) if op.cfg.smoother == "zebra" else (-1,):
        launch_concurrent([chain[part] for chain in op.sweep_launches(color)], op.cfg.line_streams)


def _time_assembly(T, imp) -> None:
    """Mean-flow assembly with the Roe operator, and with the Rusanov dissipation in the same kernel:
    the difference is the cost of the |A_Roe| blocks, the rest is everything else in the kernel."""
    T("assemble line blocks (mean flow)", lambda: imp.assemble(100.0))
    jc = imp.jc
    imp.jc = type(jc)(0.0, *list(jc)[1:])
    T("assemble, Rusanov dissipation", lambda: imp.assemble(100.0))
    imp.jc = jc
    imp.assemble(100.0)


def _krylov_bytes(kr) -> int:
    return sum(a.capacity for w in kr.ws.values() for a in w.values() if isinstance(a, wp.array))


def _timing_fp64(tmp: Path, device: str, n: int, reps: int) -> tuple[dict, dict, float, int]:
    """(timings, memory, mean-flow line sweep time, cells) with the FP64 residual."""
    gc.collect()
    base = mem_used(device)
    t0 = time.perf_counter()
    s = box_case(tmp, n, device)
    imp = s.implicit = ImplicitSolver(s)
    ncells = sum(sb.ncells for sb in s.subs)
    I, turb, cfg = s.integrator, s.turbulence, s.cfg.rans
    print(f"  FP64 residual / FP32 solve, {ncells:,} cells, setup {time.perf_counter() - t0:.1f} s")
    T = Timer(device, reps, ncells)

    T("residual (mean flow, ghosts)", lambda: I.rhs(0.0, 0))
    T("residual (SA)", turb.residual)
    T("residual norms (mean flow + SA)", lambda: (I.residual_norms(), turb.residual_norm()))
    _time_assembly(T, imp)
    T("assemble line blocks (SA)", lambda: turb.assemble(100.0))
    T("line factorization (mean flow)", imp.factor)
    T("line factorization (SA)", lambda: turb.factor(cfg.line_streams))
    sweep = T("line sweep (mean flow)", lambda: imp.relax(sweeps=1))
    T("line sweep (SA)", lambda: turb.relax(cfg, True, sweeps=1))
    T("sweep convergence check", lambda: sweep_converged([(L.dq, L.dq2) for L in imp.lines.values()], s.ng,
                                                        cfg.sweep_tolerance, imp.mp.solve))

    # outer iterations: the first ones from the free stream (low CFL), adaptive sweeps / Krylov counts
    kr = imp.krylov
    for solver in ("relax", "fgmres"):
        imp.krylov = None if solver == "relax" else kr
        counts = []

        def step():
            imp.iterate()
            counts.append(imp.last_linear)

        T(f"outer iteration ({solver})", step, reps=3)
        what = "line sweeps" if solver == "relax" else "Krylov vectors"
        T.data[f"outer iteration ({solver})"][what] = counts[1:]
        print(f"    {what} per iteration: {counts[1:]}")

    # Krylov pieces (kr.solve fills the workspace: U0, R0, Z[0], V)
    I.rhs(0.0, 0)
    turb.residual()
    imp.assemble(100.0)
    turb.assemble(100.0)
    kr.solve()
    T("Krylov preconditioner (4 sweeps + SA)", lambda: kr.precondition(("V", "Vt", 0), 0))
    T("Krylov Jacobian-free product", lambda: kr.matvec(0))
    for sid, w in kr.ws.items():  # matvec leaves the state perturbed
        wp.copy(s.U[sid], w["U0"])
        wp.copy(turb.nut[sid], w["n0"])
    w_ref = ("w", "wt", None)
    T("Krylov dot products (11 vectors)", lambda: kr.dots(11, w_ref))
    T("Krylov vector update (11 vectors)", lambda: kr.combo("V", np.zeros(11), w_ref, 1.0, w_ref))

    # multigrid levels
    I.rhs(0.0, 0)
    imp.assemble(100.0)
    without_mg = mem_used(device)
    mg = Multigrid(imp)
    T("multigrid: restrict state + assemble", lambda: mg.assemble(100.0))
    for tr, op in zip(mg.transfers, mg.operators[1:]):
        fine, lev = mg.operators[op.s.level - 1], op.s.level
        nc = sum(sb.ncells for sb in op.s.subs)
        r = {i: L.rhs for i, L in fine.lines.items()}
        rc = {i: L.rhs for i, L in op.lines.items()}
        T(f"level {lev}: restrict state", tr.restrict_state, ncells=nc)
        T(f"level {lev}: assemble operator", lambda: op.assemble_operator(100.0), ncells=nc)
        T(f"level {lev}: restrict residual", lambda: tr.restrict(r, rc), ncells=nc)
        T(f"level {lev}: prolong correction",
          lambda: tr.prolong_add({i: L.dq for i, L in op.lines.items()}, {i: L.dq for i, L in fine.lines.items()}),
          ncells=nc)
    for op in mg.operators:
        lev, nc = op.s.level, sum(sb.ncells for sb in op.s.subs)
        out = {sid: wp.zeros_like(L.dq) for sid, L in op.lines.items()}
        T(f"level {lev}: line sweep", lambda: op.relax(sweeps=1), ncells=nc)
        T(f"level {lev}: linear residual (apply)", lambda: _apply(op, out), ncells=nc)
        del out
        T(f"level {lev}: sweep, off-line rhs only", lambda: _half_sweep(op, 0), ncells=nc)
        T(f"level {lev}: sweep, substitution only", lambda: _half_sweep(op, 1), ncells=nc)

    # the cycle (M4) and outer iterations with it: the multigrid linear solver, FGMRES + multigrid
    c = cfg.multigrid
    imp.assemble(100.0)
    mg.assemble(100.0)
    T(f"multigrid {c.cycle}({c.pre_sweeps},{c.post_sweeps}) cycle, {c.coarse_sweeps} coarse sweeps",
      lambda: mg.cycle(0))
    imp.mg = mg
    for solver in ("multigrid", "fgmres + multigrid"):
        imp.krylov = None if solver == "multigrid" else kr
        counts = []

        def step():
            imp.iterate()
            counts.append(imp.last_linear)

        T(f"outer iteration ({solver})", step, reps=3)
        what = "cycles" if solver == "multigrid" else "Krylov vectors"
        T.data[f"outer iteration ({solver})"][what] = counts[1:]
        print(f"    {what} per iteration: {counts[1:]}")
    imp.mg, imp.krylov = None, kr

    gc.collect()
    total = mem_used(device)
    memory = {"cells": ncells, "krylov_bytes_per_cell": _krylov_bytes(kr) / ncells}
    if base is not None:
        memory["jfnk_bytes_per_cell"] = (without_mg - base) / ncells
        memory["jfnk_mg_bytes_per_cell"] = (total - base) / ncells
        print(f"  memory: {memory['jfnk_bytes_per_cell']:.0f} B/cell with FGMRES, "
              f"{memory['jfnk_mg_bytes_per_cell']:.0f} B/cell with the multigrid levels "
              f"(Krylov workspace {memory['krylov_bytes_per_cell']:.0f})")
    else:
        print("  memory: not measured on this device")
    return T.data, memory, sweep, ncells


def _timing_fp32(tmp: Path, device: str, n: int, reps: int, ncells: int) -> tuple[dict, float]:
    """The same mean-flow pieces with W, metrics and constants already in FP32."""
    gc.collect()  # free the FP64 solver first
    s = box_case(tmp, n, device, precision="float32", levels=0, linear_solver="relax")
    imp = ImplicitSolver(s)
    print("  FP32 residual / FP32 solve")
    T = Timer(device, reps, ncells)
    T("residual (mean flow, ghosts)", lambda: s.integrator.rhs(0.0, 0))
    _time_assembly(T, imp)
    sweep = T("line sweep (mean flow)", lambda: imp.relax(sweeps=1))
    return T.data, sweep


def timing(tmp: Path, device: str, n: int, reps: int) -> dict:
    fp64, memory, sweep, ncells = _timing_fp64(tmp, device, n, reps)
    fp32, sweep32 = _timing_fp32(tmp, device, n, reps, ncells)
    print(f"  line sweep with FP64 inputs / with FP32 inputs: {sweep / sweep32:.2f}")
    return {"float64": fp64, "memory": memory, "float32": fp32, "sweep_fp64_over_fp32_inputs": sweep / sweep32}


# ---- main ----------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n", type=int, default=128, help="cells per direction of the timing box")
    ap.add_argument("--levels", default="3,2", help="2DZP levels for the correctness check (4,3,2,1)")
    ap.add_argument("--reps", type=int, default=10, help="repetitions per timing (median)")
    ap.add_argument("--skip", default="", help="sections to skip: correct,race,timing")
    ap.add_argument("--no-cpu", action="store_true", help="skip the CPU reference runs")
    ap.add_argument("--out", default=None, help="report file (default runs/gpu_check_<device>.json)")
    args = ap.parse_args()
    init_warp()
    device = args.device
    if device != "cpu" and device not in [str(d) for d in wp.get_devices()]:
        print(f"device {device!r} not available; Warp sees {[str(d) for d in wp.get_devices()]}")
        return 2
    d = wp.get_device(device)
    report = {"warp": wp.__version__, "python": platform.python_version(), "machine": platform.platform(),
              "device": device, "device_name": d.name, "arguments": vars(args), "errors": {}}
    if d.is_cuda:
        report["device_total_memory_gb"] = d.total_memory / 1e9
    print(f"Warp {wp.__version__}, {device}: {d.name}"
          + (f", {d.total_memory / 1e9:.1f} GB" if d.is_cuda else ""))
    out = Path(args.out or f"runs/gpu_check_{device.replace(':', '')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    cpu = not args.no_cpu
    sections = {
        "correct": ("1. TMR 2DZP SA, converged", lambda: check_correct(device, [int(v) for v in args.levels.split(",")], cpu)),
        "race": ("2. repeatability and partition independence", lambda: check_race(tmp, device, cpu, n=min(args.n, 32))),
        "timing": ("3./4. timing and memory", lambda: timing(tmp, device, args.n, args.reps)),
    }
    skip = set(filter(None, args.skip.split(",")))
    for key, (title, fn) in sections.items():
        if key in skip:
            continue
        print(f"\n{title}", flush=True)
        try:
            report[key] = fn()
        except Exception:  # keep the other sections and the traceback in the report
            report["errors"][key] = traceback.format_exc()
            print(report["errors"][key])
        out.write_text(json.dumps(report, indent=1))
    failed = [k for k in ("correct", "race") if k in report and not report[k]["pass"]] + list(report["errors"])
    print(f"\nreport written to {out}")
    print("FAILED: " + ", ".join(failed) if failed else "all checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
