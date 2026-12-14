"""YAML case configuration -> validated dataclasses, plus nondimensionalization.

Nondimensionalization (all solver quantities are nondimensional):
    x* = x / L_ref,  rho* = rho / rho_ref,  u* = u / U_ref,  T* = T / T_ref,
    p* = p / (rho_ref U_ref^2),  t* = t U_ref / L_ref,  U_ref = Mach * a_ref.
Hence the equation of state is p* = rho* T* / (gamma Mach^2), and
    mu* = mu(T)/mu(T_ref) / Re,   k* = mu* / ((gamma - 1) Mach^2 Pr).
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

FACE_NAMES = ("imin", "imax", "jmin", "jmax", "kmin", "kmax")


class ConfigError(ValueError):
    pass


@dataclass
class ExtrudeCfg:
    nk: int  # number of nodes in z (cells + 1)
    length: float  # span in z, grid-file units


@dataclass
class GridCfg:
    file: str  # grid file, relative to the case file
    format: str = "plot3d"  # plot3d (binary or formatted) | cgns (structured; HDF5 or ADF)
    # NASA neutral map file with BC patches and 1-to-1 interfaces (plot3d only). With patch
    # information (nmf or cgns), blocks are split so that every patch covers whole faces, and
    # boundaries can select faces by patch label (boundaries[].patches).
    nmf: str | None = None
    # OVERFLOW run.0.inp (plot3d only, e.g. with an OVERFLOW grid.in): its $BCINP ranges become BC
    # patches labelled ibtyp<n> (ibtyp5 viscous wall, ibtyp1 the symmetry plane of the Ames DPW-8
    # grids); the first GRDNAM groups are the grid.in grids in order
    overflow: str | None = None
    base: str | None = None  # cgns: CGNSBase_t name (default: the first base)
    scale: float | None = None  # coordinates are divided by flow.ref_length unless overridden
    extrude: ExtrudeCfg | None = None


@dataclass
class FlowCfg:
    mach: float  # free-stream (or bulk) Mach number
    reynolds: float  # Reynolds number based on ref_length
    temperature: float  # reference temperature [K]
    ref_length: float = 1.0  # grid-file units per nondimensional length
    alpha: float = 0.0  # angle of attack [deg] (x-y plane)
    beta: float = 0.0  # sideslip [deg]
    # reference area (nondimensional, units of ref_length^2) for force coefficients in forces.dat;
    # None -> only the dimensionless forces and moments are written
    ref_area: float | None = None
    # lift axis: lift is this axis made normal to the free stream (y: angle of attack as alpha in
    # x-y; z: as beta in x-z, e.g. the CRM and TMR NACA 0012 grids); side force = lift x drag
    lift_axis: str = "y"
    # moment reference point and length (nondimensional, units of ref_length); moments in the grid
    # axes, C_M = M / (q_inf ref_area moment_length)
    moment_center: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    moment_length: float = 1.0  # reference length of C_M


@dataclass
class GasCfg:
    gamma: float = 1.4  # ratio of specific heats
    prandtl: float = 0.72  # laminar Prandtl number
    prandtl_t: float = 0.9  # turbulent (and SGS) Prandtl number
    viscosity: str = "sutherland"  # sutherland | power | constant
    sutherland_s: float = 110.4  # [K]
    power_exponent: float = 0.76  # exponent of the power law mu ~ T^n


@dataclass
class NumericsCfg:
    precision: str = "float64"  # precision of the state and the residual: float32 for LES on GPUs, float64 for RANS
    flux: str = "keep_pe"  # keep_pe (LES: + sensor-weighted dissipation) | roe_muscl (steady RANS)
    muscl_eps: float = 1.0e-3  # roe_muscl: van Albada regularization, relative to free-stream scales
    # roe_muscl limiter: van_albada (smooth, kappa = 0) or none (unlimited kappa-scheme, as the TMR
    # verification codes run subsonic cases: CFL3D kappa = 1/3); the limited scheme clips smooth peaks
    # (NACA 0012 leading edge: +59 % pressure drag on family II.6)
    limiter: str = "van_albada"
    muscl_kappa: float = 1.0 / 3.0  # kappa of the unlimited scheme (limiter: none)
    entropy_fix_linear: float = 0.0  # roe_muscl: Harten fix on the entropy/shear waves (fraction of a)
    sensor: str = "ducros_pressure"  # ducros_pressure | ducros | none
    dissipation: str = "roe"  # dissipation of keep_pe at shocks, weighted by the sensor
    cfl: float = 0.8  # CFL number of the explicit time step (les, without run.dt)
    rk: str = "ssprk3"  # explicit time integration (les)
    ghost_layers: int = 2  # ghost cell layers on every block face (>= 2)
    viscous: bool = True  # False -> Euler equations
    sensor_threshold: float = 0.0  # dissipation only where Ducros theta exceeds this
    sensor_eps: float = 1e-12  # regularization of the Ducros sensor denominator
    sensor_pressure_gain: float = 10.0  # phi ~ min(1, gain * |d2p| / sum p) in ducros_pressure
    entropy_fix: float = 0.1  # Harten entropy fix (fraction of sound speed) for Roe


@dataclass
class SgsCfg:
    model: str = "vreman"  # vreman | wale | smagorinsky | none
    c: float | None = None  # model constant; None -> model default (see SGS_DEFAULT_C)

    @property
    def coefficient(self) -> float:
        return self.c if self.c is not None else SGS_DEFAULT_C.get(self.model, 0.0)


SGS_DEFAULT_C = {"vreman": 0.07, "wale": 0.5, "smagorinsky": 0.17}


@dataclass
class ExchangeCfg:
    cell_index: int | None = 3  # exchange point: centroid of this cell, 1 = the cell at the wall
    distance: float | None = None  # first cell centroid at least this high; overrides cell_index


@dataclass
class WallModelCfg:
    type: str = "equilibrium_ode"  # equilibrium_ode | algebraic | none
    exchange: ExchangeCfg = field(default_factory=ExchangeCfg)
    n_points: int = 40  # wall-model grid points (<= 64)
    stretching: float = 1.15  # geometric stretching of the wall-model grid
    iterations: int = 30  # fixed-point iterations, cold start (equilibrium model)
    iterations_warm: int = 4  # fixed-point iterations when warm-started from the previous tau_w
    update: str = "step"  # step: evaluate once per time step (first RK stage) | stage: every RK stage
    kappa: float = 0.41  # von Karman constant of the mixing length (equilibrium model)
    a_plus: float = 17.0  # van Driest damping constant (equilibrium model)


@dataclass
class BoundaryCfg:
    type: str  # kind of condition; dirichlet is for verification only
    faces: list[str] = field(default_factory=list)  # face names; empty -> any face
    # patch labels from the grid file (NMF patch names; CGNS BC names, BC types and families);
    # empty -> any patch. At least one of faces/patches must be given.
    patches: list[str] = field(default_factory=list)
    block: int | list[int] | None = None  # None -> all blocks (indices after patch splitting)
    thermal: str = "adiabatic"  # adiabatic | isothermal
    T_wall: float | None = None  # nondimensional (T/T_ref)
    # wall: u_wall | outflow: p_ratio | inflow_total: p_total, T_total, direction
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class PeriodicCfg:
    translation: list[float]  # vector between the two periodic faces, nondimensional
    faces: list[str] | None = None  # informative; matching is geometric


@dataclass
class ForcingCfg:
    type: str = "none"  # none | body_force | constant_mass_flux
    direction: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])  # constant_mass_flux: flow direction
    value: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])  # body_force (per unit mass)
    target: float = 1.0  # constant_mass_flux: bulk momentum per unit volume along direction


@dataclass
class RunCfg:
    steps: int = 0  # last step, counted from the start of the case (0: no limit, use t_end)
    t_end: float | None = None  # final time, nondimensional
    dt: float | None = None  # fixed time step; None -> CFL-based
    log_every: int = 100  # steps or iterations between log lines and rows of forces.dat
    stats_every: int = 1  # steps between statistics samples
    output_every: int = 0  # steps between field outputs (0: first and last only)
    stats_start: int = 0  # first step of the statistics (0: no statistics)
    # start statistics at this (nondimensional) time instead of a step; takes precedence over
    # stats_start. Samples are taken on steps that are multiples of stats_every.
    stats_start_time: float | None = None
    restart_every: int = 0  # steps between restart files (0: only restart_final.npz)
    restart_keep: int = 0  # keep only the N most recent periodic restart_*.npz files (0: keep all)
    restart_file: str | None = None  # continue from this file, relative to the case file


@dataclass
class InitCfg:
    type: str = "freestream"  # freestream | channel
    # channel: turbulent mean profile u = (8/7) U_b (1 - |eta|)^(1/7) along forcing.direction,
    # eta = (y - center) / half_height, plus divergence-free-ish perturbations
    center: float = 0.0  # channel: y of the centre plane
    half_height: float = 1.0  # channel half-height
    amplitude: float = 0.1  # channel: amplitude of the perturbations, relative to the bulk velocity
    seed: int = 0  # channel: changes the perturbation pattern


@dataclass
class ParallelCfg:
    devices: str | list[str] = "auto"  # auto (all GPUs, else the CPU) or a list such as ["cuda:0", "cuda:1"]
    partitions: int | str = "auto"  # number of sub-blocks at least; auto: one per device
    # never bisect a parent block along its line axis (wall-normal, else highest aspect ratio), so
    # implicit line solves see whole lines (RANS); off for LES
    keep_lines: bool = False


@dataclass
class SolverCfg:
    # les: explicit SSP-RK3 | rans: steady, implicit pseudo-time | urans: time-accurate, implicit
    # dual-time stepping with the physical step run.dt (docs/plan_rans.md)
    mode: str = "les"


@dataclass
class MultigridCfg:
    """Geometric multigrid hierarchy for the implicit solver (grid/coarsen.py; docs/plan_rans.md R4)."""

    # coarse levels requested (0: none). Fewer are built when the cell counts stop allowing it;
    # with levels > 0 the partition cuts are aligned so coarse sub-blocks are halved fine ones.
    levels: int = 0
    # an axis is halved only while the half keeps at least this many cells (and the ghost layers)
    min_cells: int = 2
    # cycle (rans.linear_solver: multigrid, or rans.preconditioner: multigrid with fgmres): line
    # sweeps before and after the coarse-grid correction on every level but the coarsest, sweeps on
    # the coarsest level (one thread per line: a coarse sweep costs ~ the line length, so the
    # coarsest level should be deep), V or W cycle, cycles per outer iteration (linear_solver:
    # multigrid; the preconditioner applies one)
    pre_sweeps: int = 2
    post_sweeps: int = 2  # line sweeps after the coarse-grid correction
    coarse_sweeps: int = 20  # line sweeps on the coarsest level
    cycle: str = "V"  # V visits each coarse level once, W twice
    cycles: int = 1  # cycles per outer iteration (linear_solver: multigrid)


@dataclass
class ForceCriterionCfg:
    """One force/moment stopping criterion (rans.force_convergence): satisfied when the half-range
    (max - min) / 2 of ``field`` over the last ``window`` iterations is <= ``tolerance`` (divided
    by the window's mean |field| with ``relative``)."""

    field: str = "CL"  # a force-monitor column (Solver.FORCE_COLUMNS: Fx .. CMz)
    tolerance: float = 1.0e-5  # largest accepted half-range
    window: int = 200  # iterations
    relative: bool = False  # divide the half-range by the mean |field| of the window


@dataclass
class ForceConvergenceCfg:
    """Stop the steady iterations once every criterion holds at the same iteration (or when the
    residual has dropped by rans.tolerance, whichever comes first)."""

    criteria: list[ForceCriterionCfg] = field(default_factory=list)
    every: int = 1  # force sample interval (iterations); every sample is a row of forces.dat


@dataclass
class DualTimeCfg:
    """Physical time stepping of solver.mode: urans (ImplicitSolver.step). Every step of size run.dt
    solves the BDF equations with pseudo-time subiterations (rans.linear_solver and the other rans settings)."""

    scheme: str = "bdf2"  # bdf2 (variable step, BDF1 start-up) | bdf1
    # a step ends when the unsteady residual (mean flow, and nu tilde with SA) has dropped by
    # ``tolerance`` since its first subiteration, or is below ``absolute_tolerance`` (rms of dQ/dt
    # in free-stream units: flows that are already steady), or after max_subiterations. The defaults
    # keep the iteration error within a few percent of the BDF2 error (verification/vortex.py; steps
    # that stop after 2 subiterations, as at small dt even with a 1e-3 drop, reach half of it)
    tolerance: float = 1.0e-3
    absolute_tolerance: float = 1.0e-8  # residual below which a step counts as converged at once
    min_subiterations: int = 3  # subiterations taken even if the tolerance is met earlier
    max_subiterations: int = 20  # subiteration limit of a step
    # pseudo-time CFL of the first subiteration of every step, in place of rans.cfl_start (the ramp
    # restarts every step; capped by rans.cfl_max). The physical step is itself a local CFL of ~1e5 in
    # the cells of a resolved boundary layer, so a smaller pseudo-time CFL dominates the diagonal and
    # stalls the subiterations (NACA 0012, SA: 30 are not enough with 100, 5 are with 1e4 and fgmres)
    cfl_start: float = 1.0e4


SA_TURBULENCE = ("sa", "sa-rc", "sa-qcr2000", "sa-rc-qcr2000")


@dataclass
class RansCfg:
    """Implicit solver (solver.mode: rans and urans). The residual precision is numerics.precision."""

    # none: laminar | sa: negative Spalart-Allmaras (numerics/sa.py), with the TMR corrections
    # -rc (Spalart-Shur rotation/curvature, f_r1 on the production) and/or -qcr2000 (quadratic
    # constitutive relation, C_cr1 = 0.3, in the turbulent stress): sa-rc, sa-qcr2000, sa-rc-qcr2000
    turbulence: str = "none"
    nut_inf_ratio: float = 3.0  # free-stream nu tilde / nu (NASA TMR: 3)
    smoother: str = "zebra"  # zebra (red-black line Gauss-Seidel) | line_jacobi
    # linear sweeps per outer iteration: stop when max|dQ_new - dQ_old| <= sweep_tolerance max|dQ|
    # (max norms: independent of the partitioning), after min_sweeps and at most sweeps. The cap
    # matters on fine grids whose outer cells are thin across the lines (TMR 2DB 353x161: 1457
    # iterations with 32, 397 with 128); the tolerance test still stops early where it can.
    sweeps: int = 128
    min_sweeps: int = 4  # smallest number of sweeps
    sweep_tolerance: float = 0.02  # relative change of the correction that stops the sweeps
    solve_precision: str = "float32"  # precision of the linear relaxation (Jacobian blocks, dQ)
    # CUDA streams over which the line kernels of the sub-blocks on one GPU run concurrently (a
    # sub-block has too few lines to fill a GPU); 1: one after the other. Results do not depend on it
    line_streams: int = 8
    cfl_start: float = 5.0  # CFL number of the first iterations
    cfl_max: float = 1.0e4  # largest CFL number
    ser_exponent: float = 1.0  # CFL = cfl_start * (res0 / res)^ser_exponent, capped by cfl_max
    max_iterations: int = 2000  # iteration limit of a steady run
    tolerance: float = 1.0e-12  # stop when the residual norm drops by this factor
    relax_limit: float = 0.5  # largest relative density/pressure change per cell and iteration
    # dissipation in the implicit operator and its scale (1 = as in a fully upwind residual); roe
    # matches a Roe residual more closely but can limit-cycle (numerics/implicit.py)
    # auto: roe when the residual's dissipation is Roe (flux roe_muscl, or keep_pe with dissipation
    # roe), else rusanov; the operator must not be less dissipative than the residual
    jacobian: str = "auto"  # auto | rusanov | roe
    implicit_dissipation: float = 1.25  # > 1: second-order residuals respond more strongly than the first-order operator
    # roe Jacobian only (the residual is not affected): Harten floors |lambda| >= fix * a of the
    # acoustic waves and of the entropy/shear waves
    jacobian_entropy_fix: float = 0.2
    jacobian_entropy_fix_linear: float = 0.05  # floor of the entropy and shear waves
    # linear solver per outer iteration: relax = line relaxation only (defect correction) | fgmres =
    # FGMRES (numerics/krylov.py) | multigrid = rans.multigrid.cycles cycles of the geometric linear
    # multigrid (numerics/multigrid.py) in place of the line relaxation
    linear_solver: str = "relax"
    # fgmres preconditioner for the mean flow: lines (rans.krylov_sweeps line sweeps) | multigrid
    # (one cycle); nu tilde always takes line sweeps
    preconditioner: str = "lines"
    # fgmres: jfnk = Jacobian-free product with the full residual (inexact Newton) | operator = the
    # approximate first-order operator (only accelerates the inner solve)
    krylov_matvec: str = "jfnk"
    krylov_restart: int = 10  # Krylov vectors (2 m + 1 arrays of vec5 in the solve precision)
    krylov_tolerance: float = 0.1  # relative drop of the linear residual
    krylov_sweeps: int = 4  # line sweeps per preconditioner application (0: adaptive, as relax)
    fd_epsilon: float = 1.0e-7  # jfnk: largest perturbation of Q relative to the free-stream scales
    krylov_stall: float = 0.99  # a cycle with less drop takes the preconditioner (defect-correction) step
    multigrid: MultigridCfg = field(default_factory=MultigridCfg)
    force_convergence: ForceConvergenceCfg = field(default_factory=ForceConvergenceCfg)
    dual_time: DualTimeCfg = field(default_factory=DualTimeCfg)  # solver.mode: urans


@dataclass
class IdwCfg:
    """Inverse-distance weights A_i [(L/r)^a + (alpha L/r)^b] (Luke, Collins & Blades 2012)."""

    a: float = 3.0  # exponent a
    b: float = 5.0  # exponent b
    alpha: float = 0.2  # weight of the second term
    farfield_stride: int = 2  # far-field source nodes: every n-th node along each face direction


@dataclass
class DeformAxisCfg:
    """Beam axis: the grids of the CBEAM elements of a NASTRAN BDF (structure coordinates, which
    are ``scale`` x the grid-file coordinates), or a polyline of points in grid-file units."""

    bdf: str | None = None  # NASTRAN file whose CBEAM grids define the axis (required by aeroelastic and beam modes)
    scale: float = 1.0  # structure length / grid-file length (e.g. 0.027 for the 2.7 % CRM model)
    points: list[list[float]] | None = None  # polyline [[x, y, z], ...] instead of a bdf, grid-file units


@dataclass
class DeformTablesCfg:
    """R8 step 1: prescribed deflection about the axis at eta = s / semispan."""

    eta: list[float]  # span stations s / semispan, increasing
    w: list[float]  # bending along deform.up_axis [grid-file units]
    theta: list[float]  # streamwise twist [deg], nose-up positive
    v: list[float] | None = None  # in-plane deflection along span x up [grid-file units]


@dataclass
class DeformCfg:
    """Wing mesh deformation (R8): wall nodes move with a beam axis (structure/transfer.py), the
    volume follows by IDW (grid/deform.py)."""

    axis: DeformAxisCfg = field(default_factory=DeformAxisCfg)
    span_axis: str = "y"  # grid axis along the span
    up_axis: str = "z"  # grid axis of bending (lift direction)
    # span coordinate [grid-file units] of the wing-fuselage junction: the wall displacement ramps
    # (C1) from zero there to its full value over ramp x semispan, and loads are taken outboard of
    # it. Default: the first axis node.
    junction: float | None = None
    ramp: float = 0.05  # width of the displacement ramp at the junction, fraction of the semispan
    semispan: float | None = None  # [grid-file units]; default: the last axis node
    blocks: list[int] | None = None  # walls of these blocks move (default: all walls)
    tables: DeformTablesCfg | None = None  # prescribed deflection, applied at setup
    idw: IdwCfg = field(default_factory=IdwCfg)


@dataclass
class AeroelasticCfg:
    """Static aeroelastic coupling (R8): RANS loads -> beam (deform.axis.bdf) -> deformed grid."""

    q_inf: float  # test dynamic pressure in structure units (force / length^2)
    shear: str = "none"  # none: Euler-Bernoulli | bdf: PBEAM shear flexibility (K1 = K2 = 1)
    cl_target: float | None = None  # adjust the angle of attack (flow.beta with lift_axis z, else alpha)
    cl_tolerance: float = 1.0e-3  # accepted |C_L - cl_target|
    cl_slope: float = 0.1  # initial dC_L / d(angle) [1/deg] of the secant update
    max_angle_step: float = 1.0  # [deg] per coupling cycle
    coupling_iterations: int = 30  # limit of coupling cycles
    inner_iterations: int = 200  # RANS iterations per coupling cycle
    initial_iterations: int | None = None  # RANS iterations of the first (rigid) cycle; default inner_iterations
    relaxation: str = "aitken"  # aitken | fixed
    omega: float = 0.5  # (initial) relaxation factor of the beam displacement
    tolerance: float = 1.0e-4  # max |u_new - u| / max |u_new| (translations)


@dataclass
class ModeCfg:
    """A motion mode of the walls (structure/modes.py): plunge, pitch, or the first ``count`` modes of
    the beam in deform.axis.bdf (named beam1, beam2, ...)."""

    type: str  # plunge | pitch | beam
    name: str | None = None  # default: the type
    direction: list[float] | None = None  # plunge: default flow.lift_axis
    # pitch: rotation axis (default: nose up for x downstream) and a point on it, nondimensional
    # (default flow.moment_center)
    axis: list[float] | None = None
    center: list[float] | None = None  # pitch: point on the rotation axis
    count: int = 1  # beam
    blocks: list[int] | None = None  # plunge, pitch: walls of these blocks move (default: all walls)
    # plunge, pitch, for the flutter analysis: natural frequency [rad/s] and generalized mass
    # [structure units: mass for plunge, mass length^2 for pitch]
    frequency: float | None = None
    mass: float | None = None  # generalized mass, structure units

    @property
    def label(self) -> str:
        return self.name or self.type


@dataclass
class MotionCfg:
    """Forced harmonic motion (solver.mode: urans): q(t) = amplitude sin(omega t) of one mode."""

    mode: str  # name of a mode in ``modes``
    amplitude: float  # generalized coordinate: plunge in reference lengths, pitch in radians
    reduced_frequency: float  # omega k_length / U_inf
    k_length: float = 0.5  # nondimensional (0.5: semichord, with ref_length = chord)
    ramp: float = 0.0  # C1 amplitude ramp over this many periods


@dataclass
class LfdCfg:
    """Linearized frequency domain solver (numerics/lfd.py, harmonic.py), run in solver.mode: rans after the
    steady (or static aeroelastic) solution: generalized aerodynamic forces of ``modes``."""

    reduced_frequencies: list[float]  # omega k_length / U_inf (0: steady derivative)
    k_length: float = 0.5  # nondimensional (0.5: semichord, with ref_length = chord)
    modes: list[str] | None = None  # names of the perturbed modes (default: all)
    # complex Krylov vectors per GMRES cycle; memory 2 (restart + 1) real vectors (24 B per cell and
    # vector with SA and rans.solve_precision float32, i.e. 4.8 kB per cell with 100)
    restart: int = 100
    max_vectors: int = 1000  # per solve
    tolerance: float = 1.0e-6  # relative drop of the true linear residual
    # preconditioner: the first-order operator plus V / dtau (at this CFL) plus |s| V, relaxed by a fixed
    # number of line sweeps, or one multigrid cycle for the mean flow (rans.multigrid.levels >= 1)
    cfl: float = 1000.0
    sweeps: int = 8  # line sweeps per preconditioner application
    preconditioner: str = "lines"  # lines | multigrid
    difference: str = "forward"  # Jacobian-free products: forward | central (twice the cost)
    grid_epsilon: float = 1.0e-4  # largest node displacement of the grid derivatives (central differences)
    steady: bool = True  # converge the steady state first (False: linearize about the restart file as it is)


@dataclass
class FlutterCfg:
    """p-k flutter analysis with the GAFs of the lfd: block (structure/flutter.py; ``python -m wmles_wrap
    flutter case.yaml``, no flow solution). Structure units throughout."""

    velocity: float  # free-stream speed [structure length / s], fixed over the sweep
    q_max: float  # dynamic pressure sweep from 0 to q_max
    points: int = 100  # dynamic pressures of the sweep (refined where modes change fast)
    damping: float | list[float] = 0.0  # modal damping ratio (one value, or one per mode)
    # structure length of one nondimensional length (default: deform.axis.scale / grid scale)
    length: float | None = None
    modes: list[str] | None = None  # default: all modes of lfd.npz


# force monitor columns (Solver.force_coefficients, forces.dat)
FORCE_COLUMNS = ("Fx", "Fy", "Fz", "CL", "CD", "CS", "Mx", "My", "Mz", "CMx", "CMy", "CMz")
VOLUME_FIELDS = ("rho", "u", "v", "w", "p", "T", "mach", "wall_distance", "nut", "mut")
SURFACE_FIELDS = ("yplus", "cf", "cp", "ch", "p", "T", "q")


@dataclass
class OversetComponentCfg:
    name: str  # informative
    blocks: list[int]  # parent blocks of the body (after patch splitting); their wall faces form its surface


@dataclass
class OversetMirrorCfg:
    axis: str  # x | y | z: normal of a symmetry plane that closes the component surfaces
    value: float = 0.0  # plane position along axis (grid-file units)


@dataclass
class OffBodyCfg:
    """Off-body Cartesian bricks generated around the grid file's blocks (grid/offbody.py, after
    OVERFLOW's $GBRICK): levels of cubic bricks, the cell size doubling per level, to the far field."""

    spacing: float  # level-1 cell size (grid-file units; OVERFLOW DS)
    far: float  # far-field distance from the bounding box of the grid file's blocks (grid-file units; OVERFLOW DFAR)
    brick: int = 16  # cells per brick edge (CRM L1: 16 gives 2.8 M off-body cells, 32 gives 7.9 M)
    buffer: int = 4  # cells of each level beyond the finer level (level 1: beyond the grid file's nodes)
    # symmetry plane: no bricks below it, slip faces on it (OVERFLOW I_YMIN: {axis: y, value: 0})
    symmetry: OversetMirrorCfg | None = None
    span: str | None = None  # 2D cases: x | y | z, one cell across the span of the grid file's blocks (slip ends)


@dataclass
class OversetCfg:
    """Overset (chimera) grids (grid/overset.py, parallel/overset.py): faces with the boundary type
    overset take values interpolated from the other grids."""

    # bodies for hole cutting: each cuts the blocks of the other components (and of no component)
    components: list[OversetComponentCfg] = field(default_factory=list)
    mirror: list[OversetMirrorCfg] = field(default_factory=list)  # symmetry planes that close the bodies
    hole_offset: float = 0.0  # also cut cells within this distance outside a body (grid-file units; OVERFLOW XDELTA)
    import_holes: bool = False  # hole cells from the IBLANK of a Plot3D grid (OVERFLOW grid.in: 0 = hole)
    fringe: int = 2  # receivers: non-field cells within this L1 index distance of a field cell
    size_ratio: float = 1.0  # overlap minimization: receiver if a donor is smaller than this times the cell (0: off)
    wall_gap: float = 0.0  # near-wall projection between walls closer than this (grid-file units; 0: off)
    wall_blend: float | None = None  # wall distance where the projection fades out (grid-file units; default 20 wall_gap)
    wall_angle: float = 60.0  # largest angle (degrees) between the normals of two walls taken as one surface
    # off-body bricks around the grid file's blocks; their faces get the BC types overset, farfield
    # and slip (patch labels offbody_overset, offbody_farfield, offbody_slip)
    offbody: OffBodyCfg | None = None


@dataclass
class OutputCfg:
    dir: str = "out"  # output folder, relative to the case file
    # volume cell fields; None -> rho u v w p T mach, plus mut (eddy viscosity) with a RANS
    # turbulence model (see volume_fields)
    fields: list[str] | None = None
    format: str = "vtm"  # only vtm is written
    # fields on the wall faces (wall and wall_modeled), written as surface_*.vtm with every volume
    # output; [] -> none. yplus (first cell centroid, wall units), cf (vector tau_w / q_inf), cp,
    # ch (Stanton number q_w / (rho U c_p (T0_inf - T_w)), isothermal walls only), p, T (wall), q
    # (heat flux into the wall, k dT/dn)
    surface_fields: list[str] = field(default_factory=lambda: ["yplus", "cf", "cp", "ch"])


def has_overset(cfg: "CaseConfig") -> bool:
    """True if a boundary has the type overset."""
    return any(b.type == "overset" for b in cfg.boundaries)


OFFBODY_BCS = (("offbody_overset", "overset"), ("offbody_farfield", "farfield"), ("offbody_slip", "slip"))


def _validate_overset(cfg: "CaseConfig", choice) -> None:
    o = cfg.overset
    if o is not None and o.offbody is not None:
        ob = o.offbody
        if ob.spacing <= 0 or ob.far <= 0 or ob.brick < 2 or not 1 <= ob.buffer < ob.brick:
            raise ConfigError("overset.offbody: need spacing, far > 0, brick >= 2 and 1 <= buffer < brick")
        if ob.symmetry is not None:
            choice(ob.symmetry.axis, ("x", "y", "z"), "overset.offbody.symmetry.axis")
        if ob.span is not None:
            choice(ob.span, ("x", "y", "z"), "overset.offbody.span")
            if ob.symmetry is not None and ob.symmetry.axis == ob.span:
                raise ConfigError("overset.offbody: the symmetry axis cannot be the span axis")
        # the brick faces' conditions, last so that they win over entries without patches
        have = {p for b in cfg.boundaries for p in b.patches}
        cfg.boundaries += [BoundaryCfg(type=t, patches=[lab]) for lab, t in OFFBODY_BCS if lab not in have]
    if not has_overset(cfg):
        if o is not None:
            raise ConfigError("overset given but no boundary has type overset")
        return
    if cfg.rans.multigrid.levels > 0:
        raise ConfigError("overset grids do not support rans.multigrid.levels > 0 yet")
    for name in ("deform", "aeroelastic", "motion", "lfd"):
        if getattr(cfg, name) is not None:
            raise ConfigError(f"overset grids do not support {name} yet (the connectivity is static)")
    if o is None:
        return
    for i, m in enumerate(o.mirror):
        choice(m.axis, ("x", "y", "z"), f"overset.mirror[{i}].axis")
    if o.fringe < 1 or o.fringe > cfg.numerics.ghost_layers:
        raise ConfigError("overset.fringe must be between 1 and numerics.ghost_layers")
    if o.size_ratio < 0 or o.hole_offset < 0 or o.wall_gap < 0 or not 0 < o.wall_angle <= 90:
        raise ConfigError("overset: need size_ratio, hole_offset, wall_gap >= 0 and 0 < wall_angle <= 90")
    if o.wall_blend is not None and o.wall_blend <= 0:
        raise ConfigError("overset.wall_blend must be > 0")
    if o.import_holes and cfg.grid.format != "plot3d":
        raise ConfigError("overset.import_holes needs grid.format: plot3d (the IBLANK of the grid file)")


def volume_fields(cfg: "CaseConfig") -> list[str]:
    """output.fields, or its default for the mode (RANS with a turbulence model adds mut)."""
    if cfg.output.fields is not None:
        return list(cfg.output.fields)
    base = ["rho", "u", "v", "w", "p", "T", "mach"]
    return base + ["mut"] if cfg.implicit and cfg.rans.turbulence != "none" else base


@dataclass
class CaseConfig:
    grid: GridCfg
    flow: FlowCfg
    gas: GasCfg = field(default_factory=GasCfg)
    numerics: NumericsCfg = field(default_factory=NumericsCfg)
    sgs: SgsCfg = field(default_factory=SgsCfg)
    wall_model: WallModelCfg = field(default_factory=WallModelCfg)
    boundaries: list[BoundaryCfg] = field(default_factory=list)
    periodic: list[PeriodicCfg] = field(default_factory=list)
    forcing: ForcingCfg = field(default_factory=ForcingCfg)
    run: RunCfg = field(default_factory=RunCfg)
    init: InitCfg = field(default_factory=InitCfg)
    parallel: ParallelCfg = field(default_factory=ParallelCfg)
    output: OutputCfg = field(default_factory=OutputCfg)
    solver: SolverCfg = field(default_factory=SolverCfg)
    rans: RansCfg = field(default_factory=RansCfg)
    deform: DeformCfg | None = None
    aeroelastic: AeroelasticCfg | None = None
    modes: list[ModeCfg] = field(default_factory=list)
    motion: MotionCfg | None = None
    lfd: LfdCfg | None = None
    flutter: FlutterCfg | None = None
    overset: OversetCfg | None = None
    case_dir: Path = field(default_factory=Path.cwd)

    @property
    def implicit(self) -> bool:
        """The implicit solver runs the case: steady (rans) or dual-time (urans)."""
        return self.solver.mode in ("rans", "urans")

    # ---- derived nondimensional constants -------------------------------------------
    @property
    def r_gas(self) -> float:
        """Nondimensional gas constant: p = rho R T."""
        return 1.0 / (self.gas.gamma * self.flow.mach**2)

    @property
    def cp(self) -> float:
        return self.gas.gamma * self.r_gas / (self.gas.gamma - 1.0)

    @property
    def sutherland_s_nd(self) -> float:
        return self.gas.sutherland_s / self.flow.temperature

    @property
    def grid_path(self) -> Path:
        p = Path(self.grid.file)
        return p if p.is_absolute() else self.case_dir / p

    @property
    def nmf_path(self) -> Path | None:
        if self.grid.nmf is None:
            return None
        p = Path(self.grid.nmf)
        return p if p.is_absolute() else self.case_dir / p

    @property
    def overflow_path(self) -> Path | None:
        if self.grid.overflow is None:
            return None
        p = Path(self.grid.overflow)
        return p if p.is_absolute() else self.case_dir / p

    @property
    def grid_scale(self) -> float:
        return self.grid.scale if self.grid.scale is not None else 1.0 / self.flow.ref_length


# ---- generic dict -> dataclass conversion ----------------------------------------------

def _convert(tp, value, path: str):
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin in (typing.Union, getattr(__import__("types"), "UnionType", None)):
        if value is None and type(None) in args:
            return None
        errors = []
        for a in args:
            if a is type(None):
                continue
            try:
                return _convert(a, value, path)
            except ConfigError as e:
                errors.append(str(e))
        raise ConfigError(f"{path}: value {value!r} does not match {tp}: {errors}")
    if origin is list:
        if not isinstance(value, list):
            value = [value]
        return [_convert(args[0], v, f"{path}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected mapping")
        return dict(value)
    if dataclasses.is_dataclass(tp):
        return _from_dict(tp, value, path)
    if tp is Any:
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path}: expected number, got {value!r}")
        return float(value)
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path}: expected integer, got {value!r}")
        return value
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path}: expected string, got {value!r}")
        return value
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{path}: expected bool, got {value!r}")
        return value
    return value


def _from_dict(cls, data, path: str):
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected mapping, got {data!r}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ConfigError(f"{path}: unknown key(s) {sorted(unknown)}; allowed: {sorted(names)}")
    kwargs = {k: _convert(hints[k], v, f"{path}.{k}" if path else k) for k, v in data.items()}
    try:
        return cls(**kwargs)
    except TypeError as e:
        raise ConfigError(f"{path or 'case'}: {e}") from None


def _validate(cfg: CaseConfig) -> None:
    def choice(val, allowed, name):
        if val not in allowed:
            raise ConfigError(f"{name}={val!r}; expected one of {allowed}")

    choice(cfg.grid.format, ("plot3d", "cgns"), "grid.format")
    if cfg.grid.nmf is not None and cfg.grid.format != "plot3d":
        raise ConfigError("grid.nmf is only used with grid.format: plot3d")
    if cfg.grid.overflow is not None and (cfg.grid.format != "plot3d" or cfg.grid.nmf is not None):
        raise ConfigError("grid.overflow is only used with grid.format: plot3d, without grid.nmf")
    if cfg.grid.base is not None and cfg.grid.format != "cgns":
        raise ConfigError("grid.base is only used with grid.format: cgns")
    if cfg.grid.extrude is not None and (cfg.grid.nmf is not None or cfg.grid.overflow is not None
                                         or cfg.grid.format == "cgns"):
        raise ConfigError("grid.extrude cannot be combined with patch information (grid.nmf, grid.overflow or cgns)")
    choice(cfg.numerics.precision, ("float32", "float64"), "numerics.precision")
    choice(cfg.numerics.flux, ("keep_pe", "roe_muscl"), "numerics.flux")
    choice(cfg.numerics.limiter, ("van_albada", "none"), "numerics.limiter")
    if not -1.0 <= cfg.numerics.muscl_kappa <= 1.0:
        raise ConfigError("numerics.muscl_kappa must be in [-1, 1]")
    if cfg.numerics.muscl_eps <= 0 or cfg.numerics.entropy_fix_linear < 0:
        raise ConfigError("numerics.muscl_eps must be > 0 and numerics.entropy_fix_linear >= 0")
    choice(cfg.numerics.sensor, ("ducros_pressure", "ducros", "none"), "numerics.sensor")
    choice(cfg.numerics.dissipation, ("roe", "rusanov", "none"), "numerics.dissipation")
    choice(cfg.numerics.rk, ("ssprk3",), "numerics.rk")
    choice(cfg.sgs.model, ("vreman", "wale", "smagorinsky", "none"), "sgs.model")
    choice(cfg.wall_model.type, ("equilibrium_ode", "algebraic", "none"), "wall_model.type")
    choice(cfg.gas.viscosity, ("sutherland", "power", "constant"), "gas.viscosity")
    choice(cfg.forcing.type, ("none", "body_force", "constant_mass_flux"), "forcing.type")
    choice(cfg.init.type, ("freestream", "channel"), "init.type")
    choice(cfg.wall_model.update, ("step", "stage"), "wall_model.update")
    if not 3 <= cfg.wall_model.n_points <= 64:
        raise ConfigError("wall_model.n_points must be in [3, 64]")
    ex = cfg.wall_model.exchange
    if (ex.distance is None or ex.distance <= 0) and (ex.cell_index is None or ex.cell_index < 1):
        raise ConfigError("wall_model.exchange needs cell_index >= 1 or distance > 0")
    if cfg.flow.mach <= 0 or cfg.flow.reynolds <= 0 or cfg.flow.temperature <= 0:
        raise ConfigError("flow.mach, flow.reynolds and flow.temperature must be positive")
    if cfg.numerics.ghost_layers < 2:
        raise ConfigError("numerics.ghost_layers must be >= 2")
    bc_types = ("wall", "wall_modeled", "slip", "farfield", "inflow", "inflow_total", "outflow", "extrapolate",
                "dirichlet", "overset")
    for i, b in enumerate(cfg.boundaries):
        choice(b.type, bc_types, f"boundaries[{i}].type")
        if not b.faces and not b.patches:
            raise ConfigError(f"boundaries[{i}]: give faces and/or patches")
        for f in b.faces:
            choice(f, FACE_NAMES, f"boundaries[{i}].faces")
        choice(b.thermal, ("adiabatic", "isothermal"), f"boundaries[{i}].thermal")
        if b.thermal == "isothermal" and b.T_wall is None:
            raise ConfigError(f"boundaries[{i}]: isothermal wall requires T_wall")
    for i, p in enumerate(cfg.periodic):
        if len(p.translation) != 3:
            raise ConfigError(f"periodic[{i}].translation must have 3 components")
    choice(cfg.solver.mode, ("les", "rans", "urans"), "solver.mode")
    choice(cfg.rans.turbulence, ("none",) + SA_TURBULENCE, "rans.turbulence")
    if cfg.rans.nut_inf_ratio < 0:
        raise ConfigError("rans.nut_inf_ratio must be >= 0")
    choice(cfg.rans.smoother, ("zebra", "line_jacobi"), "rans.smoother")
    choice(cfg.rans.solve_precision, ("float32", "float64"), "rans.solve_precision")
    choice(cfg.rans.jacobian, ("auto", "rusanov", "roe"), "rans.jacobian")
    if cfg.rans.sweeps < 1 or cfg.rans.max_iterations < 0 or not 1 <= cfg.rans.min_sweeps <= cfg.rans.sweeps:
        raise ConfigError("rans: need 1 <= min_sweeps <= sweeps and max_iterations >= 0")
    if cfg.rans.sweep_tolerance < 0:
        raise ConfigError("rans.sweep_tolerance must be >= 0")
    if cfg.rans.line_streams < 1:
        raise ConfigError("rans.line_streams must be >= 1")
    if not 0 < cfg.rans.cfl_start <= cfg.rans.cfl_max:
        raise ConfigError("rans: need 0 < cfl_start <= cfl_max")
    if cfg.rans.jacobian_entropy_fix < 0 or cfg.rans.jacobian_entropy_fix_linear < 0:
        raise ConfigError("rans.jacobian_entropy_fix(_linear) must be >= 0")
    if cfg.rans.implicit_dissipation < 0:
        raise ConfigError("rans.implicit_dissipation must be >= 0")
    choice(cfg.rans.linear_solver, ("relax", "fgmres", "multigrid"), "rans.linear_solver")
    choice(cfg.rans.preconditioner, ("lines", "multigrid"), "rans.preconditioner")
    mgc = cfg.rans.multigrid
    if cfg.rans.preconditioner == "multigrid" and cfg.rans.linear_solver != "fgmres":
        raise ConfigError("rans.preconditioner: multigrid needs rans.linear_solver: fgmres "
                          "(or use rans.linear_solver: multigrid)")
    if (cfg.rans.linear_solver == "multigrid" or cfg.rans.preconditioner == "multigrid") and mgc.levels < 1:
        raise ConfigError("multigrid linear solver/preconditioner needs rans.multigrid.levels >= 1")
    choice(mgc.cycle, ("V", "W"), "rans.multigrid.cycle")
    if min(mgc.pre_sweeps, mgc.post_sweeps) < 0 or mgc.coarse_sweeps < 1 or mgc.cycles < 1:
        raise ConfigError("rans.multigrid: need pre_sweeps, post_sweeps >= 0, coarse_sweeps >= 1, cycles >= 1")
    choice(cfg.rans.krylov_matvec, ("jfnk", "operator"), "rans.krylov_matvec")
    if cfg.rans.krylov_restart < 1 or cfg.rans.krylov_sweeps < 0:
        raise ConfigError("rans.krylov_restart must be >= 1 and rans.krylov_sweeps >= 0")
    if not 0 <= cfg.rans.krylov_tolerance < 1 or cfg.rans.fd_epsilon <= 0:
        raise ConfigError("rans.krylov_tolerance must be in [0, 1) and rans.fd_epsilon > 0")
    if not 0 < cfg.rans.krylov_stall <= 1:
        raise ConfigError("rans.krylov_stall must be in (0, 1]")
    if cfg.rans.multigrid.levels < 0 or cfg.rans.multigrid.min_cells < 1:
        raise ConfigError("rans.multigrid: need levels >= 0 and min_cells >= 1")
    if not 0 < cfg.rans.relax_limit < 1:
        raise ConfigError("rans.relax_limit must be in (0, 1)")
    if cfg.rans.turbulence != "none" and not cfg.implicit:
        raise ConfigError("rans.turbulence needs solver.mode: rans or urans")
    dual = cfg.rans.dual_time
    choice(dual.scheme, ("bdf1", "bdf2"), "rans.dual_time.scheme")
    if not 0 < dual.tolerance < 1 or dual.absolute_tolerance < 0:
        raise ConfigError("rans.dual_time: need 0 < tolerance < 1 and absolute_tolerance >= 0")
    if dual.cfl_start <= 0:
        raise ConfigError("rans.dual_time.cfl_start must be > 0")
    if not 1 <= dual.min_subiterations <= dual.max_subiterations:
        raise ConfigError("rans.dual_time: need 1 <= min_subiterations <= max_subiterations")
    if cfg.solver.mode == "urans" and (cfg.run.dt is None or cfg.run.dt <= 0):
        raise ConfigError("solver.mode: urans needs a physical time step run.dt > 0")
    fc = cfg.rans.force_convergence
    if fc.criteria and cfg.solver.mode != "rans":
        raise ConfigError("rans.force_convergence needs solver.mode: rans (steady)")
    if fc.every < 1:
        raise ConfigError("rans.force_convergence.every must be >= 1")
    for i, c in enumerate(fc.criteria):
        choice(c.field, FORCE_COLUMNS, f"rans.force_convergence.criteria[{i}].field")
        if c.tolerance <= 0 or c.window < 1:
            raise ConfigError(f"rans.force_convergence.criteria[{i}]: need tolerance > 0 and window >= 1")
        if c.field.startswith("C") and cfg.flow.ref_area is None:
            raise ConfigError(f"rans.force_convergence.criteria[{i}]: coefficient {c.field} needs flow.ref_area")
    if cfg.implicit:
        mode = f"solver.mode: {cfg.solver.mode}"
        if cfg.sgs.model != "none":
            raise ConfigError(f"{mode} needs sgs.model: none")
        if cfg.wall_model.type != "none":
            raise ConfigError(f"{mode} needs wall_model.type: none (wall_modeled faces are no-slip walls)")
        if cfg.forcing.type == "constant_mass_flux":
            raise ConfigError(f"{mode} does not support forcing.type: constant_mass_flux")
    if cfg.flow.ref_area is not None and cfg.flow.ref_area <= 0:
        raise ConfigError("flow.ref_area must be positive")
    choice(cfg.flow.lift_axis, ("y", "z"), "flow.lift_axis")
    if len(cfg.flow.moment_center) != 3 or cfg.flow.moment_length <= 0:
        raise ConfigError("flow.moment_center needs 3 components and flow.moment_length must be positive")
    for f in cfg.output.fields or []:
        choice(f, VOLUME_FIELDS, "output.fields")
    for f in cfg.output.surface_fields:
        choice(f, SURFACE_FIELDS, "output.surface_fields")
    if cfg.run.stats_every < 1:
        raise ConfigError("run.stats_every must be >= 1")
    if cfg.run.restart_keep < 0:
        raise ConfigError("run.restart_keep must be >= 0")
    _validate_deform(cfg, choice)
    _validate_modes(cfg, choice)


def _validate_modes(cfg: CaseConfig, choice) -> None:
    labels = [m.label for m in cfg.modes]
    if len(set(labels)) != len(labels):
        raise ConfigError(f"modes: duplicate names {labels}; give them a name")
    for i, m in enumerate(cfg.modes):
        choice(m.type, ("plunge", "pitch", "beam"), f"modes[{i}].type")
        for key in ("direction", "axis", "center"):
            v = getattr(m, key)
            if v is not None and (len(v) != 3 or (key != "center" and not any(v))):
                raise ConfigError(f"modes[{i}].{key} needs 3 components (a nonzero vector)")
        if m.count < 1 or (m.type != "beam" and m.count != 1):
            raise ConfigError(f"modes[{i}].count must be >= 1 (beam modes only)")
        if m.type == "beam" and (cfg.deform is None or cfg.deform.axis.bdf is None):
            raise ConfigError(f"modes[{i}]: type beam needs deform.axis.bdf (the structural model)")
        if m.type == "beam" and (m.blocks is not None or m.frequency is not None or m.mass is not None):
            raise ConfigError(f"modes[{i}]: blocks, frequency and mass of beam modes come from deform and the beam")
        if (m.frequency is not None and m.frequency < 0) or (m.mass is not None and m.mass <= 0):
            raise ConfigError(f"modes[{i}]: need frequency >= 0 and mass > 0")
    _validate_overset(cfg, choice)
    if cfg.motion is not None:
        a = cfg.motion
        if cfg.solver.mode != "urans":
            raise ConfigError("motion needs solver.mode: urans")
        if not cfg.modes:
            raise ConfigError("motion needs modes")
        if a.reduced_frequency <= 0 or a.k_length <= 0 or a.ramp < 0:
            raise ConfigError("motion: need reduced_frequency, k_length > 0 and ramp >= 0")
        _validate_moving(cfg, "motion")
    if cfg.lfd is not None:
        a = cfg.lfd
        if cfg.solver.mode != "rans":
            raise ConfigError("lfd needs solver.mode: rans (it linearizes about the steady state)")
        if not cfg.modes:
            raise ConfigError("lfd needs modes")
        if not a.reduced_frequencies or min(a.reduced_frequencies) < 0 or a.k_length <= 0:
            raise ConfigError("lfd: need reduced_frequencies >= 0 (at least one) and k_length > 0")
        if a.restart < 1 or a.max_vectors < 1 or a.sweeps < 1 or not 0 < a.tolerance < 1 or a.cfl <= 0:
            raise ConfigError("lfd: need restart, max_vectors, sweeps >= 1, 0 < tolerance < 1 and cfl > 0")
        if a.grid_epsilon <= 0:
            raise ConfigError("lfd.grid_epsilon must be > 0")
        choice(a.preconditioner, ("lines", "multigrid"), "lfd.preconditioner")
        choice(a.difference, ("forward", "central"), "lfd.difference")
        if a.preconditioner == "multigrid" and cfg.rans.multigrid.levels < 1:
            raise ConfigError("lfd.preconditioner: multigrid needs rans.multigrid.levels >= 1")
        _validate_moving(cfg, "lfd")
    if cfg.flutter is not None:
        a = cfg.flutter
        if cfg.lfd is None:
            raise ConfigError("flutter needs an lfd block (the generalized aerodynamic forces)")
        damp = a.damping if isinstance(a.damping, list) else [a.damping]
        if a.velocity <= 0 or a.q_max <= 0 or a.points < 1 or min(damp, default=-1.0) < 0:
            raise ConfigError("flutter: need velocity, q_max > 0, points >= 1 and damping >= 0")
        if a.length is not None and a.length <= 0:
            raise ConfigError("flutter.length must be > 0")


def _validate_moving(cfg: CaseConfig, name: str) -> None:
    """Restrictions of the moving-grid terms (grid/motion.py)."""
    if cfg.numerics.flux != "roe_muscl":
        raise ConfigError(f"{name} needs numerics.flux: roe_muscl (keep_pe has no grid velocity)")
    if cfg.numerics.precision != "float64":
        raise ConfigError(f"{name} needs numerics.precision: float64")
    if cfg.rans.turbulence.startswith("sa-rc"):
        raise ConfigError(f"{name}: SA-RC has no unsteady or moving-grid term in DS/Dt; use sa or sa-qcr2000")


def _validate_deform(cfg: CaseConfig, choice) -> None:
    d = cfg.deform
    if cfg.aeroelastic is not None and (d is None or d.axis.bdf is None):
        raise ConfigError("aeroelastic needs deform.axis.bdf (the structural model)")
    if d is None:
        return
    choice(d.span_axis, ("x", "y", "z"), "deform.span_axis")
    choice(d.up_axis, ("x", "y", "z"), "deform.up_axis")
    if d.span_axis == d.up_axis:
        raise ConfigError("deform.span_axis and deform.up_axis must differ")
    if (d.axis.bdf is None) == (d.axis.points is None):
        raise ConfigError("deform.axis: give exactly one of bdf and points")
    if d.axis.scale <= 0:
        raise ConfigError("deform.axis.scale must be positive")
    if d.axis.points is not None and (len(d.axis.points) < 2 or any(len(p) != 3 for p in d.axis.points)):
        raise ConfigError("deform.axis.points: at least 2 points with 3 coordinates")
    if d.ramp < 0 or (d.semispan is not None and d.semispan <= 0):
        raise ConfigError("deform.ramp must be >= 0 and deform.semispan > 0")
    if d.idw.a <= 0 or d.idw.b <= 0 or d.idw.alpha <= 0 or d.idw.farfield_stride < 1:
        raise ConfigError("deform.idw: need a, b, alpha > 0 and farfield_stride >= 1")
    t = d.tables
    if t is not None:
        n = len(t.eta)
        if n < 2 or len(t.w) != n or len(t.theta) != n or (t.v is not None and len(t.v) != n):
            raise ConfigError("deform.tables: eta, w, theta (and v) need the same length >= 2")
        if any(b <= a for a, b in zip(t.eta, t.eta[1:])):
            raise ConfigError("deform.tables.eta must be increasing")
        if cfg.aeroelastic is not None:
            raise ConfigError("deform.tables (prescribed deflection) and aeroelastic exclude each other")
    a = cfg.aeroelastic
    if a is not None:
        if cfg.solver.mode != "rans":
            raise ConfigError("aeroelastic needs solver.mode: rans")
        choice(a.shear, ("none", "bdf"), "aeroelastic.shear")
        choice(a.relaxation, ("aitken", "fixed"), "aeroelastic.relaxation")
        if a.q_inf <= 0 or a.coupling_iterations < 1 or a.inner_iterations < 1 or (
                a.initial_iterations is not None and a.initial_iterations < 1):
            raise ConfigError("aeroelastic: need q_inf > 0 and coupling_iterations, inner_iterations, "
                              "initial_iterations >= 1")
        if not 0 < a.omega <= 1 or a.tolerance <= 0 or a.cl_tolerance <= 0 or a.cl_slope <= 0 or a.max_angle_step <= 0:
            raise ConfigError("aeroelastic: need 0 < omega <= 1 and positive tolerance, cl_tolerance, cl_slope, max_angle_step")
        if a.cl_target is not None and cfg.flow.ref_area is None:
            raise ConfigError("aeroelastic.cl_target needs flow.ref_area")
    if cfg.grid.extrude is not None and cfg.grid.extrude.nk < 2:
        raise ConfigError("grid.extrude.nk must be >= 2")


def load_config(path: str | Path) -> CaseConfig:
    path = Path(path)
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    return config_from_dict(data, case_dir=path.resolve().parent)


def config_from_dict(data: dict, case_dir: Path | None = None) -> CaseConfig:
    if "case_dir" in data:
        raise ConfigError("'case_dir' is reserved")
    cfg = _from_dict(CaseConfig, data, "")
    if case_dir is not None:
        cfg.case_dir = Path(case_dir)
    _validate(cfg)
    return cfg
