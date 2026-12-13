# NASA Ames DPW-8 CRM jig wing-body, OVERFLOW overset grid system (L1)

This is the NASA Ames OVERFLOW grid system for the DPW-8 CRM wing-body in its jig shape, level L1.
It is the first test case for the overset grids of stage R10 ([docs/plan_rans.md](../../../docs/plan_rans.md)).
`L1.tar` extracts to `L1/`.

| File | In git | Size |
|---|---|---|
| `L1/grid.in` | no (git-ignored) | 232 MB |
| `L1/XINTOUT` | no | 55 MB |
| `L1/xrays.in` | no | 140 KB |
| `L1/run.0.inp` | yes | 20 KB |
| `L1/fomoco_wmc.i` | yes | 7 KB |

No format description came with the files. The layouts below were decoded from the files
themselves (checked by `tests/test_overflow.py`), and they are read by
[src/wmles_wrap/io/overflow.py](../../../src/wmles_wrap/io/overflow.py).

## Conventions

- Every binary file is a **Fortran sequential unformatted, little-endian** file, with a 4-byte
  record length before and after each record.
- OVERFLOW indices J, K, L are our i, j, k. They are 1-based in the files.
- A negative index −n counts back from the last node: −1 is the last node, −2 the one before it.
- `IBDIR` = ±1, ±2, ±3 is the J, K or L direction normal to a boundary. A positive sign points
  into the domain, so +3 is our `kmin` face and −3 is `kmax`.
- Units are inches.
  - x is streamwise, y spanwise (half model with y ≥ 0; y = 0 is the symmetry plane) and z up.
  - The angle of attack therefore enters as `flow.beta`, as in `../DPW7_l1.yaml`.
- c_ref = 275.8 in, S_ref/2 = 297360 in², moment center (1325.89, 0, 177.96).

## `grid.in`: near-body grids

A multi-grid Plot3D "whole" file:

```
[ngrid]                                  int32           (67)
[J K L for each grid]                    int32 × 3·ngrid
for each grid:
  [x(J,K,L), y(...), z(...), IBLANK(...)]   float64 × 3·N, int32 × N   (28 bytes per point, J fastest)
```

- There are 67 grids with 8.30 M points (7.84 M cells). Every grid has L = 62 points normal to
  the wall.
- The wall is at L = 1, with a first spacing of about 5e-4 in. The outer boundary is 60–100 in
  from the wall.
- These are **near-body grids only**. OVERFLOW generates the off-body Cartesian grids at run time
  (see `$GBRICK` below), so they are in none of the files.
- All grids are right-handed. No block has closed seams: every J and K boundary is an overset
  boundary.
- The IBLANK holds surface-overlap information. It is not a volume connectivity:
  - 0 marks hole columns: every L at a (J, K) where the surface is hidden by another component.
  - −n at L = 1 marks a fringe column, with surface grid n as its donor.
  - 1 is field.
- `wmles_wrap.io.plot3d.read_plot3d` reads the file (the IBLANK is discarded).

## `run.0.inp`: OVERFLOW-D namelists

The input is a list of `$NAME key = value, ... $END` groups.

**Global groups**
- `$FLOINP`: FSMACH = 0.85, ALPHA = 0, REY = 18129.08 per inch (Re = 5.0 M on c_ref), and
  TINF = 508 °R (282.2 K).
- `$OMIGLB` IRUN = 2, LFRINGE = 2: two fringe layers.
- `$DCFGLB` DQUAL = 0.5, MORFAN = 1: donor quality threshold and overlap minimization of the
  built-in domain connectivity (DCF).
- `$GBRICK` OBGRIDS = .T., DS = 8.14387, DFAR = 120000, I_YMIN = 1, P_YMIN = 0: off-body
  Cartesian bricks.
  - The level-1 spacing is DS.
  - The spacing doubles from level to level out to DFAR.
  - The y-min boundary of the off-body grids is a symmetry plane at y = 0.
- `$XRINFO` IDXRAY = 1, IGXBEG = IGXEND = −1, XDELTA = 33: X-ray 1 (`xrays.in`) cuts holes in the
  off-body grids (−1), grown by a 33 in offset.

**Per-grid groups**
- Each `$GRDNAM NAME = 'G-n'` is followed by the namelists of that grid.
- 67 groups belong to the `grid.in` grids, in order. A 68th group, `'Off-Body'`, is the
  off-body system.
- `$BCINP` lists IBTYP, IBDIR, JBCS, JBCE, KBCS, KBCE, LBCS, LBCE. Each list has one entry per
  BC.
  - **IBTYP 5** (viscous adiabatic wall) is at L = 1 on all 67 grids.
  - **IBTYP 1** is at K = 1 (IBDIR 2) on grids 29, 31–37 and 49–61. These faces lie exactly on
    y = 0, so this is the symmetry plane (our `slip`).
  - All other faces are overset boundaries.
- `read_overflow_inp` turns each BC into a patch labelled `ibtyp<n>`. The patches are selected
  with `grid.overflow` and `boundaries[].patches`.

## `XINTOUT`: Pegasus-5 interpolation file

The file has four records per grid:

```
[IBPNTS, IIPNTS, IIEPTR, IISPTR]                      int32 × 4
[JI, KI, LI (int32 × IIPNTS each), DX, DY, DZ (float64 × IIPNTS each)]   donor stencils of this grid
[JB, KB, LB, IBC]                                     int32 × IBPNTS each, one array after the other
[IBLANK(J,K,L)]                                       int32 × N (1 field, 0 hole or fringe)
```

- There are 1.34 M fringe points.
- **IIPNTS = 0 for every grid and IBC = 0: the file holds no donors.** The donors to and from
  the run-time off-body grids could not be written.
- The holes are whole (J, K) columns. The fringes are the columns next to them plus every non-hole
  point at L = 61, 62 (LFRINGE = 2, receiving from the off-body grids).
- Here the file is only a reference for our own hole cutting and fringe selection. All
  connectivity is recomputed cell-centered, because OVERFLOW is node-centered.

## `xrays.in`: DCF X-ray hole-cutting file

```
[nxray]                                                int32          (1)
per X-ray:
  [ni, nj, id]                                         int32 × 3      (166, 78, 1)
  [xmin, xmax, ymin, ymax, zmin, zmax]                 float64 × 6    (92.5..2562.9, 0..1159.9, 91.0..343.2)
  [npierce]                                            int32          (4490)
  [first(ni·nj), last(ni·nj)]                          int32, 1-based inclusive, i fastest; empty ray: last = first − 1
  [z(npierce)]                                         float64: (entry, exit) pairs along each ray
```

- The rays run along z on an x–y lattice with about 15 in spacing.
- A point is inside the body if its z lies between an entry and an exit of the nearest ray,
  after growing the body by XDELTA.

## `fomoco_wmc.i`: MIXSUR / FOMOCO force-integration input

Each line holds numbers first and comments after them:

1. FSMACH, ALPHA, BETA, REY, GAMINF, TINF.
2. NREF, INTPR, OUTUNITS, RHOINF, AINF, GRLEN.
3. NREF lines of REFL, REFA, XMC, YMC, ZMC.
4. NSURF.
5. For each surface:
   - a line with NSUB and IREF, plus `(name)` as a comment;
   - NSUB subset lines with NG, IBDIR, JS, JE, KS, KE, LS, LE;
   - NPRI;
   - NPRI priority pairs (i, j): subset i is kept where i and j overlap.
6. NCOMP.
7. For each component:
   - its name;
   - NIS and IREF;
   - the surface numbers.

This file has two surfaces and three components:
- Surfaces: Fuselage (49 subsets, 27 priority pairs) and Right_Wing (22 subsets, 14 pairs).
- Components: Total, Fuselage and Right_Wing.

The wing grids are 1–5, 13, 14, 16–19, 21–24, 46 and parts of 15, 20, 25, 44, 45 and 67. The
fuselage is grids 6–12, 26–43 and 47–66, with the other parts of 15, 20, 25 and 45.

## Status

- Read: the coordinates, BC patches and parameters (stage O0).
- Next stages in [docs/plan_rans.md](../../../docs/plan_rans.md) R10:
  - hole cutting and the donor search (O1);
  - solver integration (O2);
  - 2D verification (O3);
  - off-body bricks (O4);
  - forces on overlapping walls (O5);
  - this case on the GPU node (O6).
