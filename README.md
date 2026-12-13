# WMLES Wrap

Compressible flow solver for structured multiblock grids (cell-centered finite volume) in Python + NVIDIA Warp. One process drives all GPUs of a node; it also runs on the CPU.

| Mode | What it does | Status |
|---|---|---|
| `les` | Explicit LES and wall-modeled LES | Numerics and SGS verified; wall-model validation in progress |
| `rans` | Implicit steady RANS with Spalart-Allmaras (RC, QCR2000), static aeroelastic, linearized frequency domain | Verified on the NASA TMR cases; aeroelastic part in progress |
| `urans` | Dual time stepping, moving grids | Verified; buffet runs open |

## Quick start

```bash
conda activate pyvista
export PYTHONPATH=src
python -m pytest -q                                              # all tests, a few minutes
python cases/channel_retau180/make_grid.py                       # writes the grid of a small channel case
python -m wmles_wrap info cases/channel_retau180/case.yaml       # sets it up and prints a summary
```

`python -m wmles_wrap run <case.yaml>` runs a case. The channel case as it stands is a long GPU run (300 000 steps); the [quick start](docs/user/quickstart.rst) has versions that finish in seconds on a laptop.

## Documentation

```bash
pip install sphinx pydata-sphinx-theme sphinxcontrib-bibtex markdown-it-py
python docs/serve.py            # http://127.0.0.1:8000, rebuilds when something changes
```

- [User manual](docs/user/index.rst): setting up and running cases, every configuration key
- [Theory manual](docs/theory/index.rst): equations, discretization, models
- [Developer guide](docs/developer/index.rst): architecture, conventions, how to extend the code
- [Verification and validation](docs/verification/index.rst): tests, results and the findings that shaped the code

Roadmaps: [docs/plan.md](docs/plan.md) (LES) and [docs/plan_rans.md](docs/plan_rans.md) (RANS).
