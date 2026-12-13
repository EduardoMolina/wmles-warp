"""The manuals (docs/) stay in step with the code: references resolve, examples load, quoted constants
equal those of the code, and the build has no warnings."""

import ast
import copy
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from wmles_wrap.config import config_from_dict

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAGES = sorted(p for p in DOCS.rglob("*.rst") if "_build" not in p.parts)


@pytest.fixture(scope="module")
def live():
    pytest.importorskip("sphinx")
    pytest.importorskip("markdown_it")
    sys.path.insert(0, str(DOCS / "_ext"))
    try:
        import live as module
    finally:
        sys.path.pop(0)
    return module


def yaml_blocks():
    """(page, n, text) of every YAML example of the manuals."""
    out = []
    for p in PAGES:
        lines = p.read_text(encoding="utf-8").splitlines()
        n = 0
        for i, line in enumerate(lines):
            m = re.match(r"(\s*)\.\. code-block:: yaml\s*$", line)
            if not m:
                continue
            indent = len(m[1]) + 3
            body = []
            for text in lines[i + 1:]:
                if text.strip() and len(text) - len(text.lstrip()) < indent:
                    break
                body.append(text[indent:])
            n += 1
            out.append(pytest.param("\n".join(body), id=f"{p.relative_to(DOCS).as_posix()}-{n}"))
    return out


def merge(base, extra):
    out = copy.deepcopy(base)
    for k, v in extra.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


@pytest.mark.parametrize("text", yaml_blocks())
def test_yaml_examples_are_valid_cases(text):
    """Every YAML example loads with the solver's reader on top of a minimal case (keys, types, choices and the
    rules between keys)."""
    base = {"grid": {"file": "g.p3d"}, "flow": {"mach": 0.5, "reynolds": 1.0e6, "temperature": 300.0}}
    config_from_dict(merge(base, yaml.safe_load(text)))


def test_configuration_reference_is_complete(live):
    """Every key has a comment in config.py, which is its description in the manual."""
    assert [f"{b.path}.{r[0]}" for b in live.config_blocks() for r in b.rows if not r[3] and r[5] is None] == []


def test_allowed_values_come_from_the_validation(live):
    allowed = live.allowed_values()
    assert allowed["solver.mode"] == ("les", "rans", "urans")
    assert "inflow_total" in allowed["boundaries.type"]
    assert set(allowed) <= live.config_keys()


def test_constants_quoted_in_the_theory():
    """Numbers written into the formulas equal the defaults and constants of the code."""
    from wmles_wrap import config as c
    from wmles_wrap.numerics import integrator, sa

    text = {p.stem: p.read_text(encoding="utf-8") for p in (DOCS / "theory").glob("*.rst")}
    wm = c.WallModelCfg()
    assert rf"\kappa = {wm.kappa:g},\ A^+ = {wm.a_plus:g}" in text["wall_models"]
    for model, sym in (("vreman", "c"), ("wale", "C_w"), ("smagorinsky", "C_s")):
        assert f"{sym} = {c.SGS_DEFAULT_C[model]:g}" in text["viscous_sgs"]
    idw = c.IdwCfg()
    assert f"a = {idw.a:g}`" in text["structures"] and f"b = {idw.b:g}`" in text["structures"]
    assert rf"\alpha = {idw.alpha:g}`" in text["structures"]
    assert r"\nut_\infty = 3\nu_\infty" in text["boundary_conditions"] and c.RansCfg().nut_inf_ratio == 3.0
    assert "C_{cr1} = 0.3" in text["spalart_allmaras"] and "0.3" in (ROOT / "src/wmles_wrap/numerics/sa.py").read_text()
    assert integrator.SSPRK3 == ((0.0, 1.0, 0.0), (0.75, 0.25, 1.0), (1 / 3, 2 / 3, 0.5))
    assert sa.KAPPA == wm.kappa


def test_constants_are_read_without_importing(live):
    from wmles_wrap.numerics import sa

    values = live.module_constants(ROOT / "src/wmles_wrap/numerics/sa.py")
    assert {"CB1", "SIGMA", "CB2", "KAPPA", "CW1", "CV1", "CT3", "CN1", "CR2"} <= values.keys()
    for k, v in values.items():
        assert v == getattr(sa, k)


def test_catalogues_have_descriptions(live):
    """Every test file, verification script and case explains itself; the manuals show those texts."""
    assert [p.name for p in live.test_files() if not ast.get_docstring(live.parse(p))] == []
    assert [p.name for p in live.scripts() if not live.script_doc(p)] == []


def test_command_line_arguments_have_help():
    import argparse

    from wmles_wrap.cli import build_parser

    subs = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    assert [(n, a.dest) for n, p in subs.choices.items() for a in p._actions if not a.help] == []


def test_charts_are_drawn_from_the_results(live):
    sys.path.insert(0, str(DOCS / "_ext"))
    import charts

    for name in charts.CHARTS:
        html, files = charts.render(name, ROOT)
        assert html.count("<svg") == 1 and "nan" not in html and all(f.exists() for f in files)


def test_build_without_warnings(tmp_path):
    """Broken links, files, symbols, configuration keys, commits, citations and equations are warnings."""
    for name in ("sphinx", "pydata_sphinx_theme", "sphinxcontrib.bibtex", "markdown_it"):
        pytest.importorskip(name)
    r = subprocess.run([sys.executable, "-m", "sphinx", "-q", "-W", "--keep-going", "-E", "-b", "html", "-d",
                        str(tmp_path / "doctrees"), str(DOCS), str(tmp_path / "html")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
