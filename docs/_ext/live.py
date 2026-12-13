"""Sphinx extension that keeps the manuals in step with the repository.

Everything here reads the source tree at build time, so the pages change when the code does:

roles
    ``:src:`numerics/sa.py:sa_kernels```   link to a file (and symbol); a missing file or symbol is a warning
    ``:cfg:`rans.cfl_max```                link to a key of the configuration reference; unknown keys are a warning
    ``:commit:`7e24c0a```                  link to a commit; an unknown one is a warning
directives
    ``live-config``       configuration reference from the dataclasses and checks of config.py
    ``live-cli``          command line reference from cli.build_parser()
    ``live-constants``    module-level numeric constants of a source file
    ``live-modules``      module map from the module docstrings
    ``live-tests``        test catalogue (all files, or the ones given), with the last recorded run
    ``live-scripts``      verification scripts from their docstrings
    ``live-cases``        case files from their header comments
    ``live-markdown``     a Markdown file of the repository (or one section of it) as documentation
    ``live-chart``        a chart drawn from the result files (charts.py)

Only config.py and cli.py are imported; everything else is read with ``ast``, so a build needs no
Warp and compiles no kernels. tests/test_docs.py builds the manuals with warnings as errors.
"""

import argparse
import ast
import dataclasses
import functools
import re
import subprocess
import sys
import typing
import xml.etree.ElementTree as ET
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import Directive, directives
from docutils.statemachine import StringList
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective

logger = logging.getLogger(__name__)

DOCS = Path(__file__).resolve().parents[1]
ROOT = DOCS.parent
PACKAGE = ROOT / "src" / "wmles_wrap"
JUNIT = DOCS / "_build" / "junit.xml"  # written by `python docs/serve.py --tests`
GITHUB = "https://github.com/EduardoMolina/wmles-warp"
# Markdown files that are pages of the manuals: links to them stay inside the documentation
MARKDOWN_PAGES = {
    "verification/README.md": "verification/results",
    "docs/plan.md": "developer/roadmap_les",
    "docs/plan_rans.md": "developer/roadmap_rans",
}

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


# ---- repository access -------------------------------------------------------------------

def repo_file(path: str) -> Path | None:
    """A file or folder given relative to the repository or to src/wmles_wrap."""
    for base in (PACKAGE, ROOT):
        p = base / path
        if p.exists():
            return p
    return None


@functools.lru_cache(maxsize=1)
def git_commit() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        return r.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "main"


def url_of(path: Path, line: int | None = None) -> str:
    kind = "tree" if path.is_dir() else "blob"
    url = f"{GITHUB}/{kind}/{git_commit()}/{path.relative_to(ROOT)}"
    return f"{url}#L{line}" if line else url


def parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def symbol_line(tree: ast.AST, name: str) -> int | None:
    """Line of a function, class or assigned name; nested ones (kernels in factories) too.
    ``Class.member`` looks inside the class."""
    head, _, rest = name.partition(".")
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == head:
            if not rest:
                return node.lineno
            line = symbol_line(ast.Module(body=node.body, type_ignores=[]), rest)
            if line:
                return line
        elif not rest and isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
            if head in names:
                return node.lineno
    return None


# ---- roles ---------------------------------------------------------------------------------

def src_role(name, rawtext, text, lineno, inliner, options=None, content=None):
    path, _, symbol = text.partition(":")
    p = repo_file(path)
    line = None
    if p is None:
        msg = inliner.reporter.warning(f"src role: no file {path!r} in the repository", line=lineno)
        return [inliner.problematic(rawtext, rawtext, msg)], [msg]
    if symbol:
        line = symbol_line(parse(p), symbol)
        if line is None:
            msg = inliner.reporter.warning(f"src role: no symbol {symbol!r} in {path}", line=lineno)
            return [inliner.problematic(rawtext, rawtext, msg)], [msg]
    label = f"{symbol} ({path})" if symbol else path
    ref = nodes.reference("", "", nodes.literal(label, label), refuri=url_of(p, line), classes=["src-link"])
    return [ref], []


def cfg_role(name, rawtext, text, lineno, inliner, options=None, content=None):
    from sphinx.addnodes import pending_xref

    key, _, value = text.partition(":")
    key = key.strip()
    if normalize_key(key) not in config_keys():
        msg = inliner.reporter.warning(f"cfg role: {key!r} is not a configuration key", line=lineno)
        return [inliner.problematic(rawtext, rawtext, msg)], [msg]
    label = text
    ref = pending_xref("", nodes.literal(label, label), refdomain="std", reftype="ref", reftarget=cfg_label(key),
                       refexplicit=True, refwarn=True, refdoc=inliner.document.settings.env.docname)
    return [ref], []


def commit_role(name, rawtext, text, lineno, inliner, options=None, content=None):
    r = subprocess.run(["git", "cat-file", "-e", f"{text}^{{commit}}"], cwd=ROOT, capture_output=True)
    if r.returncode and (ROOT / ".git").exists():
        msg = inliner.reporter.warning(f"commit role: no commit {text!r}", line=lineno)
        return [inliner.problematic(rawtext, rawtext, msg)], [msg]
    return [nodes.reference("", "", nodes.literal(text, text), refuri=f"{GITHUB}/commit/{text}", classes=["src-link"])], []


# ---- configuration ---------------------------------------------------------------------------

def normalize_key(key: str) -> str:
    return key.replace("[]", "")


def cfg_label(key: str) -> str:
    return "cfg-" + re.sub(r"[^a-z0-9]+", "-", normalize_key(key).lower()).strip("-")


def field_comments(cls_node: ast.ClassDef, lines: list[str]) -> dict[str, str]:
    """Comment lines directly above a field plus its inline comment."""
    out = {}
    for node in cls_node.body:
        if not (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)):
            continue
        above = []
        i = node.lineno - 2
        while i >= 0 and lines[i].strip().startswith("#"):
            above.insert(0, lines[i].strip().lstrip("#").strip())
            i -= 1
        tail = lines[node.end_lineno - 1][node.end_col_offset:].strip()
        text = " ".join(above)
        if tail.startswith("#"):
            inline = tail.lstrip("#").strip()
            text = f"{text}. {inline}" if text and not text.endswith((".", ":", ";")) else f"{text} {inline}".strip()
        out[node.target.id] = text
    return out


def type_name(tp) -> str:
    args = [a for a in typing.get_args(tp) if a is not type(None)]
    origin = typing.get_origin(tp)
    if origin is list:
        return f"list of {type_name(args[0])}"
    if origin is dict:
        return "mapping"
    if args:
        return " or ".join(type_name(a) for a in args)
    return {"str": "string", "int": "integer", "float": "number", "bool": "boolean"}.get(
        getattr(tp, "__name__", ""), getattr(tp, "__name__", str(tp)))


def sub_dataclass(tp):
    for a in (tp, *typing.get_args(tp)):
        if dataclasses.is_dataclass(a):
            return a
        for b in typing.get_args(a):
            if dataclasses.is_dataclass(b):
                return b
    return None


@functools.lru_cache(maxsize=1)
def allowed_values() -> dict[str, tuple]:
    """Choices checked by config._validate*: the calls choice(value, allowed, "key")."""
    from wmles_wrap import config

    tree = parse(PACKAGE / "config.py")
    names = dict(vars(config))
    out = {}
    for fn in tree.body:
        if not (isinstance(fn, ast.FunctionDef) and fn.name.startswith("_validate")):
            continue
        scope = dict(names)
        for node in ast.walk(fn):  # constants assigned inside the function (bc_types)
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Tuple) and isinstance(node.targets[0], ast.Name):
                try:
                    scope[node.targets[0].id] = ast.literal_eval(node.value)
                except ValueError:
                    pass
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "choice" and len(node.args) == 3:
                label = node.args[2]
                if isinstance(label, ast.JoinedStr):
                    key = "".join(v.value if isinstance(v, ast.Constant) else "" for v in label.values)
                elif isinstance(label, ast.Constant):
                    key = label.value
                else:
                    continue
                out[normalize_key(key)] = tuple(eval(compile(ast.Expression(node.args[1]), "config", "eval"), scope))
    return out


@dataclasses.dataclass
class ConfigBlock:
    path: str  # "" for the top level, "rans.multigrid", "boundaries[]"
    cls: type
    optional: bool
    rows: list  # (key, type, default, description, allowed, sub path or None)


@functools.lru_cache(maxsize=1)
def config_blocks() -> tuple:
    from wmles_wrap import config

    tree = parse(PACKAGE / "config.py")
    lines = (PACKAGE / "config.py").read_text(encoding="utf-8").splitlines()
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    blocks = []

    def visit(cls, path, optional):
        comments = field_comments(classes[cls.__name__], lines)
        hints = typing.get_type_hints(cls)
        rows, subs = [], []
        for f in dataclasses.fields(cls):
            if not path and f.name == "case_dir":
                continue  # set by the loader, reserved
            tp = hints[f.name]
            sub = sub_dataclass(tp)
            is_list = typing.get_origin(tp) is list
            key = f"{path}.{f.name}" if path else f.name
            if f.default is not dataclasses.MISSING:
                default = f.default
            elif f.default_factory is not dataclasses.MISSING:
                default = None if sub and not is_list else f.default_factory()
            else:
                default = dataclasses.MISSING
            is_opt = type(None) in typing.get_args(tp)
            subpath = None
            if sub:
                subpath = key + ("[]" if is_list else "")
                subs.append((sub, subpath, is_opt or is_list))
            rows.append((f.name, "block" + (" list" if is_list else "") if sub else type_name(tp), default,
                         comments.get(f.name, ""), allowed_values().get(normalize_key(key)), subpath))
        blocks.append(ConfigBlock(path, cls, optional, rows))
        for s in subs:
            visit(*s)

    visit(config.CaseConfig, "", False)
    return tuple(blocks)


@functools.lru_cache(maxsize=1)
def config_keys() -> frozenset:
    keys = set()
    for b in config_blocks():
        if b.path:
            keys.add(normalize_key(b.path))
        keys.update(normalize_key(f"{b.path}.{r[0]}" if b.path else r[0]) for r in b.rows)
    return frozenset(keys)


def format_default(value) -> str:
    if value is dataclasses.MISSING:
        return "required"
    if value is None:
        return "–"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


# ---- directive helpers ------------------------------------------------------------------------

class LiveDirective(SphinxDirective):
    """Base: marks the page as live, so every build regenerates it."""

    def run(self):
        live = getattr(self.env, "live_docs", None)
        if live is None:
            live = self.env.live_docs = set()
        live.add(self.env.docname)
        return self.build()

    def depends(self, *paths):
        for p in paths:
            self.env.note_dependency(str(p))

    def rst(self, text: str) -> list[nodes.Node]:
        node = nodes.container()
        self.state.nested_parse(StringList(text.splitlines(), source="live"), self.content_offset, node)
        return node.children

    def table(self, header, rows, widths, classes=()):
        """rows of cells; a cell is a string (plain text) or a list of nodes."""
        table = nodes.table(classes=["live-table", *classes])
        group = nodes.tgroup(cols=len(header))
        table += group
        for w in widths:
            group += nodes.colspec(colwidth=w)
        head = nodes.thead()
        group += head
        head += self._row(header)
        body = nodes.tbody()
        group += body
        for r in rows:
            body += self._row(r)
        return table

    @staticmethod
    def _row(cells):
        row = nodes.row()
        for c in cells:
            entry = nodes.entry()
            entry += nodes.paragraph("", c) if isinstance(c, str) else c
            row += entry
        return row

    def section(self, title: str, ident: str | None = None):
        sec = nodes.section(classes=["live-section"])
        sec += nodes.title(title, title)
        if ident:
            sec["ids"].append(ident)
            sec["names"].append(ident)
            std = self.env.get_domain("std")
            std.labels[ident] = (self.env.docname, ident, title)
            std.anonlabels[ident] = (self.env.docname, ident)
        else:
            sec["names"].append(nodes.fully_normalize_name(title))
            self.state.document.note_implicit_target(sec, sec)
        return sec


def sentence(text: str, names=()) -> str:
    """Capitalized, unless the text starts with a value, a key or a symbol."""
    first = text.split()[0]
    if first in names or not re.fullmatch(r"[a-z][a-z-]+,?", first) or text.split()[1:2] in (["|"], ["="]) \
            or re.match(r"[\w ,]+(:|\|| \()", text) and first.rstrip(",") in config_words():
        return text
    return text[0].upper() + text[1:]


@functools.lru_cache(maxsize=1)
def config_words() -> frozenset:
    """Allowed values and key names: written as they are."""
    return frozenset(str(v) for vals in allowed_values().values() for v in vals) | {r[0] for b in config_blocks() for r in b.rows}


def literal(text: str) -> nodes.paragraph:
    p = nodes.paragraph()
    p += nodes.literal(text, text)
    return p


def inline(text: str) -> list[nodes.Node]:
    """Plain text with ``code`` spans."""
    out = []
    for i, part in enumerate(re.split(r"``(.+?)``", text)):
        if part:
            out.append(nodes.literal(part, part) if i % 2 else nodes.Text(part))
    return out


def para(text: str) -> nodes.paragraph:
    p = nodes.paragraph()
    p += inline(text)
    return p


def link_paragraph(label: str, path: Path, line: int | None = None) -> nodes.paragraph:
    p = nodes.paragraph()
    p += nodes.reference("", "", nodes.literal(label, label), refuri=url_of(path, line), classes=["src-link"])
    return p


def first_paragraph(doc: str | None) -> str:
    return " ".join((doc or "").strip().split("\n\n")[0].split())


# ---- directives ---------------------------------------------------------------------------------

class LiveConfig(LiveDirective):
    def build(self):
        self.depends(PACKAGE / "config.py")
        out = []
        for b in config_blocks():
            title = f"{b.path}" if b.path else "Top level"
            sec = self.section(title, cfg_label(b.path) if b.path else "cfg-top-level")
            doc = b.cls.__doc__ or ""
            if doc and not doc.startswith(b.cls.__name__ + "("):
                sec += para(" ".join(doc.split()))
            if b.path:
                tree_line = symbol_line(parse(PACKAGE / "config.py"), b.cls.__name__)
                note = nodes.paragraph(classes=["live-origin"])
                note += nodes.Text(("List of blocks. " if b.path.endswith("[]") else "Optional block. " if b.optional else "")
                                   + "Defined by ")
                note += nodes.reference("", "", nodes.literal("", b.cls.__name__),
                                        refuri=url_of(PACKAGE / "config.py", tree_line))
                note += nodes.Text(".")
                sec += note
            rows = []
            for key, tp, default, text, allowed, sub in b.rows:
                kp = literal(key)
                full = f"{b.path}.{key}" if b.path else key
                if sub is None:
                    label = cfg_label(full)
                    kp["ids"].append(label)
                    std = self.env.get_domain("std")
                    std.labels[label] = (self.env.docname, label, full)
                    std.anonlabels[label] = (self.env.docname, label)
                cell = []
                if sub is not None:
                    p = nodes.paragraph()
                    p += nodes.Text("See ")
                    p += nodes.reference("", "", nodes.literal(sub, sub), refid=cfg_label(sub), internal=True)
                    p += nodes.Text(".")
                    cell.append(p)
                if text:
                    cell.append(para(sentence(text, allowed or ())))
                if allowed:
                    p = nodes.paragraph(classes=["allowed"])
                    p += nodes.Text("Allowed: ")
                    for i, a in enumerate(allowed):
                        if i:
                            p += nodes.Text(", ")
                        p += nodes.literal(a, a)
                    cell.append(p)
                d = "–" if sub is not None and default is not dataclasses.MISSING else format_default(default)
                rows.append([kp, tp, literal(d) if d not in ("–", "required") else d, cell or [nodes.paragraph("", "")]])
            sec += self.table(["Key", "Type", "Default", "Meaning"], rows, [20, 14, 14, 52], ["config-table"])
            out.append(sec)
        return out


class LiveCli(LiveDirective):
    def build(self):
        from wmles_wrap.cli import build_parser

        self.depends(PACKAGE / "cli.py")
        parser = build_parser()
        sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
        helps = {a.dest: a.help or "" for a in sub._choices_actions}
        out = []
        for name, p in sub.choices.items():
            sec = self.section(name, f"cli-{name}")
            sec += para(helps[name][0].upper() + helps[name][1:] + ".")
            usage = " ".join(p.format_usage().replace("usage: ", "").split()).replace("wmles_wrap", "python -m wmles_wrap", 1)
            block = nodes.literal_block(usage, usage, language="bash")
            sec += block
            rows = []
            for a in p._actions:
                if isinstance(a, argparse._HelpAction):
                    continue
                label = ", ".join(a.option_strings) or a.dest
                d = "required" if a.required else "–" if a.default in (None, False) else str(a.default)
                desc = a.help or ""
                if a.choices:
                    desc += f" (one of {', '.join(a.choices)})" if not desc else ""
                rows.append([literal(label), d, para(desc) if desc else nodes.paragraph("", "")])
            sec += self.table(["Argument", "Default", "Meaning"], rows, [25, 15, 60])
            out.append(sec)
        return out


class LiveConstants(LiveDirective):
    required_arguments = 1

    def build(self):
        p = repo_file(self.arguments[0])
        if p is None:
            raise self.error(f"live-constants: no file {self.arguments[0]}")
        self.depends(p)
        rows = [[literal(k), f"{v:.10g}"] for k, v in module_constants(p).items()]
        return [self.table(["Constant", "Value in the code"], rows, [40, 60], ["constants-table"])]


def module_constants(path: Path) -> dict[str, float]:
    """Module-level numeric assignments, evaluated in order (no import of the module)."""
    scope: dict = {}
    for node in parse(path).body:
        if isinstance(node, ast.Assign):
            names = {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)}
            if names <= set(scope) and not any(isinstance(n, ast.Call) for n in ast.walk(node.value)):
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), {}, scope)
    return {k: float(v) for k, v in scope.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


class LiveModules(LiveDirective):
    def build(self):
        files = sorted(p for p in PACKAGE.rglob("*.py"))
        self.depends(*files)
        groups: dict[str, list] = {}
        for p in files:
            rel = p.relative_to(PACKAGE)
            text = p.read_text(encoding="utf-8")
            if not text.strip() or p.name == "__init__.py":
                continue
            doc = first_paragraph(ast.get_docstring(parse(p)))
            groups.setdefault(rel.parent.as_posix(), []).append((p, rel, doc, len(text.splitlines())))
        out = []
        for g, items in sorted(groups.items()):
            sec = self.section("wmles_wrap" if g == "." else f"wmles_wrap/{g}")
            sec += self.table(["Module", "Lines", "Purpose"],
                              [[link_paragraph(rel.name, p), str(n), para(doc or "Entry point.")] for p, rel, doc, n in items],
                              [22, 8, 70])
            out.append(sec)
        return out


def humanize(name: str) -> str:
    text = re.sub(r"^test_", "", name).replace("_", " ")
    return text[:1].upper() + text[1:]


def read_tests(path: Path) -> tuple[str, list[tuple[str, int, str, int | None]]]:
    """Docstring of a test file and its tests: name, line, purpose, parametrized cases (None: one)."""
    tree = parse(path)
    tests = []
    for node in tree.body:
        items = [node] if isinstance(node, ast.FunctionDef) else node.body if isinstance(node, ast.ClassDef) else []
        for fn in items:
            if isinstance(fn, ast.FunctionDef) and fn.name.startswith("test"):
                cases = None
                for dec in fn.decorator_list:
                    if isinstance(dec, ast.Call) and ast.unparse(dec.func).endswith("parametrize") and len(dec.args) > 1 \
                            and isinstance(dec.args[1], (ast.List, ast.Tuple)):
                        cases = (cases or 1) * len(dec.args[1].elts)
                tests.append((fn.name, fn.lineno, first_paragraph(ast.get_docstring(fn)) or humanize(fn.name), cases))
    return first_paragraph(ast.get_docstring(tree)), tests


def test_files() -> list[Path]:
    return sorted((ROOT / "tests").glob("test_*.py"))


def recorded_run():
    """(summary, {file stem: {outcome: count}}) of the last recorded pytest run, or None."""
    if not JUNIT.exists():
        return None
    suite = ET.parse(JUNIT).getroot()
    suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
    per: dict[str, dict[str, int]] = {}
    for case in suite.iter("testcase"):
        stem = case.get("classname", "").split(".")[-1]
        state = "failed" if case.find("failure") is not None or case.find("error") is not None \
            else "skipped" if case.find("skipped") is not None else "passed"
        d = per.setdefault(stem, {})
        d[state] = d.get(state, 0) + 1
    return suite, per


class LiveTests(LiveDirective):
    """Arguments: test files without ``test_`` and ``.py``; none means all."""

    optional_arguments = 100

    def build(self):
        files = test_files()
        if self.arguments:
            by_name = {p.stem.removeprefix("test_"): p for p in files}
            missing = [a for a in self.arguments if a not in by_name]
            if missing:
                raise self.error(f"live-tests: no test file for {missing}")
            files = [by_name[a] for a in self.arguments]
        self.depends(*files)
        run = recorded_run()
        out = []
        if not self.arguments:
            n = sum(len(read_tests(p)[1]) for p in files)
            text = f"{n} test functions in {len(files)} files. "
            if run is None:
                text += "No recorded run: ``python docs/serve.py --tests`` runs the suite and adds its outcome here."
            else:
                suite, per = run
                tot = {k: sum(d.get(k, 0) for d in per.values()) for k in ("passed", "failed", "skipped")}
                text += (f"Last recorded run ({suite.get('timestamp', '')[:16].replace('T', ' ')}, "
                         f"{float(suite.get('time', 0)) / 60:.0f} min): {tot['passed']} passed, {tot['failed']} failed, "
                         f"{tot['skipped']} skipped (parametrized cases count separately).")
            out.append(para(text))
        for p in files:
            doc, tests = read_tests(p)
            rows = [[link_paragraph(name, p, line), para(text + (f" ({cases} cases)" if cases else ""))]
                    for name, line, text, cases in tests]
            head = p.name
            if run is not None and p.stem in run[1]:
                d = run[1][p.stem]
                head += " – " + ", ".join(f"{d[k]} {k}" for k in ("passed", "failed", "skipped") if d.get(k))
            table = self.table(["Test", "What it checks"], rows, [38, 62])
            if self.arguments:
                out += [self._detail(head, doc, table, p)]
            else:
                sec = self.section(head, f"tests-{p.stem}")
                sec += para(doc or "Unit tests.")
                sec += table
                out.append(sec)
        return out

    @staticmethod
    def _detail(head, doc, table, path):
        box = nodes.container(classes=["test-detail"])
        box += nodes.raw("", f"<details><summary><code>{head}</code></summary>", format="html")
        if doc:
            box += para(doc)
        box += table
        box += nodes.raw("", "</details>", format="html")
        return box


def script_doc(path: Path) -> str:
    """Docstring of a Python script, or the leading comment block of a shell script."""
    if path.suffix == ".py":
        return ast.get_docstring(parse(path)) or ""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#!"):
            continue
        if not line.startswith("#"):
            break
        lines.append(line.lstrip("#").strip())
    return "\n".join(lines)


def scripts() -> list[Path]:
    v = ROOT / "verification"
    return sorted([*v.glob("*.py"), *v.glob("*.sh")])


class LiveScripts(LiveDirective):
    def build(self):
        self.depends(*scripts())
        out = []
        for p in scripts():
            sec = self.section(p.name, f"script-{p.stem.replace('_', '-')}{'-sh' if p.suffix == '.sh' else ''}")
            doc = script_doc(p)
            if doc:
                box = nodes.literal_block(doc, doc, language="text", classes=["script-doc"])
                sec += box
            sec += link_paragraph(f"verification/{p.name}", p)
            out.append(sec)
        return out


class LiveCases(LiveDirective):
    def build(self):
        import yaml

        files = sorted((ROOT / "cases").rglob("*.yaml"))
        files = [p for p in files if not any(part.startswith("out") for part in p.parts) and p.name != "case_coarse.yaml"]
        self.depends(*files)
        rows = []
        for p in files:
            head = []
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.startswith("#"):
                    break
                head.append(line.lstrip("#").strip())
            text = " ".join(" ".join(head).split())
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            flow = data.get("flow", {})
            mode = data.get("solver", {}).get("mode", "les")
            rows.append([link_paragraph(p.relative_to(ROOT / "cases").as_posix(), p), mode,
                         f"{flow.get('mach', '–')}", f"{float(flow['reynolds']):.3g}" if "reynolds" in flow else "–",
                         para(text if len(text) <= 420 else text[:420].rsplit(" ", 1)[0] + " …") if text else nodes.paragraph("", "")])
        return [self.table(["Case file", "Mode", "M", "Re", "Description (header of the file)"], rows, [24, 8, 8, 10, 50])]


# ---- Markdown -------------------------------------------------------------------------------------

def markdown_tokens(path: Path):
    from markdown_it import MarkdownIt

    return MarkdownIt("commonmark").enable("table").parse(path.read_text(encoding="utf-8"))


def slug(text: str) -> str:
    return re.sub(r"[^\w\- ]", "", text.lower()).strip().replace(" ", "-")


class LiveMarkdown(LiveDirective):
    """``.. live-markdown:: verification/README.md`` with ``:section: heading`` for one section
    (its subsections included, its own heading dropped)."""

    required_arguments = 1
    final_argument_whitespace = True
    option_spec = {"section": directives.unchanged}

    def build(self):
        path = ROOT / self.arguments[0]
        if not path.exists():
            raise self.error(f"live-markdown: no file {self.arguments[0]}")
        self.depends(path)
        self.path = path
        toks = markdown_tokens(path)
        want = self.options.get("section")
        if want:
            start = None
            for i, t in enumerate(toks):
                if t.type == "heading_open":
                    level = int(t.tag[1])
                    if start is None and toks[i + 1].content == want:
                        start, top = i + 3, level
                    elif start is not None and level <= top:
                        toks = toks[start:i]
                        break
            else:
                if start is None:
                    raise self.error(f"live-markdown: no heading {want!r} in {self.arguments[0]}")
                toks = toks[start:]
        elif toks and toks[0].type == "heading_open" and toks[0].tag == "h1":
            toks = toks[3:]  # the page has its own title
        return self.render(toks)

    def render(self, toks):
        root = nodes.container()
        stack: list[nodes.Element] = [root]
        sections: list[tuple[int, nodes.section]] = []
        i = 0
        while i < len(toks):
            t = toks[i]
            k = t.type
            if k == "heading_open":
                level = int(t.tag[1])
                while sections and sections[-1][0] >= level:
                    sections.pop()
                title = toks[i + 1]
                sec = nodes.section(classes=["live-section"])
                ttl = nodes.title(title.content, "")
                ttl += self.inlines(title.children)
                sec += ttl
                sec["names"].append(nodes.fully_normalize_name(ttl.astext()))
                self.state.document.note_implicit_target(sec, sec)
                (sections[-1][1] if sections else root).append(sec)
                sections.append((level, sec))
                stack = [sec]
                i += 3
                continue
            if k == "inline":
                stack[-1].extend(self.inlines(t.children))
            elif k in ("fence", "code_block"):
                lang = (t.info or "text").split()[0] if t.info else "text"
                stack[-1] += nodes.literal_block(t.content.rstrip(), t.content.rstrip(), language=lang)
            elif k == "hr":
                pass
            elif k == "html_block":
                stack[-1] += nodes.paragraph("", t.content)
            elif k.endswith("_open"):
                node = self.open_node(t)
                if k == "tr_open" and isinstance(stack[-1], nodes.thead):
                    stack[-2]["cols"] = 0  # counted below
                stack[-1] += node
                if k == "table_open":
                    group = nodes.tgroup(cols=0)
                    node += group
                    node = group
                elif k in ("th_open", "td_open"):
                    p = nodes.paragraph()
                    node += p
                    node = p
                stack.append(node)
            elif k.endswith("_close"):
                node = stack.pop()
                if k == "table_close":
                    n = max(len(r.children) for r in node.findall(nodes.row))
                    node["cols"] = n
                    for _ in range(n):
                        node.insert(0, nodes.colspec(colwidth=100 // n))
            i += 1
        return root.children

    @staticmethod
    def open_node(t):
        return {
            "paragraph_open": nodes.paragraph, "bullet_list_open": nodes.bullet_list,
            "ordered_list_open": nodes.enumerated_list, "list_item_open": nodes.list_item,
            "blockquote_open": nodes.block_quote, "table_open": lambda: nodes.table(classes=["live-table", "md-table"]),
            "thead_open": nodes.thead, "tbody_open": nodes.tbody, "tr_open": nodes.row,
            "th_open": nodes.entry, "td_open": nodes.entry,
        }[t.type]()

    def inlines(self, toks):
        root = nodes.inline()
        stack = [root]
        for t in toks or []:
            if t.type == "text":
                stack[-1] += nodes.Text(t.content)
            elif t.type == "code_inline":
                stack[-1] += nodes.literal(t.content, t.content)
            elif t.type == "softbreak" or t.type == "hardbreak":
                stack[-1] += nodes.Text(" ")
            elif t.type == "strong_open":
                stack.append(nodes.strong())
            elif t.type == "em_open":
                stack.append(nodes.emphasis())
            elif t.type == "link_open":
                stack.append(self.link(t.attrs["href"]))
            elif t.type.endswith("_close"):
                node = stack.pop()
                stack[-1] += node
            else:
                stack[-1] += nodes.Text(t.content)
        return root.children

    def link(self, href):
        if re.match(r"https?:", href):
            return nodes.reference("", "", refuri=href)
        file, _, anchor = href.partition("#")
        target = (self.path.parent / file).resolve() if file else self.path
        try:
            rel = target.relative_to(ROOT).as_posix()
        except ValueError:
            rel = ""
        if rel in MARKDOWN_PAGES:
            uri = self.env.app.builder.get_relative_uri(self.env.docname, MARKDOWN_PAGES[rel])
            return nodes.reference("", "", refuri=uri + (f"#{anchor}" if anchor else ""), internal=True)
        if not target.exists():
            logger.warning("live-markdown: %s links to a missing file %s", self.path.name, href,
                           location=(self.env.docname, self.lineno))
            return nodes.inline()
        return nodes.reference("", "", refuri=url_of(target))


class LiveChart(LiveDirective):
    """A chart of charts.py, drawn from the repository's result files."""

    required_arguments = 1

    def build(self):
        import charts

        try:
            html, files = charts.render(self.arguments[0], ROOT)
        except (KeyError, ValueError, OSError) as e:
            raise self.error(f"live-chart {self.arguments[0]}: {e!r}")
        self.depends(*files)
        return [nodes.raw("", html, format="html")]


def outdated(app, env, added, changed, removed):
    return list(getattr(env, "live_docs", ()))


def clear_caches(app):
    for f in (allowed_values, config_blocks, config_keys, config_words, git_commit):
        f.cache_clear()


def purge(app, env, docname):
    getattr(env, "live_docs", set()).discard(docname)


def merge(app, env, docnames, other):
    if hasattr(other, "live_docs"):
        env.live_docs = getattr(env, "live_docs", set()) | other.live_docs


def setup(app):
    app.add_role("src", src_role)
    app.add_role("cfg", cfg_role)
    app.add_role("commit", commit_role)
    for name, cls in {"config": LiveConfig, "cli": LiveCli, "constants": LiveConstants, "modules": LiveModules,
                      "tests": LiveTests, "scripts": LiveScripts, "cases": LiveCases, "markdown": LiveMarkdown,
                      "chart": LiveChart}.items():
        app.add_directive(f"live-{name}", cls)
    app.connect("builder-inited", clear_caches)
    app.connect("env-get-outdated", outdated)
    app.connect("env-purge-doc", purge)
    app.connect("env-merge-info", merge)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
