"""NASTRAN bulk data reader for the equivalent-beam structural models (R8).

Supports small-field, large-field (``GRID*``) and free-field (comma) entries with continuations,
and the NASTRAN number shorthand (``5.8193-1`` = 5.8193e-1). Only the cards that the beam solver
([beam.py](beam.py)) uses are accepted; any other bulk data card is an error, so a model is never
silently simplified. Case control: the ``SPC``, ``LOAD`` and ``METHOD`` set ids.

Field convention: ``card.f`` holds the data fields in reading order, without field 1 (the card
name or continuation marker) and field 10 of each line, so ``f[8 * n + k]`` is field ``k + 2`` of
continuation ``n``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_SHORT_EXP = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d+)$")


def nastran_value(s: str):
    """Parse one field: None (blank), int, float (incl. ``1.-3``, ``1.D3``) or str."""
    s = s.strip()
    if not s:
        return None
    t = s.upper().replace("D", "E")
    if re.fullmatch(r"[+-]?\d+", t):
        return int(t)
    m = _SHORT_EXP.match(t)
    if m:
        return float(f"{m.group(1)}e{m.group(2)}")
    try:
        return float(t)
    except ValueError:
        return s.upper()


@dataclass
class Card:
    name: str
    f: list
    line: int  # first line in the file (1-based), for error messages

    def get(self, i: int, default=None):
        v = self.f[i] if i < len(self.f) else None
        return default if v is None else v

    def int(self, i: int, default=None) -> int:
        v = self.get(i, default)
        if not isinstance(v, int) or isinstance(v, bool):
            raise ValueError(f"{self.name} (line {self.line}): field {self._label(i)} must be an integer, got {v!r}")
        return v

    def real(self, i: int, default=None) -> float:
        v = self.get(i, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{self.name} (line {self.line}): field {self._label(i)} must be a number, got {v!r}")
        return float(v)

    def _label(self, i: int) -> str:
        return f"{i % 8 + 2}" + (f" of continuation {i // 8}" if i >= 8 else "")

    def blank_after(self, i: int) -> bool:
        return all(v is None for v in self.f[i:])


def _split_line(raw: str) -> tuple[str, list[str], bool]:
    """(field 1, data fields, large-field?) of one physical line."""
    if "," in raw:
        parts = raw.split(",")
        head, data = parts[0], parts[1:]
        if len(data) > 8:  # field 10 is a continuation marker
            data = data[:8]
        return head, data, False
    head = raw[:8]
    if head.rstrip().endswith("*") or head.startswith("*"):
        data = [raw[8 + 16 * k: 24 + 16 * k] for k in range(4)]
        return head, data, True
    data = [raw[8 + 8 * k: 16 + 8 * k] for k in range(8)]
    return head, data, False


@dataclass
class Bdf:
    """Cards of a bulk data file, grouped by name, plus the case control set ids."""

    cards: dict[str, list[Card]] = field(default_factory=dict)
    case: dict[str, int] = field(default_factory=dict)
    sol: str | None = None
    params: dict[str, object] = field(default_factory=dict)
    path: Path | None = None

    def __getitem__(self, name: str) -> list[Card]:
        return self.cards.get(name, [])


SUPPORTED = {"GRID", "CBEAM", "PBEAM", "MAT1", "CONM2", "SPC", "SPC1", "RBE2", "FORCE", "MOMENT",
             "PARAM", "EIGRL"}


def read_bdf(path: str | Path) -> Bdf:
    """Read a NASTRAN input file (executive and case control are scanned for SOL, SPC, LOAD and
    METHOD; the bulk data must only hold supported cards)."""
    path = Path(path)
    lines = path.read_text().splitlines()
    out = Bdf(path=path)
    bulk = False
    last: Card | None = None
    for lineno, raw in enumerate(lines, 1):
        s = raw.split("$", 1)[0].rstrip()
        if not s.strip():
            continue
        u = s.strip().upper()
        if not bulk:
            if u.startswith("BEGIN") and "BULK" in u:
                bulk = True
                continue
            if u.startswith("SOL "):
                out.sol = u.split()[1]
            m = re.match(r"^(SPC|LOAD|METHOD)\s*=\s*(\d+)$", u)
            if m:
                out.case[m.group(1)] = int(m.group(2))
            continue
        if u.startswith("ENDDATA"):
            break
        if u.startswith("INCLUDE"):
            raise ValueError(f"{path}:{lineno}: INCLUDE is not supported")
        head, data, _large = _split_line(s.expandtabs(8))
        hs = head.strip()
        is_cont = hs == "" or hs.startswith("+") or hs.startswith("*")
        if is_cont:
            if last is None:
                raise ValueError(f"{path}:{lineno}: continuation without a parent card")
            last.f.extend(nastran_value(d) for d in data)
            continue
        name = hs.rstrip("*").upper()
        card = Card(name=name, f=[nastran_value(d) for d in data], line=lineno)
        out.cards.setdefault(name, []).append(card)
        last = card
    unknown = sorted(set(out.cards) - SUPPORTED)
    if unknown:
        raise ValueError(f"{path}: unsupported bulk data cards {unknown} (supported: {sorted(SUPPORTED)})")
    for c in out["PARAM"]:
        out.params[str(c.get(0)).upper()] = c.get(1)
    return out


# ---- typed model ------------------------------------------------------------------------------

@dataclass
class BeamElement:
    eid: int
    pid: int
    ga: int
    gb: int
    v: np.ndarray | None  # orientation vector (basic), or None when g0 is used
    g0: int | None
    wa: np.ndarray  # offset of end A from GA (basic)
    wb: np.ndarray


@dataclass
class BeamProperty:
    pid: int
    mid: int
    A: float
    I1: float
    I2: float
    I12: float
    J: float
    nsm: float


@dataclass
class Material:
    mid: int
    E: float
    G: float
    nu: float
    rho: float


@dataclass
class ConcentratedMass:
    eid: int
    grid: int
    m: float
    offset: np.ndarray
    inertia: np.ndarray  # 3x3 about the CG (NASTRAN sign convention applied)


@dataclass
class RigidElement:
    eid: int
    gn: int
    cm: str  # dependent components, e.g. "123456"
    gm: list[int]


@dataclass
class PointLoad:
    sid: int
    grid: int
    vec: np.ndarray  # F * N (force or moment)
    moment: bool


@dataclass
class StructuralModel:
    """The typed content of a beam BDF (basic coordinates, input units; masses not yet scaled by
    WTMASS)."""

    grids: dict[int, np.ndarray]
    ps: dict[int, str]
    beams: list[BeamElement]
    props: dict[int, BeamProperty]
    mats: dict[int, Material]
    masses: list[ConcentratedMass]
    rbe2: list[RigidElement]
    spc: dict[int, list[tuple[int, str]]]  # sid -> [(grid, components)]
    loads: dict[int, list[PointLoad]]
    wtmass: float = 1.0
    case: dict[str, int] = field(default_factory=dict)
    eigrl: dict[int, dict] = field(default_factory=dict)


def _components(v, card: Card) -> str:
    s = "" if v is None else str(v)
    if not s or any(ch not in "0123456" for ch in s):
        raise ValueError(f"{card.name} (line {card.line}): bad component list {v!r}")
    return "".join(sorted(set(s) - {"0"}))


def _ints_with_thru(vals: list, card: Card) -> list[int]:
    out: list[int] = []
    i = 0
    vals = [v for v in vals if v is not None]
    while i < len(vals):
        v = vals[i]
        if v == "THRU":
            a, b = out[-1], vals[i + 1]
            out.extend(range(a + 1, int(b) + 1))
            i += 2
            continue
        if not isinstance(v, int):
            raise ValueError(f"{card.name} (line {card.line}): expected a grid id, got {v!r}")
        out.append(v)
        i += 1
    return out


def build_model(bdf: Bdf) -> StructuralModel:
    grids: dict[int, np.ndarray] = {}
    ps: dict[int, str] = {}
    for c in bdf["GRID"]:
        gid = c.int(0)
        if c.get(1, 0) != 0 or c.get(5, 0) != 0:
            raise ValueError(f"GRID {gid} (line {c.line}): only the basic system (CP = CD = 0) is supported")
        grids[gid] = np.array([c.real(2, 0.0), c.real(3, 0.0), c.real(4, 0.0)])
        if c.get(6) is not None:
            ps[gid] = _components(c.get(6), c)
    beams = []
    for c in bdf["CBEAM"]:
        eid = c.int(0)
        pid = c.get(1, eid)
        x1 = c.get(4)
        if isinstance(x1, int) and c.get(5) is None and c.get(6) is None:
            v, g0 = None, x1
        else:
            v, g0 = np.array([c.real(4), c.real(5, 0.0), c.real(6, 0.0)]), None
        offt = c.get(7)
        if offt not in (None, "GGG"):
            raise ValueError(f"CBEAM {eid} (line {c.line}): only OFFT = GGG is supported, got {offt!r}")
        if c.get(8) is not None or c.get(9) is not None:
            raise ValueError(f"CBEAM {eid} (line {c.line}): pin flags are not supported")
        if not c.blank_after(16):
            raise ValueError(f"CBEAM {eid} (line {c.line}): SA/SB (scalar points) are not supported")
        wa = np.array([c.real(10, 0.0), c.real(11, 0.0), c.real(12, 0.0)])
        wb = np.array([c.real(13, 0.0), c.real(14, 0.0), c.real(15, 0.0)])
        beams.append(BeamElement(eid, int(pid), c.int(2), c.int(3), v, g0, wa, wb))
    props = {}
    for c in bdf["PBEAM"]:
        pid = c.int(0)
        if not c.blank_after(16):
            raise ValueError(
                f"PBEAM {pid} (line {c.line}): only a constant section (one line, plus the optional "
                "stress-recovery line) is supported; set the shear flexibility with aeroelastic.shear")
        props[pid] = BeamProperty(pid, c.int(1), c.real(2), c.real(3, 0.0), c.real(4, 0.0), c.real(5, 0.0),
                                  c.real(6, 0.0), c.real(7, 0.0))
    mats = {}
    for c in bdf["MAT1"]:
        mid = c.int(0)
        E, G, nu = c.get(1), c.get(2), c.get(3)
        if E is None and G is None:
            raise ValueError(f"MAT1 {mid} (line {c.line}): E or G is required")
        E = float(E) if E is not None else 2.0 * float(G) * (1.0 + float(nu or 0.0))
        G = float(G) if G is not None else E / (2.0 * (1.0 + float(nu or 0.0)))
        mats[mid] = Material(mid, E, G, float(nu or 0.0), float(c.get(4, 0.0)))
    masses = []
    for c in bdf["CONM2"]:
        if c.get(2, 0) != 0:
            raise ValueError(f"CONM2 {c.get(0)} (line {c.line}): only CID = 0 (basic) is supported")
        I11, I21, I22, I31, I32, I33 = (c.real(8 + k, 0.0) for k in range(6))
        inertia = np.array([[I11, -I21, -I31], [-I21, I22, -I32], [-I31, -I32, I33]])
        masses.append(ConcentratedMass(c.int(0), c.int(1), c.real(3),
                                       np.array([c.real(4, 0.0), c.real(5, 0.0), c.real(6, 0.0)]), inertia))
    rbe2 = []
    for c in bdf["RBE2"]:
        gm = [v for v in c.f[3:] if v is not None]
        if gm and isinstance(gm[-1], float):  # trailing ALPHA
            gm = gm[:-1]
        rbe2.append(RigidElement(c.int(0), c.int(1), _components(c.get(2), c), _ints_with_thru(gm, c)))
    spc: dict[int, list[tuple[int, str]]] = {}
    for c in bdf["SPC"]:
        sid = c.int(0)
        for k in (1, 4):
            if c.get(k) is not None:
                if c.get(k + 2, 0.0) != 0.0:
                    raise ValueError(f"SPC {sid} (line {c.line}): enforced displacements are not supported")
                spc.setdefault(sid, []).append((c.int(k), _components(c.get(k + 1), c)))
    for c in bdf["SPC1"]:
        sid, comp = c.int(0), _components(c.get(1), c)
        for g in _ints_with_thru(c.f[2:], c):
            spc.setdefault(sid, []).append((g, comp))
    loads: dict[int, list[PointLoad]] = {}
    for name in ("FORCE", "MOMENT"):
        for c in bdf[name]:
            if c.get(2, 0) != 0:
                raise ValueError(f"{name} (line {c.line}): only CID = 0 is supported")
            vec = c.real(3) * np.array([c.real(4, 0.0), c.real(5, 0.0), c.real(6, 0.0)])
            loads.setdefault(c.int(0), []).append(PointLoad(c.int(0), c.int(1), vec, name == "MOMENT"))
    eigrl = {}
    for c in bdf["EIGRL"]:
        eigrl[c.int(0)] = {"v1": c.get(1), "v2": c.get(2), "nd": c.get(3), "norm": c.get(7, "MASS")}
    wtmass = float(bdf.params.get("WTMASS", 1.0) or 1.0)
    return StructuralModel(grids, ps, beams, props, mats, masses, rbe2, spc, loads, wtmass, dict(bdf.case), eigrl)


def read_model(path: str | Path) -> StructuralModel:
    return build_model(read_bdf(path))
