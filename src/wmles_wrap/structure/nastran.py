"""Reader for the NASTRAN ``.f06`` tables used to verify the beam solver (R8): displacements, SPC
forces, real eigenvalues, real eigenvectors and the grid point weight generator (MO)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?"
_GRID_ROW = re.compile(rf"^[ 01]?\s+(\d+)\s+G\s+((?:{_NUM}\s*){{6}})\s*$")
_EIG_ROW = re.compile(rf"^[ 01]?\s+(\d+)\s+(\d+)\s+({_NUM})\s+({_NUM})\s+({_NUM})\s+({_NUM})\s+({_NUM})\s*$")
_MO_ROW = re.compile(rf"^[ 01]?\s*\*\s*((?:{_NUM}\s*){{6}})\*\s*$")
_EIGVEC = re.compile(r"R E A L\s+E I G E N V E C T O R\s+N O \.\s+(\d+)")


def _floats(s: str) -> list[float]:
    return [float(t.replace("D", "E").replace("d", "e")) for t in s.split()]


@dataclass
class F06:
    displacements: dict[int, np.ndarray] = field(default_factory=dict)  # last subcase
    spc_forces: dict[int, np.ndarray] = field(default_factory=dict)
    eigenvalues: list[dict] = field(default_factory=list)  # mode, eigenvalue, radians, cycles, gm, gk
    eigenvectors: dict[int, dict[int, np.ndarray]] = field(default_factory=dict)
    mo: np.ndarray | None = None

    def frequencies(self) -> np.ndarray:
        return np.array([e["cycles"] for e in sorted(self.eigenvalues, key=lambda e: e["mode"])])


def read_f06(path: str | Path) -> F06:
    out = F06()
    table: tuple | None = None
    mo_rows: list[list[float]] = []
    for line in Path(path).read_text(errors="replace").splitlines():
        if "D I S P L A C E M E N T   V E C T O R" in line:
            table = ("disp",)
            continue
        if "S I N G L E - P O I N T   C O N S T R A I N T" in line:
            table = ("spc",)
            continue
        if "R E A L   E I G E N V A L U E S" in line:
            table = ("eigval",)
            continue
        m = _EIGVEC.search(line)
        if m:
            table = ("eigvec", int(m.group(1)))
            continue
        if "G R I D   P O I N T   W E I G H T   G E N E R A T O R" in line:
            table = ("gpwg",)
            mo_rows = []
            continue
        if table is None:
            continue
        kind = table[0]
        if kind in ("disp", "spc", "eigvec"):
            m = _GRID_ROW.match(line)
            if m:
                v = np.array(_floats(m.group(2)))
                gid = int(m.group(1))
                if kind == "disp":
                    out.displacements[gid] = v
                elif kind == "spc":
                    out.spc_forces[gid] = v
                else:
                    out.eigenvectors.setdefault(table[1], {})[gid] = v
        elif kind == "eigval":
            m = _EIG_ROW.match(line)
            if m:
                vals = _floats(" ".join(m.group(k) for k in range(3, 8)))
                out.eigenvalues.append({"mode": int(m.group(1)), "eigenvalue": vals[0], "radians": vals[1],
                                        "cycles": vals[2], "gm": vals[3], "gk": vals[4]})
        elif kind == "gpwg" and len(mo_rows) < 6:
            m = _MO_ROW.match(line)
            if m:
                mo_rows.append(_floats(m.group(1)))
                if len(mo_rows) == 6:
                    out.mo = np.array(mo_rows)
    return out


def mac(a: np.ndarray, b: np.ndarray) -> float:
    """Modal assurance criterion of two real mode shapes."""
    return float((a @ b) ** 2 / ((a @ a) * (b @ b)))
