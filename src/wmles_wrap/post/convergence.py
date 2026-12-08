"""Force/moment stopping criteria for the steady solver (rans.force_convergence).

A criterion on field f (a force-monitor column) with tolerance tol and window W holds at
iteration n when the samples taken at iterations n - W .. n (a full window: the first sample is
at or before n - W) satisfy

    (max f - min f) / 2 <= tol            (relative: <= tol * mean |f| over the window)

the half-range test of Flow360's StoppingCriterion. The steady iterations stop once every
criterion holds at the same sample (Solver.run_steady), or when the residual has dropped by
rans.tolerance. Samples are host floats from Solver.force_coefficients, so the test does not
depend on the partitioning beyond the round-off of the force sums.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from ..config import FORCE_COLUMNS, ForceConvergenceCfg


@dataclass
class CriterionState:
    field: str
    tolerance: float
    window: int
    relative: bool
    column: int
    deviation: float = float("nan")  # last half-range (relative: divided by mean |f|); NaN: window not full

    @property
    def satisfied(self) -> bool:
        return bool(self.deviation <= self.tolerance)  # NaN -> False


class ForceConvergence:
    """Sliding windows of the monitored force columns; ``add`` returns True when all criteria hold."""

    def __init__(self, cfg: ForceConvergenceCfg):
        self.every = cfg.every
        self.criteria = [CriterionState(c.field, c.tolerance, c.window, c.relative, FORCE_COLUMNS.index(c.field))
                         for c in cfg.criteria]
        self.samples: deque[tuple[int, np.ndarray]] = deque()
        self.span = max((c.window for c in self.criteria), default=0)

    def __bool__(self) -> bool:
        return bool(self.criteria)

    def due(self, iteration: int) -> bool:
        return bool(self.criteria) and iteration % self.every == 0

    def add(self, iteration: int, values) -> bool:
        """Record the force columns at ``iteration`` (increasing); True if every criterion holds."""
        v = np.asarray(values, dtype=np.float64)
        self.samples.append((iteration, v))
        # keep one sample at or before the start of the widest window
        while len(self.samples) > 1 and self.samples[1][0] <= iteration - self.span:
            self.samples.popleft()
        for c in self.criteria:
            start = iteration - c.window
            if self.samples[0][0] > start:
                c.deviation = float("nan")
                continue
            first = max(i for i, (it, _) in enumerate(self.samples) if it <= start)
            x = np.array([s[1][c.column] for s in list(self.samples)[first:]])
            if not np.all(np.isfinite(x)):
                c.deviation = float("nan")
                continue
            dev = 0.5 * float(x.max() - x.min())
            if c.relative:
                m = float(np.mean(np.abs(x)))
                dev = dev / m if m > 0 else float("inf")
            c.deviation = dev
        return all(c.satisfied for c in self.criteria)

    def converged(self) -> bool:
        return bool(self.criteria) and all(c.satisfied for c in self.criteria)

    def status(self) -> str:
        """``CL 3.1e-06/1e-05 CD -/1e-06``: half-range per criterion ('-' until the window is full)."""
        return " ".join(f"{c.field} " + ("-" if np.isnan(c.deviation) else f"{c.deviation:.2e}") + f"/{c.tolerance:.0e}"
                        for c in self.criteria)
