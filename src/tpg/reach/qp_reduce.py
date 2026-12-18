"""Reduced-row QP for the reach and carry controllers (``TPG_QP_REDUCE=1``, opt-in).

Only robot-link box rows (nonnegative groups) are reduced. For each link the initial problem keeps the ``k`` tightest
rows and the rows whose keys were active at the previous solve. ``prev_keys`` tracks only these nonnegative link
groups. Every negative group is mandatory, including all carried-object box rows in carry (group -2) and all
non-box rows (group -1). The command, clipped to the bounds actually used, is then checked against **all** original
rows: rows it violates are added and the problem re-solved (at most ``max_retries`` times), after which the full
problem is solved. A final command that still violates a row by more than ``fail_tol`` [m] of predicted distance
is replaced by zero (fail closed).

The acceleration relaxation of the legacy path is kept: each candidate active set is solved with the
acceleration-limited bounds first and, if OSQP finds no solution, with the position / velocity bounds only.
"""

from __future__ import annotations

import numpy as np

from tpg.reach.controller import WarmQP

PRIMAL_INFEASIBLE = 3  # osqp.SolverStatus.OSQP_PRIMAL_INFEASIBLE


def _ok(res) -> bool:
  return res.info.status_val in (1, 2) and res.x is not None and bool(np.all(np.isfinite(res.x)))


class ReducedQP:
  """``solve`` returns (qdot, ok, status, info) for min x'Hx + 2g'x s.t. bounds and rows @ x >= lo_rows."""

  def __init__(self, n: int, k: int = 3, max_retries: int = 3, check_tol: float = 1e-5, fail_tol: float = 1e-4,
               rows: int = 64, full_rows: int = 128):
    self.n, self.k, self.max_retries = n, k, max_retries
    self.check_tol, self.fail_tol = check_tol, fail_tol
    self.qp = WarmQP(n, rows=rows)  # reduced problems
    self._full_rows = full_rows
    self.full = None  # WarmQP for the full fallback, made at the first one (its own warm start)
    self.prev_keys: set = set()
    self.stats = dict(solves=0, retries=0, rows_added=0, fallbacks=0, fail_closed=0, relaxed=0, infeasible=0,
                      active_rows=0, total_rows=0)
    self.last: dict = {}

  def reset(self) -> None:
    self.prev_keys = set()

  def _propose(self, qp: WarmQP, H, g, rows, lo_rows, active, bounds, relaxed_bounds):
    n = self.n
    lb = np.concatenate([bounds[0], lo_rows[active]])
    ub = np.concatenate([bounds[1], np.full(int(active.sum()), np.inf)])
    res, resolve = qp.solve(H, g, rows[active], lb, ub)
    lower, upper, relaxed = bounds[0], bounds[1], False
    if not _ok(res):
      # The acceleration bound can make the distance constraints infeasible; braking wins (as in the legacy path).
      lb[:n], ub[:n] = relaxed_bounds
      res = resolve(lb, ub)
      lower, upper, relaxed = relaxed_bounds[0], relaxed_bounds[1], True
    ok = _ok(res)
    x = np.clip(res.x, lower, upper) if ok else None
    return x, ok, res, relaxed

  def initial_active(self, group: np.ndarray, key: list, slack: np.ndarray) -> np.ndarray:
    """All mandatory rows (group < 0), the ``k`` tightest box rows per link and previously active link keys."""
    active = group < 0
    box = np.nonzero(~active)[0]
    if len(box):
      order = box[np.lexsort((slack[box], group[box]))]  # by group, then slack ascending
      g_sorted = group[order]
      first = np.r_[True, g_sorted[1:] != g_sorted[:-1]]
      start = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
      active[order[np.arange(len(order)) - start < self.k]] = True
      if self.prev_keys:
        for i in box:
          if key[i] in self.prev_keys:
            active[i] = True
    return active

  def solve(self, H, g, rows, lo_rows, bounds, relaxed_bounds, group, key, slack):
    """``rows`` (m, n) and ``lo_rows`` (m,) as in the legacy problem (rows scaled by the horizon, so ``rows @ x`` is
    a predicted distance change [m]); ``bounds`` / ``relaxed_bounds``: (lower, upper) on x with and without the
    acceleration limit; ``group`` (m,) int, -1 for non-box rows and -2 for mandatory carried-object box rows;
    ``key`` (m,) hashable identity of a box row across ticks (None for the others);
    ``slack`` (m,) distance minus margin."""
    n = self.n
    rows = np.asarray(rows, float).reshape(-1, n)
    lo_rows = np.asarray(lo_rows, float).reshape(-1)
    group = np.asarray(group, int).reshape(-1)
    slack = np.asarray(slack, float).reshape(-1)
    m = len(rows)
    active = self.initial_active(group, key, slack)
    retries = added = 0
    fallback = relaxed_any = False
    while True:
      x, ok, res, relaxed = self._propose(self.qp, H, g, rows, lo_rows, active, bounds, relaxed_bounds)
      relaxed_any |= relaxed
      if not ok:
        if res.info.status_val == PRIMAL_INFEASIBLE or active.all():
          break  # a subset of the rows is infeasible: so is the full problem
        fallback = True
        break
      bad = (lo_rows - rows @ x > self.check_tol) & ~active
      if not bad.any():
        break
      if retries >= self.max_retries:
        fallback = True
        break
      retries += 1
      added += int(bad.sum())
      active |= bad
    if fallback:
      active = np.ones(m, bool)
      if self.full is None:
        self.full = WarmQP(n, rows=max(self._full_rows, m))
      x, ok, res, relaxed = self._propose(self.full, H, g, rows, lo_rows, active, bounds, relaxed_bounds)
      relaxed_any |= relaxed
    status = str(res.info.status)
    viol = float(np.max(lo_rows - rows @ x)) if ok and m else (0.0 if ok else np.inf)
    failed_closed = False
    if ok and viol > self.fail_tol:
      ok, failed_closed, status = False, True, f"fail_closed ({1e3 * viol:.3f} mm)"
    qdot = x if ok else np.zeros(n)
    self.prev_keys = {key[i] for i in np.nonzero(active & (group >= 0))[0]}
    s = self.stats
    s["solves"] += 1
    s["retries"] += retries
    s["rows_added"] += added
    s["fallbacks"] += int(fallback)
    s["fail_closed"] += int(failed_closed)
    s["relaxed"] += int(relaxed_any)
    s["infeasible"] += int(not ok and not failed_closed)
    s["active_rows"] += int(active.sum())
    s["total_rows"] += m
    self.last = dict(active=int(active.sum()), total=m, retries=retries, added=added, fallback=fallback,
                     fail_closed=failed_closed, relaxed=relaxed_any, max_violation=viol)
    return qdot, ok, status, self.last
