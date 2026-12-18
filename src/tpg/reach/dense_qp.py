"""Opt-in dense active-set QP path for ``WarmQP`` (``TPG_QP_SOLVER=daqp``; default ``osqp`` is unchanged).

The controllers' QPs are small and dense (n = 6 or 18 variables, up to a few hundred distance rows), where DAQP's
dense active-set method is two orders of magnitude faster than OSQP (``scripts/bench_qp_dense.py``,
``outputs/overnight/dense``) and exact to rounding. DAQP is not a project dependency: run with
``uv run --with daqp ...``. Without it every solve falls back to OSQP (with a single warning).

Problem (``WarmQP``'s): min x'Hx + 2g'x  s.t.  lo[:n] <= x <= hi[:n],  lo[n:] <= rows x <= hi[n:].
All of it goes to DAQP as given: the identity block as simple bounds, every row with its lower *and* upper bound,
``lo == hi`` as equality constraints, infinite bounds as DAQP's 1e30.

A DAQP answer is used only if it passes these checks; otherwise the call falls back to ``WarmQP``'s OSQP path
(unchanged, with its warm start), and the reason is counted:

- ``missing``: ``daqp`` cannot be imported.
- ``exception``: DAQP raised.
- ``bad_input``: nonfinite H / g / rows, NaN bounds or ``lo > hi`` (left to OSQP, which behaves as before).
- ``flag``: exit flag other than optimal (1, 2) or infeasible (-1), e.g. a non-convex H or the iteration limit.
- ``nonfinite``: nonfinite x or multipliers.
- ``inaccurate``: a residual above tolerance. Checked on x as returned (box) **and** on x clipped to the box as the
  callers do (every row, both sides), plus stationarity and the multipliers' signs (KKT).

An infeasible exit (-1) is reported like OSQP's (``status_val`` 3, "primal infeasible", ``x`` None), so the
callers' acceleration relaxation (re-solve through ``resolve`` with the position / velocity box) is kept; the
re-solve goes through the same dense-then-OSQP logic.

Counts: ``stats()`` (process-wide) and ``WarmQP.dense_stats`` (per problem); ``reset_stats()`` clears the former.
"""

from __future__ import annotations

import os
import warnings
from collections import Counter
from types import SimpleNamespace

import numpy as np

SOLVERS = ("osqp", "daqp")
DAQP_INF = 1e30  # DAQP's "no bound"
EQUALITY = 5  # DAQP sense flag (active + immutable)
PRIMAL_INFEASIBLE = 3  # osqp status_val, as tested by tpg.reach.qp_reduce
FALLBACKS = ("missing", "exception", "bad_input", "flag", "nonfinite", "inaccurate")

STATS: Counter = Counter()
_daqp = None  # module once imported; False after a failed import


def solver_name() -> str:
  """``TPG_QP_SOLVER``: ``osqp`` (default) or ``daqp``."""
  s = os.environ.get("TPG_QP_SOLVER", "osqp").strip().lower() or "osqp"
  if s not in SOLVERS:
    raise ValueError(f"TPG_QP_SOLVER={s!r}: expected one of {SOLVERS}")
  return s


def tolerances() -> tuple[float, float]:
  """(primal, dual) acceptance tolerances: ``TPG_DENSE_TOL`` (default 1e-6, the units of the bounds: rad/s for the
  box, m for the reach rows) and ``TPG_DENSE_DUAL_TOL`` (default 1e-6, relative to the gradient's scale).
  OSQP's own tolerances are 1e-5 (``WarmQP.SETTINGS``)."""
  return float(os.environ.get("TPG_DENSE_TOL", 1e-6)), float(os.environ.get("TPG_DENSE_DUAL_TOL", 1e-6))


def stats() -> dict:
  """Process-wide counts: ``attempts`` (dense solves tried, first solves and re-solves), ``solved``,
  ``infeasible``, ``resolves``, ``fallback`` (total) and ``fallback_<reason>``."""
  out = dict.fromkeys(["attempts", "solved", "infeasible", "resolves", "fallback", *(f"fallback_{r}" for r in FALLBACKS)], 0)
  out.update(STATS)
  return out


def reset_stats() -> None:
  STATS.clear()


def _import_daqp():
  global _daqp
  if _daqp is None:
    try:
      import daqp

      _daqp = daqp
    except ImportError:
      _daqp = False
      warnings.warn("TPG_QP_SOLVER=daqp but daqp is not installed (uv run --with daqp ...): using OSQP", stacklevel=3)
  if _daqp is False:
    raise ImportError("daqp")
  return _daqp


def _result(x, y, status_val: int, status: str, iters: int = 0, obj=None):
  """An object with the fields of an OSQP result the callers read (``x``, ``y``, ``info.status_val``,
  ``info.status``), plus ``info.solver``."""
  info = SimpleNamespace(status_val=status_val, status=status, solver="daqp", iter=iters,
                         obj_val=np.nan if obj is None else obj)
  return SimpleNamespace(x=x, y=y, info=info)


def _bounds_ok(lo, hi) -> bool:
  return not (np.isnan(lo).any() or np.isnan(hi).any() or (lo > hi).any())


def check(H, g, rows, lo, hi, x, lam, tol_p: float, tol_d: float) -> str | None:
  """Acceptance test of a dense solution. Returns None if accepted, else the fallback reason."""
  n = len(g)
  if x is None or lam is None or not (np.all(np.isfinite(x)) and np.all(np.isfinite(lam))):
    return "nonfinite"
  blo, bhi = lo[:n], hi[:n]
  # Box, as returned (the callers then clip to it).
  if np.any(blo - x > tol_p * (1.0 + np.abs(blo))) or np.any(x - bhi > tol_p * (1.0 + np.abs(bhi))):
    return "inaccurate"
  xc = np.clip(x, blo, bhi)
  # Every row, both sides, at the clipped command (the one that is executed).
  if len(rows):
    r = rows @ xc
    rlo, rhi = lo[n:], hi[n:]
    with np.errstate(invalid="ignore"):
      if np.any(rlo - r > tol_p * (1.0 + np.abs(rlo))) or np.any(r - rhi > tol_p * (1.0 + np.abs(rhi))):
        return "inaccurate"
    ax = np.concatenate([x, rows @ x])
  else:
    ax = x
  # Stationarity: 2 H x + 2 g + [I; rows]' lam = 0 (DAQP's and OSQP's sign: lam > 0 at an upper bound).
  grad = (H + H.T) @ x + 2.0 * g
  kkt = grad + lam[:n] + (rows.T @ lam[n:] if len(rows) else 0.0)
  scale = 1.0 + max(float(np.max(np.abs(grad))), float(np.max(np.abs(lam), initial=0.0)))
  if np.max(np.abs(kkt)) > tol_d * scale:
    return "inaccurate"
  # Multipliers only on active sides.
  big = np.abs(lam) > tol_d * scale
  fin_hi, fin_lo = np.isfinite(hi), np.isfinite(lo)
  with np.errstate(invalid="ignore"):
    at_hi = fin_hi & (np.where(fin_hi, hi, 0.0) - ax <= tol_p * (1.0 + np.abs(np.where(fin_hi, hi, 0.0))))
    at_lo = fin_lo & (ax - np.where(fin_lo, lo, 0.0) <= tol_p * (1.0 + np.abs(np.where(fin_lo, lo, 0.0))))
  if np.any(big & (lam > 0) & ~at_hi) or np.any(big & (lam < 0) & ~at_lo):
    return "inaccurate"
  return None


def _dense(H, g, rows, lo, hi):
  """One DAQP solve. Returns (result, None) when it can be used, else (None, fallback reason)."""
  if not _bounds_ok(lo, hi) or not (np.all(np.isfinite(H)) and np.all(np.isfinite(g)) and np.all(np.isfinite(rows))):
    return None, "bad_input"
  try:
    daqp = _import_daqp()
  except ImportError:
    return None, "missing"
  n = len(g)
  bu = np.where(np.isfinite(hi), hi, DAQP_INF)
  bl = np.where(np.isfinite(lo), lo, -DAQP_INF)
  sense = np.where(np.isfinite(lo) & (lo == hi), EQUALITY, 0).astype(np.int32)
  try:
    x, obj, flag, info = daqp.solve(np.ascontiguousarray(H + H.T), np.ascontiguousarray(2.0 * g),
                                    np.ascontiguousarray(rows).reshape(-1, n), bu, bl, sense)
  except Exception:  # noqa: BLE001 - any solver error falls back to OSQP
    return None, "exception"
  iters = int(info.get("iterations", 0)) if isinstance(info, dict) else 0
  if flag == -1:
    return _result(None, None, PRIMAL_INFEASIBLE, "primal infeasible", iters), None
  if flag not in (1, 2):
    return None, "flag"
  x = np.asarray(x, float)
  lam = np.asarray(info.get("lam"), float) if isinstance(info, dict) and info.get("lam") is not None else None
  if lam is not None and lam.shape != (len(lo),):
    lam = None
  reason = check(H, g, rows, lo, hi, x, lam, *tolerances())
  if reason is not None:
    return None, reason
  return _result(x, lam, 1, "solved", iters, float(obj)), None


def dense_solve(qp, H, g, rows, lo, hi):
  """``WarmQP.solve`` with DAQP first and ``qp._solve_osqp`` as the fallback. Same interface: returns (result,
  resolve), ``resolve(lo2, hi2)`` re-solving with new bounds (same H, g, rows)."""
  solver_name()  # validates TPG_QP_SOLVER
  n = qp.n
  H = np.asarray(H, float)
  g = np.asarray(g, float)
  rows = np.asarray(rows, float).reshape(-1, n)
  local = qp.__dict__.setdefault("dense_stats", Counter())
  osqp_resolve = None  # OSQP's re-solve function, once OSQP has been set up with this problem

  def count(key):
    STATS[key] += 1
    local[key] += 1

  def attempt(lo2, hi2):
    nonlocal osqp_resolve
    lo2 = np.array(lo2, float)
    hi2 = np.array(hi2, float)
    count("attempts")
    res, reason = _dense(H, g, rows, lo2, hi2)
    if res is not None:
      count("solved" if res.info.status_val == 1 else "infeasible")
      return res
    count("fallback")
    count(f"fallback_{reason}")
    if osqp_resolve is not None:
      return osqp_resolve(lo2, hi2)
    res, osqp_resolve = qp._solve_osqp(H, g, rows, lo2, hi2)
    return res

  def resolve(lo2, hi2):
    count("resolves")
    return attempt(lo2, hi2)

  return attempt(lo, hi), resolve
