"""Opt-in dense QP path of WarmQP (TPG_QP_SOLVER=daqp, tpg.reach.dense_qp) against the default OSQP path.

Tests that need the real solver are skipped without it: run ``uv run --with daqp pytest tests/test_dense_qp.py``.
The fallback tests use a stand-in solver and run without daqp."""

from types import SimpleNamespace

import numpy as np
import pytest

from tpg.objects import ycb
from tpg.reach import dense_qp
from tpg.reach.controller import WarmQP

HAVE_ASSETS = (ycb.OUT_DIR / "tomato_soup_can" / "heatmap.npz").exists()
needs_assets = pytest.mark.skipif(not HAVE_ASSETS, reason="YCB assets not built")
try:
  import daqp  # noqa: F401

  HAVE_DAQP = True
except ImportError:
  HAVE_DAQP = False
needs_daqp = pytest.mark.skipif(not HAVE_DAQP, reason="daqp not installed (uv run --with daqp pytest ...)")


@pytest.fixture
def dense(monkeypatch):
  monkeypatch.setenv("TPG_QP_SOLVER", "daqp")
  monkeypatch.setattr(dense_qp, "_daqp", None)
  dense_qp.reset_stats()
  yield
  dense_qp.reset_stats()


def _problem(n=6, k=12, seed=0, upper_rows=0):
  """Random strictly convex QP with a known feasible point inside the box; ``upper_rows`` rows get a finite upper
  bound as well."""
  rng = np.random.default_rng(seed)
  M = rng.normal(size=(n, n))
  H = M @ M.T / n + 0.05 * np.eye(n)
  g = -H @ rng.normal(scale=2.0, size=n)  # unconstrained optimum mostly outside the box
  rows = rng.normal(size=(k, n))
  x0 = rng.uniform(-0.3, 0.3, n)
  lo = np.r_[np.full(n, -1.0), rows @ x0 - rng.uniform(0.0, 0.2, k)]
  hi = np.r_[np.full(n, 1.0), np.full(k, np.inf)]
  hi[n : n + upper_rows] = rows[:upper_rows] @ x0 + rng.uniform(0.0, 0.2, upper_rows)
  return H, g, rows, lo, hi


def _osqp(H, g, rows, lo, hi, cap=64):
  """The default path on a fresh WarmQP (reference)."""
  return WarmQP(len(g), rows=cap)._solve_osqp(H, g, rows, lo.copy(), hi.copy())


def _residual(rows, lo, hi, x):
  """Largest violation of the box and of every row (both sides) at the clipped command, as the callers execute it."""
  n = len(x)
  xc = np.clip(x, lo[:n], hi[:n])
  r = rows @ xc if len(rows) else np.zeros(0)
  return float(max(0.0, np.max(lo[:n] - x), np.max(x - hi[:n]), np.max(lo[n:] - r, initial=0.0), np.max(r - hi[n:], initial=0.0)))


def _obj(H, g, x):
  return float(x @ H @ x + 2 * g @ x)


def _caller(qp, H, g, rows, lo, hi, relaxed):
  """The controllers' logic around WarmQP (controller._solve / carry._solve): solve, re-solve with the relaxed box if
  that fails, clip to the box used, zero command if both fail."""
  n = len(g)
  lo, hi = lo.copy(), hi.copy()
  res, resolve = qp.solve(H, g, rows, lo, hi)
  ok = res.info.status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x))
  lower, upper = lo[:n].copy(), hi[:n].copy()
  if not ok:
    lo[:n], hi[:n] = relaxed
    res = resolve(lo, hi)
    ok = res.info.status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x))
    lower, upper = relaxed
  return (np.clip(res.x, lower, upper) if ok else np.zeros(n)), ok, res


# -- selection and the default path ---------------------------------------------------------------------------
def test_default_is_osqp_and_untouched(monkeypatch):
  def boom(*a, **k):
    raise AssertionError("dense path used by default")

  monkeypatch.setattr(dense_qp, "dense_solve", boom)
  H, g, rows, lo, hi = _problem()
  ref, _ = _osqp(H, g, rows, lo, hi)
  for value in (None, "osqp", "OSQP", ""):
    if value is None:
      monkeypatch.delenv("TPG_QP_SOLVER", raising=False)
    else:
      monkeypatch.setenv("TPG_QP_SOLVER", value)
    res, resolve = WarmQP(6).solve(H, g, rows, lo.copy(), hi.copy())
    assert np.array_equal(res.x, ref.x) and res.info.status_val == ref.info.status_val
    assert not hasattr(res.info, "solver")  # OSQP's own result object
    assert callable(resolve)
  assert dense_qp.solver_name() == "osqp"


def test_invalid_solver_name(monkeypatch):
  monkeypatch.setenv("TPG_QP_SOLVER", "quadprog")
  H, g, rows, lo, hi = _problem()
  with pytest.raises(ValueError):
    WarmQP(6).solve(H, g, rows, lo, hi)


# -- the real solver ------------------------------------------------------------------------------------------
@needs_daqp
@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("n,k,upper", [(6, 12, 0), (6, 40, 5), (18, 200, 20), (18, 0, 0)])
def test_feasible_matches_osqp_with_low_residual(dense, seed, n, k, upper):
  H, g, rows, lo, hi = _problem(n, k, seed, upper)
  ref, _ = _osqp(H, g, rows, lo, hi, cap=max(8, k))
  res, _ = WarmQP(n, rows=8).solve(H, g, rows, lo.copy(), hi.copy())
  assert res.info.status_val == 1 and res.info.status == "solved" and res.info.solver == "daqp"
  # DAQP's primal_tol (1e-6) is also the acceptance tolerance; the random 200-row problems reach ~2e-7
  # (the controller's own problems ~1e-17, outputs/overnight/dense)
  assert _residual(rows, lo, hi, res.x) < dense_qp.tolerances()[0]
  if ref.info.status_val in (1, 2):  # (OSQP sometimes stops at max_iter on the 200-row problems; DAQP does not)
    np.testing.assert_allclose(res.x, ref.x, atol=2e-3)
    ref_obj = _obj(H, g, np.clip(ref.x, lo[:n], hi[:n]))
    assert _obj(H, g, res.x) <= ref_obj + 1e-4 * (1 + abs(ref_obj))  # exact optimum (OSQP's is within its eps)
  # KKT with OSQP's sign convention for the multipliers (y > 0 on an active upper bound)
  assert dense_qp.check(H, g, rows, lo, hi, res.x, res.y, *dense_qp.tolerances()) is None
  s = dense_qp.stats()
  assert s["solved"] == 1 and s["fallback"] == 0


@needs_daqp
def test_upper_bounds_on_rows_and_box(dense):
  """An objective pulling x0 up: a row's (finite) upper bound and the box's upper bound must hold."""
  n = 3
  H, g = np.eye(n), -np.array([5.0, 0.0, 5.0])
  rows = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
  lo = np.r_[np.full(n, -1.0), -np.inf, -0.2]
  hi = np.r_[np.full(n, 1.0), 0.4, 0.3]
  res, _ = WarmQP(n).solve(H, g, rows, lo.copy(), hi.copy())
  assert res.info.status_val == 1
  np.testing.assert_allclose(res.x, [0.4, -0.7, 1.0], atol=1e-12)
  assert res.y[n] > 0 and res.y[n + 1] > 0 and res.y[2] > 0  # active upper bounds
  ref, _ = _osqp(H, g, rows, lo, hi)
  np.testing.assert_allclose(res.x, ref.x, atol=1e-4)


@needs_daqp
def test_equality_rows_and_box(dense):
  H, g, rows, lo, hi = _problem(6, 10, seed=3)
  x0 = np.full(6, 0.1)
  rows[0] = np.r_[1.0, 1.0, 0, 0, 0, 0]
  lo[6] = hi[6] = 0.3  # equality row
  lo[1] = hi[1] = 0.2  # fixed variable
  lo[7:] = np.minimum(lo[7:], rows[1:] @ np.r_[0.1, 0.2, x0[2:]] - 0.01)  # keep it feasible
  res, _ = WarmQP(6).solve(H, g, rows, lo.copy(), hi.copy())
  assert res.info.status_val == 1
  assert abs(rows[0] @ res.x - 0.3) < 1e-12 and abs(res.x[1] - 0.2) < 1e-12
  assert _residual(rows, lo, hi, res.x) < 1e-9
  ref, _ = _osqp(H, g, rows, lo, hi)
  assert ref.info.status_val in (1, 2)
  np.testing.assert_allclose(res.x, ref.x, atol=2e-3)


@needs_daqp
def test_infeasible_then_relaxed_retry(dense, monkeypatch):
  """The acceleration box makes a row infeasible: reported like OSQP's primal infeasibility, then the caller's
  re-solve with the position / velocity box succeeds (dense, no OSQP)."""
  n = 4
  H, g = np.eye(n), np.zeros(n)
  rows = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0]])
  lo = np.r_[np.full(n, -0.1), 0.5, -1.0]
  hi = np.r_[np.full(n, 0.1), np.inf, np.inf]
  relaxed = (np.full(n, -1.0), np.full(n, 1.0))
  qp = WarmQP(n)
  res, resolve = qp.solve(H, g, rows, lo.copy(), hi.copy())
  assert res.info.status_val == dense_qp.PRIMAL_INFEASIBLE and res.x is None
  osqp_first, _ = _osqp(H, g, rows, lo, hi)
  assert osqp_first.info.status_val not in (1, 2)  # OSQP agrees
  v, ok, res = _caller(WarmQP(n), H, g, rows, lo, hi, relaxed)
  assert ok and res.info.solver == "daqp"
  np.testing.assert_allclose(v, [0.5, 0, 0, 0], atol=1e-12)
  s = dense_qp.stats()
  assert s["infeasible"] == 2 and s["solved"] == 1 and s["resolves"] == 1 and s["fallback"] == 0
  # the same caller on the default path
  monkeypatch.setenv("TPG_QP_SOLVER", "osqp")
  v_osqp, ok_osqp, _ = _caller(WarmQP(n), H, g, rows, lo, hi, relaxed)
  assert ok_osqp
  np.testing.assert_allclose(v, v_osqp, atol=1e-4)


@needs_daqp
def test_both_infeasible_gives_zero_command(dense):
  n = 2
  H, g = np.eye(n), np.zeros(n)
  rows = np.array([[1.0, 0.0]])
  lo, hi = np.r_[-0.1, -0.1, 5.0], np.r_[0.1, 0.1, np.inf]
  v, ok, res = _caller(WarmQP(n), H, g, rows, lo, hi, (np.full(n, -1.0), np.full(n, 1.0)))
  assert not ok and np.array_equal(v, np.zeros(n)) and res.info.status_val == dense_qp.PRIMAL_INFEASIBLE


@needs_daqp
def test_repeated_resolve(dense):
  """``resolve`` may be called several times, each with new bounds on the same H, g, rows."""
  H, g, rows, lo, hi = _problem(6, 20, seed=5)
  qp = WarmQP(6, rows=4)
  res, resolve = qp.solve(H, g, rows, lo.copy(), hi.copy())
  assert res.info.status_val == 1
  for scale in (0.5, 0.8, 2.0):
    lo2, hi2 = lo.copy(), hi.copy()
    lo2[:6], hi2[:6] = -scale, scale
    lo2[6:] = np.minimum(lo2[6:], -0.0)  # x = 0 stays feasible
    r = resolve(lo2, hi2)
    fresh, _ = WarmQP(6).solve(H, g, rows, lo2.copy(), hi2.copy())
    np.testing.assert_array_equal(r.x, fresh.x)
    ref, _ = _osqp(H, g, rows, lo2, hi2)
    np.testing.assert_allclose(r.x, ref.x, atol=2e-3)
  assert dense_qp.stats()["resolves"] == 3
  assert qp.dense_stats["attempts"] == 4 and qp.dense_stats["solved"] == 4


@needs_daqp
def test_reduced_qp_uses_dense_path(dense):
  """ReducedQP (TPG_QP_REDUCE) goes through WarmQP.solve and so through the dense path too."""
  from tpg.reach.qp_reduce import ReducedQP

  n, m = 6, 30
  H, g, rows, lo, hi = _problem(n, m, seed=9)
  bounds = (lo[:n], hi[:n])
  rq = ReducedQP(n, k=2)
  x, ok, status, info = rq.solve(H, g, rows, lo[n:], bounds, bounds, np.zeros(m, int), list(range(m)), lo[n:] - 0.0)
  assert ok and status == "solved"
  assert _residual(rows, lo, hi, x) < 1e-5
  assert dense_qp.stats()["solved"] >= 1


# -- fallbacks (stand-in solver; daqp not needed) ---------------------------------------------------------------
def _fake(monkeypatch, fn):
  monkeypatch.setattr(dense_qp, "_import_daqp", lambda: SimpleNamespace(solve=fn))


def _assert_same_as_osqp(H, g, rows, lo, hi, res, resolve):
  ref, ref_resolve = _osqp(H, g, rows, lo, hi, cap=4)
  assert np.array_equal(res.x, ref.x) and res.info.status_val == ref.info.status_val
  assert not hasattr(res.info, "solver")
  lo2, hi2 = lo.copy(), hi.copy()
  lo2[:6], hi2[:6] = -2.0, 2.0
  np.testing.assert_array_equal(resolve(lo2, hi2).x, ref_resolve(lo2.copy(), hi2.copy()).x)


def _raise(*a, **k):
  raise RuntimeError("solver crashed")


@pytest.mark.parametrize(
  "reason,fn",
  [
    ("exception", _raise),
    ("nonfinite", lambda H, f, A, bu, bl, s: (np.full(len(f), np.nan), 0.0, 1, {"lam": np.zeros(len(bu))})),
    ("flag", lambda H, f, A, bu, bl, s: (np.zeros(len(f)), 0.0, -4, {"lam": np.zeros(len(bu))})),
    ("flag", lambda H, f, A, bu, bl, s: (np.zeros(len(f)), 0.0, -5, {"lam": np.zeros(len(bu))})),
    # feasible (x = 0 is) but not optimal: fails stationarity
    ("inaccurate", lambda H, f, A, bu, bl, s: (np.zeros(len(f)), 0.0, 1, {"lam": np.zeros(len(bu))})),
    # outside the box by 1e-3
    ("inaccurate", lambda H, f, A, bu, bl, s: (bu[: len(f)] + 1e-3, 0.0, 1, {"lam": np.zeros(len(bu))})),
  ],
)
def test_fallback_to_osqp(dense, monkeypatch, reason, fn):
  _fake(monkeypatch, fn)
  H, g, rows, lo, hi = _problem(6, 10, seed=1)
  lo[6:] = np.minimum(lo[6:], 0.0)
  res, resolve = WarmQP(6, rows=4).solve(H, g, rows, lo.copy(), hi.copy())  # (capacity grows on the fallback)
  _assert_same_as_osqp(H, g, rows, lo, hi, res, resolve)
  s = dense_qp.stats()
  assert s[f"fallback_{reason}"] == 2 and s["fallback"] == 2 and s["solved"] == 0  # solve and resolve


def test_fallback_missing_dependency(dense, monkeypatch):
  def missing():
    raise ImportError("daqp")

  monkeypatch.setattr(dense_qp, "_import_daqp", missing)
  H, g, rows, lo, hi = _problem(6, 10, seed=2)
  res, resolve = WarmQP(6, rows=4).solve(H, g, rows, lo.copy(), hi.copy())
  _assert_same_as_osqp(H, g, rows, lo, hi, res, resolve)
  assert dense_qp.stats()["fallback_missing"] == 2


def test_missing_dependency_warns_once(dense, monkeypatch):
  import builtins

  real = builtins.__import__

  def no_daqp(name, *a, **k):
    if name == "daqp":
      raise ImportError(name)
    return real(name, *a, **k)

  monkeypatch.setattr(builtins, "__import__", no_daqp)
  H, g, rows, lo, hi = _problem()
  with pytest.warns(UserWarning, match="daqp is not installed"):
    WarmQP(6).solve(H, g, rows, lo.copy(), hi.copy())
  import warnings

  with warnings.catch_warnings():
    warnings.simplefilter("error", UserWarning)
    res, _ = WarmQP(6).solve(H, g, rows, lo.copy(), hi.copy())
  assert res.info.status_val in (1, 2) and dense_qp.stats()["fallback_missing"] == 2


def test_inaccurate_after_clipping(dense, monkeypatch):
  """x outside the box by less than the tolerance, but a steep row is violated once x is clipped into the box (as
  the callers do): rejected."""
  n = 2
  H, g = np.eye(n), np.zeros(n)
  rows = np.array([[1e4, 0.0]])
  lo, hi = np.r_[-1.0, -1.0, 4e-3], np.r_[0.0, 1.0, np.inf]
  x_bad = np.array([5e-7, 0.0])  # box: 5e-7 over (tolerance 1e-6); row: 5e-3 >= 4e-3 before clipping, 0 after
  lam = np.zeros(3)
  assert dense_qp.check(H, g, rows, lo, hi, x_bad, lam, 1e-6, 1e30) == "inaccurate"
  assert dense_qp.check(H, g, rows, lo, hi, np.clip(x_bad, lo[:n], hi[:n]), lam, 1e-6, 1e30) == "inaccurate"
  _fake(monkeypatch, lambda *a: (x_bad.copy(), 0.0, 1, {"lam": lam.copy()}))
  res, _ = WarmQP(n).solve(H, g, rows, lo.copy(), hi.copy())
  ref, _ = WarmQP(n)._solve_osqp(H, g, rows, lo.copy(), hi.copy())
  assert res.info.status_val == ref.info.status_val and dense_qp.stats()["fallback_inaccurate"] == 1


def test_wrong_multiplier_sign_rejected():
  """Stationarity alone is not enough: a multiplier on a bound that is not active is rejected."""
  n = 1
  H, g = np.eye(n), np.array([-0.5])  # optimum x = 0.5 inside [-1, 1]
  rows = np.zeros((0, n))
  lo, hi = np.array([-1.0]), np.array([1.0])
  assert dense_qp.check(H, g, rows, lo, hi, np.array([0.5]), np.array([0.0]), 1e-9, 1e-9) is None
  # x = 0.2 with a multiplier on the (inactive) upper bound balancing the gradient: stationary, wrong active set
  assert dense_qp.check(H, g, rows, lo, hi, np.array([0.2]), np.array([0.6]), 1e-9, 1e-9) == "inaccurate"


def test_bad_input_left_to_osqp(dense, monkeypatch):
  """lo > hi (or NaN) goes to OSQP untouched, so the default path's behaviour (here OSQP's error) is kept."""
  _fake(monkeypatch, lambda *a: pytest.fail("dense solver called on bad input"))
  H, g, rows, lo, hi = _problem()
  lo[0], hi[0] = 0.5, 0.4

  def outcome(fn):
    try:
      r, _ = fn()
      return ("ok", r.info.status_val)
    except Exception as e:  # noqa: BLE001
      return ("raise", type(e))

  got = outcome(lambda: WarmQP(6).solve(H, g, rows, lo.copy(), hi.copy()))
  ref = outcome(lambda: WarmQP(6)._solve_osqp(H, g, rows, lo.copy(), hi.copy()))
  assert got == ref
  assert dense_qp.stats()["fallback_bad_input"] == 1


# -- end to end on the reach controller ----------------------------------------------------------------------
@needs_daqp
@needs_assets
def test_reach_controller_daqp_matches_osqp(monkeypatch):
  """Same states through the full legacy reach QP with both solvers (the OSQP command drives the state)."""
  from dataclasses import replace

  from tpg.heatmap.affordance import Heatmap
  from tpg.reach.controller import ReachController, ReachParams
  from tpg.sim import scene

  asset = ycb.load("tomato_soup_can")
  hm = Heatmap.load(asset.dir / "heatmap.npz")
  boxes = tuple(((0.53, y, z), (0.004, 0.03, 0.03)) for y in (-0.09, -0.03, 0.03, 0.09) for z in (0.03, 0.09, 0.15))
  monkeypatch.setenv("TPG_QP_RATE", "100")
  ctrls = {s: ReachController(asset, hm, replace(ReachParams(), boxes=boxes)) for s in ("osqp", "daqp")}
  T = scene.resting_pose(asset, [0.42, 0.03], yaw=0.5)
  q = np.concatenate([scene.ARM_HOME, ctrls["osqp"].q_hand_nominal[:12]])
  dense_qp.reset_stats()
  worst, solves = 0.0, 0
  for _ in range(300):
    out = {}
    for s, c in ctrls.items():
      monkeypatch.setenv("TPG_QP_SOLVER", s)
      out[s] = c.step(q, T)
    ctrls["daqp"]._qdot_prev = ctrls["osqp"]._qdot_prev.copy()  # (same acceleration box next tick)
    assert ctrls["daqp"].last_solve[0] == ctrls["osqp"].last_solve[0]
    worst = max(worst, float(np.abs(out["daqp"][0] - out["osqp"][0]).max()))
    solves += 1
    q = q + out["osqp"][0] * ctrls["osqp"].p.dt
    if out["osqp"][1].handoff:
      break
  s = dense_qp.stats()
  assert s["attempts"] > 0 and s["fallback"] == 0
  assert worst < 0.02  # OSQP's tolerance (eps 1e-5) on the commands
