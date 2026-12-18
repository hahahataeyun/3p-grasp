"""Reduced-row QP (TPG_QP_REDUCE), Scene backends (TPG_QP_BACKEND) and ReachController.set_via_offset."""

import sys
import types

import numpy as np
import pytest

from tpg.objects import ycb

HAVE_ASSETS = (ycb.OUT_DIR / "tomato_soup_can" / "heatmap.npz").exists()
needs_assets = pytest.mark.skipif(not HAVE_ASSETS, reason="YCB assets not built")


# -- ReducedQP on small synthetic problems ---------------------------------------------------------------------
def _problem(n=4, seed=0):
  rng = np.random.default_rng(seed)
  M = rng.normal(size=(n, n))
  H = M @ M.T + 0.1 * np.eye(n)
  g = -H @ rng.normal(size=n)  # unconstrained optimum away from 0
  lower, upper = np.full(n, -2.0), np.full(n, 2.0)
  return H, g, (lower, upper), (lower, upper)


def _full_solution(H, g, rows, lo_rows, bounds):
  from tpg.reach.controller import WarmQP

  qp = WarmQP(len(g), rows=max(8, len(rows)))
  res, _ = qp.solve(H, g, rows, np.r_[bounds[0], lo_rows], np.r_[bounds[1], np.full(len(rows), np.inf)])
  return np.clip(res.x, *bounds)


def test_reduced_matches_full_and_keeps_k_per_group():
  from tpg.reach.qp_reduce import ReducedQP

  H, g, b, rb = _problem()
  rng = np.random.default_rng(1)
  m = 40
  rows = rng.normal(size=(m, 4)) * 0.05
  lo_rows = np.full(m, -0.5)  # all slack
  group = np.r_[np.full(5, -1), np.repeat(np.arange(7), 5)]
  key = [None] * 5 + [(int(gr), i) for i, gr in enumerate(group[5:])]
  slack = rng.uniform(0.0, 0.05, size=m)
  q = ReducedQP(4)
  x, ok, status, info = q.solve(H, g, rows, lo_rows, b, rb, group, key, slack)
  assert ok and info["retries"] == 0 and not info["fallback"]
  assert info["active"] == 5 + 7 * 3  # non-box rows + 3 per group
  np.testing.assert_allclose(x, _full_solution(H, g, rows, lo_rows, b), atol=1e-4)
  assert np.all(rows @ x >= lo_rows - 1e-4)


def test_inactive_violation_is_added_and_retried():
  from tpg.reach.qp_reduce import ReducedQP

  H, g, b, rb = _problem()
  x_free = _full_solution(H, g, np.zeros((0, 4)), np.zeros(0), b)
  n = 4
  # One group of 4 rows: three slack rows with the smallest slack, one with larger slack that the unconstrained
  # optimum violates.
  a = -x_free / np.linalg.norm(x_free)
  rows = np.vstack([np.eye(n)[:3] * 1e-3, a])
  lo_rows = np.r_[np.full(3, -1.0), -0.5 * np.linalg.norm(x_free)]
  group = np.zeros(4, int)
  key = [(0, i) for i in range(4)]
  slack = np.array([0.001, 0.002, 0.003, 0.05])
  q = ReducedQP(n)
  x, ok, _, info = q.solve(H, g, rows, lo_rows, b, rb, group, key, slack)
  assert ok and info["retries"] == 1 and info["added"] == 1 and not info["fallback"]
  assert rows[3] @ x >= lo_rows[3] - 1e-4
  np.testing.assert_allclose(x, _full_solution(H, g, rows, lo_rows, b), atol=1e-4)
  assert (0, 3) in q.prev_keys  # stays active on the next solve
  assert q.initial_active(group, key, slack).all()
  assert q.stats["retries"] == 1 and q.stats["rows_added"] == 1


def test_fallback_after_max_retries(monkeypatch):
  from tpg.reach.qp_reduce import ReducedQP

  H, g, b, rb = _problem()
  x_free = _full_solution(H, g, np.zeros((0, 4)), np.zeros(0), b)
  # Rows each cut off part of the optimum after the previous one is added: with max_retries=0 the first
  # violation goes straight to the full problem.
  a = -x_free / np.linalg.norm(x_free)
  rows = np.vstack([np.eye(4)[:3] * 1e-3, a])
  lo_rows = np.r_[np.full(3, -1.0), -0.5 * np.linalg.norm(x_free)]
  q = ReducedQP(4, max_retries=0)
  x, ok, _, info = q.solve(H, g, rows, lo_rows, b, rb, np.zeros(4, int), [(0, i) for i in range(4)],
                           np.array([0.001, 0.002, 0.003, 0.05]))
  assert ok and info["fallback"] and info["active"] == 4 and q.stats["fallbacks"] == 1
  np.testing.assert_allclose(x, _full_solution(H, g, rows, lo_rows, b), atol=1e-4)


def test_fail_closed_on_violation_left_by_clipping():
  from tpg.reach.qp_reduce import ReducedQP

  # Non-box row requiring x0 >= 0.5 while the acceleration bound caps x0 at 0.1 and the relaxed bound allows it:
  # the QP is infeasible with the acceleration bound and feasible after relaxation; then make the relaxed bound
  # too tight as well so that OSQP fails and the result is zero.
  n = 2
  H, g = np.eye(n), np.zeros(n)
  rows, lo_rows = np.array([[1.0, 0.0]]), np.array([0.5])
  b = (np.full(n, -0.1), np.full(n, 0.1))
  rb = (np.full(n, -1.0), np.full(n, 1.0))
  q = ReducedQP(n)
  x, ok, _, info = q.solve(H, g, rows, lo_rows, b, rb, [-1], [None], [0.0])
  assert ok and info["relaxed"] and x[0] == pytest.approx(0.5, abs=1e-3)
  x, ok, _, info = q.solve(H, g, rows, lo_rows, b, b, [-1], [None], [0.0])
  assert not ok and np.all(x == 0.0)

  # A solution that violates a row by more than fail_tol after clipping is replaced by zero.
  q = ReducedQP(n, fail_tol=1e-4)
  q._propose = lambda *a, **k: (np.array([0.1, 0.0]), True, types.SimpleNamespace(info=types.SimpleNamespace(status="solved", status_val=1)), False)
  x, ok, status, info = q.solve(H, g, rows, lo_rows, b, rb, [-1], [None], [0.0])
  assert not ok and info["fail_closed"] and status.startswith("fail_closed") and np.all(x == 0.0)
  assert q.stats["fail_closed"] == 1


def test_empty_rows():
  from tpg.reach.qp_reduce import ReducedQP

  H, g, b, rb = _problem()
  x, ok, _, info = ReducedQP(4).solve(H, g, np.zeros((0, 4)), np.zeros(0), b, rb, [], [], np.zeros(0))
  assert ok and info["active"] == 0 and info["max_violation"] == 0.0


# -- controller / carry integration (fake Scene) -----------------------------------------------------------------
class FakeScene:
  """Same rows as the legacy path (BoxArray.near + _oriented_box_rows), through the Scene interface."""

  made = 0

  def __init__(self, boxes, backend):
    from tpg.reach.controller import BoxArray

    FakeScene.made += 1
    self.backend = backend
    self.specs = [(b.centre, b.half, b.rot) if hasattr(b, "centre") else tuple(b[:3]) for b in boxes]
    self.arr = BoxArray(self.specs)

  def query(self, points, radius, dist_max, sphere=None):
    from tpg.reach.controller import _bounding_sphere, _oriented_box_rows

    sphere = sphere if sphere is not None else _bounding_sphere(points)
    out = []
    for k in self.arr.near(sphere[0], sphere[1], dist_max + radius):
      for d, n, j in _oriented_box_rows(points, self.specs[k], dist_max + radius, sphere=sphere):
        out.append((int(k), d, n, j))
    return out


@pytest.fixture
def fake_geometry(monkeypatch):
  from tpg.reach.controller import _cloud_distance

  mod = types.ModuleType("tpg.reach.geometry")
  mod.Scene = FakeScene
  mod.cloud_distance = lambda cache, *a, **k: _cloud_distance(*a, **k)  # (the native object-cloud query's stand-in)
  monkeypatch.setitem(sys.modules, "tpg.reach.geometry", mod)
  FakeScene.made = 0
  return mod


def _tiles(cx=0.42, cy=0.03, tile=0.03):
  """A bin-like shell of thin tiles around the object (back wall and two side walls), so that each link near a
  wall sees several boxes; the last tile carries a rotation (9 values)."""
  out = []
  for y in np.arange(-0.12, 0.12 + 1e-9, 2 * tile):
    for z in np.arange(tile, 0.24, 2 * tile):
      out.append(((cx + 0.11, cy + y, z), (0.004, tile, tile)))
  for s in (-1, 1):
    for x in np.arange(-0.09, 0.09 + 1e-9, 2 * tile):
      for z in np.arange(tile, 0.24, 2 * tile):
        out.append(((cx + x, cy + s * 0.13, z), (tile, 0.004, tile)))
  c, h = out[-1]
  out[-1] = (c, h, np.eye(3).ravel())
  return out


def _controller(boxes=(), **kw):
  from dataclasses import replace

  from tpg.heatmap.affordance import Heatmap
  from tpg.reach.controller import ReachController, ReachParams

  asset = ycb.load("tomato_soup_can")
  ctrl = ReachController(asset, Heatmap.load(asset.dir / "heatmap.npz"), replace(ReachParams(), boxes=tuple(boxes), **kw))
  return asset, ctrl


@needs_assets
def test_env_selection(monkeypatch):
  from tpg.reach import controller as C

  monkeypatch.delenv("TPG_QP_BACKEND", raising=False)
  monkeypatch.delenv("TPG_QP_REDUCE", raising=False)
  assert C.qp_backend() == "legacy" and not C.qp_reduce()
  monkeypatch.setenv("TPG_QP_BACKEND", "esdf")
  monkeypatch.setenv("TPG_QP_REDUCE", "1")
  assert C.qp_backend() == "esdf" and C.qp_reduce()
  monkeypatch.setenv("TPG_QP_BACKEND", "nope")
  with pytest.raises(ValueError):
    C.qp_backend()


@needs_assets
def test_scene_backend_matches_legacy(fake_geometry):
  from tpg.sim import scene

  asset, legacy = _controller(_tiles())
  _, fast = _controller(_tiles())
  fast.qp_backend = "fast"
  T = scene.resting_pose(asset, [0.42, 0.03], yaw=0.5)
  q = np.concatenate([scene.ARM_HOME, legacy.q_hand_nominal[:12]])
  boxes_seen = 0
  for _ in range(60):
    v1, s1 = legacy.step(q, T)
    v2, s2 = fast.step(q, T)
    np.testing.assert_allclose(v2, v1, atol=1e-9)
    assert legacy._last_rows[0] == fast._last_rows[0]
    boxes_seen += sum(" vs box " in lab for lab in fast._last_rows[0])
    q = q + v1 * legacy.p.dt
  assert boxes_seen > 0  # the test exercised box rows
  assert FakeScene.made == 1  # cached across ticks (same tuple)


@needs_assets
def test_reduced_reach_respects_all_rows(fake_geometry):
  from tpg.sim import scene

  asset, ref = _controller(_tiles())
  _, red = _controller(_tiles())
  red.qp_backend, red.qp_reduce = "fast", True
  T = scene.resting_pose(asset, [0.42, 0.03], yaw=0.5)
  q = np.concatenate([scene.ARM_HOME, red.q_hand_nominal[:12]])
  worst = 0.0
  for _ in range(400):
    v_ref, _ = ref.step(q, T)  # legacy full QP at the same state
    ref._qdot_prev = red._qdot_prev.copy()  # (same acceleration bound next tick)
    v, st = red.step(q, T)
    if red._held[0] == 0:
      info = red._rqp.last
      assert red.last_solve[2] == info["total"]
      if red.last_solve[0]:
        assert info["max_violation"] <= 1e-4
        worst = max(worst, float(np.abs(v - v_ref).max()))
    q = q + v * red.p.dt
    if st.handoff:
      break
  stats = red.qp_stats()
  assert stats["solves"] > 0 and stats["active_rows"] < stats["total_rows"]  # rows were actually dropped
  assert worst < 0.02  # same command as the full QP up to solver tolerance
  assert st.handoff


@needs_assets
def test_via_offset():
  from tpg.sim import scene

  asset, ctrl = _controller()
  T = scene.resting_pose(asset, [0.42, 0.03], yaw=0.5)
  q = np.concatenate([scene.ARM_HOME, ctrl.q_hand_nominal[:12]])
  ctrl.step(q, T)
  assert ctrl._held is not None
  ctrl.set_via_offset([0.0, 0.0, 0.08])
  assert ctrl._held is None
  via_errors = []
  for _ in range(500):
    qdot, st = ctrl.step(q, T)
    assert not st.handoff and not st.reselect and not st.converged
    via_errors.append(st.via_error)
    q = q + qdot * ctrl.p.dt
  assert via_errors[-1] < 0.03 < via_errors[0]
  assert st.tip_error.min() > 0.05  # held off the goals by the offset
  ctrl.set_via_offset(None)
  assert ctrl._via_done and ctrl.via_offset is None
  for _ in range(600):
    qdot, st = ctrl.step(q, T)
    assert st.via_error is None
    q = q + qdot * ctrl.p.dt
    if st.handoff:
      break
  assert st.handoff
  ctrl.set_via_offset([0.0, 0.0, 0.05])
  ctrl.reset()
  assert ctrl.via_offset is None
  with pytest.raises(ValueError):
    ctrl.set_via_offset([np.nan, 0.0, 0.0])


@needs_assets
def test_carry_last_solve_and_reduce(fake_geometry):
  from tpg.reach.carry import Box, CarryController
  from tpg.sim import scene

  _, reach = _controller()
  boxes = [Box(centre=c, half=h, name=f"t{i}") for i, (c, h, *_) in enumerate(_tiles(0.35, 0.0))]
  runs = {}
  for mode in ("legacy", "reduce"):
    carry = CarryController(reach, boxes)
    if mode == "reduce":
      carry.qp_backend, carry.qp_reduce = "fast", True
    q_arm, q_hand = np.array(scene.ARM_HOME, float), reach.q_hand_nominal.copy()
    carry.attach(q_arm, q_hand, None)
    T_goal = carry.frame(q_arm, q_hand).copy()
    T_goal[:3, 3] += [0.10, 0.0, -0.05]
    errs = []
    for _ in range(150):
      qdot, st = carry.step(q_arm, q_hand, T_goal)
      ok, status, count = carry.last_solve
      assert isinstance(ok, bool) and isinstance(status, str) and count >= 0
      q_arm = q_arm + qdot * carry.p.dt
      errs.append(st.pos_error)
    runs[mode] = (q_arm, errs[-1], carry)
  assert runs["legacy"][2].qp_stats() == {}
  assert runs["reduce"][2].qp_stats()["solves"] > 0
  assert abs(runs["reduce"][1] - runs["legacy"][1]) < 5e-3
