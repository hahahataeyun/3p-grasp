"""Predictive QP rollouts (tpg.deploy.rollout): detached snapshots, equivalence with the live controllers, stall
prediction, candidate search and proposal validation."""

import json
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from tpg.objects import ycb

pytestmark = pytest.mark.skipif(
  not (ycb.OUT_DIR / "tomato_soup_can" / "heatmap.npz").exists(),
  reason="YCB assets not built (run tpg.objects.ycb and scripts/build_heatmaps.py)",
)


@pytest.fixture(scope="module")
def can():
  from tpg.heatmap.affordance import Heatmap
  from tpg.sim import scene

  asset = ycb.load("tomato_soup_can")
  return asset, Heatmap.load(asset.dir / "heatmap.npz"), scene.resting_pose(asset, [0.42, 0.03], yaw=0.5)


def _reach(can, boxes=(), ticks=0):
  from tpg.reach.controller import ReachController, ReachParams
  from tpg.sim import scene

  asset, hm, T = can
  ctrl = ReachController(asset, hm, replace(ReachParams(), boxes=tuple(boxes)))
  q = np.concatenate([scene.ARM_HOME, ctrl.q_hand_nominal[:12]])
  for _ in range(ticks):
    qdot, _ = ctrl.step(q, T)
    q = q + qdot * ctrl.p.dt
  return ctrl, q, T


def _wall_carry(can, side: float):
  """Palm carried 25 cm sideways at home height, a wall in the way whose top is 12 cm below the palm. side=-1: the
  arm is clear of the wall; side=+1: the wall overlaps the arm from the start."""
  from tpg.heatmap.affordance import Heatmap
  from tpg.reach.carry import Box, CarryController
  from tpg.reach.controller import ReachController
  from tpg.sim import scene

  asset, hm, _ = can
  reach = ReachController(asset, hm)
  qa = np.array(scene.ARM_HOME, float)
  qh = np.array(scene.nominal_hand_pose(), float)
  P = CarryController(reach, []).palm_pose(qa, qh)
  p = P[:3, 3]
  goal = P.copy()
  goal[1, 3] += side * 0.25
  top = p[2] - 0.12
  wall = Box((p[0], p[1] + side * 0.12, top / 2.0), (0.30, 0.01, top / 2.0), name="wall")
  ctrl = CarryController(reach, [wall])
  ctrl.attach(qa, qh, None)
  for _ in range(300):
    qdot, st = ctrl.step(qa, qh, goal, through=True)
    qa = qa + qdot * ctrl.p.dt
    if st.pos_error < 0.03:
      break
  del Heatmap
  return ctrl, qa, qh, goal


def _json(res):
  json.dumps(res, allow_nan=False)  # JSON-safe: no numpy types, no NaN / inf


def test_snapshot_is_fast_and_detached(can):
  from tpg.deploy import rollout

  ctrl, q, T = _reach(can, ticks=40)
  before = dict(qpos=ctrl.data.qpos.copy(), qp=ctrl._qp, qdot=ctrl._qdot_prev.copy(), prev=ctrl._prev_index,
                scores=ctrl._scores, via=ctrl.via_offset, fine=ctrl._fine_time, cache=ctrl._box_cache)
  t = time.perf_counter()
  snap = rollout.snapshot_reach(ctrl, q, T)
  assert time.perf_counter() - t < 0.005
  assert snap.reach_state["_qdot_prev"] is not ctrl._qdot_prev  # dynamic arrays copied
  assert snap.reach_state["object_tree"] is ctrl.object_tree  # geometry shared
  assert "data" not in snap.reach_state and "_qp" not in snap.reach_state
  res = rollout.evaluate(snap, dict(action="reach_offset", xyz=[0.0, 0.0, 0.05], duration=0.3), mode="inline", horizon=0.4)
  _json(res)
  assert np.array_equal(ctrl.data.qpos, before["qpos"]) and ctrl._qp is before["qp"]
  assert np.array_equal(ctrl._qdot_prev, before["qdot"]) and ctrl._prev_index == before["prev"]
  assert ctrl._scores is before["scores"] and ctrl.via_offset is None and ctrl._fine_time == before["fine"]
  assert ctrl._box_cache is before["cache"]


def test_reach_rollout_matches_live_controller(can):
  """The rollout is the real controller: its trace equals the live controller's under the same proposal and release
  rule."""
  from tpg.deploy import rollout
  from tpg.reach.controller import _hold_ticks

  ctrl, q, T = _reach(can, ticks=30)
  prop = dict(action="reach_offset", xyz=[0.03, 0.0, 0.06], duration=0.3)
  res = rollout.evaluate(rollout.snapshot_reach(ctrl, q, T), prop, mode="thread", horizon=0.6)
  trace = res["validated"]["metrics"]["trace_mm"]
  period = _hold_ticks(ctrl.p) * ctrl.p.dt
  ctrl.set_via_offset(prop["xyz"])
  live, st = [], None
  for k in range(int(round(0.6 / period))):
    t = k * period
    if ctrl.via_offset is not None and st is not None and (t >= 0.3 - 1e-9 or st.via_error < rollout.RELEASE_TOL_REACH):
      ctrl.set_via_offset(None)
    qdot, st = ctrl._solve(q, T, period)
    live.append((t, 1e3 * st.tip_error.max()))
    if st.handoff:
      break
    if not st.converged:
      q = q + qdot * period
  live = dict((round(t, 3), e) for t, e in live)
  assert len(trace) >= 5
  for t, e in trace:
    assert abs(live[round(t, 3)] - e) < 0.2, (t, e, live[round(t, 3)])


def test_free_reach_predicts_no_stall(can):
  from tpg.deploy import rollout

  ctrl, q, T = _reach(can)
  res = rollout.evaluate(rollout.snapshot_reach(ctrl, q, T), mode="thread")
  _json(res)
  assert res["predicted_stall"] is False and res["proposal"] is None and res["candidates"] == []
  nom = res["nominal"]
  assert nom["progress"] > 0.05 and not nom["new_penetration"] and nom["qp_fail_frac"] == 0.0


def test_reach_proposal_validation(can):
  from tpg.deploy import rollout

  ctrl, q, T = _reach(can, ticks=20)
  snap = rollout.snapshot_reach(ctrl, q, T)
  for bad in (dict(action="carry_waypoint", xyz=[0.4, 0.0, 0.3], duration=0.5),
              dict(action="reach_offset", xyz=[0.0, float("nan"), 0.0], duration=0.5),
              dict(action="reach_offset", xyz=[0.0, 0.0, 0.5], duration=0.5),
              dict(action="reach_direction", xyz=[0.0, 0.0, 0.0], duration=0.5),
              dict(action="reach_offset", xyz=[0.0, 0.0, 0.05], duration=-1.0),
              "up"):
    res = rollout.evaluate(snap, bad, mode="inline", horizon=0.2)
    _json(res)
    assert res["validated"]["valid"] is False and res["validated"]["accepted"] is False
    assert res["proposal"] is None and res["validated"]["reason"].startswith("invalid")
  res = rollout.evaluate(snap, dict(action="reach_direction", xyz=[0.0, 0.0, 2.0], duration=0.3, distance=0.05),
                         mode="inline", horizon=0.4)
  _json(res)
  v = res["validated"]
  assert v["valid"] and v["proposal"]["xyz"] == [0.0, 0.0, 1.0] and v["metrics"]["released_at"] is not None
  if v["accepted"]:
    assert res["apply"]["via_offset"] == pytest.approx([0.0, 0.0, 0.05])


def test_evaluate_in_background_while_live_controller_steps(can):
  """evaluate on a background thread, the live controller stepping meanwhile: same result as an undisturbed run."""
  from tpg.deploy import rollout

  ctrl, q, T = _reach(can, ticks=20)
  snap = rollout.snapshot_reach(ctrl, q, T)
  ref = rollout.evaluate(snap, mode="inline", horizon=0.5)
  out = {}
  th = threading.Thread(target=lambda: out.update(res=rollout.evaluate(snap, mode="thread", horizon=0.5)))
  th.start()
  while th.is_alive():
    qdot, _ = ctrl.step(q, T)
    q = q + qdot * ctrl.p.dt
  th.join()
  assert out["res"]["nominal"]["trace_mm"] == ref["nominal"]["trace_mm"]


def test_reach_stall_is_predicted_and_candidates_judged(can):
  from tpg.deploy import rollout

  _, _, T = can
  board = ((float(T[0, 3]), float(T[1, 3]), 0.20), (0.07, 0.07, 0.004))  # above the can, wider than the hand
  ctrl, q, T = _reach(can, boxes=[board], ticks=300)
  res = rollout.evaluate(rollout.snapshot_reach(ctrl, q, T), mode="process", budget=10.0)
  _json(res)
  assert res["predicted_stall"] and "box" in res["stall_reason"]
  assert 1 <= len(res["candidates"]) <= 8
  for c in res["candidates"]:
    assert c["proposal"]["action"] == "reach_offset" and 0.0 < c["proposal"]["duration"] <= 1.0
    assert isinstance(c["accepted"], bool) and (c["accepted"] or c["reason"])
  if res["proposal"] is not None:
    assert any(c["accepted"] and c["proposal"] == res["proposal"] for c in res["candidates"])


def test_carry_stall_waypoint_frees_the_live_controller(can):
  from tpg.deploy import rollout

  ctrl, qa, qh, goal = _wall_carry(can, side=-1.0)
  res = rollout.evaluate(rollout.snapshot_carry(ctrl, qa, qh, goal, through=True), mode="process", budget=10.0)
  _json(res)
  assert res["predicted_stall"] and "wall" in res["stall_reason"]
  prop = res["proposal"]
  assert prop is not None and prop["action"] == "carry_waypoint"
  assert prop["xyz"] == res["apply"]["waypoint"]
  # Applied to the live controller with the release rule, the waypoint gets the palm past the wall.
  wp = goal.copy()
  wp[:3, 3] = prop["xyz"]
  active, st = True, None
  for k in range(200):
    pos = ctrl.frame(qa, qh)[:3, 3]
    if active and (k * ctrl.p.dt >= prop["duration"] or np.linalg.norm(pos - wp[:3, 3]) < rollout.RELEASE_TOL_CARRY):
      active = False
    qdot, st = ctrl.step(qa, qh, wp if active else goal, through=True)
    qa = qa + qdot * ctrl.p.dt
    if not active and st.pos_error < 0.03:
      break
  assert st.pos_error < 0.03
  # The supervisor's own proposal is validated the same way.
  res2 = rollout.evaluate(rollout.snapshot_carry(*_wall_carry(can, side=-1.0)[:3], goal, through=True), prop,
                          mode="process", budget=10.0)
  assert res2["validated"]["accepted"] and res2["proposal"] == prop


def test_carry_candidates_infeasible_when_the_qp_fails(can):
  from tpg.deploy import rollout

  ctrl, qa, qh, goal = _wall_carry(can, side=1.0)
  res = rollout.evaluate(rollout.snapshot_carry(ctrl, qa, qh, goal, through=True), mode="thread", max_candidates=2,
                         horizon=0.4)
  _json(res)
  assert res["predicted_stall"] and res["proposal"] is None
  assert res["candidates"] and all(c["reason"].startswith("infeasible") for c in res["candidates"])
