"""Clock-driven monitor tests. No Isaac, Herdr or robot connection."""
import json
from queue import SimpleQueue
from types import SimpleNamespace

import numpy as np
import pytest

from tpg.deploy.supervisor import KEYS, Mailbox, Supervisor, bounded, for_backend


def monitor(phase="reach"):
  workers = SimpleNamespace(**{k: SimpleQueue() for k in ("jobs", "results", "messages", "replies")})
  s = Supervisor(workers, "mock")
  s.begin(phase)
  return s


def tick(s, t, score=.1, ok=True, held=0):
  ctrl = SimpleNamespace(_held=[held], last_solve=(ok, "", 0))
  s.observe(t, ctrl, score, np.zeros(3), np.ones(3), lambda: "snapshot")


def events(s):
  return [s.w.messages.get_nowait() for _ in range(s.w.messages.qsize())]


def answer(s, proposal):
  return {**{k: s.pending[k] for k in KEYS}, "proposal": proposal}


def test_isaac_only(monkeypatch):
  monkeypatch.setenv("TPG_SUPERVISOR", "astra")
  assert for_backend(SimpleNamespace()) is None
  monkeypatch.delenv("TPG_SUPERVISOR")
  assert for_backend(SimpleNamespace(is_isaac_sim=True)) is None


@pytest.mark.parametrize("delay", [.1, 2, 20, None])
@pytest.mark.parametrize("phase", ["reach", "carry"])
def test_async_latency_and_no_answer(tmp_path, delay, phase):
  s = monitor(phase)
  now = 0.
  mail = Mailbox(tmp_path, delay, lambda: now)
  # The evaluation is deliberately blocked for the whole move. No catch-up bursts.
  for i in range(2201):
    now = i / 100
    if i % 5 == 0:
      for reply in mail.poll():
        s.w.replies.put(reply)
    tick(s, now)
    if i == 80:
      mail.send(next(e for e in events(s) if e["event"] == "request"))
    assert s.active is None
  assert s.w.jobs.qsize() == 1
  assert len(list(tmp_path.glob("req_*"))) == 1
  assert len(list(tmp_path.glob("resp_*"))) == int(delay is not None)
  assert (s.validate is not None) == (delay in (.1, 2))
  if delay == 20:
    assert "rejected" in [e["event"] for e in events(s)]


def test_progress_and_infeasible_counts():
  s = monitor()
  for i in range(5):
    tick(s, i * .01, ok=False, held=i % 2)
  assert s.pending and s.bad == 3
  assert [e["event"] for e in events(s)].count("infeasible") == 1
  tick(s, .1, score=.091)
  tick(s, .85, score=.09)
  assert not s.stalled
  tick(s, .90, score=.09)
  assert s.stalled


@pytest.mark.parametrize("key", KEYS)
def test_stale_duplicate_and_cancel(key):
  s = monitor()
  tick(s, 0.)
  tick(s, .8)
  resp = answer(s, {"action": "cancel"})
  s.w.replies.put({**resp, key: "old"})
  tick(s, .85)
  assert not s.cancelled
  s.w.replies.put(resp)
  s.w.replies.put(resp)
  tick(s, .90)
  assert s.cancelled
  assert [e["event"] for e in events(s)].count("rejected") == 2


@pytest.mark.parametrize("proposal,delay,event,reason", [
  (None, .1, "abstained", None),
  (None, 3.1, "rejected", "stale_or_duplicate"),
  ({}, .1, "rejected", "invalid_proposal"),
])
def test_only_fresh_null_is_abstention(proposal, delay, event, reason):
  s = monitor()
  s._request({})
  reply = answer(s, proposal)
  s.w.replies.put(reply)
  tick(s, delay)
  last = events(s)[-1]
  assert last["event"] == event and last.get("reason") == reason
  assert s.pending is None and s.active is None and s.validate is None and not s.cancelled
  if event == "abstained":
    assert last["request_id"] == reply["request_id"]


def test_detour_validated_and_goal_resumed():
  s = monitor("carry")
  s.next_eval = 0.
  tick(s, 0.)
  meta, _, _ = s.w.jobs.get_nowait()
  s.w.results.put((meta, dict(predicted_stall=True, proposal=None)))
  tick(s, .05)
  proposal = dict(action="carry_waypoint", xyz=[.07, 0, 0], duration=.5)
  s.w.replies.put(answer(s, proposal))
  tick(s, .1)
  assert s.active is None
  meta, snapshot, candidate = s.w.jobs.get_nowait()
  assert candidate == proposal and snapshot == "snapshot"
  s.w.results.put((meta, dict(predicted_stall=True, proposal=candidate)))
  tick(s, .15)
  assert s.active == proposal
  tick(s, .65)
  assert s.active is None


def test_late_rollout_and_proposal_limits():
  s = monitor()
  tick(s, 0)
  meta, _, _ = s.w.jobs.get_nowait()
  proposal = dict(action="reach_offset", xyz=[.06, 0, 0], duration=.5)
  s.invalidate("reselect")
  s.w.results.put((meta, dict(predicted_stall=True, proposal=proposal)))
  tick(s, .1)
  assert s.active is None
  for invalid in [dict(duration=2), dict(xyz=[1, 0, 0]), dict(xyz=[0, 0, np.nan]),
                  dict(action="carry_waypoint"), dict(margin=0)]:
    assert bounded("reach", proposal | invalid, np.zeros(3)) is None
  direction = dict(action="reach_direction", xyz=[1, 0, 0], duration=.5)
  assert bounded("reach", direction, np.zeros(3))["xyz"] == [.07, 0., 0.]



def test_worker_isolation_and_flush(tmp_path, monkeypatch):
  from threading import Event

  from tpg.deploy.supervisor import Workers

  started, release = Event(), Event()

  def evaluate(snapshot, proposal):
    started.set()
    release.wait(timeout=3)
    return dict(predicted_stall=False, proposal=None)

  monkeypatch.setenv("TPG_MOCK_DELAY", "0")
  workers = Workers(SimpleNamespace(evaluate=evaluate), tmp_path, "mock")
  s = Supervisor(workers, "mock")
  try:
    s.begin("reach")
    tick(s, 0)
    assert started.wait(timeout=1)
    for i in range(1, 81):
      tick(s, i * .01)
    assert s.busy and workers.results.empty()
    # Synchronize from test harness only, while the rollout worker is still blocked.
    assert workers.replies.get(timeout=1)["request_id"] == s.pending["request_id"]
    s.end("invalidated")
  finally:
    release.set()
    s.close()
  data = [json.loads(line) for line in (tmp_path / "supervisor.jsonl").read_text().splitlines()]
  assert [e["event"] for e in data] == ["started", "stalled", "request", "invalidated", "expired"]


@pytest.mark.parametrize("outcome", ["reached", "lost", "cancelled", "fallback"])
def test_mover_preserves_final_goal_and_slip_watch(monkeypatch, outcome):
  from tpg.deploy.move import Mover
  from tpg.reach.carry import CarryParams, CarryStatus

  monkeypatch.setenv("TPG_SUPERVISOR", "mock")
  s = monitor("carry")
  s.end("invalidated")
  s.w.rollout = SimpleNamespace(snapshot_carry=lambda *args: "detached")
  xyz = np.zeros(3)
  goal = np.eye(4)
  goal[0, 3] = .2
  commands = []

  def frame(*_):
    T = np.eye(4)
    T[:3, 3] = xyz
    return T

  def solve(qa, qh, target, **kw):
    commands.append(target.copy())
    return np.zeros(6), CarryStatus(np.linalg.norm(xyz-target[:3, 3]), 0, 0, .1, "box")

  def command(*_):
    if not s.w.jobs.empty():
      meta, _, _ = s.w.jobs.get_nowait()
      proposal = dict(action="carry_waypoint", xyz=[0., .06, 0.], duration=.5)
      if outcome != "fallback":
        s.w.results.put((meta, dict(predicted_stall=True, proposal=None if outcome == "cancelled" else proposal)))
    if outcome == "cancelled" and s.pending:
      s.w.replies.put(answer(s, {"action": "cancel"}))
    if s.active:
      xyz[:] = s.active["xyz"]
    elif xyz[1] > 0 and outcome == "reached":
      xyz[:] = goal[:3, 3]

  b = SimpleNamespace(is_isaac_sim=True, supervisor=s, tracked_pose=lambda: (frame(), 0),
                      read=lambda: (np.zeros(6), np.zeros(20), None), command=command)
  m = Mover.__new__(Mover)
  m.b, m.params, m.dt, m.arm_lead = b, CarryParams(), .01, .1
  m.qa, m.qh, _ = b.read()
  m.holding, m.core, m.grip_ref = True, None, np.eye(4)
  m.grip_drift = lambda: (.2 if outcome == "lost" and xyz[1] else 0, 0)
  m.ctrl = SimpleNamespace(attach=lambda *_: None, sweep=None, step=solve, frame=frame, boxes=[], carrying=True,
                           _held=None, last_solve=(True, "", 0), q_min=-np.ones(6), q_max=np.ones(6))
  result = m.move(goal)
  assert result.reached == (outcome == "reached")
  assert result.lost == (outcome == "lost")
  assert result.cancelled == (outcome == "cancelled")
  assert result.stalled == (outcome == "fallback")
  if outcome == "reached":
    assert any(t[1, 3] > 0 for t in commands)
    assert np.array_equal(commands[-1], goal)
  if outcome == "fallback":
    assert 1 <= result.seconds < 1.05


def test_reach_direction_uses_temporary_offset_and_invalidates_on_displacement():
  s = monitor()
  s.w.rollout = SimpleNamespace(snapshot_reach=lambda *_: "detached")
  ctrl = SimpleNamespace(p=SimpleNamespace(via_tol=.025, boxes=()), _held=[0],
                         last_solve=(True, "", 0), via_offset=None, tightest_rows=lambda: [],
                         reach_dir_object=np.array([0., 0., 1.]), tip_positions=lambda: np.zeros((3, 3)))
  ctrl.set_via_offset = lambda v: setattr(ctrl, "via_offset", v)
  st = SimpleNamespace(target=SimpleNamespace(index=7, points=np.ones((3, 3))),
                       tip_error=np.full(3, .12), handoff=False, via_error=None)
  T = np.eye(4)
  s.reach_tick(0, ctrl, None, T, st, True)
  meta, _, _ = s.w.jobs.get_nowait()
  s.w.results.put((meta, dict(predicted_stall=True, proposal=None)))
  s.reach_tick(.05, ctrl, None, T, st, True)
  s.w.replies.put(answer(s, dict(action="reach_direction", xyz=[1, 0, 0], duration=.5)))
  s.reach_tick(.10, ctrl, None, T, st, True)
  meta, _, proposal = s.w.jobs.get_nowait()
  assert proposal["action"] == "reach_offset"
  s.w.results.put((meta, dict(predicted_stall=True, proposal=proposal)))
  s.reach_tick(.15, ctrl, None, T, st, True)
  assert np.allclose(ctrl.via_offset, [.07, 0, 0])
  assert np.allclose(ctrl.reach_dir_object, [0, 0, 1])
  version = s.scene_version
  T[0, 3] += .02
  s.reach_tick(.16, ctrl, None, T, st, True)
  assert s.scene_version > version and ctrl.via_offset is None


def test_request_limits_scene_only_for_reporting():
  from tpg.deploy.supervisor import _request_summary
  from tpg.reach.carry import Box

  boxes = tuple(Box((i, 0., 0.), (.01, .01, .01)) for i in range(100))
  msg = dict(phase="carry", scene={"boxes": boxes}, position=[99., 0., 0.])
  scene = _request_summary(msg)["scene"]
  assert len(scene["boxes"]) == 16 and scene["box_count"] == 100
  assert scene["boxes"][0]["box_id"] == 99
  assert msg["scene"]["boxes"] is boxes


def test_rollout_candidate_guardrails():
  from tpg.deploy.rollout import _candidates, _judge

  cand = dict(no_target=False, within_limits=True, new_penetration=False,
              qp_fail_frac=0., goal_changed=False, target_end=1)
  for reason in [dict(qp_fail_frac=.001), dict(goal_changed=True), dict(new_penetration=True)]:
    assert not _judge({}, cand | reason, 1)[0]
  snap = SimpleNamespace(kind="reach", reach_state={"p": SimpleNamespace(v_const=.2, ground_z=0.)})
  dirs = dict(centroid=[0., .2, .5], goal_centroid=[0., 0., .1], normal=[0., 0., -1.])
  with np.errstate(invalid="raise"):
    proposals = _candidates(snap, dirs, 8)
  assert proposals and all(np.linalg.norm(p["xyz"]) <= .100001 for p in proposals)


def test_slow_search_adapts_without_shortening_validation():
  from tpg.deploy.supervisor import search_options

  assert search_options(False, None, .1) == {}
  moderate = search_options(False, None, .65)
  slow = search_options(False, None, 1.2)
  assert slow["max_candidates"] < moderate["max_candidates"] < 8
  assert slow["horizon"] < moderate["horizon"] < 1.
  assert search_options(False, {"action": "carry_waypoint"}, 2.) == {}


def test_agent_only_still_validates_and_never_adopts_local(monkeypatch):
  monkeypatch.setenv("TPG_AGENT_ONLY", "1")
  s = monitor("carry")
  tick(s, .4)
  proposal = dict(action="carry_waypoint", xyz=[0., .08, 0.], duration=.6)
  meta, _, _ = s.w.jobs.get_nowait()
  s.w.results.put((meta, dict(predicted_stall=True, proposal=proposal)))
  tick(s, .45)
  assert s.pending and not s.active
  s.w.replies.put(answer(s, proposal))
  tick(s, .50)
  meta, _, candidate = s.w.jobs.get_nowait()
  assert not s.active and candidate == proposal
  s.w.results.put((meta, dict(predicted_stall=True, proposal=candidate)))
  tick(s, .55)
  assert s.active == proposal
  assert next(e for e in events(s) if e["event"] == "accepted")["source"] == "agent"



def test_astra_cooldown_spans_plan_changes(monkeypatch):
  import time

  s = monitor()
  s.mode = "astra"
  s.astra_cooldown = 20.
  _now = 1.
  monkeypatch.setattr(time, "monotonic", lambda: _now)
  for _now in (1., 2., 3., 15., 21.):
    s.invalidate("new_target")
    s._request({})
  assert len([e for e in events(s) if e["event"] == "request"]) == 2
