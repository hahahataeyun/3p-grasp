"""Opt-in Isaac motion supervisor. Only the control thread owns the live controller.

Time in the monitor is phase-relative simulation time. IO and rollout evaluation run
independently, each with at most one outstanding request for the current plan.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import time
from collections import deque
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
from weakref import WeakSet, finalize

import numpy as np

KEYS = ("request_id", "phase", "scene_version", "plan_id")
_live_workers = WeakSet()


@atexit.register
def _flush_workers():
  for workers in list(_live_workers):
    workers.close()


def warm_isaac_workers():
  """Called by the Isaac entrypoints before environment construction."""
  if (os.getenv("TPG_SUPERVISOR") in ("local", "mock", "astra")
      and os.getenv("TPG_ROLLOUT_MODE", "auto") in ("auto", "process")):
    from tpg.deploy.rollout import start_workers

    Thread(target=start_workers, daemon=True).start()


def for_backend(backend, out=None):
  mode = os.getenv("TPG_SUPERVISOR", "off")
  if mode not in ("local", "mock", "astra"):
    return None
  if type(backend).__name__ != "IsaacBackend" and getattr(backend, "is_isaac_sim", False) is not True:
    return None
  if getattr(backend, "supervisor", None) is None:
    from tpg.deploy import rollout

    out = Path(out or os.getenv("TPG_OUT", "outputs/supervisor"))
    # Kinematic replays have no simulator startup in which to hide the process pool launch.
    # Keep evaluation on the dedicated background thread unless an explicit mode was chosen.
    inline = type(backend).__name__ != "IsaacBackend" and "TPG_ROLLOUT_MODE" not in os.environ
    workers = Workers(rollout, out, mode, inline=inline)
    backend.supervisor = Supervisor(workers, mode)
    # One pair of workers per simulator, including when many Pipeline/Mover instances come and go.
    finalize(backend.supervisor, workers.stop)
  return backend.supervisor


def bounded(phase, proposal, position):
  """Accept only a temporary Cartesian hint. Never accept joint targets or QP settings."""
  if not isinstance(proposal, dict):
    return None
  if proposal == {"action": "cancel"}:
    return proposal
  if set(proposal) != {"action", "xyz", "duration"}:
    return None
  action = proposal["action"]
  if action not in (("reach_offset", "reach_direction") if phase == "reach" else ("carry_waypoint",)):
    return None
  try:
    if isinstance(proposal["duration"], (bool, str)):
      return None
    values = np.asarray(proposal["xyz"])
    if values.dtype.kind not in "iuf":
      return None
    v = values.astype(float)
    duration = float(proposal["duration"])
    if v.shape != (3,) or not np.isfinite(v).all() or not 0.1 <= duration <= 1.0:
      return None
    if action == "carry_waypoint":
      v = v - position
    length = np.linalg.norm(v)
    if action == "reach_direction":
      if abs(length - 1) > 0.001:
        return None
      return dict(action="reach_offset", xyz=(v * .07).tolist(), duration=duration)
    elif not 0.001 <= length <= .100001:
      return None
    return dict(action=action, xyz=np.asarray(proposal["xyz"], float).tolist(), duration=duration)
  except (TypeError, ValueError, OverflowError):
    return None


def _request_summary(msg):
  """Select nearby oriented boxes on the IO thread. The rollout still uses the entire scene."""
  scene = msg.get("scene", {})
  boxes = scene.get("boxes", ())
  if not boxes:
    return msg
  carry = msg["phase"] == "carry"
  geometry = [(b.centre, b.half, b.rot) for b in boxes] if carry else [b[:3] for b in boxes]
  centres = np.asarray([b[0] for b in geometry])
  half = np.asarray([b[1] for b in geometry])
  identity = np.eye(3).ravel()
  rotations = np.asarray([b[2] if len(b) >= 3 and b[2] is not None else identity
                          for b in geometry], float).reshape(-1, 3, 3)
  local = np.einsum("ni,nij->nj", centres - msg["position"], rotations)
  distance = np.linalg.norm(np.maximum(np.abs(local) - half, 0.), axis=1)
  near = np.argsort(distance)[:16]
  subset = []
  for i in near:
    b = boxes[i]
    info = vars(b) if carry else dict(centre=b[0], half=b[1], rot=b[2] if len(b) > 2 else None,
                                      margin=b[3] if len(b) > 3 else None)
    subset.append(dict(box_id=int(i), **info))
  return {**msg, "scene": {**scene, "boxes": subset, "box_count": len(boxes)}}


def _jsonable(data):
  """Candidate diagnostics may contain numpy scalars and infinite clearances."""
  if isinstance(data, dict):
    return {k: _jsonable(v) for k, v in data.items()}
  if isinstance(data, (tuple, list)):
    return [_jsonable(v) for v in data]
  if isinstance(data, (np.ndarray, np.generic)):
    return _jsonable(data.tolist())
  if isinstance(data, float) and not math.isfinite(data):
    return None
  return data


def atomic_json(path, data):
  tmp = path.with_suffix(".tmp")
  tmp.write_text(json.dumps(data, allow_nan=False))
  tmp.replace(path)


class Mailbox:
  """File protocol shared by the external bridge and the deterministic mock."""

  def __init__(self, directory, delay=None, clock=time.monotonic):
    self.directory, self.delay, self.clock = directory, delay, clock
    self.pending = {}

  def send(self, request):
    self.directory.mkdir(parents=True, exist_ok=True)
    rid = request["request_id"]
    atomic_json(self.directory / f"req_{rid}.json", request)
    self.pending[rid] = (request, self.clock())

  def poll(self):
    for rid, (req, start) in list(self.pending.items()):
      file = self.directory / f"resp_{rid}.json"
      age = self.clock() - start
      if self.delay is not None and age >= self.delay and not file.exists():
        proposal = dict(action="reach_offset", xyz=[0.0, 0.0, 0.10], duration=0.6)
        if req["phase"] == "carry":
          xyz = np.add(req["position"], [0, 0, 0.08]).tolist()
          proposal.update(action="carry_waypoint", xyz=xyz)
        atomic_json(file, {**{k: req[k] for k in KEYS}, "proposal": proposal})
      if file.exists():
        try:
          reply = json.loads(file.read_text())
        except ValueError:  # writer may still be flushing
          reply = None
        if reply is not None:
          del self.pending[rid]
          yield reply
          continue
      if age > 30:
        del self.pending[rid]


def search_options(probe, proposal, previous_cost):
  """Scale the next local search to the recent compute cost. Never shorten agent validation."""
  if proposal is not None:
    return {}
  # Probe a single lateral escape first. A full batch may outlive a short carry.
  if probe:
    return dict(max_candidates=1, horizon=.9, window=.4)
  if previous_cost >= 1.0:
    return dict(max_candidates=2, horizon=.8, window=.4)
  if previous_cost >= .5:
    return dict(max_candidates=4, horizon=.9, window=.4)
  return {}


class Workers:
  def __init__(self, rollout, out, mode, *, inline=False):
    self.rollout, self.out = rollout, out
    self.inline = inline
    delay = os.getenv("TPG_MOCK_DELAY", "0.1")
    self.mail = Mailbox(out / "agent_async", float(delay) if mode == "mock" and delay != "none" else None)
    self.jobs, self.results, self.messages, self.replies = (SimpleQueue() for _ in range(4))
    self.io = Thread(target=self._io, daemon=True)
    self.io.start()
    self.compute = Thread(target=self._evaluate, daemon=True)
    self.compute.start()
    _live_workers.add(self)

  def stop(self):
    self.jobs.put(None)
    self.messages.put(None)

  def close(self):
    self.stop()
    self.io.join(timeout=1.0)
    self.compute.join(timeout=1.0)
    _live_workers.discard(self)

  def _evaluate(self):
    # Pool startup and first imports can take seconds. Overlap with simulator initialization.
    if not self.inline and hasattr(self.rollout, "start_workers") and os.getenv("TPG_ROLLOUT_MODE", "auto") in ("auto", "process"):
      self.rollout.start_workers()
    costs = {}
    while (job := self.jobs.get()) is not None:
      meta, snapshot, proposal = job
      try:
        phase = getattr(snapshot, "kind", None)
        options = search_options(meta["probe"], proposal, costs.get(phase, 0.))
        if self.inline:
          options["mode"] = "inline"
        result = self.rollout.evaluate(snapshot, proposal, **options)
        result["search"] = options
        if proposal is None:
          # Pool startup and model transfer are independent of trajectory length.
          costs[phase] = max(0., result.get("elapsed_s", 0.) - result.get("setup_s", 0.))
      except Exception as exc:
        result = dict(error=str(exc))
      self.results.put((meta, result))
      del snapshot, job  # do not keep the last model alive while the next phase is idle

  def _io(self):
    self.out.mkdir(parents=True, exist_ok=True)
    with (self.out / "supervisor.jsonl").open("a", buffering=1) as log:
      while True:
        try:
          try:
            msg = self.messages.get(timeout=.02)
          except Empty:
            msg = {}
          if msg is None:
            return
          if msg:
            msg = _jsonable(_request_summary(msg) if msg["event"] == "request" else msg)
            log.write(json.dumps(msg, allow_nan=False) + "\n")
            if msg["event"] == "request":
              self.mail.send(msg)
            elif msg["event"] == "expired":
              rid = msg["request_id"]
              (self.mail.directory / f"expired_{rid}").touch()
          for response in self.mail.poll():
            self.replies.put(response)
        except (OSError, ValueError, TypeError) as exc:
          log.write(json.dumps(dict(event="io_error", error=str(exc))) + "\n")


class Supervisor:
  def __init__(self, workers, mode):
    self.w, self.mode = workers, mode
    self.agent_only = mode in ("astra", "mock") and os.getenv("TPG_AGENT_ONLY") == "1"
    self.run_id = f"{os.getpid()}_{time.time_ns()}"
    self.scene_version = self.plan_id = self.serial = 0
    self.phase = self.pending = self.active = self.busy = None
    self.now = 0.
    self.next_astra = 0.
    self.astra_cooldown = max(0., float(os.getenv("TPG_ASTRA_COOLDOWN", "20")))
    self.ttl = float(os.getenv("TPG_ROLLOUT_TTL", "1.5"))
    self.history = deque(maxlen=12)
    self.attempts = deque(maxlen=8)
    self.joints = {}
    self.candidates = None

  def _event(self, event, **fields):
    if self.w.messages.qsize() >= 512:
      return  # a stalled disk must not cause unbounded telemetry growth
    event_type = {"stalled": "motion_stalled", "infeasible": "qp_infeasible",
                  "invalidated": "plan_invalidated", "reached": "goal_reached",
                  "lost": "grasp_lost"}.get(event, event)
    if event in ("accepted", "invalidated", "lost", "stalled", "reached", "cancelled"):
      self.attempts.append(dict(event_type=event_type, phase=self.phase, plan_id=self.plan_id,
                                reason=fields.get("reason"), proposal=fields.get("proposal")))
    self.w.messages.put(dict(event=event, event_type=event_type, phase=self.phase, scene_version=self.scene_version,
                             plan_id=self.plan_id, t=self.now, wall=time.time(), **fields))

  def _change(self):
    if self.pending:
      self._event("expired", request_id=self.pending["request_id"])
    self.pending = self.active = self.validate = None
    self.plan_id += 1
    self.best, self.last_progress = np.inf, self.now
    self.requested = False
    self.bad = 0
    self.stalled = self.predicted = False
    self.next_check = self.next_eval = self.now

  def begin(self, phase):
    if self.phase:
      self.end("invalidated")
    self.phase, self.now, self.count = phase, 0., 0
    self.scene_version += 1
    self.reference = None
    self.history.clear()
    self.candidates = None
    self.scene = {}
    self.nominal = None
    self.cancelled = False
    self._change()
    if phase == "carry":
      # Let the approach settle before proposing absolute waypoints from the current pose.
      self.next_eval = .4
    self._event("started")

  def invalidate(self, reason):
    self._event("invalidated", reason=reason)
    self.history.clear()
    self.candidates = None
    self.scene_version += 1
    self._change()

  def end(self, event):
    self._event(event)
    self._change()
    self.phase = None

  def _request(self, state):
    if self.requested or self.mode == "local" or self.active or self.count >= 2:
      return
    if self.mode == "astra":
      wall = time.monotonic()
      if wall < self.next_astra:
        return
      self.next_astra = wall + self.astra_cooldown
    self.requested = True
    self.serial += 1
    rid = f"{self.run_id}_{self.serial}"
    self.pending = dict(request_id=rid, phase=self.phase, scene_version=self.scene_version,
                        plan_id=self.plan_id, t=self.now, wall=time.monotonic())
    reason = "qp_infeasible" if self.bad >= 3 else "motion_stalled" if self.stalled else "predicted_stall"
    self._event("request", request_id=rid, history=list(self.history), candidates=self.candidates,
                scene=self.scene, nominal=self.nominal, agent_only=self.agent_only, past_attempts=list(self.attempts), failure_reason=reason,
                **self.joints, **state)

  def _receive(self, reply, position):
    if (not isinstance(reply, dict) or not self.pending
        or set(reply) != {*KEYS, "proposal"}
        or any(type(reply[k]) is not type(self.pending[k]) or reply[k] != self.pending[k] for k in KEYS)
        or self.now - self.pending["t"] > 3.0):
      self._event("rejected", reason="stale_or_duplicate")
      return
    self._event("response", request_id=reply["request_id"], wall_delay=time.monotonic() - self.pending["wall"])
    self.pending = None
    if reply["proposal"] is None:
      self._event("abstained", request_id=reply["request_id"])
      return
    proposal = bounded(self.phase, reply["proposal"], position)
    if proposal is None:
      self._event("rejected", reason="invalid_proposal")
    elif proposal["action"] == "cancel":
      self.cancelled = True
      self._change()
    else:
      self.validate = proposal

  def _result(self, meta, result, position, state):
    self.busy = None
    if (meta["plan_id"] != self.plan_id or self.now - meta["t"] > self.ttl
        or np.linalg.norm(meta["position"] - position) > 0.04):
      self._event("rejected", reason="stale_rollout")
      return
    error = result.get("error") or (result.get("nominal") or {}).get("error")
    if error:
      self._event("rollout_error", reason=error)
      return
    self.candidates = result.get("candidates")
    self.nominal = result.get("nominal")
    self._event("rollout", predicted_stall=bool(result.get("predicted_stall")),
                candidates=self.candidates, search=result.get("search"), age=self.now - meta["t"], nominal=result.get("nominal"),
                mode=result.get("mode"), elapsed_s=result.get("elapsed_s"), validated=result.get("validated"))
    if result.get("predicted_stall") and not self.predicted:
      self.predicted = True
      self._event("predicted_stall", **state)
      self._request(state)
    if self.agent_only and not meta["agent"]:
      return
    proposal = bounded(self.phase, result.get("proposal"), position)
    if not proposal or proposal["action"] == "cancel" or (meta["agent"] and proposal != meta["agent"]):
      if meta["agent"]:
        self._event("rejected", reason="failed_validation")
      return
    if not (self.stalled or self.predicted or self.bad >= 3):
      return
    self._change()
    self.active = proposal
    self.until = self.now + proposal["duration"]
    self.count += 1
    self._event("accepted", proposal=proposal, source="agent" if meta["agent"] else "local")

  def observe(self, now, ctrl, score, position, goal, snapshot, closest=""):
    """Called after a QP tick. No waits, logging calls, filesystem access or agent work here."""
    self.now = now
    if ctrl._held is None or ctrl._held[0] == 0:  # count independent solves, not repeated commands
      self.bad = 0 if ctrl.last_solve[0] else self.bad + 1
      if self.bad == 3:
        self._event("infeasible")
        self.next_check = now
    if now + 1e-9 < self.next_check and not self.active:
      return
    if callable(position):
      position = position()
    if self.active and (now >= self.until or
                        (self.phase == "carry" and np.linalg.norm(position - self.active["xyz"]) < getattr(self.w.rollout, "RELEASE_TOL_CARRY", .03))):
      self._event("resumed")
      self._change()
    if now + 1e-9 < self.next_check:
      return
    self.next_check = now + .05
    if score <= self.best - (.005 if self.phase == "reach" else .001):
      self.best, self.last_progress = score, now
      if self.stalled or self.predicted:
        self._event("progress")
        self._change()
        self.best = score
    state = dict(score=float(score), position=position.tolist(), goal=goal.tolist(),
                 closest=closest() if callable(closest) else closest, solve=ctrl.last_solve)
    if not self.history:
      self.scene["start_xyz"] = state["position"]
      if self.phase == "carry":
        self.scene["goal_xyz"] = goal[:3, 3].tolist() if goal.ndim == 2 else goal.tolist()
    self.history.append(dict(t=now, position=state["position"], score=state["score"]))
    if not self.stalled and now - self.last_progress >= .8 - 1e-9:
      self.stalled = True
      self._event("stalled", **state)
      self.next_eval = now
    if self.pending and now - self.pending["t"] > 3:
      self._event("expired", request_id=self.pending["request_id"])
      self.pending = None
    for _ in range(4):
      try:
        self._receive(self.w.replies.get_nowait(), position)
      except Empty:
        break
    if self.cancelled:
      return
    try:
      meta, result = self.w.results.get_nowait()
    except Empty:
      pass
    else:
      self._result(meta, result, position, state)
    if self.active or self.count >= 2:
      return
    if self.stalled or self.bad >= 3:
      self._request(state)
    if self.agent_only and self.requested and not self.validate:
      return  # reserve the worker for validating a fresh reply
    if not self.busy and (self.validate or now >= self.next_eval):
      self.next_eval = now + .25
      try:
        data = snapshot()
      except Exception as exc:
        self._event("rollout_error", reason=str(exc))
        return
      self.busy = dict(plan_id=self.plan_id, position=position.copy(), t=now, agent=self.validate,
                       probe=self.phase == "carry" and not self.predicted and not self.validate)
      self.w.jobs.put((self.busy, data, self.validate))
      self.validate = None

  def close(self):
    self.w.close()

  def reach_tick(self, now, ctrl, q, T, st, fresh):
    self.now = now
    if not fresh:
      if self.reference is not None:
        self.invalidate("tracking")
        self.reference = None
        if ctrl.via_offset is not None:
          ctrl.set_via_offset(None)
      return
    if self.reference is not None:
      index, pose = self.reference
      if (index != st.target.index or np.linalg.norm(T[:3, 3] - pose[:3, 3]) > .01
          or np.linalg.norm(T[:3, :3] - pose[:3, :3]) > .15):
        self.invalidate("target_changed")
        self.reference = None
    if self.reference is None:
      self.reference = st.target.index, T.copy()
      self.scene = dict(object_pose=T.copy(), target_index=int(st.target.index), boxes=ctrl.p.boxes,
                        direction=T[:3, :3] @ ctrl.reach_dir_object)
    if self.active and st.via_error is not None and st.via_error < getattr(self.w.rollout, "RELEASE_TOL_REACH", .02):
      self._event("resumed")
      self._change()
    if not st.handoff:
      if hasattr(ctrl, "data"):
        self.joints = dict(q_arm=q[:6].copy(), q_hand=q[6:].copy(), palm_position=ctrl.data.site_xpos[ctrl.palm].copy(),
                           palm_rotation=ctrl.data.site_xmat[ctrl.palm].copy())
      self.observe(now, ctrl, float(st.tip_error.max()), lambda: ctrl.tip_positions().mean(axis=0),
                   st.target.points, lambda: self.w.rollout.snapshot_reach(ctrl, q, T), ctrl.tightest_rows)
    if self.active and ctrl.via_offset is None:
      ctrl.set_via_offset(self.active["xyz"])
    elif not self.active and ctrl.via_offset is not None:
      ctrl.set_via_offset(None)

  def carry_tick(self, now, ctrl, qa, qh, goal, through, q_ref, w_joint, score, closest):
    previous = self.active
    if self.reference is not ctrl.boxes or len(self.scene["boxes"]) != len(ctrl.boxes):
      if self.reference is not None:
        self.invalidate("boxes_changed")
      self.reference = ctrl.boxes
      self.scene = dict(carrying=ctrl.carrying, boxes=tuple(ctrl.boxes))
    self.joints = dict(q_arm=qa.copy(), q_hand=qh.copy())
    if hasattr(ctrl, "d"):
      self.joints.update(palm_position=ctrl.d.site_xpos[ctrl.site].copy(), palm_rotation=ctrl.d.site_xmat[ctrl.site].copy())
    self.observe(now, ctrl, score, lambda: ctrl.frame(qa, qh)[:3, 3], goal,
                 lambda: self.w.rollout.snapshot_carry(ctrl, qa, qh, goal, through, q_ref, w_joint),
                 closest=closest)
    if previous is not self.active:
      ctrl._held = None  # re-solve immediately with the new attraction, retaining velocity history
      return True
    return False
