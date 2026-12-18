"""Predictive kinematic rollouts of the reach / carry QPs, for a supervisor that steers them with intermediate goals.

The control thread takes a cheap snapshot of a live controller (``snapshot_reach`` / ``snapshot_carry``): the
controller's attributes by reference (geometry, model, clouds: never modified after construction) and copies of its
small dynamic arrays; no solver, ``MjData`` or cache is copied and nothing on the live controller is modified.

A background thread then calls ``evaluate(snapshot, proposal=None)``. It rebuilds independent copies of the real
controller classes from the snapshot (own ``MjData``, own OSQP problem, own box cache) and integrates their joint
velocity commands kinematically (q += qdot * period at the QP rate, the object held still during the reach, rigidly
attached during the carry) for up to ``horizon`` seconds:

* the nominal rollout predicts a stall (no progress towards the goal over the last ``window`` seconds while still
  far from it, as the pipeline's stuck test);
* with no proposal and a predicted stall, up to 8 exploration candidates (3-10 cm upward, away from the tightest
  obstacle, along it towards the goal, sideways) are rolled out, each released after ``duration`` or once its
  intermediate goal is reached, and then heading for the original goal. Candidates that make the QP fail, leave
  the joint limits, enter an obstacle deeper than at the start, change the selected grasp target, or do not get
  the controller moving towards the goal again are rejected; the best of the rest is returned as ``proposal``;
* with a proposal, that proposal alone is validated the same way.

Proposals (base frame of the robot):

* ``reach_offset``: ``xyz`` [m] added to every fingertip goal of the selected target (``ReachController.set_via_offset``);
* ``reach_direction``: ``xyz`` unit vector; the offset applied is ``xyz * distance`` (``distance`` key, default the
  reach's ``via_dist``): come at the goals from that side;
* ``carry_waypoint``: ``xyz`` absolute position for the carried frame (orientation: the goal's), passed through
  (``through=True``) before the original goal.

Release rule, used by the rollouts and to be used by whoever applies a proposal: clear the offset / leave the
waypoint after ``duration`` seconds or as soon as it is reached (reach: ``ReachStatus.via_error`` below
``RELEASE_TOL_REACH``; carry: carried frame within ``RELEASE_TOL_CARRY`` of the waypoint), whichever comes first.

Rollouts run in up to 4 persistent worker subprocesses (``python -c``: fork+exec, never a bare fork, and the
parent's ``__main__`` is not imported, so this is safe inside Isaac); large immutable objects (the 55 MB MjModel,
clouds, heatmap) are sent to each worker once and cached there. If the workers cannot be started, or with
``TPG_ROLLOUT_MODE=thread``, a thread pool on independent copies is used instead (``inline``: serial, for tests).
Every result is JSON-safe (non-finite numbers become None).
"""

from __future__ import annotations

import atexit
import os
import pickle
import queue
import select
import struct
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

RELEASE_TOL_REACH = 0.020  # [m] largest fingertip distance to the offset goals
RELEASE_TOL_CARRY = 0.030  # [m] carried frame to the waypoint (Mover's pass-through tolerance)
MIN_GAIN = 0.010  # [m] an accepted proposal ends at least this much closer to the goal than the nominal rollout
WORKERS = 4
_SMALL = 8192  # [bytes] arrays up to this size are copied into the snapshot / sent inline

_REACH_EXCLUDE = frozenset({"data", "_qp", "_rqp", "_held", "_box_cache", "_cloud_cache", "last_status", "_last_rows", "row_labels",
                            "_row_group", "_row_key"})
_CARRY_EXCLUDE = frozenset({"r", "m", "d", "_qp", "_rqp", "_held", "_box_cache"})


# -- snapshots (control thread) ---------------------------------------------------------------------------------
@dataclass
class Snapshot:
  kind: str  # "reach" | "carry"
  reach_cls: type
  reach_state: dict
  inputs: dict
  carry_cls: type | None = None
  carry_state: dict | None = None
  stamp: float = field(default_factory=time.time)


def _capture(obj, exclude) -> dict:
  out = {}
  for k, v in vars(obj).items():
    if k in exclude or k == "step":  # replay instrumentation can close over the live controller
      continue
    if isinstance(v, np.ndarray) and v.nbytes <= _SMALL:
      v = v.copy()
    elif isinstance(v, list) and k == "boxes":  # the carry's box list is appended to in place (Mover.release)
      v = list(v)
    out[k] = v
  return out


def _arr(x, shape=None):
  a = np.array(x, dtype=float, copy=True)
  return a.reshape(shape) if shape is not None else a


def snapshot_reach(ctrl, q_cmd, T_object) -> Snapshot:
  """Detached state of a ``ReachController`` about to be stepped with ``q_cmd`` (18,) and ``T_object`` (4, 4)."""
  return Snapshot("reach", type(ctrl), _capture(ctrl, _REACH_EXCLUDE), dict(q=_arr(q_cmd), T_object=_arr(T_object, (4, 4))))


def snapshot_carry(ctrl, qa, q_hand, T_goal, through=False, q_ref=None, w_joint=None) -> Snapshot:
  """Detached state of a ``CarryController`` (attached as it is now) stepped towards ``T_goal``."""
  return Snapshot("carry", type(ctrl.r), _capture(ctrl.r, _REACH_EXCLUDE),
                  dict(qa=_arr(qa), q_hand=_arr(q_hand), T_goal=_arr(T_goal, (4, 4)), through=bool(through),
                       q_ref=None if q_ref is None else _arr(q_ref), w_joint=None if w_joint is None else float(w_joint)),
                  type(ctrl), _capture(ctrl, _CARRY_EXCLUDE))


# -- rebuilding controllers (worker side) -----------------------------------------------------------------------
_local = threading.local()  # per thread / per worker process: box caches


def _thread_cache(name: str, limit: int = 32) -> dict:
  cache = getattr(_local, name, None)
  if cache is None or len(cache) > limit:
    cache = {}
    setattr(_local, name, cache)
  return cache


def _box_cache_for(boxes):
  """(canonical boxes object, cache dict) for this thread: the controllers' box caches key on the list's identity,
  so equal lists are mapped onto one object. Never shared with the live controller or other threads."""
  caches = getattr(_local, "box_caches", None)
  if caches is None or len(caches) > 16:
    caches = _local.box_caches = {}
  key = ("seq", tuple(map(id, boxes))) if isinstance(boxes, list) else ("id", id(boxes))
  if key not in caches:
    caches[key] = (boxes, {})
  return caches[key]


def _restore_reach(cls, state):
  import mujoco

  c = cls.__new__(cls)
  c.__dict__.update(state)
  c.data = mujoco.MjData(c.model)
  c._qp = c._rqp = c._held = c.last_status = None
  c._last_rows, c.row_labels, c._row_group, c._row_key = ([], [], []), [], [], []
  c._cloud_cache = _thread_cache("cloud_cache")  # native cloud handles: per thread / worker, keyed by the KD-tree
  c._box_cache = _box_cache_for(c.p.boxes)[1] if getattr(c.p, "boxes", ()) else {}
  return c


def _restore_carry(snap_parts):
  r = _restore_reach(snap_parts["reach_cls"], snap_parts["reach_state"])
  c = snap_parts["carry_cls"].__new__(snap_parts["carry_cls"])
  c.__dict__.update(snap_parts["carry_state"])
  c.r, c.m, c.d = r, r.model, r.data
  c._qp = c._rqp = c._held = None
  c.boxes, c._box_cache = _box_cache_for(c.boxes)
  return c


# -- rollouts -------------------------------------------------------------------------------------------------
def _late(ts, es, window):
  """Improvement of ``es`` over the last ``window`` seconds (positive: getting closer) and the window used."""
  if len(ts) < 2:
    return 0.0, 0.0
  t_end = ts[-1]
  w = min(window, t_end - ts[0])
  e_then = float(np.interp(t_end - w, ts, es))
  return e_then - float(es[-1]), w


def _trace(ts, es, every=0.1):
  out, nxt = [], 0.0
  for t, e in zip(ts, es, strict=True):
    if t + 1e-9 >= nxt:
      out.append([round(t, 3), round(1e3 * e, 1)])
      nxt += every
  return out


def _tightest_direction(rows, labels, dists, margins, J_c):
  """Task-space escape direction from the tightest external obstacle row: the centroid motion of moving the joints
  along the row's gradient (``J_c a``)."""
  order = np.argsort(np.asarray(dists) - np.asarray(margins))
  for i in order:
    if not any(w in labels[i] for w in ("object", "ground", "box", "neighbour")):
      continue
    n = J_c @ np.asarray(rows[i])
    if np.linalg.norm(n) > 1e-6:
      return n / np.linalg.norm(n), labels[i], float(dists[i] - margins[i])
  return None, None, None


def _rollout_reach(c, inputs, prop, horizon, deadline, window, want_dirs):
  import mujoco

  from tpg.reach.controller import THUMB_STANDOFF, WRAP_STANDOFF, _hold_ticks

  q, T = inputs["q"].copy(), inputs["T_object"]
  period = _hold_ticks(c.p) * c.p.dt
  steps = max(1, int(np.ceil(horizon / period - 1e-9)))
  active, released_at = False, None
  if prop is not None:
    c.set_via_offset(prop["via_offset"])
    active = True
  elif getattr(c, "via_offset", None) is not None:
    active = True  # an offset already set on the live controller: released by the same rule (no duration)
  ts, es, slacks, raws = [], [], [], []
  fails, n_solve, no_target, done, truncated = 0, 0, False, False, False
  target0 = target_end = None
  goal_changed = False
  st, c0, c_end, dirs, tight = None, None, None, None, ""
  for k in range(steps):
    if time.time() > deadline:
      truncated = True
      break
    t = k * period
    if active and st is not None:
      dur = prop["duration"] if prop is not None else np.inf
      if t >= dur - 1e-9 or (st.via_error is not None and st.via_error < RELEASE_TOL_REACH):
        c.set_via_offset(None)
        active, released_at = False, t
    qdot, st = c._solve(q, T, period)
    n_solve += 1
    fails += 0 if c.last_solve[0] else 1
    if st.target is None:
      no_target = True
      break
    target_end = st.target.index
    target0 = target_end if target0 is None else target0
    goal_changed |= target_end != target0
    tips = c.tip_positions()
    c_end = tips.mean(axis=0)
    if c0 is None:
      c0 = c_end.copy()
      standoff = np.array([THUMB_STANDOFF, WRAP_STANDOFF, WRAP_STANDOFF])[:, None]
      goal_c = (st.target.points + standoff * st.target.normals).mean(axis=0)  # the goals the offset is added to
      if want_dirs:
        jacp = np.zeros((3, c.model.nv))
        J_c = np.zeros((3, c.n))
        for site in c.tips:
          mujoco.mj_jacSite(c.model, c.data, jacp, None, site)
          J_c += jacp[:, c.dof] / len(c.tips)
        rows, dists, margins = c._distance_rows(T)
        n, lab, sl = _tightest_direction(rows, list(c.row_labels), dists, margins, J_c)
        dirs = dict(normal=None if n is None else n.tolist(), normal_row=lab, normal_slack=sl,
                    centroid=c0.tolist(), goal_centroid=goal_c.tolist())
    labels, d, m = c._last_rows
    if len(d):
      s = np.asarray(d) - np.asarray(m)
      slacks.append(float(s.min()))
      raws.append(float(np.min(d)))
      if slacks[-1] <= min(slacks):
        tight = labels[int(np.argmin(s))]
    else:
      slacks.append(np.inf)
      raws.append(np.inf)
    ts.append(t)
    es.append(float(st.tip_error.max()))
    if st.handoff:
      done = True
      break
    if not st.converged:
      q = q + qdot * period
  within = bool(np.all(q >= c.q_min - 0.02) and np.all(q <= c.q_max + 0.02))
  return dict(kind="reach", ts=ts, es=es, slacks=slacks, raws=raws, no_target=no_target, done=done, truncated=truncated,
              qp_fail_frac=fails / max(n_solve, 1), within_limits=within, goal_changed=goal_changed, target_start=target0, target_end=target_end,
              released_at=released_at, active_at_end=active, tightest=tight,
              moved=0.0 if c0 is None else float(np.linalg.norm(c_end - c0)), dirs=dirs,
              q_end=q.tolist())


def _rotvec(R):
  import mujoco

  qq, v = np.zeros(4), np.zeros(3)
  mujoco.mju_mat2Quat(qq, np.ascontiguousarray(R).ravel())
  mujoco.mju_quat2Vel(v, qq, 1.0)
  return v


def _rollout_carry(c, inputs, prop, horizon, deadline, window, want_dirs):
  from tpg.reach.controller import _box_array, _hold_ticks, _oriented_box_rows

  qa, qh, T_goal = inputs["qa"].copy(), inputs["q_hand"], inputs["T_goal"]
  through, q_ref, w_joint = inputs["through"], inputs["q_ref"], inputs["w_joint"]
  tol, rot_tol = (0.03, 0.5) if through else (0.006, 0.026)
  period = _hold_ticks(c.p) * c.p.dt
  steps = max(1, int(np.ceil(horizon / period - 1e-9)))
  active, released_at = prop is not None, None
  T_wp = None
  if active:
    T_wp = T_goal.copy()
    T_wp[:3, 3] = prop["waypoint"]
  ts, es, slacks, jds = [], [], [], []
  fails, n_solve, done, truncated, tight = 0, 0, False, False, ""
  p0, p_end, dirs = None, None, None
  for k in range(steps):
    if time.time() > deadline:
      truncated = True
      break
    t = k * period
    F = c.frame(qa, qh)
    pos = F[:3, 3]
    if p0 is None:
      p0 = pos.copy()
      if want_dirs:
        dirs = _carry_dirs(c, qa, qh, F, T_goal, _box_array, _oriented_box_rows)
    p_end = pos.copy()
    e_pos = float(np.linalg.norm(T_goal[:3, 3] - pos))
    e_rot = float(np.linalg.norm(_rotvec(T_goal[:3, :3] @ F[:3, :3].T)))
    if active and (t >= prop["duration"] - 1e-9 or np.linalg.norm(T_wp[:3, 3] - pos) < RELEASE_TOL_CARRY):
      active, released_at = False, t
    if not active and e_pos < tol and e_rot < rot_tol:
      ts.append(t)
      es.append(e_pos + 0.05 * e_rot)
      slacks.append(slacks[-1] if slacks else np.inf)
      jds.append(jds[-1] if jds else 0.0)
      done = True
      break
    Tg = T_wp if active else T_goal
    qdot, st = c._solve(qa, qh, Tg, None, True if active else through, q_ref, w_joint, period)
    n_solve += 1
    fails += 0 if c.last_solve[0] else 1
    ts.append(t)
    es.append(e_pos + 0.05 * e_rot)
    slacks.append(float(st.min_distance))
    if slacks[-1] <= min(slacks):
      tight = st.closest
    jds.append(float(np.abs(np.asarray(q_ref) - qa).sum()) if q_ref is not None else 0.0)
    qa = qa + qdot * period
  within = bool(np.all(qa >= c.q_min - 0.02) and np.all(qa <= c.q_max + 0.02))
  return dict(kind="carry", ts=ts, es=es, slacks=slacks, raws=[], jds=jds, no_target=False, done=done,
              truncated=truncated, qp_fail_frac=fails / max(n_solve, 1), within_limits=within, target_start=None,
              target_end=None, released_at=released_at, active_at_end=active, tightest=tight,
              moved=0.0 if p0 is None else float(np.linalg.norm(p_end - p0)), dirs=dirs, q_end=qa.tolist())


def _carry_dirs(c, qa, qh, F, T_goal, _box_array, _oriented_box_rows):
  """Outward normal of the box row nearest its margin (robot points and the carried object), legacy geometry."""
  best = (np.inf, None, "")
  if c.boxes:
    boxes = _box_array({}, c.boxes)
    sets = [(c.r._world_points(e), False) for e in c.robot_points]
    if c.carrying:
      sets.append(((c.palm_body, c.object_local @ F[:3, :3].T + F[:3, 3], 0.0), True))
    for (_body, pts, radius), is_obj in sets:
      for b in boxes.near(pts.mean(axis=0), float(np.linalg.norm(pts - pts.mean(axis=0), axis=1).max()), c.p.dist_max + radius):
        box = c.boxes[b]
        margin = box.object_margin if is_obj else box.margin
        for dist, normal, _i in _oriented_box_rows(pts, (box.centre, box.half, box.rot), c.p.dist_max + radius):
          if dist - radius - margin < best[0]:
            best = (dist - radius - margin, np.asarray(normal, float), box.name)
  n = best[1]
  return dict(normal=None if n is None else (n / max(np.linalg.norm(n), 1e-9)).tolist(), normal_row=best[2] or None,
              normal_slack=None if n is None else best[0], centroid=F[:3, 3].tolist(), goal_centroid=T_goal[:3, 3].tolist())


def _run_task(task: dict) -> dict:
  """One rollout on a fresh copy of the snapshot's controller (any thread / worker)."""
  t0 = time.time()
  try:
    snap = task["snap"]
    if snap["kind"] == "reach":
      c = _restore_reach(snap["reach_cls"], snap["reach_state"])
      out = _rollout_reach(c, snap["inputs"], task["prop"], task["horizon"], task["deadline"], task["window"], task["dirs"])
    else:
      c = _restore_carry(snap)
      out = _rollout_carry(c, snap["inputs"], task["prop"], task["horizon"], task["deadline"], task["window"], task["dirs"])
  except Exception:  # noqa: BLE001  (reported to the caller as an invalid rollout)
    out = dict(error=traceback.format_exc(limit=6))
  out["wall_ms"] = 1e3 * (time.time() - t0)
  return out


# -- worker processes -------------------------------------------------------------------------------------------
_HDR = struct.Struct("<Q")


def _send(f, obj) -> None:
  data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
  f.write(_HDR.pack(len(data)))
  f.write(data)
  f.flush()


def _read_exact(f, n: int) -> bytes:
  buf = bytearray()
  while len(buf) < n:
    chunk = f.read(n - len(buf))
    if not chunk:
      raise EOFError("rollout worker closed its pipe")
    buf += chunk
  return bytes(buf)


def _recv(f):
  (n,) = _HDR.unpack(_read_exact(f, _HDR.size))
  return pickle.loads(_read_exact(f, n))


def _worker_main() -> None:
  """Worker loop: length-prefixed pickles on stdin / a private copy of stdout (stdout itself goes to stderr, so
  stray prints cannot corrupt the protocol)."""
  out = os.fdopen(os.dup(1), "wb")
  os.dup2(2, 1)
  inp = sys.stdin.buffer
  cache: dict = {}
  while True:
    try:
      msg = _recv(inp)
    except EOFError:
      return
    op = msg.get("op")
    if op == "ping":
      _send(out, dict(ok=True, pid=os.getpid()))
      continue
    if msg.get("clear"):
      cache.clear()
      _local.box_caches, _local.cloud_cache = {}, {}
    for tok, blob in msg.get("blobs", {}).items():
      cache[tok] = pickle.loads(blob)
    if op == "load":
      _send(out, dict(ok=True))
      continue
    if op == "call":  # generic: ``fn`` is "module:function", called as function(args, cache)
      try:
        import importlib

        mod, _, name = msg["fn"].partition(":")
        reply = dict(ok=True, value=getattr(importlib.import_module(mod), name)(msg.get("args"), cache))
      except Exception:  # noqa: BLE001  (reported to the caller)
        reply = dict(ok=False, error=traceback.format_exc(limit=8))
      _send(out, reply)
      continue
    task = dict(msg["task"])
    task["snap"] = _decode(task["snap"], cache)
    _send(out, _run_task(task))


def _decode(snap: dict, cache: dict) -> dict:
  out = dict(snap)
  for key in ("reach_state", "carry_state"):
    if out.get(key) is not None:
      out[key] = {k: (cache[v[1]] if v[0] == "t" else v[1]) for k, v in out[key].items()}
  return out


def _inline(v) -> bool:
  if v is None or isinstance(v, (bool, int, float, str, np.integer, np.floating)):
    return True
  if isinstance(v, np.ndarray):
    return v.nbytes <= _SMALL and v.dtype != object
  if isinstance(v, tuple) and len(v) <= 8:
    return all(_inline(x) for x in v)
  return False


class _Worker:
  def __init__(self, env):
    cmd = [sys.executable, "-c", "from tpg.deploy.rollout import _worker_main; _worker_main()"]
    self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, close_fds=True)
    os.set_blocking(self.proc.stdin.fileno(), False)  # writes are bounded by the call's deadline (_write)
    self.have: set = set()
    self.generation = 0

  def alive(self) -> bool:
    return self.proc.poll() is None

  def _write(self, data, end: float) -> None:
    fd, view = self.proc.stdin.fileno(), memoryview(data).cast("B")
    while len(view):
      if not select.select([], [fd], [], max(end - time.monotonic(), 0.0))[1]:
        raise TimeoutError("rollout worker did not read")
      try:
        view = view[os.write(fd, view):]
      except BlockingIOError:
        continue

  def _read(self, n: int, end: float) -> bytes:
    fd, buf = self.proc.stdout.fileno(), bytearray()
    while len(buf) < n:
      if not select.select([fd], [], [], max(end - time.monotonic(), 0.0))[0]:
        raise TimeoutError("rollout worker did not answer")
      chunk = os.read(fd, n - len(buf))
      if not chunk:
        raise EOFError("rollout worker closed its pipe")
      buf += chunk
    return bytes(buf)

  def call(self, msg, timeout: float):
    """Send ``msg`` and return the reply; the whole exchange is bounded by ``timeout`` (a worker that stops reading
    or answering cannot block the caller)."""
    end = time.monotonic() + max(timeout, 0.01)
    data = pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL)
    self._write(_HDR.pack(len(data)), end)
    self._write(data, end)
    (n,) = _HDR.unpack(self._read(_HDR.size, end))
    return pickle.loads(self._read(n, end))

  def kill(self) -> None:
    """Kill and reap (no zombie, pipes closed)."""
    try:
      self.proc.kill()
      self.proc.wait(timeout=5.0)
    except Exception:  # noqa: BLE001
      pass
    for f in (self.proc.stdin, self.proc.stdout):
      try:
        f.close()
      except Exception:  # noqa: BLE001
        pass

  def close(self) -> None:
    try:
      self.proc.stdin.close()
      self.proc.wait(timeout=2.0)
      self.proc.stdout.close()
    except Exception:  # noqa: BLE001
      self.kill()


class _ProcessPool:
  """Persistent workers; objects that are not small are pickled once and sent to each worker once (keyed by
  identity, kept alive here so that identities are not reused)."""

  def __init__(self, n: int):
    env = dict(os.environ)
    env["TPG_ROLLOUT_WORKER"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p and os.path.exists(p)])
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
      env[k] = "1"
    self.workers = []
    try:
      for _ in range(n):
        self.workers.append(_Worker(env))
      for w in self.workers:  # (all started before the first wait: they import in parallel)
        if w.call(dict(op="ping"), timeout=60.0).get("ok") is not True:
          raise RuntimeError("rollout worker did not start")
    except BaseException:
      for w in self.workers:  # no half-started pool left behind
        w.kill()
      raise
    self.free: queue.Queue = queue.Queue()
    for w in self.workers:
      self.free.put(w)
    self.lock = threading.Lock()
    self.tokens: dict = {}  # key -> token
    self.objects: dict = {}  # token -> [object, pickled bytes or None]
    self.generation = 0
    self.exec = ThreadPoolExecutor(max_workers=n, thread_name_prefix="tpg-rollout-io")

  def _token(self, v, key=None) -> str:
    """``key``: caller's cache key (it must keep the identity of ``v`` in it); default: identity."""
    if key is None:
      key = ("seq", tuple(map(id, v))) if isinstance(v, list) else ("id", id(v))
    with self.lock:
      tok = self.tokens.get(key)
      if tok is None:
        if len(self.objects) > 512:  # bound the memory: forget everything, workers are told to clear theirs
          self.tokens.clear()
          self.objects.clear()
          self.generation += 1
        tok = f"{self.generation}:{len(self.objects)}"
        self.tokens[key] = tok
        self.objects[tok] = [v, None]
      return tok

  def _blob(self, tok) -> bytes:
    with self.lock:
      entry = self.objects[tok]
      if entry[1] is None:
        entry[1] = pickle.dumps(entry[0], protocol=pickle.HIGHEST_PROTOCOL)
      return entry[1]

  def encode(self, snap: dict) -> tuple[dict, set]:
    out, toks = dict(snap), set()
    for key in ("reach_state", "carry_state"):
      if out.get(key) is None:
        continue
      enc = {}
      for k, v in out[key].items():
        if _inline(v):
          enc[k] = ("v", v)
        else:
          tok = self._token(v)
          enc[k] = ("t", tok)
          toks.add(tok)
      out[key] = enc
    return out, toks

  def _retire(self, w) -> None:
    if w.alive():
      self.free.put(w)
    else:
      w.kill()  # reap
      with self.lock:
        if w in self.workers:
          self.workers.remove(w)

  def _acquire(self, timeout: float):
    """A free worker; raises (instead of blocking forever) once none is alive or after ``timeout``."""
    end = time.monotonic() + max(timeout, 0.01)
    while True:
      try:
        return self.free.get(timeout=0.05)
      except queue.Empty:
        if not self.workers:
          raise RuntimeError("no rollout worker left") from None
        if time.monotonic() > end:
          raise TimeoutError("no rollout worker free") from None

  def dispatch(self, msg: dict, toks: set, timeout: float):
    """Send ``msg`` plus the objects of ``toks`` that the worker does not hold yet to a free worker and return its
    reply. A worker that fails or does not answer within ``timeout`` is killed, reaped and dropped; then raises."""
    w = self._acquire(timeout)
    try:
      msg = dict(msg)
      if w.generation != self.generation:
        msg["clear"], w.have, w.generation = True, set(), self.generation
      missing = toks - w.have
      msg["blobs"] = {t: self._blob(t) for t in missing}
      out = w.call(msg, timeout)
      w.have |= missing
      return out
    except BaseException:
      w.kill()
      raise
    finally:
      self._retire(w)

  def _one(self, enc_snap, toks, task, timeout):
    try:
      return self.dispatch(dict(op="rollout", task=dict(task, snap=enc_snap)), toks, timeout)
    except Exception as e:  # noqa: BLE001
      return dict(error=f"worker failed: {type(e).__name__}: {e}")

  def prime(self, snap: dict | None, timeout: float, toks: set | None = None, msg: dict | None = None) -> list:
    """Send every worker the snapshot's objects it does not have yet (the first time: the model, ~55 MB), so that
    the rollouts' time budget is not spent on the transfer. With ``msg`` (and ``toks``), that message is sent to
    every worker instead of a bare load; returns the replies (None: not sent or the worker failed)."""
    if toks is None:
      _, toks = self.encode(snap)
    held = [self._acquire(timeout) for _ in range(len(self.workers))]

    def load(w):
      m = dict(msg or dict(op="load"))
      if w.generation != self.generation:
        m["clear"], w.have, w.generation = True, set(), self.generation
      missing = toks - w.have
      if not missing and "clear" not in m and msg is None:
        return None
      m["blobs"] = {t: self._blob(t) for t in missing}
      try:
        out = w.call(m, timeout)
        w.have |= missing
        return out
      except Exception:  # noqa: BLE001
        w.kill()
        return None

    try:
      return list(self.exec.map(load, held))
    finally:
      for w in held:
        self._retire(w)

  def run(self, snap: dict, tasks: list[dict], timeout: float) -> list[dict]:
    enc, toks = self.encode(snap)
    futs = [self.exec.submit(self._one, enc, toks, t, timeout) for t in tasks]
    return [f.result() for f in futs]

  def healthy(self) -> bool:
    return len(self.workers) > 0 and all(w.alive() for w in self.workers)

  def close(self) -> None:
    workers, self.workers = list(self.workers), []
    for w in workers:  # EOF to all first: they exit in parallel
      try:
        w.proc.stdin.close()
      except Exception:  # noqa: BLE001
        pass
    for w in workers:
      w.close()
    self.exec.shutdown(wait=False)


_pool: _ProcessPool | None = None
_pool_failed = False
_threads: ThreadPoolExecutor | None = None
_pool_lock = threading.Lock()


def start_workers(n: int = WORKERS) -> str:
  """Start the worker processes now (they are otherwise started by the first ``evaluate``); returns the mode."""
  global _pool, _pool_failed
  with _pool_lock:
    if _pool is not None and not _pool.healthy():
      _pool.close()
      _pool = None
    if _pool is None and not _pool_failed:
      try:
        _pool = _ProcessPool(max(1, min(n, os.cpu_count() or 1)))
      except Exception as e:  # noqa: BLE001
        _pool_failed = True
        print(f"[rollout] worker processes unavailable ({type(e).__name__}: {e}); using threads", file=sys.stderr)
    return "process" if _pool is not None else "thread"


def shutdown() -> None:
  global _pool, _threads
  with _pool_lock:
    if _pool is not None:
      _pool.close()
      _pool = None
    if _threads is not None:
      _threads.shutdown(wait=False)
      _threads = None


atexit.register(shutdown)


def _run(snap: dict, tasks: list[dict], mode: str, timeout: float) -> tuple[list[dict], str]:
  global _threads
  if mode in ("auto", "process") and start_workers() == "process":
    return _pool.run(snap, tasks, timeout), "process"
  if mode == "inline":
    return [_run_task(dict(t, snap=snap)) for t in tasks], "inline"
  with _pool_lock:
    if _threads is None:
      _threads = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="tpg-rollout")
  futs = [_threads.submit(_run_task, dict(t, snap=snap)) for t in tasks]
  return [f.result() for f in futs], "thread"


# -- proposals ------------------------------------------------------------------------------------------------
def _parse(snapshot: Snapshot, proposal) -> tuple[dict | None, dict | None, str | None]:
  """(internal form, public form, error)."""
  if not isinstance(proposal, dict):
    return None, None, "proposal must be a dict"
  action = proposal.get("action")
  want = ("reach_offset", "reach_direction") if snapshot.kind == "reach" else ("carry_waypoint",)
  if action not in want:
    return None, None, f"action {action!r} does not apply to a {snapshot.kind} (expected one of {want})"
  try:
    xyz = np.asarray(proposal.get("xyz"), float).reshape(3)
    duration = float(proposal.get("duration", 0.5))
  except (TypeError, ValueError):
    return None, None, "xyz must be 3 numbers and duration a number"
  if not np.all(np.isfinite(xyz)) or not np.isfinite(duration):
    return None, None, "non-finite xyz or duration"
  if not 0.0 < duration <= 3.0:
    return None, None, "duration must be in (0, 3] s"
  public = dict(action=action, xyz=[float(v) for v in xyz], duration=duration)
  if action == "reach_offset":
    if np.linalg.norm(xyz) > 0.30:
      return None, None, "reach_offset longer than 0.30 m"
    return dict(via_offset=xyz, duration=duration), public, None
  if action == "reach_direction":
    norm = float(np.linalg.norm(xyz))
    if norm < 1e-6:
      return None, None, "reach_direction is zero"
    dist = float(proposal.get("distance", snapshot.reach_state["p"].via_dist))
    if not 0.01 <= dist <= 0.25:
      return None, None, "reach_direction distance must be in [0.01, 0.25] m"
    public["xyz"] = [float(v) for v in xyz / norm]
    return dict(via_offset=xyz / norm * dist, duration=duration), public, None
  if np.linalg.norm(xyz) > 1.2:
    return None, None, "carry_waypoint farther than 1.2 m from the robot base"
  return dict(waypoint=xyz, duration=duration), public, None


def _candidates(snapshot: Snapshot, dirs: dict, n_max: int) -> list[dict]:
  """Up to ``n_max`` exploration proposals: up, away from the tightest obstacle, along it towards the goal and
  sideways, 3-10 cm from where the fingertips' centroid (reach) or the carried frame (carry) is now."""
  c = np.asarray(dirs["centroid"], float)
  goal = np.asarray(dirs["goal_centroid"], float)
  up = np.array([0.0, 0.0, 1.0])
  g = goal - c
  g = g / np.linalg.norm(g) if np.linalg.norm(g) > 1e-6 else -up
  n = np.asarray(dirs["normal"], float) if dirs.get("normal") is not None else None
  if n is None or np.linalg.norm(n) < 1e-6:
    n = -g  # no obstacle row: treat the goal direction as blocked
  n = n / np.linalg.norm(n)
  t1 = g - (g @ n) * n
  if np.linalg.norm(t1) < 1e-3:
    t1 = np.cross(n, up) if np.linalg.norm(np.cross(n, up)) > 1e-3 else np.array([1.0, 0.0, 0.0])
  t1 = t1 / np.linalg.norm(t1)
  t2 = np.cross(n, t1)

  def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-9)

  # At a concave corner a purely tangent path can stay pinned. Combine progress along
  # the face with a smaller step away from it, before returning to the final goal.
  lateral = unit(np.cross(up, g))
  raw = [(lateral, .085), (-lateral, .085), (unit(t1 + .45 * n), .085),
         (unit(n + .45 * t1), .085), (up, .05), (up, .10), (n, .05),
         (unit(n + up), .08), (t1, .06), (unit(t1 + up), .08), (t2, .06), (-t2, .06)]
  picked: list[tuple[np.ndarray, float]] = []
  for d, s in raw:
    if np.linalg.norm(d) < .99:
      continue
    if any(d @ d2 > 0.95 and abs(s - s2) < 0.02 for d2, s2 in picked):
      continue
    picked.append((d, s))
    if len(picked) >= n_max:
      break
  out = []
  for d, s in picked:
    point = c + s * d
    if snapshot.kind == "reach":
      v = snapshot.reach_state["p"].v_const
      dur = float(np.clip(0.25 + s / v, 0.3, 0.6))
      offset = point - goal
      point = goal + offset * min(1., .10 / max(float(np.linalg.norm(offset)), 1e-9))
      if point[2] < snapshot.reach_state["p"].ground_z + 0.01:
        continue
      out.append(dict(action="reach_offset", xyz=[float(x) for x in point - goal], duration=dur))
    else:
      v = snapshot.carry_state["p"].v_const
      dur = float(np.clip(0.25 + s / v, 0.3, 0.6))
      out.append(dict(action="carry_waypoint", xyz=[float(x) for x in point], duration=dur))
  return out


# -- judging --------------------------------------------------------------------------------------------------
def _metrics(r: dict, window: float, far_tol: float) -> dict:
  """Summary of one rollout (JSON-safe), with its stall prediction."""
  if "error" in r:
    return dict(error=r["error"], wall_ms=r.get("wall_ms"))
  ts, es = np.asarray(r["ts"], float), np.asarray(r["es"], float)
  ok = len(ts) > 0
  rel = r["released_at"]
  # After a release only the part heading for the goal again counts.
  sel = ts >= rel if rel is not None else np.ones(len(ts), bool)
  gain, w = _late(ts[sel], es[sel], window) if ok and sel.sum() > 1 else (0.0, 0.0)
  rate = gain / w if w > 0 else 0.0
  e_end = float(es[-1]) if ok else np.inf
  stalled = bool(not r["done"] and (r["no_target"] or (e_end > far_tol and gain < 0.005)))
  slack = np.asarray(r["slacks"], float)
  raws = np.asarray(r["raws"], float)
  s0 = float(slack[0]) if len(slack) else np.inf
  r0 = float(raws[0]) if len(raws) else np.inf
  smin = float(slack.min()) if len(slack) else np.inf
  rmin = float(raws.min()) if len(raws) else np.inf
  new_pen = bool((smin < min(s0, 0.0) - 0.001) or (rmin < -0.001 and rmin < r0 - 0.001))
  return dict(
    sim_seconds=float(ts[-1]) if ok else 0.0, steps=int(len(ts)), truncated=r["truncated"], done=r["done"],
    no_target=r["no_target"], e_start=float(es[0]) if ok else None, e_end=e_end, e_min=float(es.min()) if ok else None,
    progress=float(es[0] - es[-1]) if ok else 0.0, late_gain=gain, late_window=w, late_rate=rate, stalled=stalled,
    start_slack_mm=1e3 * s0, min_slack_mm=1e3 * smin, start_dist_mm=1e3 * r0, min_dist_mm=1e3 * rmin,
    new_penetration=new_pen, tightest=r["tightest"], qp_fail_frac=r["qp_fail_frac"], within_limits=r["within_limits"],
    target_start=r["target_start"], target_end=r["target_end"],
    goal_changed=bool(r.get("goal_changed", False) or r["target_end"] != r["target_start"]),
    released_at=rel, active_at_end=r["active_at_end"], moved_m=r["moved"], trace_mm=_trace(r["ts"], r["es"]),
    wall_ms=r["wall_ms"])


def _judge(nom: dict, cand: dict, original_target) -> tuple[bool, str | None, float]:
  if "error" in cand:
    return False, "invalid: rollout failed", -np.inf
  if cand["no_target"]:
    return False, "infeasible: no admissible target", -np.inf
  if cand["qp_fail_frac"] > 0:
    return False, "infeasible: QP failed", -np.inf
  if not cand["within_limits"]:
    return False, "infeasible: joint limits", -np.inf
  if cand["new_penetration"]:
    return False, "new penetration", -np.inf
  if original_target is not None and (cand["goal_changed"] or cand["target_end"] != original_target):
    return False, "goal changed (another grasp target selected)", -np.inf
  if cand["truncated"] and not cand["done"]:
    return False, "timeout: rollout cut by the time budget", -np.inf
  if cand["active_at_end"]:
    return False, "ineffective: intermediate goal not released within the horizon", -np.inf
  # Effective = ends measurably closer to the original goal than the nominal rollout (or finishes). Still moving
  # towards the goal at the end is not enough: the controller may run into the same obstacle again after the horizon.
  done = cand["done"]
  if nom.get("stalled", True):
    effective = done or cand["e_end"] < nom["e_end"] - MIN_GAIN
  else:
    effective = done or (not cand["stalled"] and cand["e_end"] <= nom["e_end"] + 0.02)
  if not effective or (cand["moved_m"] < 0.01 and not done):
    return False, "ineffective", -np.inf
  score = (nom["e_end"] - cand["e_end"]) + 0.3 * float(np.clip(cand["late_rate"], -0.2, 0.2)) \
    + 0.5 * float(np.clip(cand["min_slack_mm"] / 1e3, -0.01, 0.01)) + (0.05 if done else 0.0)
  return True, None, float(score)


def _js(x):
  """JSON-safe copy: numpy scalars / arrays to Python, non-finite floats to None."""
  if isinstance(x, dict):
    return {str(k): _js(v) for k, v in x.items()}
  if isinstance(x, (list, tuple)):
    return [_js(v) for v in x]
  if isinstance(x, np.ndarray):
    return _js(x.tolist())
  if isinstance(x, (bool, np.bool_)):
    return bool(x)
  if isinstance(x, (int, np.integer)):
    return int(x)
  if isinstance(x, (float, np.floating)):
    return float(x) if np.isfinite(x) else None
  return x


def _apply(snapshot: Snapshot, internal: dict) -> dict:
  if snapshot.kind == "reach":
    return dict(via_offset=[float(v) for v in internal["via_offset"]], release_tol=RELEASE_TOL_REACH)
  return dict(waypoint=[float(v) for v in internal["waypoint"]], through=True, release_tol=RELEASE_TOL_CARRY)


# -- entry point ----------------------------------------------------------------------------------------------
def evaluate(snapshot: Snapshot, proposal: dict | None = None, *, horizon: float = 1.0, budget: float = 3.0,
             max_candidates: int = 8, window: float = 0.5, mode: str | None = None) -> dict:
  """Roll the snapshot's controller out (background thread). See the module docstring. Returns a JSON-safe dict:

  predicted_stall, stall_reason, proposal (None or dict(action, xyz, duration)), apply (how to apply the returned
  proposal: via offset or waypoint, release tolerance), nominal (metrics), candidates (list of dict(proposal,
  accepted, reason, score, metrics)), validated (with a proposal: dict(proposal, valid, accepted, reason, score,
  metrics)), mode, elapsed_s, snapshot_age_s, release_rule."""
  t0 = time.time()
  mode = (mode or os.environ.get("TPG_ROLLOUT_MODE", "auto")).lower()
  # One horizon for the nominal rollout and every candidate (they are compared at its end); explorations last at
  # most 1 s of it, the rest shows whether the controller then heads for the goal.
  horizon = float(np.clip(horizon, 0.1, 2.0))
  far_tol = 0.03
  snap = dict(kind=snapshot.kind, reach_cls=snapshot.reach_cls, reach_state=snapshot.reach_state,
              carry_cls=snapshot.carry_cls, carry_state=snapshot.carry_state, inputs=snapshot.inputs)
  timeout = budget + 60.0
  with _eval_lock:  # one evaluation at a time on the shared workers
    if mode in ("auto", "process") and start_workers() == "process":
      _pool.prime(snap, timeout)  # (start-up and the model transfer are not charged to the budget)
    deadline = time.time() + max(budget, 0.2)
    out = _evaluate(snapshot, snap, proposal, mode, horizon, deadline, window, far_tol, timeout, max_candidates)
  out["setup_s"] = deadline - max(budget, 0.2) - t0
  out["elapsed_s"] = time.time() - t0
  return _js(out)


_eval_lock = threading.Lock()


def _evaluate(snapshot, snap, proposal, mode, horizon, deadline, window, far_tol, timeout, max_candidates) -> dict:
  t0 = time.time()
  base = dict(horizon=horizon, deadline=deadline, window=window)
  out = dict(kind=snapshot.kind, predicted_stall=False, stall_reason=None, proposal=None, apply=None, nominal=None,
             candidates=[], validated=None, mode=None, snapshot_age_s=t0 - snapshot.stamp,
             release_rule=("clear the via offset after `duration` s or when ReachStatus.via_error < "
                           f"{RELEASE_TOL_REACH} m" if snapshot.kind == "reach" else
                           f"leave the waypoint after `duration` s or within {RELEASE_TOL_CARRY} m of it"))
  tasks = [dict(base, prop=None, dirs=True)]
  parsed = None
  if proposal is not None:
    internal, public, err = _parse(snapshot, proposal)
    parsed = (internal, public)
    if err is not None:
      out["validated"] = dict(proposal=proposal, valid=False, accepted=False, reason=f"invalid: {err}", score=None, metrics=None)
    else:
      tasks.append(dict(base, prop=internal, dirs=False))
  results, used = _run(snap, tasks, mode, timeout)
  out["mode"] = used
  nom = _metrics(results[0], window, far_tol)
  out["nominal"] = nom
  dirs = results[0].get("dirs")
  if "error" in nom:
    out.update(predicted_stall=True, stall_reason="nominal rollout failed")
  elif nom["truncated"] and not nom["done"] and nom["sim_seconds"] < min(horizon, window):
    # Cut by the time budget before a stall could be told from slow progress: no prediction, no candidates.
    out.update(predicted_stall=False, stall_reason=None, warning="nominal rollout truncated by the time budget")
  else:
    out["predicted_stall"] = bool(nom["stalled"] or nom["qp_fail_frac"] > 0.5)
    if nom["no_target"]:
      out["stall_reason"] = "no admissible target"
    elif nom["stalled"]:
      out["stall_reason"] = f"no progress over {window:.1f} s, {1e3 * nom['e_end']:.0f} mm from the goal; tightest: {nom['tightest']}"
    elif nom["qp_fail_frac"] > 0.5:
      out["stall_reason"] = "QP failing"
  original_target = nom.get("target_start") if snapshot.kind == "reach" else None
  if proposal is not None and parsed[0] is not None:
    m = _metrics(results[1], window, far_tol)
    ok, reason, score = _judge(nom, m, original_target) if "error" not in nom else (False, "nominal failed", -np.inf)
    out["validated"] = dict(proposal=parsed[1], valid=True, accepted=ok, reason=reason, score=score, metrics=m)
    if ok:
      out["proposal"], out["apply"] = parsed[1], _apply(snapshot, parsed[0])
  elif proposal is None and out["predicted_stall"] and dirs is not None and not nom.get("no_target"):
    cands = _candidates(snapshot, dirs, max_candidates)
    internals = [_parse(snapshot, c)[0] for c in cands]
    res, _ = _run(snap, [dict(base, prop=i, dirs=False) for i in internals], mode, timeout)
    best = None
    for c, i, r in zip(cands, internals, res, strict=True):
      m = _metrics(r, window, far_tol)
      ok, reason, score = _judge(nom, m, original_target)
      out["candidates"].append(dict(proposal=c, accepted=ok, reason=reason, score=score, metrics=m))
      if ok and (best is None or score > best[0]):
        best = (score, c, i)
    if best is not None:
      out["proposal"], out["apply"] = best[1], _apply(snapshot, best[2])
  out["directions"] = dirs
  out["rollout_s"] = time.time() - t0
  return out
