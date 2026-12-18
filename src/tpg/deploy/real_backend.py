"""The real robot behind the pipeline's backend interface: xArm6, Wuji Hand 1, MV-GoTrack.

Nothing here moves unless ``execute=True``. Without it the arm and hand are only read once, the
tracker is subscribed to, and the commanded joint positions are fed back as if they had been
reached, so the reach can be previewed kinematically on the live object pose.

* Arm: joint positions streamed in servo mode (``set_mode(1)`` + ``set_servo_angle_j``, the only
  arm mode used on this rig), by default through the ROS driver that is already running
  (``RosArm`` and ``deploy/ros_arm_bridge.py``), or directly with xarm-python-sdk (``SdkArm``,
  only when no ROS driver holds the controller). Errors are reported, never cleared.
* Hand: ``WujiHand1`` from the existing deployment (its app folder is given by ``TPG_WUJI_APP``, used
  read-only): position targets through its 200 Hz servo thread and firmware low-pass. Effort is
  the motor current divided by the effort limit.
* Tracker: MV-GoTrack ``deploy/live_tracker.sh`` publishes ``tracked_pose.v1`` JSON on
  ZMQ; poses are in the camera-calibration world and mapped to the arm base with ``C2R.npy``
  (= pose of the base in that world), which must belong to the tracker's calibration session.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

# Site paths of the robot PC, set through the environment.
WUJI_APP = Path(os.environ.get("TPG_WUJI_APP", "wuji_deploy/app"))
CAM_PARAM = Path(os.environ.get("TPG_CAM_PARAM", "shared_data/cam_param"))
HANDEYE = Path(os.environ.get("TPG_HANDEYE", "shared_data/handeye_calibration"))


def load_c2r(path: Path) -> np.ndarray:
  T = np.asarray(np.load(path), dtype=float)
  if T.shape == (3, 4):
    T = np.vstack([T, [0, 0, 0, 1]])
  R = T[:3, :3]
  if T.shape != (4, 4) or not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or abs(np.linalg.det(R) - 1) > 1e-6:
    raise ValueError(f"{path}: not a rigid 4x4 transform")
  return T


def find_c2r(session: str) -> Path:
  hits = sorted((HANDEYE / session).glob("*/C2R.npy"))
  if not hits:
    raise FileNotFoundError(f"no C2R.npy under {HANDEYE / session}")
  return hits[0]


class TrackerClient:
  """Keeps the newest valid pose of one object from the live tracker."""

  def __init__(self, endpoint: str, object_name: str, T_world_base: np.ndarray, calib_session: str | None):
    import zmq

    self.object_name, self.calib_session = object_name, calib_session
    self.T_base_world = np.linalg.inv(T_world_base)
    self.sock = zmq.Context.instance().socket(zmq.SUB)
    self.sock.setsockopt(zmq.RCVHWM, 4)
    self.sock.setsockopt_string(zmq.SUBSCRIBE, "")
    self.sock.connect(endpoint)
    self._lock, self._stop = threading.Lock(), threading.Event()
    self._pose = None  # (T_base_object, stamp_capture, score)
    self.counts = dict(received=0, valid=0, rejected=0)
    self.last_status = "no message yet"
    self._thread = threading.Thread(target=self._loop, daemon=True, name="tracker-sub")
    self._thread.start()

  def _loop(self) -> None:
    import zmq

    poller = zmq.Poller()
    poller.register(self.sock, zmq.POLLIN)
    while not self._stop.is_set():
      if not poller.poll(50):
        continue
      try:
        parts = self.sock.recv_multipart(flags=zmq.NOBLOCK)
        msg = json.loads(parts[-1].decode())
      except Exception:  # noqa: BLE001  (a malformed message must not stop the subscriber)
        self.counts["rejected"] += 1
        continue
      self.counts["received"] += 1
      self.last_status = str(msg.get("status"))
      T = np.asarray(msg.get("T", []), dtype=float)
      ok = (
        bool(msg.get("valid"))
        and msg.get("object") == self.object_name
        and msg.get("frame", "world") == "world"
        and (self.calib_session is None or Path(str(msg.get("calib_session"))).name == self.calib_session)
        and T.shape == (4, 4)
        and np.all(np.isfinite(T))
      )
      if not ok:
        self.counts["rejected"] += 1
        continue
      self.counts["valid"] += 1
      with self._lock:
        self._pose = (self.T_base_world @ T, float(msg["stamp_capture"]), msg.get("score"))

  def latest(self):
    """(T_base_object or None, age in seconds since the image was taken)."""
    with self._lock:
      pose = self._pose
    if pose is None:
      return None, np.inf
    return pose[0].copy(), time.monotonic() - pose[1]

  def close(self) -> None:
    self._stop.set()
    self._thread.join(timeout=1.0)
    self.sock.close(0)


class SdkArm:
  """xArm through xarm-python-sdk directly (no ROS driver may be controlling the arm)."""

  def __init__(self, ip: str, log=print):
    from xarm.wrapper import XArmAPI

    self.arm = XArmAPI(ip, is_radian=True)
    time.sleep(0.3)
    log(f"[arm/sdk] connected={self.arm.connected} state={self.arm.state} mode={self.arm.mode} "
        f"error={self.arm.error_code} warn={self.arm.warn_code}")
    if self.arm.error_code != 0:
      raise RuntimeError(f"xArm reports error {self.arm.error_code}; clear it on site before running")

  def read(self) -> np.ndarray:
    code, states = self.arm.get_joint_states(is_radian=True)
    if code != 0:
      raise RuntimeError(f"xArm get_joint_states returned {code}")
    return np.asarray(states[0], dtype=float)[:6]

  def arm_servo(self) -> None:
    self.arm.motion_enable(enable=True)
    self.arm.set_mode(1)
    self.arm.set_state(0)
    time.sleep(0.2)

  def send(self, q) -> None:
    code = self.arm.set_servo_angle_j(angles=[float(x) for x in q], is_radian=True)
    if code != 0:
      raise RuntimeError(f"set_servo_angle_j returned {code}")

  def effort(self):
    return None  # the SDK path does not read joint torques

  def fault(self):
    return None if self.arm.error_code == 0 else f"xArm error {self.arm.error_code}"

  def close(self, armed: bool) -> None:
    if armed:
      self.arm.set_mode(0)
      self.arm.set_state(0)
    self.arm.disconnect()


class RosArm:
  """xArm through ``deploy/ros_arm_bridge.py`` (the ROS driver keeps owning the controller)."""

  def __init__(self, state_port: int = 5621, target_port: int = 5622, control_port: int = 5623, log=print):
    import zmq

    ctx = zmq.Context.instance()
    self.sub = ctx.socket(zmq.SUB)
    self.sub.setsockopt(zmq.CONFLATE, 1)
    self.sub.setsockopt_string(zmq.SUBSCRIBE, "")
    self.sub.connect(f"tcp://127.0.0.1:{state_port}")
    self.push = ctx.socket(zmq.PUSH)
    self.push.setsockopt(zmq.SNDHWM, 2)
    self.push.connect(f"tcp://127.0.0.1:{target_port}")
    self.req = ctx.socket(zmq.REQ)
    self.req.setsockopt(zmq.RCVTIMEO, 6000)
    self.req.setsockopt(zmq.LINGER, 0)
    self.req.connect(f"tcp://127.0.0.1:{control_port}")
    self._state = None
    try:
      st = self.control("status")
    except Exception as exc:
      raise RuntimeError("no answer from the arm bridge; start deploy/run.sh bridge first") from exc
    log(f"[arm/ros] bridge: joints age {st.get('q_age')}, robot {st.get('robot')}, "
        f"allow_motion={st.get('allow_motion')}, fault={st.get('fault')}")
    if st.get("q") is None or st.get("q_age") is None or st["q_age"] > 0.5:
      raise RuntimeError("the arm bridge has no fresh joint states (is the arm on and the ROS driver running?)")
    if st.get("fault"):
      raise RuntimeError(f"the arm bridge has a latched fault: {st['fault']}")
    self._state = st

  def control(self, cmd: str) -> dict:
    self.req.send_string(json.dumps({"cmd": cmd}))
    return json.loads(self.req.recv_string())

  def _poll(self) -> None:
    import zmq

    try:
      self._state = json.loads(self.sub.recv_string(flags=zmq.NOBLOCK))
    except zmq.Again:
      pass

  def read(self) -> np.ndarray:
    self._poll()
    return np.asarray(self._state["q"], dtype=float)

  def effort(self):
    self._poll()
    eff = self._state.get("effort")
    return None if eff is None else np.asarray(eff, dtype=float)

  def arm_servo(self) -> None:
    out = self.control("arm")
    if not out.get("ok"):
      raise RuntimeError(f"arm bridge refused to arm: {out.get('error')}")

  def send(self, q) -> None:
    self.push.send_string(json.dumps({"q": [float(x) for x in q]}))

  def fault(self):
    self._poll()
    st = self._state
    if st.get("fault"):
      return f"arm bridge: {st['fault']}"
    if time.monotonic() - st["t"] > 0.5:
      return "arm bridge: joint states stopped arriving"
    err = (st.get("robot") or {}).get("err")
    return None if err in (0, None) else f"xArm error {err}"

  def close(self, armed: bool) -> None:
    if armed:
      try:
        self.control("disarm")
      except Exception:  # noqa: BLE001  (the bridge stops streaming by its watchdog anyway)
        pass
    for sock in (self.sub, self.push, self.req):
      sock.close(0)


class RealWorld:
  dt = 0.01

  def __init__(self, *, arm, tracker: TrackerClient | None, execute: bool, effort_limit_a: float = 1.0,
               hand_lowpass_hz: float = 10.0, use_hand: bool = True, log=print):
    self.execute, self.tracker, self.log = execute, tracker, log
    self.effort_limit_a = effort_limit_a
    self._fault = None
    self._next = None
    self.arm = arm
    self.q_arm = self.arm.read()
    log(f"[arm] joints(deg)={np.round(np.degrees(self.q_arm), 1).tolist()}")

    self.hand = None
    if use_hand:
      sys.path.insert(0, str(WUJI_APP))
      from wdeploy import core as wcore
      from wdeploy.hand_real import WujiHand1

      self.hand = WujiHand1(wcore.HandConsts.load(), effort_limit_a=effort_limit_a, lowpass_hz=hand_lowpass_hz, log=log)
      info = self.hand.connect()
      self.q_hand = np.asarray(info["q"], dtype=float)
      log(f"[hand] connected; joints(rad)={np.round(self.q_hand, 2).tolist()}")
      log(f"[hand] temperature={info.get('joint_temperature')} error={info.get('joint_error_code')}")
    else:
      from tpg.sim import scene

      self.q_hand = scene.nominal_hand_pose()
    self.effort = np.zeros(20)

    if execute:
      self.arm.arm_servo()
      if self.hand is not None:
        self.hand.enable()
      log(f"[real] EXECUTE: arm in servo mode, hand {'enabled' if self.hand is not None else 'not used'}")
    else:
      log("[real] preview: nothing will move; commanded joints are fed back as measurements")

  def prepare_hand(self, seconds: float = 1.5) -> None:
    """Bring the fingers to the open pre-grasp posture (grasp fingers open, ring and little
    finger curled) with a slow ramp, before the reach starts. The reach assumes that posture; a
    hand left elsewhere would otherwise be sent there in one step."""
    if not self.execute or self.hand is None:
      return
    from tpg.sim import scene

    target = scene.nominal_hand_pose()
    far = float(np.abs(self.hand.read().q - target).max())
    if far < 0.05:
      return  # already there (e.g. the previous run ended in this posture)
    seconds = max(0.4, min(seconds, far / 1.0))  # at most about 1 rad/s
    self.log(f"[hand] ramping to the open posture in {seconds:.1f} s")
    if not self.hand.ramp_to(target, seconds):
      raise RuntimeError(f"hand ramp failed: {self.hand.fault()}")
    time.sleep(0.3)

  # -- backend interface -------------------------------------------------------------------------
  def read(self):
    if self.execute:
      self.q_arm = self.arm.read()
      if self.hand is not None:
        st = self.hand.read()
        self.q_hand = st.q
        eff = st.extra.get("effort")
        if eff is not None:
          self.effort = np.asarray(eff, dtype=float) / self.effort_limit_a
    return self.q_arm.copy(), self.q_hand.copy(), self.effort.copy()

  def arm_effort(self):
    return self.arm.effort() if self.execute else None

  def tracked_pose(self):
    if self.tracker is None:
      return None, np.inf
    return self.tracker.latest()

  def command(self, q_arm_target, q_hand_target) -> None:
    if not self.execute:
      self.q_arm, self.q_hand = np.asarray(q_arm_target, float).copy(), np.asarray(q_hand_target, float).copy()
      return
    try:
      self.arm.send(q_arm_target)
    except RuntimeError as exc:
      self._fault = str(exc)
    if self.hand is not None:
      self.hand.command(np.asarray(q_hand_target, dtype=float), self.dt)
    else:
      self.q_hand = np.asarray(q_hand_target, dtype=float).copy()  # no hand: the command is the state

  def wait_tick(self) -> None:
    now = time.monotonic()
    self._next = now + self.dt if self._next is None or self._next < now - self.dt else self._next + self.dt
    delay = self._next - time.monotonic()
    if delay > 0:
      time.sleep(delay)

  def fault(self):
    if self._fault is None and self.hand is not None and self.hand.fault():
      self._fault = f"hand: {self.hand.fault()}"
    if self._fault is None:
      self._fault = self.arm.fault()
    return self._fault

  def close(self) -> None:
    """Stop streaming. The arm goes back to position mode where it stands; the hand driver
    disables the finger motors (the fingers go limp), so support a held object first."""
    try:
      self.arm.close(self.execute)
    finally:
      if self.hand is not None:
        self.hand.close()
      if self.tracker is not None:
        self.tracker.close()
